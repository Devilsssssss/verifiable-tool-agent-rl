from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toolrl.environment import REASON_CODE_SCORING_PROTOCOL, SCORING_PROTOCOL
from toolrl.io import load_tasks, write_jsonl
from toolrl.metrics import summarize_reports
from toolrl.prompts import INPUT_CONTRACTS, LEGACY_INPUT_CONTRACT
from toolrl.rollout import run_episode
from toolrl.transformers_policy import normalize_tool_response


def tool_to_openai_schema(tool):
    signature, doc = inspect.signature(tool), inspect.getdoc(tool) or ""
    args_doc = dict(re.findall(r"^\s+(\w+):\s*(.*)$", doc.split("Args:", 1)[-1].split("\n\n", 1)[0], re.MULTILINE)) if "Args:" in doc else {}
    properties, required = {}, []
    for name, parameter in signature.parameters.items():
        annotation = str(parameter.annotation)
        kind = {"int": "integer", "float": "number", "bool": "boolean"}.get(annotation, "string")
        enum = re.findall(r"['\"]([^'\"]+)['\"]", annotation) if "Literal[" in annotation else []
        properties[name] = {"type": "string" if enum else kind, **({"enum": enum} if enum else {}), **({"description": args_doc[name]} if name in args_doc else {})}
        if parameter.default is inspect.Parameter.empty:
            required.append(name)
    return {"type": "function", "function": {"name": tool.__name__, "description": doc.split("\n\n", 1)[0], "parameters": {"type": "object", "properties": properties, "required": required, "additionalProperties": False}}}


def setting(name, default=None):
    env_path = Path(__file__).resolve().parents[1] / ".env"
    values = {key.strip(): value.strip().strip("'\"") for line in env_path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.lstrip().startswith("#") and "=" in line for key, _, value in [line.partition("=")]} if env_path.exists() else {}
    return os.environ.get(name) or values.get(name, default)

def ordered_map(function, tasks, workers):
    with ThreadPoolExecutor(max_workers=workers) as executor:
        yield from executor.map(function, tasks)

class OpenAIToolPolicy:
    def __init__(self, model_id, *, max_new_tokens=512, temperature=0.0, disable_thinking=False, api_key=None, base_url=None):
        self.model_id, self.max_new_tokens, self.temperature = model_id, max_new_tokens, temperature
        self.disable_thinking, self.api_key = disable_thinking, api_key or setting("SILICONFLOW_API_KEY")
        self.base_url = (base_url or setting("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")).rstrip("/")
        self.api_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def __call__(self, messages, tools):
        wire_messages = []
        for message in messages:
            calls = message.get("tool_calls") or []
            wire_messages.append({**message, "tool_calls": [{**call, "type": "function", "function": {**call["function"], "arguments": json.dumps(call["function"]["arguments"]) if isinstance(call["function"].get("arguments"), dict) else call["function"].get("arguments")}} for call in calls]} if calls else message)
        payload = {"model": self.model_id, "messages": wire_messages, "tools": [tool_to_openai_schema(tool) for tool in tools], "max_tokens": self.max_new_tokens, "temperature": self.temperature}
        if self.disable_thinking: payload["enable_thinking"] = False
        request = urllib.request.Request(f"{self.base_url}/chat/completions", json.dumps(payload).encode(), {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    result = json.loads(response.read())
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as error:
                retryable = not isinstance(error, urllib.error.HTTPError) or error.code == 429 or error.code >= 500
                if attempt == 3 or not retryable:
                    raise
                time.sleep(2**attempt)
        response = result["choices"][0]["message"]
        usage = result.get("usage") or {}
        self.api_usage = {key: value + int(usage.get(key, 0)) for key, value in self.api_usage.items()}
        for call in response.get("tool_calls") or []:
            try:
                arguments = json.loads(call["function"]["arguments"])
            except (KeyError, TypeError, json.JSONDecodeError): continue
            if isinstance(arguments, dict): call["function"]["arguments"] = arguments
        if not response.get("tool_calls"):
            response = normalize_tool_response(response)
        response["_generated_tokens"] = int(usage.get("completion_tokens", 0))
        return response


def main():
    parser = argparse.ArgumentParser(description="evaluate an OpenAI-compatible API model")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reward-mode", choices=("sparse", "shaped", "strict_shaped"), default="shaped")
    parser.add_argument("--scoring-protocol", choices=(SCORING_PROTOCOL, REASON_CODE_SCORING_PROTOCOL), default=SCORING_PROTOCOL)
    parser.add_argument("--input-contract", choices=INPUT_CONTRACTS, default=LEGACY_INPUT_CONTRACT)
    parser.add_argument("--disable-thinking", action="store_true")
    args = parser.parse_args()
    if not setting("SILICONFLOW_API_KEY"):
        raise SystemExit("SILICONFLOW_API_KEY is required in the environment or repo-root .env")

    tasks = load_tasks(args.tasks)[:args.limit]
    def evaluate_task(task):
        policy = OpenAIToolPolicy(args.model_id, max_new_tokens=args.max_new_tokens, temperature=args.temperature, disable_thinking=args.disable_thinking)
        record = run_episode(task, policy, reward_mode=args.reward_mode, scoring_protocol=args.scoring_protocol, input_contract=args.input_contract)
        record.update(run_name=args.run_name, scoring_protocol=args.scoring_protocol, input_contract=args.input_contract, reward_mode=args.reward_mode)
        return record, policy.api_usage

    records, partial = [], args.output.with_suffix(".partial.jsonl")
    api_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for index, (record, usage) in enumerate(ordered_map(evaluate_task, tasks, args.workers), 1):
        api_usage = {key: api_usage[key] + usage[key] for key in api_usage}
        records.append(record)
        write_jsonl(partial, records)
        print(json.dumps({"index": index, "task_id": record["task_id"], "success": record["success"]}), flush=True)
    partial.replace(args.output)
    summary = {"run_name": args.run_name, "model_id": args.model_id, "seed": args.seed, "temperature": args.temperature, "max_new_tokens": args.max_new_tokens, "reward_mode": args.reward_mode, "input_format": "openai-tools", "input_intervention": "original", "tasks_path": str(args.tasks), "tasks_sha256": hashlib.sha256(args.tasks.read_bytes()).hexdigest(), "limit": args.limit, "scoring_protocol": args.scoring_protocol, "input_contract": args.input_contract, "api_usage": api_usage, **summarize_reports(records)}
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
