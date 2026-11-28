from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolrl.environment import REASON_CODE_SCORING_PROTOCOL, SCORING_PROTOCOL
from toolrl.io import load_tasks, write_jsonl
from toolrl.metrics import summarize_reports
from toolrl.position_shift import target_order_position
from toolrl.prompts import INPUT_CONTRACTS, LEGACY_INPUT_CONTRACT
from toolrl.rollout import run_episode
from toolrl.transformers_policy import TransformersToolPolicy


def summarize_group(task, group, reward_modes=("sparse", "shaped", "strict_shaped", "state_shaped")):
    scores = {mode: [row[mode] for row in group] for mode in reward_modes}
    trajectories = {tuple((step["tool"], json.dumps(step["arguments"], sort_keys=True)) for step in row["trace"]) for row in group}
    return {"task_id": task.task_id, "family": task.family, "rewards": scores, "reward_stdev": {mode: statistics.pstdev(values) for mode, values in scores.items()}, "unique_tool_trajectories": len(trajectories), "successes": sum(row["success"] for row in group)}


def select_probe_tasks(tasks, limit, families=None):
    buckets = {}
    for task in tasks:
        if task.split.endswith("train") and (not families or task.family in families):
            buckets.setdefault((task.family, target_order_position(task)), []).append(task)
    selected = []
    while buckets and len(selected) < limit:
        for key in sorted(buckets):
            selected.append(buckets[key].pop(0))
            if not buckets[key]:
                del buckets[key]
            if len(selected) == limit:
                break
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="Training-only reward variation preflight")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--temperature", type=float, default=1.2)
    parser.add_argument("--top-p", type=float, default=0.98)
    parser.add_argument("--scoring-protocol", choices=(SCORING_PROTOCOL, REASON_CODE_SCORING_PROTOCOL), default=SCORING_PROTOCOL)
    parser.add_argument("--input-contract", choices=INPUT_CONTRACTS, default=LEGACY_INPUT_CONTRACT)
    parser.add_argument("--families", nargs="+")
    args = parser.parse_args()
    if args.limit < 1 or args.generations < 2 or args.temperature <= 0:
        raise ValueError("require positive limit/temperature and at least two generations")
    tasks = select_probe_tasks(load_tasks(args.tasks), args.limit, args.families)
    if not tasks or any(not task.split.endswith("train") for task in tasks):
        raise ValueError("reward preflight only accepts nonempty training tasks")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    policy = TransformersToolPolicy(
        model, tokenizer, max_new_tokens=512, temperature=args.temperature, top_p=args.top_p
    )
    records, groups = [], []
    partial_path = args.output.with_suffix(".partial.jsonl")
    for task in tasks:
        group = []
        for generation in range(args.generations):
            record = run_episode(task, policy, scoring_protocol=args.scoring_protocol, input_contract=args.input_contract)
            record["generation"] = generation
            records.append(record)
            group.append(record)
            write_jsonl(partial_path, records)
        groups.append(summarize_group(task, group))
        print(json.dumps(groups[-1]), flush=True)
    partial_path.replace(args.output)
    summary = {
        "adapter": str(args.adapter),
        "tasks": str(args.tasks),
        "tasks_sha256": hashlib.sha256(args.tasks.read_bytes()).hexdigest(),
        "groups": len(groups),
        "generations": args.generations,
        "seed": args.seed,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens_per_turn": 512,
        "scope": (
            "Transformers inference preflight, not native GRPO group measurements. "
            "Task action budgets stay fixed; native GRPO logs remain authoritative."
        ),
        "reward_modes": {
            mode: {
                "nonconstant_groups": sum(group["reward_stdev"][mode] > 0 for group in groups),
                "mean_group_stdev": statistics.mean(
                    group["reward_stdev"][mode] for group in groups
                ),
                "all_zero_groups": sum(not any(group["rewards"][mode]) for group in groups),
            }
            for mode in ("sparse", "shaped", "strict_shaped", "state_shaped")
        },
        "mixed_success_groups": sum(0 < group["successes"] < args.generations for group in groups),
        "mean_unique_tool_trajectories": statistics.mean(group["unique_tool_trajectories"] for group in groups),
        "group_details": groups,
        **summarize_reports(records),
    }
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
