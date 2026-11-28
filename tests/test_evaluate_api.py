import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import evaluate_api
from evaluate_api import OpenAIToolPolicy, tool_to_openai_schema

from toolrl.environment import RetailToolEnvironment
from toolrl.generator import generate_tasks
from toolrl.rollout import environment_tools, run_episode


def test_reason_code_schema():
    tools = {tool.__name__: tool for tool in environment_tools(RetailToolEnvironment(), input_contract="reason-code-v2")}
    escalation = tool_to_openai_schema(tools["escalate_to_human"])["function"]["parameters"]
    assert escalation["properties"]["reason_code"]["enum"] == ["shipped_order_cannot_cancel", "return_window_expired"]
    assert "reason_code" in escalation["required"]
    assert tool_to_openai_schema(tools["cancel_order"])["function"]["parameters"]["properties"]["order_id"]["type"] == "integer"


def test_api_arguments_reach_run_episode(monkeypatch):
    task = generate_tasks({"train": 1})[0]
    email = task.initial_state["users"][0]["email"]
    def reply(arguments):
        return {"choices": [{"message": {"tool_calls": [{"id": "c1", "function": {"name": "lookup_user", "arguments": arguments}}]}}], "usage": {"completion_tokens": 1}}
    responses = [reply(json.dumps({"email": email})), {"choices": [{"message": {"content": "done"}}]}, reply("{") , {"choices": [{"message": {"content": "done"}}]}]
    monkeypatch.setattr(evaluate_api.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(json.dumps(responses.pop(0)).encode()))
    policy = OpenAIToolPolicy("test", api_key="x", base_url="http://test")
    assert run_episode(task, policy)["trace"][0]["success"]
    assert run_episode(task, policy)["trace"][0]["violation"] == "invalid_tool_call"


def test_workers_preserve_task_order():
    assert list(evaluate_api.ordered_map(lambda item: item, [0, 1], 2)) == [0, 1]
