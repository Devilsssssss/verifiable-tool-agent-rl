import json
import sys
from pathlib import Path

from toolrl.generator import generate_tasks
from toolrl.position_shift import create_balanced_position_tasks, target_order_position

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_reason_code_sft_gate import _failure_diagnostics, analyze


def test_reason_code_gate_analysis_uses_task_positions_and_paired_runs(tmp_path: Path) -> None:
    tasks = generate_tasks({"test": 40}, seed=81)
    tasks = [task for task in tasks if task.family in {"return_eligible", "return_expired"}]
    tasks = create_balanced_position_tasks(tasks, seed=82, output_split="confirmation")
    task_path = tmp_path / "tasks.jsonl"
    task_path.write_text(
        "".join(json.dumps(task.to_dict()) + "\n" for task in tasks), encoding="utf-8"
    )

    seed45 = []
    seed46 = []
    for index, task in enumerate(tasks):
        seed45.append(
            {
                "task_id": task.task_id,
                "success": index < 15,
                "policy_compliant": index < 19,
                "target_order_inspected": index < 18,
                "terminal_goal_satisfied": index < 20,
                "violations": [] if index < 19 else ["step_limit"],
            }
        )
        seed46.append(
            {
                "task_id": task.task_id,
                "success": index < 17,
                "policy_compliant": index < 20,
                "target_order_inspected": index < 20,
                "terminal_goal_satisfied": index < 20,
                "violations": [] if index < 20 else ["step_limit"],
            }
        )
    seed45_path = tmp_path / "seed45.jsonl"
    seed46_path = tmp_path / "seed46.jsonl"
    seed45_path.write_text(
        "".join(json.dumps(row) + "\n" for row in seed45), encoding="utf-8"
    )
    seed46_path.write_text(
        "".join(json.dumps(row) + "\n" for row in seed46), encoding="utf-8"
    )

    report = analyze(task_path, seed45_path, seed46_path)

    assert report["task_count"] == 16
    assert report["seeds"]["45"]["overall"]["strict_successes"] == 15
    assert report["seeds"]["45"]["overall"]["gate_pass"] is False
    assert report["seeds"]["46"]["overall"]["gate_pass"] is False
    assert report["paired_strict_success_outcomes"] == {
        "both_success": 15,
        "seed46_only": 1,
    }
    assert set(report["seeds"]["45"]["by_family_and_target_position"]) == {
        f"{family}/position_{position}"
        for family in ("return_eligible", "return_expired")
        for position in (1, 2)
    }


def test_failure_diagnostics_count_wrong_orders_and_retries_after_closed_return() -> None:
    tasks = generate_tasks({"test": 40}, seed=83)
    task = next(task for task in tasks if task.family == "return_expired")
    goal_order_id = task.goal["order_id"]
    decoy_order_id = next(
        order["id"]
        for order in task.initial_state["orders"]
        if order["id"] != goal_order_id
    )
    row = {
        "task_id": task.task_id,
        "success": False,
        "policy_compliant": False,
        "target_order_inspected": False,
        "terminal_goal_satisfied": True,
        "trace": [
            {
                "tool": "get_order",
                "arguments": {"order_id": decoy_order_id},
                "violation": None,
            },
            {
                "tool": "request_return",
                "arguments": {},
                "violation": "return_window_closed",
            },
            {
                "tool": "request_return",
                "arguments": {},
                "violation": "return_window_closed",
            },
            {"tool": "finish", "arguments": {}, "violation": "step_limit"},
        ],
    }

    report = _failure_diagnostics([row], {task.task_id: task})
    position = target_order_position(task)
    assert report[f"return_expired/position_{position}"] == {
        "escalation_reason_code_mismatch_episodes": 0,
        "failed_tasks": 1,
        "request_return_after_closed_episodes": 1,
        "request_return_calls_after_closed": 1,
        "request_return_calls_on_expired_tasks": 2,
        "return_window_closed_episodes": 1,
        "step_limit_episodes": 1,
        "target_not_inspected_tasks": 1,
        "terminal_but_policy_noncompliant_tasks": 1,
        "wrong_order_get_order_calls": 1,
        "wrong_order_inspected_tasks": 1,
    }
