from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolrl.io import load_tasks, read_jsonl
from toolrl.position_shift import target_order_position


def _counts(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    if not total:
        raise ValueError("cannot analyze an empty run")
    successes = sum(bool(row.get("success")) for row in records)
    compliant = sum(bool(row.get("policy_compliant")) for row in records)
    inspected = sum(bool(row.get("target_order_inspected")) for row in records)
    terminal = sum(bool(row.get("terminal_goal_satisfied")) for row in records)
    return {
        "tasks": total,
        "strict_successes": successes,
        "strict_success_rate": successes / total,
        "policy_compliant_tasks": compliant,
        "policy_compliance_rate": compliant / total,
        "target_order_inspected_tasks": inspected,
        "target_order_inspection_rate": inspected / total,
        "terminal_goal_completions": terminal,
        "terminal_goal_completion_rate": terminal / total,
    }


def _stratify(
    rows: list[dict[str, Any]], task_by_id: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        task = task_by_id[row["task_id"]]
        position = target_order_position(task)
        groups[f"{task.family}/position_{position}"].append(row)
    return {key: _counts(group) for key, group in sorted(groups.items())}


def _episode_violations(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        violations = set(row.get("violations", []))
        if not violations:
            violations = {
                step["violation"]
                for step in row.get("trace", [])
                if step.get("violation")
            }
        counts.update(violations)
    return dict(sorted(counts.items()))


def _failure_diagnostics(
    rows: list[dict[str, Any]], task_by_id: dict[str, Any]
) -> dict[str, dict[str, int]]:
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        if row.get("success"):
            continue
        task = task_by_id[row["task_id"]]
        position = target_order_position(task)
        counts = groups[f"{task.family}/position_{position}"]
        counts["failed_tasks"] += 1
        counts["target_not_inspected_tasks"] += not row.get("target_order_inspected")
        counts["terminal_but_policy_noncompliant_tasks"] += bool(
            row.get("terminal_goal_satisfied") and not row.get("policy_compliant")
        )

        goal_id = task.to_dict().get("goal", {}).get("order_id")
        trace = row.get("trace", [])
        wrong_order_calls = [
            step
            for step in trace
            if step.get("tool") == "get_order"
            and step.get("arguments", {}).get("order_id") != goal_id
        ]
        counts["wrong_order_inspected_tasks"] += bool(wrong_order_calls)
        counts["wrong_order_get_order_calls"] += len(wrong_order_calls)

        violations = set(row.get("violations", []))
        if not violations:
            violations = {
                step["violation"]
                for step in trace
                if step.get("violation")
            }
        counts["escalation_reason_code_mismatch_episodes"] += (
            "escalation_reason_code_mismatch" in violations
        )
        counts["return_window_closed_episodes"] += "return_window_closed" in violations
        counts["step_limit_episodes"] += "step_limit" in violations

        closed_seen = False
        repeated_return_calls = 0
        return_calls = 0
        for step in trace:
            if step.get("tool") == "request_return":
                return_calls += 1
                repeated_return_calls += closed_seen
            if step.get("violation") == "return_window_closed":
                closed_seen = True
        if task.family == "return_expired":
            counts["request_return_calls_on_expired_tasks"] += return_calls
        counts["request_return_after_closed_episodes"] += repeated_return_calls > 0
        counts["request_return_calls_after_closed"] += repeated_return_calls

    return {
        key: dict(sorted(counts.items()))
        for key, counts in sorted(groups.items())
    }


def analyze(
    tasks_path: Path, seed45_path: Path, seed46_path: Path
) -> dict[str, Any]:
    tasks = load_tasks(tasks_path)
    task_by_id = {task.task_id: task for task in tasks}
    if len(task_by_id) != len(tasks):
        raise ValueError("duplicate task IDs in frozen task set")

    run_paths = {45: seed45_path, 46: seed46_path}
    records_by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for seed, path in run_paths.items():
        rows = read_jsonl(path)
        by_id = {row["task_id"]: row for row in rows}
        if len(by_id) != len(rows):
            raise ValueError(f"duplicate rollout task IDs for seed {seed}")
        unknown = set(by_id) - set(task_by_id)
        missing = set(task_by_id) - set(by_id)
        if unknown or missing:
            raise ValueError(
                f"seed {seed} task coverage mismatch: missing={len(missing)}, "
                f"unknown={len(unknown)}"
            )
        records_by_seed[seed] = by_id

    seed_reports: dict[str, Any] = {}
    for seed, by_id in records_by_seed.items():
        rows = list(by_id.values())
        overall = _counts(rows)
        overall["gate_pass"] = (
            overall["tasks"] == 120
            and overall["strict_successes"] >= 108
            and overall["target_order_inspected_tasks"] == 120
            and overall["policy_compliant_tasks"] == 120
        )
        seed_reports[str(seed)] = {
            "overall": overall,
            "by_family_and_target_position": _stratify(rows, task_by_id),
            "episodes_with_violation_by_type": _episode_violations(rows),
            "failure_diagnostics_by_family_and_target_position": _failure_diagnostics(
                rows, task_by_id
            ),
        }

    seed45 = records_by_seed[45]
    seed46 = records_by_seed[46]
    paired = Counter()
    for task_id in task_by_id:
        left = bool(seed45[task_id].get("success"))
        right = bool(seed46[task_id].get("success"))
        paired[
            "both_success" if left and right else
            "seed45_only" if left else
            "seed46_only" if right else
            "both_fail"
        ] += 1

    return {
        "analysis": "reason-code-sft-gate-v1",
        "tasks_path": str(tasks_path),
        "tasks_sha256": hashlib.sha256(tasks_path.read_bytes()).hexdigest(),
        "task_count": len(tasks),
        "gate": {
            "minimum_strict_successes": 108,
            "minimum_target_order_inspected_tasks": 120,
            "minimum_policy_compliant_tasks": 120,
            "must_pass_per_seed": True,
        },
        "seeds": seed_reports,
        "paired_strict_success_outcomes": dict(sorted(paired.items())),
        "decision": (
            "blocked: at least one matched SFT seed fails the pre-registered gate"
            if not all(seed_reports[str(seed)]["overall"]["gate_pass"] for seed in (45, 46))
            else "eligible for a bounded GRPO pilot; this is not evidence of RL gain"
        ),
        "interpretation_note": (
            "Violation counts are episode counts per violation type, not repeated tool-call counts. "
            "Position strata are computed from the task's sorted list_orders IDs."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit matched reason-code SFT seeds against the frozen GRPO gate"
    )
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--seed45", type=Path, required=True)
    parser.add_argument("--seed46", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.tasks, args.seed45, args.seed46)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
