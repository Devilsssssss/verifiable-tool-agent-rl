from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolrl.environment import REASON_CODE_SCORING_PROTOCOL, RetailToolEnvironment
from toolrl.expert import grpo_row, reset_environment
from toolrl.io import load_tasks, write_jsonl
from toolrl.prompts import REASON_CODE_INPUT_CONTRACT
from toolrl.reason_codes import strict_reason_code_task


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Freeze strict-v3 reason-code GRPO training data without touching history"
    )
    parser.add_argument(
        "--source", type=Path, default=ROOT / "data/return-boundary-v1/tasks_train.jsonl"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/reason-code-grpo-v1/train.jsonl"
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "artifacts/reason-code-grpo-v1-training-audit.summary.json",
    )
    args = parser.parse_args()

    tasks = [strict_reason_code_task(task) for task in load_tasks(args.source)]
    if not tasks or any(task.split not in {"train", "return-boundary-train"} for task in tasks):
        raise ValueError("source must contain training tasks only")

    rows = []
    for task in tasks:
        environment = RetailToolEnvironment()
        reset_environment(
            environment,
            task,
            reward_mode="strict_shaped",
            scoring_protocol=REASON_CODE_SCORING_PROTOCOL,
        )
        for step in task.expert_plan:
            getattr(environment, step["tool"])(**step["arguments"])
        if not environment.reward_report["success"]:
            raise ValueError(f"expert plan failed strict-v3 audit for {task.task_id}")
        rows.append(
            grpo_row(
                task,
                reward_mode="strict_shaped",
                scoring_protocol=REASON_CODE_SCORING_PROTOCOL,
                input_contract=REASON_CODE_INPUT_CONTRACT,
            )
        )

    expected = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    if args.output.exists() and args.output.read_text(encoding="utf-8") != expected:
        raise ValueError("refusing to overwrite a different frozen reason-code GRPO file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, rows)
    summary = {
        "status": "frozen-before-reason-code-grpo",
        "source": str(args.source),
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "tasks": len(tasks),
        "reward_mode": "strict_shaped",
        "scoring_protocol": REASON_CODE_SCORING_PROTOCOL,
        "input_contract": REASON_CODE_INPUT_CONTRACT,
        "expert_strict_successes": len(rows),
        "selection_policy": "Freeze before any candidate GRPO training or holdout evaluation.",
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
