from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolrl.audit import audit_tasks
from toolrl.environment import REASON_CODE_SCORING_PROTOCOL
from toolrl.expert import replay_expert
from toolrl.generator import generate_tasks
from toolrl.io import load_tasks, write_jsonl
from toolrl.observable_search import (
    add_observable_order_search,
    audit_observable_order_search,
)
from toolrl.position_shift import target_order_position
from toolrl.prompts import OBSERVABLE_REASON_CODE_INPUT_CONTRACT
from toolrl.reason_codes import strict_reason_code_task
from toolrl.return_holdout import RETURN_FAMILIES, build_return_holdout


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Freeze a fresh observable-search reason-code confirmation set"
    )
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--id-offset", type=int, default=80_000_000)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/observable-reason-code-v2/confirmation/tasks_test.jsonl",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "artifacts/observable-reason-code-v2-confirmation-audit.summary.json",
    )
    parser.add_argument("--development-dir", type=Path, default=ROOT / "data/generated")
    parser.add_argument("--heldout", type=Path, nargs="*", default=[])
    args = parser.parse_args()

    generated = generate_tasks({"test": 300}, seed=args.seed)
    source = [task for task in generated if task.family in RETURN_FAMILIES]
    tasks = build_return_holdout(
        source,
        seed=args.seed,
        id_offset=args.id_offset,
        output_split="observable-reason-code-v2-confirmation",
    )
    tasks = [
        add_observable_order_search(
            strict_reason_code_task(
                replace(
                    task,
                    task_id=task.task_id.replace(
                        "return-holdout-", "observable-reason-code-v2-", 1
                    ),
                    template_id=task.template_id.replace(
                        "return-holdout-", "observable-reason-code-v2-", 1
                    ),
                )
            )
        )
        for task in tasks
    ]
    search_reports = [audit_observable_order_search(task) for task in tasks]
    strict_reports = [
        replay_expert(
            task,
            scoring_protocol=REASON_CODE_SCORING_PROTOCOL,
            input_contract=OBSERVABLE_REASON_CODE_INPUT_CONTRACT,
        )
        for task in tasks
    ]
    if not all(report["reward_report"]["success"] for report in strict_reports):
        raise ValueError("observable confirmation expert audit failed")

    existing = [
        task
        for split in ("train", "validation", "test")
        for task in load_tasks(args.development_dir / f"tasks_{split}.jsonl")
    ]
    for path in args.heldout:
        existing.extend(load_tasks(path))
    audit = audit_tasks(existing + tasks)
    expected = "".join(
        json.dumps(task.to_dict(), sort_keys=True) + "\n" for task in tasks
    )
    if args.output.exists() and args.output.read_text(encoding="utf-8") != expected:
        raise ValueError("refusing to overwrite a different frozen confirmation set")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, (task.to_dict() for task in tasks))
    summary = {
        "status": "frozen-before-observable-reason-code-v2-evaluation",
        "seed": args.seed,
        "id_offset": args.id_offset,
        "tasks": len(tasks),
        "family_counts": dict(Counter(task.family for task in tasks)),
        "position_counts": dict(
            sorted(Counter(target_order_position(task) for task in tasks).items())
        ),
        "observable_search_inspections": sum(
            report["inspections"] for report in search_reports
        ),
        "strict_v3_expert_successes": len(strict_reports),
        "audit": audit,
        "file_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "scoring_protocol": REASON_CODE_SCORING_PROTOCOL,
        "input_contract": OBSERVABLE_REASON_CODE_INPUT_CONTRACT,
        "selection_policy": (
            "Freeze before evaluating either SFT seed; do not tune on outcomes."
        ),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
