from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolrl.audit import audit_tasks
from toolrl.generator import generate_tasks
from toolrl.io import load_tasks, write_jsonl
from toolrl.position_shift import target_order_position
from toolrl.reason_codes import strict_reason_code_task
from toolrl.return_holdout import RETURN_FAMILIES, build_return_holdout


def _merge_unique(existing, additions):
    by_id = {task.task_id: task for task in existing}
    merged = list(existing)
    for task in additions:
        previous = by_id.get(task.task_id)
        if previous is None:
            by_id[task.task_id] = task
            merged.append(task)
        elif previous != task:
            raise ValueError(f"conflicting duplicate task_id detected: {task.task_id}")
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Freeze a fresh strict-v3 reason-code return holdout"
    )
    parser.add_argument("--seed", type=int, default=20261031)
    parser.add_argument("--id-offset", type=int, default=60_000_000)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/reason-code-grpo-v1/holdout/tasks_test.jsonl",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "artifacts/reason-code-grpo-v1-holdout-audit.summary.json",
    )
    parser.add_argument("--development-dir", type=Path, default=ROOT / "data/generated")
    parser.add_argument("--heldout", type=Path, nargs="*", default=[])
    args = parser.parse_args()

    generated = generate_tasks({"test": 300}, seed=args.seed)
    source = [task for task in generated if task.family in RETURN_FAMILIES]
    tasks = [strict_reason_code_task(task) for task in build_return_holdout(
        source, seed=args.seed, id_offset=args.id_offset
    )]
    existing = [
        task
        for split in ("train", "validation", "test")
        for task in load_tasks(args.development_dir / f"tasks_{split}.jsonl")
    ]
    for path in args.heldout:
        existing = _merge_unique(existing, load_tasks(path))
    audit = audit_tasks(existing + tasks)
    expected = "".join(json.dumps(task.to_dict(), sort_keys=True) + "\n" for task in tasks)
    if args.output.exists() and args.output.read_text(encoding="utf-8") != expected:
        raise ValueError("refusing to overwrite a different frozen reason-code holdout")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, (task.to_dict() for task in tasks))
    summary = {
        "status": "frozen-before-reason-code-grpo-evaluation",
        "seed": args.seed,
        "id_offset": args.id_offset,
        "tasks": len(tasks),
        "family_counts": dict(Counter(task.family for task in tasks)),
        "position_counts": dict(sorted(Counter(target_order_position(task) for task in tasks).items())),
        "audit": audit,
        "file_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "scoring_protocol": "strict-v3-reason-code",
        "input_contract": "reason-code-v1",
        "selection_policy": "Freeze before evaluating any candidate adapter; do not tune on outcomes.",
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
