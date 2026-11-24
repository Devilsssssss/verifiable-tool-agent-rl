"""Read-only validation of observable-reason-code-v2 training outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

EXPECTED = {
    "base_model_suffix": "models/Qwen3-1.7B",
    "input_contract": "reason-code-v2",
    "input_format": "canonical-v4",
    "epochs": 1.0,
    "learning_rate": 0.0002,
    "max_length": 4096,
    "batch_size": 1,
    "gradient_accumulation": 8,
    "train_samples": 900,
    "validation_samples": 120,
}


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def inspect_run(root: Path, seed: int) -> dict[str, object]:
    output = root / f"outputs/qwen3-1.7b-observable-reason-code-v2-seed{seed}"
    manifest_path = output / "training_manifest.json"
    log_path = root / f"logs/observable-reason-code-v2-seed{seed}-train.log"
    manifest = _read_json(manifest_path)
    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    mismatches: dict[str, dict[str, object]] = {}
    for key, expected in EXPECTED.items():
        if key == "base_model_suffix":
            value = manifest.get("base_model", "")
            valid = str(value).replace("\\\\", "/").endswith(expected)
        else:
            value = manifest.get(key)
            valid = value == expected
        if not valid:
            mismatches[key] = {"expected": expected, "actual": value}
    error_markers = [
        line.strip()
        for line in log.splitlines()
        if "Traceback (most recent call last)" in line
        or line.startswith(("RuntimeError:", "ValueError:", "TypeError:"))
    ]
    complete = bool(manifest) and not mismatches and not error_markers
    return {
        "seed": seed,
        "output_dir": str(output),
        "manifest_exists": manifest_path.exists(),
        "log_exists": log_path.exists(),
        "complete_manifest": complete,
        "manifest": manifest,
        "mismatches": mismatches,
        "error_markers": error_markers[-5:],
        "next_action": (
            "evaluate"
            if complete
            else "inspect_log_and_resume_or_retrain_only_after_manual_confirmation"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, nargs="+", default=[45, 46])
    args = parser.parse_args()
    report = {
        "root": str(args.root),
        "read_only": True,
        "runs": [inspect_run(args.root, seed) for seed in args.seed],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
