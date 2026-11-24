import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from check_observable_reason_code_v2 import EXPECTED, inspect_run


def test_inspect_run_accepts_only_complete_matching_manifest(tmp_path: Path) -> None:
    output = tmp_path / "outputs/qwen3-1.7b-observable-reason-code-v2-seed45"
    output.mkdir(parents=True)
    manifest = {
        key: value
        for key, value in EXPECTED.items()
        if key != "base_model_suffix"
    }
    manifest["base_model"] = "/models/Qwen3-1.7B"
    (output / "training_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    report = inspect_run(tmp_path, 45)

    assert report["complete_manifest"] is True
    assert report["mismatches"] == {}
    assert report["next_action"] == "evaluate"


def test_inspect_run_rejects_partial_or_mismatched_output(tmp_path: Path) -> None:
    output = tmp_path / "outputs/qwen3-1.7b-observable-reason-code-v2-seed46"
    output.mkdir(parents=True)
    (output / "training_manifest.json").write_text(
        json.dumps({"input_contract": "reason-code-v1"}), encoding="utf-8"
    )

    report = inspect_run(tmp_path, 46)

    assert report["complete_manifest"] is False
    assert "input_contract" in report["mismatches"]
    assert report["next_action"].startswith("inspect_log")
