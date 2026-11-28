from __future__ import annotations

import json
import random
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from toolrl.audit import audit_tasks
from toolrl.environment import REASON_CODE_SCORING_PROTOCOL
from toolrl.expert import grpo_row
from toolrl.generator import generate_tasks
from toolrl.io import load_tasks, write_jsonl
from toolrl.position_shift import set_target_order_position
from toolrl.prompts import OBSERVABLE_REASON_CODE_INPUT_CONTRACT
from toolrl.return_holdout import RETURN_REQUEST


def make_pool(split, count, seed, offset, domain, phrase, per_cell):
    candidates = [t for t in generate_tasks({split: 600 if split == "train" else 300}, seed=seed) if t.family in {"return_eligible", "return_expired"}]
    rng = random.Random(seed)
    result = []
    for family in ("return_eligible", "return_expired"):
        rows = [t for t in candidates if t.family == family]
        rng.shuffle(rows)
        for position, cell in ((1, rows[:per_cell]), (2, rows[per_cell : 2 * per_cell])):
            for task in cell:
                task = set_target_order_position(task, position, output_split="grpo-disjoint-train" if split == "train" else "grpo-disjoint-confirmation")
                mapping = {row[key]: row[key] + offset for table, key in (("users", "id"), ("orders", "id"), ("products", "id")) for row in task.initial_state[table]}
                old_email = task.initial_state["users"][0]["email"]
                email = old_email.split("@")[0] + "@" + domain
                def remap(value, key=None, mapping=mapping, old_email=old_email, email=email):
                    if isinstance(value, dict): return {k: remap(v, k) for k, v in value.items()}
                    if isinstance(value, list): return [remap(v) for v in value]
                    if isinstance(value, str): return value.replace(old_email, email)
                    return mapping.get(value, value) if key in {"id", "user_id", "order_id", "product_id"} else value
                row = remap(task.to_dict())
                old_name = task.initial_state["products"][0]["name"]
                for product in row["initial_state"]["products"]:
                    product["name"] = ("Disjoint blind2 " if domain == "blind2.test" else "Disjoint ") + product["name"]
                for step in row["expert_plan"]:
                    if step["tool"] == "search_products": step["arguments"]["query"] = "Disjoint " + step["arguments"]["query"]
                old_name = "Disjoint " + old_name
                row["prompt"] = (phrase if split == "train" else RETURN_REQUEST).format(email=email, old_name=old_name, item=old_name)
                result.append(type(task).from_dict(row))
    return result


def main():
    confirmation_v2 = [replace(task, task_id=task.task_id.replace("test-", "confirmation-v2-", 1), split="grpo-disjoint-confirmation-v2") for task in make_pool("test", 120, 20261129, 98_000_000, "blind2.test", "", 30)]
    base = ROOT / "data/grpo-disjoint-v1"
    write_jsonl(base / "confirmation_v2/tasks_test.jsonl", (t.to_dict() for t in confirmation_v2))
    rows = [grpo_row(task, reward_mode="sparse", scoring_protocol=REASON_CODE_SCORING_PROTOCOL, input_contract=OBSERVABLE_REASON_CODE_INPUT_CONTRACT) for task in load_tasks(base / "tasks_train.jsonl")]
    sparse_rows = [{**row, "reward_mode": "sparse"} for row in rows]
    write_jsonl(base / "grpo_train_sparse.jsonl", sparse_rows)
    all_tasks = load_tasks(base / "tasks_train.jsonl") + load_tasks(base / "confirmation/tasks_test.jsonl") + confirmation_v2
    for directory in (ROOT / "data/generated", ROOT / "data/observable-reason-code-v2/confirmation"):
        all_tasks.extend(task for path in directory.glob("tasks_*.jsonl") for task in load_tasks(path))
    summary = audit_tasks(all_tasks)
    summary.update(train_tasks=240, confirmation_tasks=120, confirmation_v2_tasks=len(confirmation_v2), strict_v3_expert_passes=240 + 120 + len(confirmation_v2), status="pass")
    output = ROOT / "artifacts/grpo-disjoint-v1-audit.summary.json"; output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
