from toolrl.generator import generate_tasks
from toolrl.observable_search import (
    add_observable_order_search,
    audit_observable_order_search,
)
from toolrl.position_shift import create_balanced_position_tasks, target_order_position


def test_observable_search_inspects_candidates_in_visible_order_until_target() -> None:
    source = [
        task
        for task in generate_tasks({"test": 40}, seed=91)
        if task.family in {"return_eligible", "return_expired"}
    ]
    tasks = create_balanced_position_tasks(
        source, seed=92, output_split="observable-search-test"
    )

    for task in tasks:
        converted = add_observable_order_search(task)
        target_id = task.goal["order_id"]
        order_ids = sorted(order["id"] for order in task.initial_state["orders"])
        target_index = order_ids.index(target_id)
        get_order_ids = [
            step["arguments"]["order_id"]
            for step in converted.expert_plan
            if step["tool"] == "get_order"
        ]

        assert get_order_ids == order_ids[: target_index + 1]
        assert converted.goal == task.goal
        assert converted.initial_state == task.initial_state
        assert converted.optimal_steps == task.optimal_steps + target_index
        assert target_order_position(converted) == target_order_position(task)
        assert audit_observable_order_search(converted) == {
            "candidate_orders": 2,
            "inspections": target_index + 1,
            "target_position": target_index + 1,
        }
