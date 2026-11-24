from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from .schemas import AgentTask


def add_observable_order_search(task: AgentTask) -> AgentTask:
    """Teach inspection of listed candidates before acting on the target order."""
    target_id = task.goal.get("order_id")
    if not isinstance(target_id, int):
        raise TypeError(f"task has no target order ID: {task.task_id}")

    order_ids = sorted(int(order["id"]) for order in task.initial_state["orders"])
    if target_id not in order_ids:
        raise ValueError(f"target order is absent from initial state: {task.task_id}")
    target_position = order_ids.index(target_id)

    plan = [deepcopy(step) for step in task.expert_plan]
    target_get_order_indices = [
        index
        for index, step in enumerate(plan)
        if step["tool"] == "get_order"
        and step["arguments"].get("order_id") == target_id
    ]
    if len(target_get_order_indices) != 1:
        raise ValueError(f"expected one target-order inspection: {task.task_id}")
    target_get_order_index = target_get_order_indices[0]

    inspections = [
        {"tool": "get_order", "arguments": {"order_id": order_id}}
        for order_id in order_ids[: target_position + 1]
    ]
    observable_plan = (
        plan[:target_get_order_index]
        + inspections
        + plan[target_get_order_index + 1 :]
    )
    extra_steps = max(0, target_position)
    return replace(
        task,
        expert_plan=tuple(observable_plan),
        optimal_steps=task.optimal_steps + extra_steps,
    )


def audit_observable_order_search(task: AgentTask) -> dict[str, int]:
    """Verify the expert inspects listed orders in order until reaching the target."""
    target_id = task.goal.get("order_id")
    if not isinstance(target_id, int):
        raise TypeError(f"task has no target order ID: {task.task_id}")
    order_ids = sorted(int(order["id"]) for order in task.initial_state["orders"])
    target_index = order_ids.index(target_id)
    observed = [
        int(step["arguments"]["order_id"])
        for step in task.expert_plan
        if step["tool"] == "get_order"
    ]
    expected = order_ids[: target_index + 1]
    if observed != expected:
        raise ValueError(
            f"observable search mismatch for {task.task_id}: "
            f"observed={observed}, expected={expected}"
        )
    return {
        "candidate_orders": len(order_ids),
        "inspections": len(observed),
        "target_position": target_index + 1,
    }
