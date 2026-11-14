from __future__ import annotations

import itertools
import math
from functools import lru_cache
from typing import Any, Iterable


def distance(first: dict[str, Any], second: dict[str, Any]) -> float:
    return math.hypot(float(first["x"]) - float(second["x"]), float(first["y"]) - float(second["y"]))


def route_length(route: Iterable[str], nodes: dict[str, dict[str, Any]]) -> float:
    route_ids = list(route)
    return sum(distance(nodes[a], nodes[b]) for a, b in zip(route_ids, route_ids[1:]))


def shortest_path(
    start_id: str,
    visit_ids: Iterable[str],
    end_id: str,
    nodes: dict[str, dict[str, Any]],
) -> tuple[float, list[str]]:
    """Exact Held-Karp path from start through every visit node to end."""

    visits = tuple(sorted(set(visit_ids)))
    if not visits:
        return distance(nodes[start_id], nodes[end_id]), [start_id, end_id]

    @lru_cache(maxsize=None)
    def dp(mask: int, last: int) -> tuple[float, tuple[int, ...]]:
        if mask == (1 << last):
            return distance(nodes[start_id], nodes[visits[last]]), (last,)
        previous_mask = mask ^ (1 << last)
        best_cost = math.inf
        best_order: tuple[int, ...] = ()
        for previous in range(len(visits)):
            if not previous_mask & (1 << previous):
                continue
            previous_cost, previous_order = dp(previous_mask, previous)
            candidate = previous_cost + distance(nodes[visits[previous]], nodes[visits[last]])
            if candidate < best_cost - 1e-12:
                best_cost = candidate
                best_order = previous_order + (last,)
        return best_cost, best_order

    full_mask = (1 << len(visits)) - 1
    best_cost = math.inf
    best_order: tuple[int, ...] = ()
    for last in range(len(visits)):
        partial, order = dp(full_mask, last)
        candidate = partial + distance(nodes[visits[last]], nodes[end_id])
        if candidate < best_cost - 1e-12:
            best_cost = candidate
            best_order = order
    return best_cost, [start_id, *(visits[index] for index in best_order), end_id]


def shortest_cycle(depot_id: str, customer_ids: Iterable[str], nodes: dict[str, dict[str, Any]]) -> tuple[float, list[str]]:
    return shortest_path(depot_id, customer_ids, depot_id, nodes)


def nonempty_subsets_with_capacity(
    customer_ids: Iterable[str],
    demands: dict[str, int],
    capacity: int,
) -> list[tuple[str, ...]]:
    customers = tuple(sorted(customer_ids))
    subsets: list[tuple[str, ...]] = []
    for size in range(1, len(customers) + 1):
        for subset in itertools.combinations(customers, size):
            if sum(demands[customer] for customer in subset) <= capacity:
                subsets.append(subset)
    return subsets


def powerset(values: Iterable[str]) -> list[tuple[str, ...]]:
    items = tuple(sorted(values))
    return [subset for size in range(len(items) + 1) for subset in itertools.combinations(items, size)]

