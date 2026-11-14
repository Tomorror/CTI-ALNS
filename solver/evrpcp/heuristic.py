"""Four-phase heuristic reconstruction of Pingale et al. (2024)."""

from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict
from typing import Any, Iterable

from .io import lsp_ids, node_map
from .routing import distance, shortest_cycle, shortest_path
import runtime as rt


def _path_cost(start: str, order: Iterable[str], end: str, nodes: dict[str, dict[str, Any]]) -> float:
    route = [start, *order, end]
    return sum(distance(nodes[first], nodes[second]) for first, second in zip(route, route[1:]))


def _swap_improve(
    start: str,
    customer_ids: Iterable[str],
    end: str,
    nodes: dict[str, dict[str, Any]],
    rng: random.Random,
    deadline: float | None = None,
) -> tuple[float, list[str]]:
    """Phase D: randomized initial order followed by best improving swaps."""

    order = list(customer_ids)
    rng.shuffle(order)
    improved = True
    while improved and len(order) > 1:
        rt.guard(deadline)
        improved = False
        current = _path_cost(start, order, end, nodes)
        best_cost = current
        best_order = order
        for first in range(len(order) - 1):
            rt.guard(deadline)
            for second in range(first + 1, len(order)):
                rt.guard(deadline)
                candidate_order = order.copy()
                candidate_order[first], candidate_order[second] = candidate_order[second], candidate_order[first]
                candidate_cost = _path_cost(start, candidate_order, end, nodes)
                if candidate_cost < best_cost - 1e-9:
                    best_cost = candidate_cost
                    best_order = candidate_order
        if best_cost < current - 1e-9:
            order = best_order
            improved = True
    return _path_cost(start, order, end, nodes), [start, *order, end]


def _phase_a_origin_assignment(instance: dict[str, Any], deadline: float | None = None) -> dict[str, str]:
    """Nearest own satellite, followed by minimum-penalty capacity balancing."""

    nodes = node_map(instance)
    assignment: dict[str, str] = {}
    customers = instance["nodes"]["customers"]
    for lsp in lsp_ids(instance):
        rt.guard(deadline)
        lsp_customers = [customer for customer in customers if customer["lsp"] == lsp]
        satellites = [satellite for satellite in instance["nodes"]["satellites"] if satellite["lsp"] == lsp]
        loads = {satellite["id"]: 0 for satellite in satellites}
        for customer in lsp_customers:
            rt.guard(deadline)
            satellite = min(satellites, key=lambda item: distance(customer, item))
            assignment[customer["id"]] = satellite["id"]
            loads[satellite["id"]] += int(customer["demand"])

        while any(loads[satellite["id"]] > int(satellite["capacity"]) for satellite in satellites):
            rt.guard(deadline)
            overloaded = next(
                satellite for satellite in satellites if loads[satellite["id"]] > int(satellite["capacity"])
            )
            candidates: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
            for customer in lsp_customers:
                rt.guard(deadline)
                if assignment[customer["id"]] != overloaded["id"]:
                    continue
                demand = int(customer["demand"])
                for alternative in satellites:
                    rt.guard(deadline)
                    if alternative["id"] == overloaded["id"]:
                        continue
                    if loads[alternative["id"]] + demand <= int(alternative["capacity"]):
                        penalty = distance(customer, alternative) - distance(customer, overloaded)
                        candidates.append((penalty, customer, alternative))
            if not candidates:
                raise RuntimeError(f"Phase A cannot balance satellite capacity for {lsp}")
            _penalty, customer, alternative = min(candidates, key=lambda item: item[0])
            demand = int(customer["demand"])
            loads[overloaded["id"]] -= demand
            loads[alternative["id"]] += demand
            assignment[customer["id"]] = alternative["id"]
    return assignment


def _minimum_satellite_pairing(instance: dict[str, Any], deadline: float | None = None) -> list[tuple[str, str]]:
    lsps = lsp_ids(instance)
    if len(lsps) == 3:
        satellites = sorted(instance["nodes"]["satellites"], key=lambda n: n["id"])
        nodes = node_map(instance)
        def pairings(remaining):
            rt.guard(deadline)
            if not remaining:
                yield []
                return
            a = remaining[0]
            for i in range(1, len(remaining)):
                b = remaining[i]
                if nodes[a]["lsp"] != nodes[b]["lsp"]:
                    for tail in pairings(remaining[1:i]+remaining[i+1:]):
                        yield [(a,b),*tail]
        options = list(pairings([s["id"] for s in satellites]))
        if not options:
            raise ValueError("No complete cross-company satellite pairing")
        return min(options, key=lambda pairs: (sum(distance(nodes[a],nodes[b]) for a,b in pairs),pairs))
    if len(lsps) != 2:
        raise NotImplementedError("Supported company counts are two and three")
    first = sorted((node for node in instance["nodes"]["satellites"] if node["lsp"] == lsps[0]), key=lambda x: x["id"])
    second = sorted((node for node in instance["nodes"]["satellites"] if node["lsp"] == lsps[1]), key=lambda x: x["id"])
    best: tuple[float, list[tuple[str, str]]] | None = None
    for permutation in itertools.permutations(second):
        rt.guard(deadline)
        pairs = [(first[index]["id"], permutation[index]["id"]) for index in range(len(first))]
        cost = sum(distance(node_map(instance)[a], node_map(instance)[b]) for a, b in pairs)
        if best is None or cost < best[0]:
            best = cost, pairs
    assert best is not None
    return best[1]


def _phase_b_cluster_assignment(
    instance: dict[str, Any], origin: dict[str, str], assignment_policy: str = "nearest",
    deadline: float | None = None,
) -> tuple[dict[str, str], list[tuple[str, str]], dict[tuple[str, str], str]]:
    nodes = node_map(instance)
    pairing = _minimum_satellite_pairing(instance, deadline=deadline)
    partner = {first: second for first, second in pairing} | {second: first for first, second in pairing}
    delivery: dict[str, str] = {}
    for customer in instance["nodes"]["customers"]:
        rt.guard(deadline)
        own = origin[customer["id"]]
        other = partner[own]
        delivery[customer["id"]] = min((own, other), key=lambda satellite: distance(customer, nodes[satellite]))
    pair_cp: dict[tuple[str, str], str] = {}
    collaboration_points = instance["nodes"]["collaboration_points"]
    if len(collaboration_points) < len(pairing):
        raise RuntimeError("Phase B needs at least one distinct collaboration point per satellite pair")
    best_cp_assignment: tuple[float, tuple[dict[str, Any], ...]] | None = None
    for cp_permutation in itertools.permutations(collaboration_points, len(pairing)):
        rt.guard(deadline)
        assignment_cost = sum(
            distance(nodes[first], cp) + distance(nodes[second], cp)
            for (first, second), cp in zip(pairing, cp_permutation)
        )
        if best_cp_assignment is None or assignment_cost < best_cp_assignment[0]:
            best_cp_assignment = assignment_cost, cp_permutation
    assert best_cp_assignment is not None
    for (first, second), cp in zip(pairing, best_cp_assignment[1]):
        rt.guard(deadline)
        pair_cp[tuple(sorted((first, second)))] = cp["id"]
    if assignment_policy == "route_cost":
        delivery = _route_cost_delivery_assignment(instance, origin, pairing, pair_cp, deadline=deadline)
    elif assignment_policy != "nearest":
        raise ValueError("assignment_policy must be nearest or route_cost")
    return delivery, pairing, pair_cp


def _route_cost_delivery_assignment(
    instance: dict[str, Any],
    origin: dict[str, str],
    pairing: list[tuple[str, str]],
    pair_cp: dict[tuple[str, str], str],
    deadline: float | None = None,
) -> dict[str, str]:
    """Diagnostic Phase B variant that prices the CP detour explicitly.

    For each satellite pair, enumerate the cross-delivery subset while the
    Phase A origin assignment remains fixed.  The all-local assignment is a
    candidate, so this diagnostic policy never forces a harmful exchange for
    the same origin assignment.
    """

    nodes = node_map(instance)
    capacity = int(instance["capacities"]["second_echelon_vehicle"])
    demands = {node["id"]: int(node["demand"]) for node in instance["nodes"]["customers"]}
    delivery = origin.copy()
    for first, second in pairing:
        rt.guard(deadline)
        first_customers = sorted(customer for customer, satellite in origin.items() if satellite == first)
        second_customers = sorted(customer for customer, satellite in origin.items() if satellite == second)
        if sum(demands[c] for c in first_customers) > capacity or sum(demands[c] for c in second_customers) > capacity:
            # The paper instances reconstructed here use one full vehicle per
            # satellite. Multi-vehicle cross-subset optimization is left to
            # the nearest-policy Phase C batching path.
            continue
        cp = pair_cp[tuple(sorted((first, second)))]
        first_masks = range(1 << len(first_customers))
        second_masks = range(1 << len(second_customers))
        before_first: dict[int, float] = {}
        after_second: dict[int, float] = {}
        for mask in first_masks:
            rt.guard(deadline)
            cross = [customer for index, customer in enumerate(first_customers) if mask & (1 << index)]
            core = [customer for index, customer in enumerate(first_customers) if not mask & (1 << index)]
            before_first[mask] = shortest_path(first, core, cp, nodes)[0]
            after_second[mask] = shortest_path(cp, cross, second, nodes)[0]
        before_second: dict[int, float] = {}
        after_first: dict[int, float] = {}
        for mask in second_masks:
            rt.guard(deadline)
            cross = [customer for index, customer in enumerate(second_customers) if mask & (1 << index)]
            core = [customer for index, customer in enumerate(second_customers) if not mask & (1 << index)]
            before_second[mask] = shortest_path(second, core, cp, nodes)[0]
            after_first[mask] = shortest_path(cp, cross, first, nodes)[0]

        local_cost = shortest_cycle(first, first_customers, nodes)[0] + shortest_cycle(second, second_customers, nodes)[0]
        best_cost = local_cost
        best_masks = (0, 0)
        for first_mask in first_masks:
            rt.guard(deadline)
            for second_mask in second_masks:
                rt.guard(deadline)
                if first_mask == 0 and second_mask == 0:
                    continue
                cost = (
                    before_first[first_mask]
                    + after_first[second_mask]
                    + before_second[second_mask]
                    + after_second[first_mask]
                )
                if cost < best_cost - 1e-9:
                    best_cost = cost
                    best_masks = first_mask, second_mask
        for index, customer in enumerate(first_customers):
            rt.guard(deadline)
            if best_masks[0] & (1 << index):
                delivery[customer] = second
        for index, customer in enumerate(second_customers):
            rt.guard(deadline)
            if best_masks[1] & (1 << index):
                delivery[customer] = first
    return delivery


def _random_capacity_batches(
    customer_ids: Iterable[str], demands: dict[str, int], capacity: int, rng: random.Random,
    deadline: float | None = None,
) -> list[list[str]]:
    remaining = list(customer_ids)
    rng.shuffle(remaining)
    batches: list[list[str]] = []
    while remaining:
        rt.guard(deadline)
        batch: list[str] = []
        load = 0
        deferred: list[str] = []
        for customer in remaining:
            rt.guard(deadline)
            demand = demands[customer]
            if load + demand <= capacity:
                batch.append(customer)
                load += demand
            else:
                deferred.append(customer)
        if not batch:
            raise RuntimeError("A customer demand exceeds second-echelon vehicle capacity")
        batches.append(batch)
        remaining = deferred
    return batches


def _first_echelon_routes(
    instance: dict[str, Any], required_links: set[tuple[str, str]], deadline: float | None = None,
) -> tuple[float, dict[str, dict[str, Any]]]:
    nodes = node_map(instance)
    routes: dict[str, dict[str, Any]] = {}
    total = 0.0
    for lsp in lsp_ids(instance):
        rt.guard(deadline)
        depot = next(node for node in instance["nodes"]["depots"] if node["lsp"] == lsp)
        satellites = sorted(satellite for owner, satellite in required_links if owner == lsp)
        cost, route = shortest_cycle(depot["id"], satellites, nodes)
        routes[lsp] = {"satellites": satellites, "route": route, "cost": round(cost, 6)}
        total += cost
    return total, routes


def _make_result(
    instance: dict[str, Any],
    scenario: str,
    cost_convention: str,
    first_cost: float,
    second_cost: float,
    first_routes: dict[str, dict[str, Any]],
    second_routes: list[list[str]],
    second_vehicle_count: int,
    origin: dict[str, str],
    delivery: dict[str, str],
    collaboration_points: set[str],
) -> dict[str, Any]:
    nodes = node_map(instance)
    first_fixed = float(instance["costs"]["first_echelon_vehicle_fixed_cost"])
    second_fixed = float(instance["costs"]["second_echelon_vehicle_fixed_cost"])
    fixed = first_fixed * len(lsp_ids(instance))
    if cost_convention == "full_model_objective":
        fixed += second_fixed * second_vehicle_count
    elif cost_convention != "paper_table7":
        raise ValueError("cost_convention must be paper_table7 or full_model_objective")
    cross = sorted(
        customer
        for customer in origin
        if nodes[origin[customer]]["lsp"] != nodes[delivery[customer]]["lsp"]
    )
    return {
        "instance_id": instance["instance_id"],
        "scenario": scenario,
        "method": "four_phase_heuristic_reconstruction",
        "cost_convention": cost_convention,
        "first_echelon_cost": round(first_cost, 6),
        "second_echelon_cost": round(second_cost, 6),
        "fixed_vehicle_cost": round(fixed, 6),
        "total_cost": round(first_cost + second_cost + fixed, 6),
        "first_echelon_routes": first_routes,
        "second_echelon_routes": second_routes,
        "second_echelon_vehicle_count": second_vehicle_count,
        "collaboration_points_used": sorted(collaboration_points),
        "collaboration_customer_count": len(cross),
        "collaboration_customers": cross,
        "customer_plan": {
            customer: {"origin_satellite": origin[customer], "delivery_satellite": delivery[customer]}
            for customer in sorted(origin)
        },
    }


def _solve_ncs(instance: dict[str, Any], iterations: int, seed: int, cost_convention: str) -> dict[str, Any]:
    nodes = node_map(instance)
    demands = {node["id"]: int(node["demand"]) for node in instance["nodes"]["customers"]}
    capacity = int(instance["capacities"]["second_echelon_vehicle"])
    origin = _phase_a_origin_assignment(instance)
    best: tuple[float, list[list[str]], int] | None = None
    for iteration in range(iterations):
        rng = random.Random(seed + iteration)
        routes: list[list[str]] = []
        total = 0.0
        vehicles = 0
        for satellite in instance["nodes"]["satellites"]:
            assigned = [customer for customer, sat in origin.items() if sat == satellite["id"]]
            for batch in _random_capacity_batches(assigned, demands, capacity, rng):
                cost, route = _swap_improve(satellite["id"], batch, satellite["id"], nodes, rng)
                total += cost
                routes.append(route)
                vehicles += 1
        if best is None or total < best[0] - 1e-9:
            best = total, routes, vehicles
    assert best is not None
    required = {(nodes[satellite]["lsp"], satellite) for satellite in set(origin.values())}
    first_cost, first_routes = _first_echelon_routes(instance, required)
    return _make_result(
        instance, "NCS", cost_convention, first_cost, best[0], first_routes, best[1], best[2], origin, origin.copy(), set()
    )


def _solve_csn(
    instance: dict[str, Any],
    iterations: int,
    seed: int,
    cost_convention: str,
    assignment_policy: str,
    origin_assignment: dict[str, str] | None,
    deadline: float | None = None,
) -> dict[str, Any]:
    nodes = node_map(instance)
    demands = {node["id"]: int(node["demand"]) for node in instance["nodes"]["customers"]}
    capacity = int(instance["capacities"]["second_echelon_vehicle"])
    origin = origin_assignment.copy() if origin_assignment is not None else _phase_a_origin_assignment(instance, deadline=deadline)
    customer_ids = {node["id"] for node in instance["nodes"]["customers"]}
    if set(origin) != customer_ids:
        raise ValueError("origin_assignment must contain every customer exactly once")
    satellite_nodes = {node["id"]: node for node in instance["nodes"]["satellites"]}
    customer_nodes = {node["id"]: node for node in instance["nodes"]["customers"]}
    loads: dict[str, int] = defaultdict(int)
    for customer, satellite in origin.items():
        rt.guard(deadline)
        if satellite not in satellite_nodes:
            raise ValueError(f"Unknown origin satellite {satellite}")
        if customer_nodes[customer]["lsp"] != satellite_nodes[satellite]["lsp"]:
            raise ValueError(f"Customer {customer} is assigned to another LSP's origin satellite")
        loads[satellite] += int(customer_nodes[customer]["demand"])
    for satellite, load in loads.items():
        rt.guard(deadline)
        if load > int(satellite_nodes[satellite]["capacity"]):
            raise ValueError(f"Origin assignment exceeds capacity of {satellite}")
    delivery, pairing, pair_cp = _phase_b_cluster_assignment(instance, origin, assignment_policy, deadline=deadline)
    best: tuple[float, list[list[str]], int, set[str]] | None = None
    for iteration in range(iterations):
        rt.guard(deadline)
        rng = random.Random(seed + iteration)
        routes: list[list[str]] = []
        total = 0.0
        vehicles = 0
        used_cps: set[str] = set()
        for first, second in pairing:
            rt.guard(deadline)
            first_batches = _random_capacity_batches(
                [customer for customer, sat in origin.items() if sat == first], demands, capacity, rng, deadline=deadline
            )
            second_batches = _random_capacity_batches(
                [customer for customer, sat in origin.items() if sat == second], demands, capacity, rng, deadline=deadline
            )
            rng.shuffle(first_batches)
            rng.shuffle(second_batches)
            vehicle_pairs = max(len(first_batches), len(second_batches))
            first_batches += [[] for _ in range(vehicle_pairs - len(first_batches))]
            second_batches += [[] for _ in range(vehicle_pairs - len(second_batches))]
            cp = pair_cp[tuple(sorted((first, second)))]
            for first_batch, second_batch in zip(first_batches, second_batches):
                rt.guard(deadline)
                cross_first = [customer for customer in first_batch if delivery[customer] == second]
                cross_second = [customer for customer in second_batch if delivery[customer] == first]
                core_first = [customer for customer in first_batch if delivery[customer] == first]
                core_second = [customer for customer in second_batch if delivery[customer] == second]
                needs_cp = bool(cross_first or cross_second)
                if needs_cp:
                    used_cps.add(cp)
                    before_first_cost, before_first = _swap_improve(first, core_first, cp, nodes, rng, deadline=deadline)
                    after_first_cost, after_first = _swap_improve(cp, cross_second, first, nodes, rng, deadline=deadline)
                    before_second_cost, before_second = _swap_improve(second, core_second, cp, nodes, rng, deadline=deadline)
                    after_second_cost, after_second = _swap_improve(cp, cross_first, second, nodes, rng, deadline=deadline)
                    route_first = before_first + after_first[1:]
                    route_second = before_second + after_second[1:]
                    total += before_first_cost + after_first_cost + before_second_cost + after_second_cost
                    routes.extend([route_first, route_second])
                    vehicles += 2
                else:
                    if first_batch:
                        cost, route = _swap_improve(first, first_batch, first, nodes, rng, deadline=deadline)
                        total += cost
                        routes.append(route)
                        vehicles += 1
                    if second_batch:
                        cost, route = _swap_improve(second, second_batch, second, nodes, rng, deadline=deadline)
                        total += cost
                        routes.append(route)
                        vehicles += 1
        if best is None or total < best[0] - 1e-9:
            best = total, routes, vehicles, used_cps
    assert best is not None
    required = {(nodes[satellite]["lsp"], satellite) for satellite in set(origin.values())}
    first_cost, first_routes = _first_echelon_routes(instance, required, deadline=deadline)
    result = _make_result(
        instance, "CSN", cost_convention, first_cost, best[0], first_routes, best[1], best[2], origin, delivery, best[3]
    )
    result["phase_b_assignment_policy"] = assignment_policy
    result["phase_a_origin_policy"] = "provided" if origin_assignment is not None else "paper_greedy_reconstruction"
    return result


def _shared_satellite_assignment(instance: dict[str, Any]) -> dict[str, str]:
    customers = instance["nodes"]["customers"]
    satellites = instance["nodes"]["satellites"]
    loads = {satellite["id"]: 0 for satellite in satellites}
    assignment: dict[str, str] = {}
    ranked = []
    for customer in customers:
        order = sorted(satellites, key=lambda satellite: distance(customer, satellite))
        gap = distance(customer, order[1]) - distance(customer, order[0])
        ranked.append((gap, customer, order))
    for _gap, customer, order in sorted(ranked, key=lambda item: item[0], reverse=True):
        demand = int(customer["demand"])
        feasible = [satellite for satellite in order if loads[satellite["id"]] + demand <= int(satellite["capacity"])]
        if not feasible:
            raise RuntimeError("Shared-satellite greedy assignment cannot satisfy satellite capacities")
        selected = feasible[0]
        assignment[customer["id"]] = selected["id"]
        loads[selected["id"]] += demand
    return assignment


def _solve_csa(instance: dict[str, Any], iterations: int, seed: int, cost_convention: str) -> dict[str, Any]:
    nodes = node_map(instance)
    demands = {node["id"]: int(node["demand"]) for node in instance["nodes"]["customers"]}
    customers = {node["id"]: node for node in instance["nodes"]["customers"]}
    capacity = int(instance["capacities"]["second_echelon_vehicle"])
    delivery = _shared_satellite_assignment(instance)
    origin = delivery.copy()
    best: tuple[float, list[list[str]], int] | None = None
    for iteration in range(iterations):
        rng = random.Random(seed + iteration)
        routes: list[list[str]] = []
        total = 0.0
        vehicles = 0
        for satellite in instance["nodes"]["satellites"]:
            assigned = [customer for customer, sat in delivery.items() if sat == satellite["id"]]
            for batch in _random_capacity_batches(assigned, demands, capacity, rng):
                cost, route = _swap_improve(satellite["id"], batch, satellite["id"], nodes, rng)
                total += cost
                routes.append(route)
                vehicles += 1
        if best is None or total < best[0] - 1e-9:
            best = total, routes, vehicles
    assert best is not None
    required = {(customers[customer]["lsp"], satellite) for customer, satellite in delivery.items()}
    first_cost, first_routes = _first_echelon_routes(instance, required)
    # In CSA, origin_satellite denotes the shared satellite receiving the goods.
    return _make_result(
        instance, "CSA", cost_convention, first_cost, best[0], first_routes, best[1], best[2], origin, delivery, set()
    )


def solve_four_phase_heuristic(
    instance: dict[str, Any],
    scenario: str = "CSN",
    iterations: int = 100,
    seed: int = 2024,
    cost_convention: str = "paper_table7",
    assignment_policy: str = "nearest",
    origin_assignment: dict[str, str] | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    rt.guard(deadline)
    scenario = scenario.upper()
    if iterations < 1:
        raise ValueError("iterations must be positive")
    if scenario == "NCS":
        return _solve_ncs(instance, iterations, seed, cost_convention)
    if scenario == "CSN":
        return _solve_csn(
            instance, iterations, seed, cost_convention, assignment_policy, origin_assignment, deadline=deadline
        )
    if scenario == "CSA":
        return _solve_csa(instance, iterations, seed, cost_convention)
    raise ValueError("scenario must be NCS, CSN or CSA")

