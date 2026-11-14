"""Exact set-partitioning reconstruction for small A-family instances.

This is an exact solver for the explicitly documented reconstruction in this
repository.  It is not presented as byte-for-byte source reproduction of the
paper's CPLEX model because the paper does not publish the original instances,
random seeds, demands, capacities or executable model.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Iterable

import pulp

from .io import lsp_ids, node_map
from .routing import distance, nonempty_subsets_with_capacity, powerset, shortest_cycle, shortest_path


@dataclass
class Pattern:
    pattern_id: str
    kind: str
    covered: tuple[str, ...]
    second_echelon_cost: float
    vehicle_usage: dict[str, int]
    satellite_load: dict[str, int]
    required_fe_links: set[tuple[str, str]]
    routes: list[list[str]]
    collaboration_point: str | None = None
    satellite_pair: tuple[str, str] | None = None
    cross_customers: tuple[str, ...] = ()
    delivery_satellite: dict[str, str] = field(default_factory=dict)
    origin_satellite: dict[str, str] = field(default_factory=dict)


def _customer_data(instance: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    customers = {node["id"]: node for node in instance["nodes"]["customers"]}
    demands = {customer_id: int(node["demand"]) for customer_id, node in customers.items()}
    return customers, demands


def _local_patterns(instance: dict[str, Any], shared_assets: bool) -> list[Pattern]:
    nodes = node_map(instance)
    customers, demands = _customer_data(instance)
    capacity = int(instance["capacities"]["second_echelon_vehicle"])
    patterns: list[Pattern] = []
    for satellite in instance["nodes"]["satellites"]:
        satellite_id = satellite["id"]
        eligible = list(customers) if shared_assets else [
            customer_id for customer_id, customer in customers.items() if customer["lsp"] == satellite["lsp"]
        ]
        for index, subset in enumerate(nonempty_subsets_with_capacity(eligible, demands, capacity), start=1):
            cost, route = shortest_cycle(satellite_id, subset, nodes)
            load = sum(demands[customer] for customer in subset)
            if shared_assets:
                required_links = {(customers[customer]["lsp"], satellite_id) for customer in subset}
            else:
                required_links = {(satellite["lsp"], satellite_id)}
            patterns.append(
                Pattern(
                    pattern_id=f"LOCAL-{satellite_id}-{index}",
                    kind="local",
                    covered=tuple(sorted(subset)),
                    second_echelon_cost=cost,
                    vehicle_usage={satellite_id: 1},
                    satellite_load={satellite_id: load},
                    required_fe_links=required_links,
                    routes=[route],
                    delivery_satellite={customer: satellite_id for customer in subset},
                    origin_satellite={customer: satellite_id for customer in subset},
                )
            )
    return patterns


def _best_collaboration_pattern(
    pattern_id: str,
    satellite_a: dict[str, Any],
    satellite_b: dict[str, Any],
    subset_a: tuple[str, ...],
    subset_b: tuple[str, ...],
    collaboration_point: dict[str, Any],
    customers: dict[str, dict[str, Any]],
    demands: dict[str, int],
    nodes: dict[str, dict[str, Any]],
) -> Pattern | None:
    all_customers = subset_a + subset_b
    best: Pattern | None = None
    for cross_count in range(1, len(all_customers) + 1):
        for cross_tuple in itertools.combinations(all_customers, cross_count):
            cross = set(cross_tuple)
            core_a = [customer for customer in subset_a if customer not in cross]
            core_b = [customer for customer in subset_b if customer not in cross]
            incoming_a = [customer for customer in subset_b if customer in cross]
            incoming_b = [customer for customer in subset_a if customer in cross]

            first_a_cost, first_a_route = shortest_path(
                satellite_a["id"], core_a, collaboration_point["id"], nodes
            )
            second_a_cost, second_a_route = shortest_path(
                collaboration_point["id"], incoming_a, satellite_a["id"], nodes
            )
            first_b_cost, first_b_route = shortest_path(
                satellite_b["id"], core_b, collaboration_point["id"], nodes
            )
            second_b_cost, second_b_route = shortest_path(
                collaboration_point["id"], incoming_b, satellite_b["id"], nodes
            )
            routes = [first_a_route + second_a_route[1:], first_b_route + second_b_route[1:]]
            cost = first_a_cost + second_a_cost + first_b_cost + second_b_cost
            delivery = {
                **{customer: (satellite_b["id"] if customer in cross else satellite_a["id"]) for customer in subset_a},
                **{customer: (satellite_a["id"] if customer in cross else satellite_b["id"]) for customer in subset_b},
            }
            origin = {
                **{customer: satellite_a["id"] for customer in subset_a},
                **{customer: satellite_b["id"] for customer in subset_b},
            }
            candidate = Pattern(
                pattern_id=pattern_id,
                kind="collaboration",
                covered=tuple(sorted(all_customers)),
                second_echelon_cost=cost,
                vehicle_usage={satellite_a["id"]: 1, satellite_b["id"]: 1},
                satellite_load={
                    satellite_a["id"]: sum(demands[customer] for customer in subset_a),
                    satellite_b["id"]: sum(demands[customer] for customer in subset_b),
                },
                required_fe_links=(
                    ({(satellite_a["lsp"], satellite_a["id"])} if subset_a else set())
                    | ({(satellite_b["lsp"], satellite_b["id"])} if subset_b else set())
                ),
                routes=routes,
                collaboration_point=collaboration_point["id"],
                satellite_pair=(satellite_a["id"], satellite_b["id"]),
                cross_customers=tuple(sorted(cross)),
                delivery_satellite=delivery,
                origin_satellite=origin,
            )
            if best is None or candidate.second_echelon_cost < best.second_echelon_cost - 1e-9:
                best = candidate
    return best


def _satellite_pairings(instance: dict[str, Any]) -> list[list[tuple[dict[str, Any], dict[str, Any]]]]:
    lsps = lsp_ids(instance)
    if len(lsps) != 2:
        raise NotImplementedError("The paper experiments and this exact reconstruction use exactly two LSPs")
    first = sorted((sat for sat in instance["nodes"]["satellites"] if sat["lsp"] == lsps[0]), key=lambda x: x["id"])
    second = sorted((sat for sat in instance["nodes"]["satellites"] if sat["lsp"] == lsps[1]), key=lambda x: x["id"])
    return [[(first[index], permutation[index]) for index in range(len(first))] for permutation in itertools.permutations(second)]


def _all_cross_lsp_satellite_pairs(instance: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Return every cross-LSP satellite pair allowed by the MILP.

    The paper's Phase B heuristic forms one-to-one pairs of nearby satellites,
    but the exact 2E-VRP-CP formulation does not impose that heuristic pairing
    restriction.  The exact reconstruction therefore needs the complete
    bipartite set of satellite pairs.
    """

    lsps = lsp_ids(instance)
    if len(lsps) != 2:
        raise NotImplementedError("The paper experiments and this exact reconstruction use exactly two LSPs")
    first = sorted(
        (satellite for satellite in instance["nodes"]["satellites"] if satellite["lsp"] == lsps[0]),
        key=lambda item: item["id"],
    )
    second = sorted(
        (satellite for satellite in instance["nodes"]["satellites"] if satellite["lsp"] == lsps[1]),
        key=lambda item: item["id"],
    )
    return list(itertools.product(first, second))


def _collaboration_patterns(
    instance: dict[str, Any], pairing: list[tuple[dict[str, Any], dict[str, Any]]]
) -> list[Pattern]:
    nodes = node_map(instance)
    customers, demands = _customer_data(instance)
    capacity = int(instance["capacities"]["second_echelon_vehicle"])
    collaboration_points = instance["nodes"]["collaboration_points"]
    patterns: list[Pattern] = []
    serial = 0
    for pair_index, (satellite_a, satellite_b) in enumerate(pairing, start=1):
        eligible_a = [customer for customer, node in customers.items() if node["lsp"] == satellite_a["lsp"]]
        eligible_b = [customer for customer, node in customers.items() if node["lsp"] == satellite_b["lsp"]]
        subsets_a = [()] + nonempty_subsets_with_capacity(eligible_a, demands, capacity)
        subsets_b = [()] + nonempty_subsets_with_capacity(eligible_b, demands, capacity)
        for subset_a in subsets_a:
            for subset_b in subsets_b:
                if not subset_a and not subset_b:
                    continue
                for collaboration_point in collaboration_points:
                    serial += 1
                    pattern = _best_collaboration_pattern(
                        f"CP-P{pair_index}-{collaboration_point['id']}-{serial}",
                        satellite_a,
                        satellite_b,
                        subset_a,
                        subset_b,
                        collaboration_point,
                        customers,
                        demands,
                        nodes,
                    )
                    if pattern is not None:
                        patterns.append(pattern)
    return patterns


def _fe_subset_options(
    instance: dict[str, Any], scenario: str
) -> dict[str, list[tuple[tuple[str, ...], float, list[str]]]]:
    nodes = node_map(instance)
    options: dict[str, list[tuple[tuple[str, ...], float, list[str]]]] = {}
    for lsp in lsp_ids(instance):
        depot = next(node for node in instance["nodes"]["depots"] if node["lsp"] == lsp)
        eligible_satellites = instance["nodes"]["satellites"] if scenario == "CSA" else [
            node for node in instance["nodes"]["satellites"] if node["lsp"] == lsp
        ]
        options[lsp] = []
        for subset in powerset(node["id"] for node in eligible_satellites):
            cost, route = shortest_cycle(depot["id"], subset, nodes)
            options[lsp].append((subset, cost, route))
    return options


def _solve_pattern_model(
    instance: dict[str, Any],
    scenario: str,
    patterns: list[Pattern],
    cost_convention: str,
    solver_name: str,
    time_limit: int,
) -> dict[str, Any]:
    customers, demands = _customer_data(instance)
    satellites = {node["id"]: node for node in instance["nodes"]["satellites"]}
    lsps = lsp_ids(instance)
    fe_options = _fe_subset_options(instance, scenario)
    first_fixed = float(instance["costs"]["first_echelon_vehicle_fixed_cost"])
    second_fixed = float(instance["costs"]["second_echelon_vehicle_fixed_cost"])

    model = pulp.LpProblem(f"2E_VRP_CP_{scenario}_{instance['instance_id']}", pulp.LpMinimize)
    x = {
        pattern.pattern_id: model.add_variable(f"x_{index}", cat="Binary")
        for index, pattern in enumerate(patterns)
    }
    y: dict[tuple[str, int], pulp.LpVariable] = {}
    for lsp, options in fe_options.items():
        for index, _option in enumerate(options):
            y[(lsp, index)] = model.add_variable(f"y_{lsp}_{index}", cat="Binary")

    for customer in customers:
        covering = [x[pattern.pattern_id] for pattern in patterns if customer in pattern.covered]
        model += pulp.lpSum(covering) == 1, f"cover_{customer}"

    for satellite_id, satellite in satellites.items():
        model += (
            pulp.lpSum(pattern.satellite_load.get(satellite_id, 0) * x[pattern.pattern_id] for pattern in patterns)
            <= int(satellite["capacity"])
        ), f"satellite_capacity_{satellite_id}"
        max_vehicles = math.ceil(int(satellite["capacity"]) / int(instance["capacities"]["second_echelon_vehicle"]))
        model += (
            pulp.lpSum(pattern.vehicle_usage.get(satellite_id, 0) * x[pattern.pattern_id] for pattern in patterns)
            <= max_vehicles
        ), f"vehicle_limit_{satellite_id}"

    if scenario == "CSN":
        for collaboration_point in instance["nodes"]["collaboration_points"]:
            cp_id = collaboration_point["id"]
            model += (
                pulp.lpSum(
                    2 * x[pattern.pattern_id]
                    for pattern in patterns
                    if pattern.collaboration_point == cp_id
                )
                <= 2
            ), f"cp_vehicle_limit_{cp_id}"

    for lsp, options in fe_options.items():
        model += pulp.lpSum(y[(lsp, index)] for index in range(len(options))) == 1, f"fe_subset_{lsp}"
        for satellite_id in satellites:
            requiring = [
                x[pattern.pattern_id]
                for pattern in patterns
                if (lsp, satellite_id) in pattern.required_fe_links
            ]
            if not requiring:
                continue
            selected_with_satellite = [
                y[(lsp, index)]
                for index, (subset, _cost, _route) in enumerate(options)
                if satellite_id in subset
            ]
            model += (
                pulp.lpSum(requiring) <= len(requiring) * pulp.lpSum(selected_with_satellite)
            ), f"fe_link_{lsp}_{satellite_id}"

    second_fixed_term = 0
    if cost_convention == "full_model_objective":
        second_fixed_term = pulp.lpSum(
            second_fixed * sum(pattern.vehicle_usage.values()) * x[pattern.pattern_id]
            for pattern in patterns
        )
    elif cost_convention != "paper_table7":
        raise ValueError("cost_convention must be paper_table7 or full_model_objective")
    model += (
        pulp.lpSum(pattern.second_echelon_cost * x[pattern.pattern_id] for pattern in patterns)
        + second_fixed_term
        + pulp.lpSum(
            cost * y[(lsp, index)]
            for lsp, options in fe_options.items()
            for index, (_subset, cost, _route) in enumerate(options)
        )
        + first_fixed * len(lsps)
    )

    if solver_name == "HiGHS":
        solver = pulp.HiGHS(msg=False, timeLimit=time_limit)
    elif solver_name == "CBC":
        solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit)
    elif solver_name == "GUROBI":
        solver = pulp.GUROBI(msg=False, timeLimit=time_limit)
    else:
        raise ValueError(f"Unsupported solver: {solver_name}")
    status_code = model.solve(solver)
    status = pulp.LpStatus[status_code]
    if status not in {"Optimal", "Integer Feasible"}:
        raise RuntimeError(f"Solver status is {status}")

    chosen = [pattern for pattern in patterns if pulp.value(x[pattern.pattern_id]) > 0.5]
    chosen_fe: dict[str, dict[str, Any]] = {}
    for lsp, options in fe_options.items():
        for index, (subset, cost, route) in enumerate(options):
            if pulp.value(y[(lsp, index)]) > 0.5:
                chosen_fe[lsp] = {"satellites": list(subset), "cost": cost, "route": route}
                break
    first_echelon_cost = sum(item["cost"] for item in chosen_fe.values())
    second_echelon_cost = sum(pattern.second_echelon_cost for pattern in chosen)
    second_vehicle_count = sum(sum(pattern.vehicle_usage.values()) for pattern in chosen)
    fixed_cost = first_fixed * len(lsps) + (
        second_fixed * second_vehicle_count if cost_convention == "full_model_objective" else 0.0
    )
    cross_customers = sorted({customer for pattern in chosen for customer in pattern.cross_customers})
    collaboration_satellite_pairs = sorted(
        {pattern.satellite_pair for pattern in chosen if pattern.satellite_pair is not None}
    )
    customer_plan: dict[str, dict[str, str]] = {}
    for pattern in chosen:
        for customer in pattern.covered:
            customer_plan[customer] = {
                "origin_satellite": pattern.origin_satellite[customer],
                "delivery_satellite": pattern.delivery_satellite[customer],
            }
    return {
        "instance_id": instance["instance_id"],
        "scenario": scenario,
        "method": "exact_set_partitioning_reconstruction",
        "solver": solver_name,
        "solver_status": status,
        "cost_convention": cost_convention,
        "first_echelon_cost": round(first_echelon_cost, 6),
        "second_echelon_cost": round(second_echelon_cost, 6),
        "fixed_vehicle_cost": round(fixed_cost, 6),
        "total_cost": round(first_echelon_cost + second_echelon_cost + fixed_cost, 6),
        "first_echelon_routes": chosen_fe,
        "second_echelon_routes": [route for pattern in chosen for route in pattern.routes],
        "second_echelon_vehicle_count": second_vehicle_count,
        "collaboration_points_used": sorted({pattern.collaboration_point for pattern in chosen if pattern.collaboration_point}),
        "collaboration_satellite_pairs": [list(pair) for pair in collaboration_satellite_pairs],
        "collaboration_customer_count": len(cross_customers),
        "collaboration_customers": cross_customers,
        "customer_plan": customer_plan,
        "pattern_count": len(patterns),
    }


def solve_exact(
    instance: dict[str, Any],
    scenario: str,
    cost_convention: str = "paper_table7",
    collaboration_network: str = "milp_full_network",
    solver_name: str = "HiGHS",
    time_limit: int = 600,
) -> dict[str, Any]:
    """Solve NCS, CSN or CSA exactly for the repository reconstruction."""

    scenario = scenario.upper()
    if scenario not in {"NCS", "CSN", "CSA"}:
        raise ValueError("scenario must be NCS, CSN or CSA")
    if collaboration_network not in {"milp_full_network", "heuristic_bijection"}:
        raise ValueError("collaboration_network must be milp_full_network or heuristic_bijection")
    customer_count = len(instance["nodes"]["customers"])
    if scenario in {"CSN", "CSA"} and customer_count > 12:
        raise ValueError("Exact CSN/CSA pattern generation is limited to the paper's 12-customer A-family instances")
    if scenario == "NCS" and customer_count > 24:
        raise ValueError("Exact NCS pattern generation is limited to at most 24 customers")

    if scenario == "CSA":
        patterns = _local_patterns(instance, shared_assets=True)
        return _solve_pattern_model(instance, scenario, patterns, cost_convention, solver_name, time_limit)
    local_patterns = _local_patterns(instance, shared_assets=False)
    if scenario == "NCS":
        return _solve_pattern_model(instance, scenario, local_patterns, cost_convention, solver_name, time_limit)

    if collaboration_network == "milp_full_network":
        satellite_pairs = _all_cross_lsp_satellite_pairs(instance)
        patterns = local_patterns + _collaboration_patterns(instance, satellite_pairs)
        result = _solve_pattern_model(instance, scenario, patterns, cost_convention, solver_name, time_limit)
        result["collaboration_network"] = collaboration_network
        result["candidate_satellite_pairs"] = [[a["id"], b["id"]] for a, b in satellite_pairs]
        return result

    best: dict[str, Any] | None = None
    for pairing_index, pairing in enumerate(_satellite_pairings(instance), start=1):
        patterns = local_patterns + _collaboration_patterns(instance, pairing)
        result = _solve_pattern_model(instance, scenario, patterns, cost_convention, solver_name, time_limit)
        result["collaboration_network"] = collaboration_network
        result["candidate_satellite_pairs"] = [[a["id"], b["id"]] for a, b in pairing]
        result["pairing_index"] = pairing_index
        if best is None or result["total_cost"] < best["total_cost"] - 1e-9:
            best = result
    assert best is not None
    return best

