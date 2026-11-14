from __future__ import annotations

import math
from typing import Any

from .io import lsp_ids, node_map
from .routing import route_length


def validate_solution(instance: dict[str, Any], result: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    nodes = node_map(instance)
    customer_nodes = {node["id"]: node for node in instance["nodes"]["customers"]}
    customers = set(customer_nodes)
    satellites = {node["id"]: node for node in instance["nodes"]["satellites"]}
    collaboration_points = {node["id"] for node in instance["nodes"]["collaboration_points"]}
    depots_by_lsp = {
        lsp: {node["id"] for node in instance["nodes"]["depots"] if node["lsp"] == lsp}
        for lsp in lsp_ids(instance)
    }
    plan = result.get("customer_plan", {})
    if set(plan) != customers:
        errors.append("customer_plan does not cover every customer exactly once")

    for customer, assignment in plan.items():
        if customer not in customers:
            continue
        origin = assignment.get("origin_satellite")
        delivery = assignment.get("delivery_satellite")
        if origin not in satellites:
            errors.append(f"customer {customer} has an invalid origin satellite: {origin}")
        if delivery not in satellites:
            errors.append(f"customer {customer} has an invalid delivery satellite: {delivery}")
        if result.get("scenario") in {"NCS", "CSN"} and origin in satellites:
            if satellites[origin]["lsp"] != customer_nodes[customer]["lsp"]:
                errors.append(f"customer {customer} originates at a foreign satellite: {origin}")
        if result.get("scenario") == "NCS" and origin != delivery:
            errors.append(f"NCS customer {customer} is assigned across satellites")

    visited: list[str] = []
    cp_visits: dict[str, int] = {}
    cp_route_records: dict[str, list[dict[str, Any]]] = {}
    vehicles_by_satellite = {satellite: 0 for satellite in satellites}
    second_cost = 0.0
    for route in result.get("second_echelon_routes", []):
        unknown_nodes = [node for node in route if node not in nodes]
        if unknown_nodes:
            errors.append(f"second-echelon route contains unknown nodes: {unknown_nodes}")
            continue
        if not route or route[0] != route[-1]:
            errors.append(f"second-echelon route is not closed: {route}")
            continue
        start = route[0]
        if start not in satellites:
            errors.append(f"second-echelon route does not start at a satellite: {route}")
            continue
        vehicles_by_satellite[start] += 1
        route_cps = [node for node in route[1:-1] if node in collaboration_points]
        if len(route_cps) > 1:
            errors.append(f"a vehicle visits more than one collaboration point: {route}")
        for cp in route_cps:
            cp_visits[cp] = cp_visits.get(cp, 0) + 1
        route_customers = [node for node in route if node in customers]
        visited.extend(route_customers)
        for customer in route_customers:
            if customer in plan and plan[customer].get("delivery_satellite") != start:
                errors.append(
                    f"customer {customer} is visited by {start} but assigned to "
                    f"{plan[customer].get('delivery_satellite')}"
                )

        if route_cps:
            cp = route_cps[0]
            cp_index = route.index(cp)
            before = [node for node in route[1:cp_index] if node in customers]
            after = [node for node in route[cp_index + 1 : -1] if node in customers]
            for customer in before:
                if customer in plan and plan[customer].get("origin_satellite") != start:
                    errors.append(f"foreign customer {customer} is visited before collaboration point {cp}")
            for customer in after:
                if customer in plan and plan[customer].get("origin_satellite") == start:
                    errors.append(f"own customer {customer} is visited after collaboration point {cp}")
            cp_route_records.setdefault(cp, []).append(
                {"start": start, "before": before, "after": after, "route": route}
            )
        else:
            for customer in route_customers:
                if customer in plan and plan[customer].get("origin_satellite") != start:
                    errors.append(f"cross-delivered customer {customer} is served without a collaboration point")
            load = sum(int(customer_nodes[customer]["demand"]) for customer in route_customers)
            if load > int(instance["capacities"]["second_echelon_vehicle"]):
                errors.append(f"second-echelon route exceeds vehicle capacity: {route}")
        second_cost += route_length(route, nodes)

    if sorted(visited) != sorted(customers):
        errors.append("second-echelon routes do not visit each customer exactly once")
    if result.get("scenario") == "CSN":
        for cp, visits in cp_visits.items():
            if visits > 2:
                errors.append(f"collaboration point {cp} is visited by {visits} vehicles")
            if visits != 2:
                errors.append(f"collaboration point {cp} does not have exactly two exchange vehicles")

    second_capacity = int(instance["capacities"]["second_echelon_vehicle"])
    for cp, records in cp_route_records.items():
        if len(records) != 2:
            continue
        first, second = records
        if satellites[first["start"]]["lsp"] == satellites[second["start"]]["lsp"]:
            errors.append(f"collaboration point {cp} is used by vehicles from the same LSP")
        for own, partner in ((first, second), (second, first)):
            for customer in partner["after"]:
                if customer in plan and plan[customer].get("origin_satellite") != own["start"]:
                    errors.append(
                        f"customer {customer} received at {cp} does not originate at partner satellite {own['start']}"
                    )
            initial_load = sum(
                int(customer_nodes[customer]["demand"])
                for customer in own["before"] + partner["after"]
            )
            post_exchange_load = sum(
                int(customer_nodes[customer]["demand"]) for customer in own["after"]
            )
            if initial_load > second_capacity or post_exchange_load > second_capacity:
                errors.append(f"vehicle from {own['start']} exceeds capacity at collaboration point {cp}")

    for satellite_id, satellite in satellites.items():
        assigned_load = sum(
            int(customer_nodes[customer]["demand"])
            for customer, assignment in plan.items()
            if customer in customer_nodes and assignment.get("origin_satellite") == satellite_id
        )
        if assigned_load > int(satellite["capacity"]):
            errors.append(f"satellite {satellite_id} exceeds capacity")
        max_vehicles = math.ceil(int(satellite["capacity"]) / second_capacity)
        if vehicles_by_satellite[satellite_id] > max_vehicles:
            errors.append(f"satellite {satellite_id} uses too many second-echelon vehicles")

    first_cost = 0.0
    first_routes = result.get("first_echelon_routes", {})
    first_capacity = int(instance["capacities"]["first_echelon_vehicle"])
    for lsp, depot_ids in depots_by_lsp.items():
        route_record = first_routes.get(lsp)
        if not route_record:
            errors.append(f"missing first-echelon route for {lsp}")
            continue
        route = route_record.get("route", [])
        if not route or route[0] != route[-1] or route[0] not in depot_ids:
            errors.append(f"invalid first-echelon route for {lsp}: {route}")
            continue
        if any(node not in nodes for node in route):
            errors.append(f"first-echelon route for {lsp} contains unknown nodes")
            continue
        listed_satellites = set(route_record.get("satellites", []))
        visited_satellites = {node for node in route if node in satellites}
        if listed_satellites != visited_satellites:
            errors.append(f"first-echelon satellite list does not match route for {lsp}")
        if result.get("scenario") != "CSA" and any(
            satellites[satellite]["lsp"] != lsp for satellite in visited_satellites
        ):
            errors.append(f"first-echelon route for {lsp} visits a foreign satellite")
        required_satellites = {
            assignment.get("origin_satellite")
            for customer, assignment in plan.items()
            if customer in customer_nodes and customer_nodes[customer]["lsp"] == lsp
        }
        if not required_satellites.issubset(visited_satellites):
            errors.append(f"first-echelon route for {lsp} misses a required satellite")
        owned_demand = sum(
            int(node["demand"]) for node in customer_nodes.values() if node["lsp"] == lsp
        )
        if owned_demand > first_capacity:
            errors.append(f"first-echelon vehicle for {lsp} exceeds capacity")
        recomputed = route_length(route, nodes)
        if abs(recomputed - float(route_record.get("cost", 0.0))) > 2e-4:
            errors.append(f"reported first-echelon route cost is inconsistent for {lsp}")
        first_cost += recomputed

    if abs(first_cost - float(result["first_echelon_cost"])) > 2e-4:
        errors.append("reported first-echelon cost does not equal route lengths")
    if abs(second_cost - float(result["second_echelon_cost"])) > 2e-4:
        errors.append("reported second-echelon cost does not equal route lengths")

    route_count = len(result.get("second_echelon_routes", []))
    if route_count != int(result.get("second_echelon_vehicle_count", -1)):
        errors.append("reported second-echelon vehicle count does not equal route count")
    fixed_cost = float(instance["costs"]["first_echelon_vehicle_fixed_cost"]) * len(depots_by_lsp)
    if result.get("cost_convention") == "full_model_objective":
        fixed_cost += float(instance["costs"]["second_echelon_vehicle_fixed_cost"]) * route_count
    if abs(fixed_cost - float(result["fixed_vehicle_cost"])) > 2e-4:
        errors.append("reported fixed vehicle cost is inconsistent with the cost convention")

    cross_customers = {
        customer
        for customer, assignment in plan.items()
        if assignment.get("origin_satellite") != assignment.get("delivery_satellite")
    }
    if result.get("scenario") == "CSN" and len(cross_customers) != int(
        result.get("collaboration_customer_count", -1)
    ):
        errors.append("reported collaboration customer count is inconsistent with customer_plan")
    expected_total = (
        float(result["first_echelon_cost"])
        + float(result["second_echelon_cost"])
        + float(result["fixed_vehicle_cost"])
    )
    if abs(expected_total - float(result["total_cost"])) > 2e-4:
        errors.append("reported total cost does not equal its components")
    return errors

