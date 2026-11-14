"""Core data structures for 2E-VRP-CP instances."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import cached_property
import json
from math import hypot
from pathlib import Path
from typing import Any


DEPOT = "depot"
SATELLITE = "satellite"
CUSTOMER = "customer"
COLLABORATION_POINT = "collaboration_point"

FIRST_ECHELON = 1
SECOND_ECHELON = 2


@dataclass(frozen=True)
class Node:
    """A location in the two-echelon network."""

    id: str
    kind: str
    x: float
    y: float
    lsp: int | None = None
    demand: int = 0
    capacity: int | None = None
    area: str | None = None
    depot_id: str | None = None

    def distance_to(self, other: "Node") -> float:
        return hypot(self.x - other.x, self.y - other.y)


@dataclass(frozen=True)
class Vehicle:
    """A first- or second-echelon vehicle."""

    id: str
    echelon: int
    capacity: int
    fixed_cost: float
    lsp: int | None = None


@dataclass
class Instance:
    """Complete input consumed by the MILP model and heuristic."""

    name: str
    lsp_count: int
    depots: list[Node]
    satellites: list[Node]
    customers: list[Node]
    collaboration_points: list[Node]
    first_echelon_vehicles: list[Vehicle]
    second_echelon_vehicles: list[Vehicle]
    first_vehicle_capacity: int
    second_vehicle_capacity: int
    first_vehicle_fixed_cost: float
    second_vehicle_fixed_cost: float
    satellite_capacity: int
    radii: dict[str, float]
    alpha: float
    beta: float
    granularities: dict[str, float]
    seed: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @cached_property
    def nodes(self) -> list[Node]:
        return [
            *self.depots,
            *self.satellites,
            *self.customers,
            *self.collaboration_points,
        ]

    @cached_property
    def first_echelon_nodes(self) -> list[Node]:
        return [*self.depots, *self.satellites]

    @cached_property
    def second_echelon_nodes(self) -> list[Node]:
        return [*self.satellites, *self.customers, *self.collaboration_points]

    @cached_property
    def node_by_id(self) -> dict[str, Node]:
        return {node.id: node for node in self.nodes}

    @cached_property
    def node_index_by_id(self) -> dict[str, int]:
        return {node.id: index for index, node in enumerate(self.nodes)}

    @cached_property
    def customer_demand_by_id(self) -> dict[str, int]:
        return {customer.id: customer.demand for customer in self.customers}

    @cached_property
    def depots_by_lsp_id(self) -> dict[int, list[Node]]:
        return {
            lsp: [node for node in self.depots if node.lsp == lsp]
            for lsp in range(1, self.lsp_count + 1)
        }

    @cached_property
    def satellites_by_lsp_id(self) -> dict[int, list[Node]]:
        return {
            lsp: [node for node in self.satellites if node.lsp == lsp]
            for lsp in range(1, self.lsp_count + 1)
        }

    @cached_property
    def customers_by_lsp_id(self) -> dict[int, list[Node]]:
        return {
            lsp: [node for node in self.customers if node.lsp == lsp]
            for lsp in range(1, self.lsp_count + 1)
        }

    @cached_property
    def first_vehicles_by_lsp_id(self) -> dict[int, list[Vehicle]]:
        return {
            lsp: [
                vehicle
                for vehicle in self.first_echelon_vehicles
                if vehicle.lsp == lsp
            ]
            for lsp in range(1, self.lsp_count + 1)
        }

    @cached_property
    def second_vehicles_by_lsp_id(self) -> dict[int, list[Vehicle]]:
        return {
            lsp: [
                vehicle
                for vehicle in self.second_echelon_vehicles
                if vehicle.lsp == lsp
            ]
            for lsp in range(1, self.lsp_count + 1)
        }

    @cached_property
    def distance_by_id(self) -> dict[str, dict[str, float]]:
        matrix = self.distance_matrix
        node_index = self.node_index_by_id
        return {
            from_node.id: {
                to_node.id: matrix[node_index[from_node.id]][node_index[to_node.id]]
                for to_node in self.nodes
            }
            for from_node in self.nodes
        }

    @cached_property
    def distance_matrix(self) -> list[list[float]]:
        return [
            [from_node.distance_to(to_node) for to_node in self.nodes]
            for from_node in self.nodes
        ]

    def distance(self, from_id: str, to_id: str) -> float:
        node_index = self.node_index_by_id
        return self.distance_matrix[node_index[from_id]][node_index[to_id]]

    def depots_by_lsp(self, lsp: int) -> list[Node]:
        return self.depots_by_lsp_id.get(lsp, [])

    def satellites_by_lsp(self, lsp: int) -> list[Node]:
        return self.satellites_by_lsp_id.get(lsp, [])

    def customers_by_lsp(self, lsp: int) -> list[Node]:
        return self.customers_by_lsp_id.get(lsp, [])

    def first_vehicles_by_lsp(self, lsp: int) -> list[Vehicle]:
        return self.first_vehicles_by_lsp_id.get(lsp, [])

    def second_vehicles_by_lsp(self, lsp: int) -> list[Vehicle]:
        return self.second_vehicles_by_lsp_id.get(lsp, [])

    def customer_depot_id(self, customer: Node) -> str:
        if customer.depot_id:
            return customer.depot_id
        depots = self.depots_by_lsp(customer.lsp or 1)
        if not depots:
            raise ValueError(f"No depot found for customer {customer.id}.")
        return depots[0].id

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Instance":
        return cls(
            name=data["name"],
            lsp_count=int(data["lsp_count"]),
            depots=[Node(**item) for item in data["depots"]],
            satellites=[Node(**item) for item in data["satellites"]],
            customers=[Node(**item) for item in data["customers"]],
            collaboration_points=[Node(**item) for item in data["collaboration_points"]],
            first_echelon_vehicles=[
                Vehicle(**item) for item in data["first_echelon_vehicles"]
            ],
            second_echelon_vehicles=[
                Vehicle(**item) for item in data["second_echelon_vehicles"]
            ],
            first_vehicle_capacity=int(data["first_vehicle_capacity"]),
            second_vehicle_capacity=int(data["second_vehicle_capacity"]),
            first_vehicle_fixed_cost=float(data["first_vehicle_fixed_cost"]),
            second_vehicle_fixed_cost=float(data["second_vehicle_fixed_cost"]),
            satellite_capacity=int(data["satellite_capacity"]),
            radii={key: float(value) for key, value in data["radii"].items()},
            alpha=float(data["alpha"]),
            beta=float(data["beta"]),
            granularities={
                key: float(value) for key, value in data["granularities"].items()
            },
            seed=data.get("seed"),
            metadata=dict(data.get("metadata", {})),
        )


def demand_by_id(customers: list[Node]) -> dict[str, int]:
    return {customer.id: customer.demand for customer in customers}


def load_instance(path: str | Path) -> Instance:
    with Path(path).open("r", encoding="utf-8") as handle:
        return Instance.from_dict(json.load(handle))


def save_instance(instance: Instance, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(instance.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")


def save_json(data: dict[str, Any], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def short_timestamp() -> str:
    return datetime.now().strftime("%m%d_%H%M%S")


def timestamped_path(path: str | Path, timestamp: str | None = None) -> Path:
    original = Path(path)
    stamp = timestamp or short_timestamp()
    if original.suffix:
        return original.with_name(f"{original.stem}_{stamp}{original.suffix}")
    return original.with_name(f"{original.name}_{stamp}")

