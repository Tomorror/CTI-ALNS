from __future__ import annotations
from dataclasses import dataclass,asdict

@dataclass(frozen=True)
class CustomerAssignment:
    customer_id: str
    origin_satellite_id: str
    clustered_satellite_id: str
    collaboration_point_id: str | None

    @property
    def is_core(self) -> bool:
        return self.origin_satellite_id == self.clustered_satellite_id

@dataclass
class FirstEchelonRoute:
    vehicle_id: str
    lsp: int
    depot_id: str
    satellite_ids: list[str]
    path: list[str]
    load: int
    distance: float

@dataclass
class SecondEchelonRoute:
    vehicle_id: str
    lsp: int
    satellite_id: str
    collaboration_point_id: str | None
    core_customers: list[str]
    outbound_customers: list[str]
    non_core_customers: list[str]
    path: list[str]
    pre_cp_load: int
    post_cp_load: int
    distance: float

    @property
    def served_customers(self) -> list[str]:
        return [*self.core_customers, *self.non_core_customers]

@dataclass
class HeuristicSolution:
    instance_name: str
    assignments: dict[str, CustomerAssignment]
    first_echelon_routes: list[FirstEchelonRoute]
    second_echelon_routes: list[SecondEchelonRoute]
    total_distance: float
    total_fixed_cost: float
    total_cost: float
    paper_table_fixed_cost: float
    paper_table_total_cost: float
    validation_errors: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

