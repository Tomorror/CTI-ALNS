"""Generate paired three-carrier instances in the existing two-echelon format."""
import math
import random
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent
SIZES = (150, 300)
SIGMAS = {"compact": 2.5, "spread": 5.0}
OWNERS = ("LSP1", "LSP2", "LSP3")


def node(id_, xy, **fields):
    x, y = (round(float(v), 6) for v in xy)
    r = math.hypot(x, y)
    return dict(id=id_, x=x, y=y, radius=round(r, 6),
                area="III" if r < 15 else "II" if r < 20 else "I", **fields)


def polar(radius, angle):
    return np.array([radius * math.cos(angle), radius * math.sin(angle)])


def coordinates(nodes):
    return [(n["x"], n["y"]) for n in nodes]


def layout(n, seed):
    rng = random.Random(seed)
    angle = rng.uniform(0, 2 * math.pi)
    depots, satellites, extra, centers = [], [], [], []
    units = math.ceil(0.65 * (n // 3) / 6)
    for i, owner in enumerate(OWNERS):
        direction = angle + i * 2 * math.pi / 3 + rng.uniform(-0.12, 0.12)
        depots.append(node(f"D{i+1}", polar(rng.uniform(24, 29), direction), lsp=owner))
        center = polar(rng.uniform(10, 12), direction)
        lateral = polar(1, direction + math.pi / 2)
        for j, side in enumerate((-1, 1)):
            xy = center + side * rng.uniform(2.0, 3.0) * lateral
            satellites.append(node(f"S{2*i+j+1}", xy, lsp=owner, capacity=units * 6))
        extra.append(node(f"S{7+i}", center + polar(2.5, direction + math.pi), lsp=owner))
        centers.append(center)
    cps = []
    station_centers = [
        np.mean(coordinates(satellites[2*i:2*i+2]), axis=0)
        for i in range(len(OWNERS))
    ]
    for a, b in combinations(range(3), 2):
        for fraction in (1/3, 2/3):
            xy = station_centers[a] + fraction * (station_centers[b] - station_centers[a])
            cps.append(node(f"O{len(cps)+1}", xy))
    return depots, satellites, extra, cps, np.array(centers)


def point_cloud(n, seed, centers):
    rng = np.random.default_rng(seed)
    center_ids = np.arange(n) % 3
    origins = centers[center_ids]
    residuals = rng.standard_normal((n, 2))
    # Both widths use the same accepted standard-normal offsets.
    outside = np.linalg.norm(origins + max(SIGMAS.values()) * residuals, axis=1) > 30
    while np.any(outside):
        residuals[outside] = rng.standard_normal((int(outside.sum()), 2))
        outside = np.linalg.norm(origins + max(SIGMAS.values()) * residuals, axis=1) > 30
    return {name: np.round(origins + sigma * residuals, 6) for name, sigma in SIGMAS.items()}, origins


def station_distances(points, stations):
    return np.column_stack([
        cdist(points, coordinates([s for s in stations if s["lsp"] == owner])).min(axis=1)
        for owner in OWNERS
    ])


def instance(n, seed, width, points, labels, layout_nodes):
    depots, satellites, _, cps, centers = layout_nodes
    return dict(schema_version="1.0", family=f"N{n}", seed=seed,
                geometry={"center": [0, 0], "radii": {"R1_outer": 30, "R2_middle": 20, "R3_inner": 15}},
                costs={"distance_cost_per_unit": 1, "first_echelon_vehicle_fixed_cost": 100,
                       "second_echelon_vehicle_fixed_cost": 50},
                capacities={"first_echelon_vehicle": n//2, "second_echelon_vehicle": 6},
                provenance={"base_seed": seed, "coordinate_seed": seed+1000,
                            "width": width, "sigma": SIGMAS[width], "centers": centers.tolist()},
                nodes={"depots": deepcopy(depots), "satellites": deepcopy(satellites),
                       "collaboration_points": deepcopy(cps),
                       "customers": [node(f"C{i+1}", xy, lsp=OWNERS[label], demand=1, cloud=i%3+1)
                                     for i, (xy, label) in enumerate(zip(points, labels))]})


def supplementary(raw, extra, variant):
    obj = deepcopy(raw)
    nodes = obj["nodes"]
    if variant == "satellites_9":
        for i, new in enumerate(extra):
            a, b = nodes["satellites"][2*i:2*i+2]
            units = (a["capacity"]+b["capacity"])//6
            for station, capacity in zip((a, b, new), ((units+2)//3, (units+1)//3, units//3)):
                station["capacity"] = 6*capacity
            nodes["satellites"].append(deepcopy(new))
    elif variant == "cp_3":
        nodes["collaboration_points"] = nodes["collaboration_points"][::2]
    elif variant == "cp_outward":
        nodes["collaboration_points"] = [
            node(cp["id"], np.array([cp["x"], cp["y"]])*1.8)
            for cp in nodes["collaboration_points"]
        ]
    elif variant == "unequal_orders":
        n = len(nodes["customers"])
        stations = nodes["satellites"]
        required = max(0, math.ceil((n//2 - sum(s["capacity"] for s in stations[:2]))/6))
        for move in range(required):
            stations[move%2]["capacity"] += 6
            stations[4+move%2]["capacity"] -= 6
    else:
        raise ValueError(variant)
    return obj


if __name__ == "__main__":
    from generate_regional import generate
    generate()
