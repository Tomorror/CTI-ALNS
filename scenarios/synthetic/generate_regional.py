"""Generate three-carrier maps using fixed regional order quotas."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from generate import (ROOT, OWNERS, SIZES, SIGMAS, coordinates, instance, layout,
                      point_cloud, station_distances, supplementary)

QUOTAS = {
    15: (45, 3, 2),
    35: (30, 10, 10),
    65: (20, 15, 15),
}
BANDS = {15: "low", 35: "medium", 65: "high"}
GRID = np.stack(np.meshgrid(np.arange(-39.5, 40), np.arange(-39.5, 40)), axis=-1).reshape(-1, 2)
BANDWIDTH = 2.0


def assign(n, seed, quotas):
    labels = np.empty(n, dtype=int)
    rng = np.random.default_rng(seed)
    for region, counts in enumerate(quotas):
        slots = rng.permutation(np.arange(region, n, 3))
        labels[slots] = np.repeat(np.arange(3), counts)
    return labels


def measure(points, labels, satellites, origins):
    distances = station_distances(points, satellites)
    density = []
    own, medians, p90, foreign, counts = [], [], [], [], []
    for i in range(3):
        mask = labels == i
        values = distances[mask, i]
        counts.append(int(mask.sum()))
        own.append(float(values.mean()))
        medians.append(float(np.median(values)))
        p90.append(float(np.quantile(values, .90)))
        foreign.append(float(np.mean(values > distances[mask].min(axis=1) + 1e-10)))
        mass = np.exp(-cdist(GRID, points[mask], "sqeuclidean") / (2 * BANDWIDTH**2)).sum(axis=1)
        density.append(mass / mass.sum())
    overlaps = [float(np.minimum(density[i], density[j]).sum()) for i, j in ((0, 1), (0, 2), (1, 2))]
    return dict(orders_per_company=counts, spatial_overlap=float(np.mean(overlaps)),
                overlap_LSP1_LSP2=overlaps[0], overlap_LSP1_LSP3=overlaps[1],
                overlap_LSP2_LSP3=overlaps[2], mean_own_station_by_company=own,
                median_own_station_by_company=medians, p90_own_station_by_company=p90,
                nearer_foreign_station_by_company=foreign,
                mean_distance_to_cloud_center=float(np.linalg.norm(points-origins, axis=1).mean()))


def build():
    outputs, rows = {}, []
    for n in SIZES:
        for rep in range(1, 11):
            seed = 2026114000 + n + rep
            facilities = layout(n, seed)
            clouds, origins = point_cloud(n, seed+1000, facilities[-1])
            for width, points in clouds.items():
                for key, counts in QUOTAS.items():
                    scale = n // 150
                    quotas = [[counts[(j-i) % 3]*scale for j in range(3)] for i in range(3)]
                    labels = assign(n, seed+2000, quotas)
                    case = f"N{n}_{rep:02d}_{width}_mix{key:02d}"
                    raw = instance(n, seed, width, points, labels, facilities)
                    variants = {"main": raw}
                    if rep <= 3 and width == "spread" and key == 35:
                        for variant in ("satellites_9", "cp_3", "cp_outward", "unequal_orders"):
                            variants[variant] = supplementary(raw, facilities[2], variant)
                    for variant, obj in variants.items():
                        variant_quotas, variant_labels = quotas, labels
                        if variant == "unequal_orders":
                            variant_quotas = [[x*scale for x in row] for row in
                                              ((35, 9, 6), (20, 24, 6), (20, 12, 18))]
                            variant_labels = assign(n, seed+2000, variant_quotas)
                            for customer, owner in zip(obj["nodes"]["customers"], variant_labels):
                                customer["lsp"] = OWNERS[owner]
                        name = case if variant == "main" else f"{case}_{variant}"
                        obj["instance_id"] = name
                        stats = measure(points, variant_labels, obj["nodes"]["satellites"], origins)
                        obj["provenance"].update(variant=variant, reference_case=case,
                            generation_rule="regional_order_quotas", overlap_band=BANDS[key],
                            regional_quotas=variant_quotas, assignment_seed=seed+2000,
                            kde_bandwidth=BANDWIDTH, metrics=stats)
                        relative = f"instances/{name}.json"
                        payload = (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()
                        outputs[relative] = payload
                        rows.append(dict(case=name, file=relative, sha256=hashlib.sha256(payload).hexdigest(),
                            size=n, seed=seed, width=width, variant=variant, reference_case=case,
                            overlap_band=BANDS[key], quota_code=key, **stats))
    return outputs, rows


def generate():
    outputs, rows = build()
    for relative, payload in outputs.items():
        (ROOT / relative).write_bytes(payload)
    (ROOT / "manifest.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    with (ROOT / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    generate()

