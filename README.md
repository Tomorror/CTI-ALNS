# CTI-ALNS

Adaptive Large Neighborhood Search with Coupled Transfer Insertion for two-echelon collaborative parcel delivery.

| Directory | Contents |
| --- | --- |
| `solver/` | CTI-ALNS, coupled transfer insertion, same-CP transfer-group relocation, feasibility audit and frozen solver settings |
| `seeds/map_seeds.csv` | Facility, customer-coordinate and ownership-assignment seeds for 120 synthetic instances |
| `seeds/algorithm_seeds.csv` | 360 instance–algorithm-seed combinations, budgets and archived start checksums |
| `data/instances/` | Frozen solver inputs used by the paper's synthetic algorithm comparison |
| `data/starts/` | Compressed full initial routing solutions, extracted from the archived shared starts |
| `generation/` | Source generators for the synthetic map geometry and ownership allocations |

## Run

Requires Python 3.13. The solver inputs retain the frozen kernel distance scale and cost convention. Run commands from the repository root.

```sh
python -m pip install -r requirements.txt
python run_cti_alns.py N150_01_compact_mix15 2026110501
```

The default total budget is 180 seconds for 150 customers and 600 seconds for 300 customers, including a 15-second charge for the archived start. Add `--no-group` for the same-CP group-relocation ablation or `--output solution.json` to save the audited solution. Wall-clock stopping can produce different iteration counts across machines.

The three search seeds are 2026110501, 2026110502 and 2026110503. Map seeds control a different random stream. The source generators produce the original synthetic dataset; the frozen inputs in `data/instances/` also include the paper's final fleet and capacity settings.
`seeds/synthetic_privacy_seeds.csv` records the 432 synthetic privacy experiment seed pairs (release and solver). The runner above covers the synthetic algorithm comparison.
