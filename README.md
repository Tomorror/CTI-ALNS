# CTI-ALNS

Adaptive Large Neighborhood Search with Coupled Transfer Insertion for two-echelon collaborative parcel delivery.

## Repository contents

| Material | Location |
| --- | --- |
| CTI-ALNS implementation and feasibility audit | `solver/` |
| Synthetic benchmark instances used in the solver comparison | `data/instances/` |
| Archived common initial solutions | `data/starts/` |
| Map, algorithm, and synthetic privacy seeds | `seeds/` |
| Synthetic map and order-ownership construction | `scenarios/synthetic/` |
| Five-city LaDe scenario construction | `scenarios/lade/` |
| Archived formal run records | `records/` |
| Reproduction instructions and scope | `REPRODUCIBILITY.md` |

## Quick start

Use Python 3.13. Run commands from the repository root:

```sh
python -m pip install -r requirements.txt
python run_cti_alns.py N150_01_compact_mix15 2026110501
```

The default total budget is 180 seconds for 150 customers and 600 seconds for 300 customers, including a 15-second charge for the archived common start. Use `--no-group` to disable same-CP transfer-group relocation, or `--output solution.json` to save the audited solution. A short installation check is:

```sh
python run_cti_alns.py N150_01_compact_mix15 2026110501 --seconds 16
```

This short check tests execution and feasibility; use the default budgets for the reported comparison. Wall-clock stopping can produce different iteration counts and costs across machines.

## LaDe data

Obtain the LaDe delivery data from its original distribution: <https://github.com/aliyun/LaDe>. The repository publishes scenario-construction code, not raw orders, exact real-customer-location files, or source-order mappings. Road data must also be supplied locally. See `REPRODUCIBILITY.md` for input columns and commands.
