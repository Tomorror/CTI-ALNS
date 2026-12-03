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

## Interactive illustration

[Open the interactive demo](https://anonymous.4open.science/w/parcel-routing-48BD/) or download `docs/index.html` and open it directly in a browser. No installation or network access is needed for the local file.

Drag customers, satellites, or CPs to see the resulting route choices and costs. The Chinese-language demo illustrates coupled transfer insertion on a small, fixed-fleet example. The ALNS panel illustrates geometric CP preselection, as used in the paper’s ALNS implementation, while the CTI-ALNS panel illustrates coupled transfer insertion. On the initial map, both panels’ selected CPs, routes, and route lengths have been checked against the formal implementations. For interactive dragging, the ALNS panel uses simplified insertion rather than the formal route reconstruction. The four-phase construction is simplified for this example; use the Python implementation and archived runs for the formal experiments.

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
