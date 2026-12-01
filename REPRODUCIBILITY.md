# Reproduction instructions

## Synthetic solver comparison

`data/instances/` contains 120 frozen solver inputs. `seeds/map_seeds.csv` records facility, coordinate and ownership seeds and input checksums. `seeds/algorithm_seeds.csv` records 360 instance/search-seed combinations, budgets and initial-solution checksums. The runner checks the instance and archived-start checksums and audits feasibility before and after search.

The three search seeds are 2026110501, 2026110502 and 2026110503. Map seeds use a separate random stream. `seeds/synthetic_privacy_seeds.csv` records 432 release/search seed pairs; the provided runner covers the synthetic solver comparison, not the complete privacy-experiment pipeline.

`scenarios/synthetic/generate_regional.py` and `generate.py` retain the source generators for geometry and ownership. Low, medium and high mixing allocate 45/3/2, 30/10/10 and 20/15/15 customers per region at size 150; counts double at size 300. Frozen solver inputs also include the final fleet/capacity settings and are the authoritative inputs for the paper's solver comparison. Generator products are not a replacement for these frozen inputs.

## LaDe scenario construction

Install the additional dependencies:

```sh
python -m pip install -r requirements-lade.txt
python scenarios/lade/build_scenarios.py --data-dir /path/to/local_data --output-dir results/lade
```

Supply `delivery_cq.csv`, `delivery_hz.csv`, `delivery_jl.csv`, `delivery_sh.csv`, and `delivery_yt.csv`. Required order columns are `order_id`, `city`, `ds`, `lng`, `lat`, `accept_time`. `ds` is the month/day integer (for example 604); `accept_time` begins with MM-DD. The city labels must match `scenarios/lade/config.json`.

Supply tab-separated `roads.csv` with `city`, `fclass`, and WKT `geometry`. Road coordinates use EPSG:3857; order longitude/latitude use EPSG:4326. Road classes are filtered by `facility_layout.py`. Obtain these inputs separately under their applicable data conditions.

The code uses May calibration data, selects 12 evaluation dates per city from June through September, samples 150 orders per date and constructs three ownership settings, yielding 60 base maps and 180 scenarios. Seed roots, projection scale, dates-per-month, and facility parameters are in `config.json`. The scenario geometry, sampling and ownership functions are retained from the experiment scripts; project-specific archive-path checks are replaced by local source-file hashes. The runner rejects an output directory with an existing frozen manifest.

Generated `inputs/`, `private_input_mapping/`, and the manifest contain exact locations or source-order identifiers. Keep the output directory local and do not commit it. The `results/` directory is ignored by Git. No source order data or original order mappings are distributed here.

## Scope

The repository supplies the CTI-ALNS solver, frozen synthetic benchmarks and starts, experimental seed records, and synthetic/LaDe scenario-construction scripts. Archived privacy-release runs, prior construction and all paper figures are not reproduced by the synthetic solver command. Full time-limited runs may differ with machine load; feasibility is checked explicitly.
