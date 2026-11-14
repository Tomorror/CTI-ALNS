import argparse
import csv
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(ROOT/"solver"))


def rows(name):
    with (ROOT/"seeds"/f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def checked_bytes(path, checksum):
    data = path.read_bytes()
    if sha256(data).hexdigest() != checksum:
        raise ValueError(f"SHA256 mismatch: {path.name}")
    return data


def run(case, seed, seconds, no_group):
    import candidate_evaluation
    from adapter import audit, load_early
    from cp_transfer_insertion import TransferInsertionRouteOps
    from ported.alns import run_routes
    from solution_types import CustomerAssignment, FirstEchelonRoute, HeuristicSolution, SecondEchelonRoute

    map_row = next(row for row in rows("map_seeds") if row["instance"] == case)
    run_row = next(row for row in rows("algorithm_seeds")
                   if row["instance"] == case and int(row["algorithm_seed"]) == seed)
    raw = json.loads(checked_bytes(ROOT/"data/instances"/f"{case}.json", map_row["sha256"]))
    start = json.loads(gzip.decompress(checked_bytes(
        ROOT/"data/starts"/f"{case}_{seed}.json.gz", run_row["start_sha256"])))
    config = json.loads((ROOT/"solver/config.json").read_text(encoding="utf-8"))
    instance = load_early(raw, config["rules"])
    initial = start["solution"]
    initial["assignments"] = {k: CustomerAssignment(**a) for k, a in initial["assignments"].items()}
    initial["first_echelon_routes"] = [FirstEchelonRoute(**r) for r in initial["first_echelon_routes"]]
    initial["second_echelon_routes"] = [SecondEchelonRoute(**r) for r in initial["second_echelon_routes"]]
    initial = HeuristicSolution(**initial)
    if not audit(instance, initial)["passed"]:
        raise ValueError("Archived start failed feasibility verification")
    budget = int(run_row["total_seconds"]) if seconds is None else seconds
    remaining = budget - start["charged_seconds"]
    if remaining <= 0:
        raise ValueError("Total budget must exceed the preparation charge")
    original = candidate_evaluation.OptimizedRouteOps
    candidate_evaluation.OptimizedRouteOps = TransferInsertionRouteOps
    try:
        solution, report = run_routes(instance, initial, config["parameters"], seed,
                                     perf_counter()+remaining,
                                     group_mode="disabled" if no_group else "repair",
                                     group_seconds=config["group_seconds"], **config["search"])
    finally:
        candidate_evaluation.OptimizedRouteOps = original
    checked = audit(instance, solution)
    if not checked["passed"]:
        raise ValueError(checked)
    return dict(instance=case, seed=seed, total_seconds=budget, solution=asdict(solution),
                audit=checked, report=report)


def main():
    parser = argparse.ArgumentParser(description="Run CTI-ALNS on a paper instance")
    parser.add_argument("instance")
    parser.add_argument("algorithm_seed", type=int)
    parser.add_argument("--seconds", type=float, help="Total budget including the archived preparation charge")
    parser.add_argument("--no-group", action="store_true", help="Disable same-CP transfer-group relocation")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.instance, args.algorithm_seed, args.seconds, args.no_group)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"{args.instance}  cost={result['solution']['total_cost']:.6f}  feasible={result['audit']['passed']}")


if __name__ == "__main__":
    main()
