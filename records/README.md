# Archived synthetic solver runs

`solver_runs.csv` contains all 1,800 formal runs: 120 instances, three search seeds, and five method settings. Costs, budgets, feasibility status, and original input/solution/search hashes are retained. Method labels use the terminology in the paper.

`solver_run_records.jsonl.gz` contains the corresponding completion records and feasibility audits. Absolute local source paths have been removed. Historical source-method identifiers, where present, record provenance; use the `method` field for the paper terminology. Full iteration-by-iteration search traces are not included.

Average the three costs per instance before calculating paired percentage reductions. These records reproduce mean reductions of 8.88% against the four-phase heuristic and 7.31% against ALNS. Wall-clock reruns need not reproduce identical iteration counts.
