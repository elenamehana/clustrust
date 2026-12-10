"""Compare k-selection rules on saved profiles.
Usage: python benchmarks/compare_rules.py benchmarks/profiles_tune benchmarks/benchmark_tune_raw.csv
"""
import sys
from pathlib import Path
import pandas as pd
from clustrust.core.evidence import passing_k, pick_k
from run_benchmark import wilson

RULES = ["pac", "z", "vote", "smallest_stable"]
folder, raw = Path(sys.argv[1]), pd.read_csv(sys.argv[2])
truth = raw.set_index(["scenario", "seed"])["k_true"]
rows = []
for (sc, seed), k_true in truth.items():
    if pd.isna(k_true):
        continue
    prof = pd.read_csv(folder / f"{sc}_{seed}.csv")
    ps = passing_k(prof)
    rows.append({"scenario": sc, "seed": seed, "k_true": k_true,
                 "in_set": k_true in ps, "set_size": len(ps),
                 **{r: pick_k(prof, ps, r) == k_true for r in RULES}})
d = pd.DataFrame(rows)
out = d.groupby("scenario")[["in_set", "set_size"] + RULES].mean().round(2)
print(out.to_string())
for r in RULES:   # pooled over structured scenarios, with Wilson interval
    k, n = int(d[r].sum()), len(d)
    lo, hi = wilson(k, n)
    print(f"{r:16s} {k}/{n}  ({lo:.2f}-{hi:.2f})")