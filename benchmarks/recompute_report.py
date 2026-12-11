"""Recompute verdict, preferred k and hits from saved profiles with the declared rule.
Usage: python benchmarks/recompute_report.py benchmarks/profiles_report benchmarks/benchmark_report_raw.csv
"""
import sys
from pathlib import Path
import pandas as pd
from clustrust.core.evidence import summarize, passing_k, pick_k
from run_benchmark import wilson

folder, raw = Path(sys.argv[1]), pd.read_csv(sys.argv[2])
RULES = ["z", "pac", "vote", "smallest_stable"]
rows = []
for r in raw.itertuples():
    prof = pd.read_csv(folder / f"{r.scenario}_{r.seed}.csv")
    s, ps = summarize(prof, rule="z"), passing_k(prof)
    has = pd.notna(r.k_true)
    rows.append({"scenario": r.scenario, "seed": r.seed, "k_true": r.k_true,
                 "claims": s["verdict"] != "No evidence of clusters",
                 "clear": s["verdict"] == "Clear structure", "set_size": len(ps),
                 "in_set": has and r.k_true in ps,
                 "chance": len(ps) / 5 if has else None,
                 **{f"hit_{x}": has and pick_k(prof, ps, x) == r.k_true for x in RULES},
                 "clear_correct": s["verdict"] == "Clear structure" and has and s["best_k"] == r.k_true,
                 "bias_z": (s["best_k"] - r.k_true) if (has and s["best_k"] is not None) else None})
d = pd.DataFrame(rows)
d.to_csv("benchmarks/report_recomputed.csv", index=False)
g = d.groupby("scenario")
n = g.size()
print(g[["claims", "clear", "set_size", "in_set", "chance"] + [f"hit_{x}" for x in RULES]
      + ["clear_correct", "bias_z"]].mean().round(2).to_string())
for sc, grp in g:
    for col in ("claims", "clear", "in_set", "hit_z"):
        k = int(grp[col].fillna(False).sum()); lo, hi = wilson(k, len(grp))
        print(f"{sc:16s}{col:10s}{k}/{len(grp)} ({lo:.2f}-{hi:.2f})")