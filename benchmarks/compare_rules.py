"""Compare k-selection rules on saved profiles.
Usage: python benchmarks/compare_rules.py benchmarks/profiles_tune benchmarks/benchmark_tune_raw.csv
"""
import sys
from pathlib import Path
import pandas as pd
from clustrust.core.evidence import passing_k, pick_k
from run_benchmark import wilson

RULES = ["z", "pac", "vote", "smallest_stable"]
folder, raw = Path(sys.argv[1]), pd.read_csv(sys.argv[2])
truth = raw.set_index(["scenario", "seed"])["k_true"]

rows = []
for (sc, seed), k_true in truth.items():
    if pd.isna(k_true):
        continue
    prof = pd.read_csv(folder / f"{sc}_{seed}.csv")
    ps = passing_k(prof)
    picks = {r: pick_k(prof, ps, r) for r in RULES}
    rows.append({
        "scenario": sc,
        "seed": seed,
        "k_true": k_true,
        "in_set": k_true in ps,
        "set_size": len(ps),
        **{f"pick_{r}": picks[r] for r in RULES},
        **{r: picks[r] == k_true for r in RULES},
    })

d = pd.DataFrame(rows)
out = d.groupby("scenario")[["in_set", "set_size"] + RULES].mean().round(2)
print(out.to_string())

print("\n--- Pooled over all structured scenarios ---")
for r in RULES:
    k, n = int(d[r].sum()), len(d)
    lo, hi = wilson(k, n)
    print(f"{r:16s} {k}/{n} ({lo:.2f}-{hi:.2f})")

print("\n--- Pooled over 4 blob scenarios (excluding moons) ---")
blobs = d[d["scenario"] != "moons"]
for r in RULES:
    k, n = int(blobs[r].sum()), len(blobs)
    lo, hi = wilson(k, n)
    print(f"{r:16s} {k}/{n} ({lo:.2f}-{hi:.2f})")

print("\n--- Passing set vs random chance ---")
d["chance"] = d["set_size"] / 5
print(d.groupby("scenario")[["in_set", "chance"]].mean().round(2))

print("\n--- Bias direction (picked k minus true k) ---")
for r in RULES:
    s = pd.to_numeric(d[f"pick_{r}"], errors="coerce") - d["k_true"]
    print(r, s.groupby(d["scenario"]).mean().round(2).to_dict())

print("\n--- Single-index baselines on the same seeds ---")
b = raw[raw["k_true"].notna()]
for col in ["sil_k", "ch_k", "db_k", "vote_k"]:
    if col in b.columns:
        print(col, (b[col] == b["k_true"]).groupby(b["scenario"]).mean().round(2).to_dict())
