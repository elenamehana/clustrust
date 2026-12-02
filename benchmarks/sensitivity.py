"""How does the verdict change when the thresholds change? Uses saved evidence tables.
Usage: python benchmarks/sensitivity.py examples/noise/evidence_profile.csv examples/wine/evidence_profile.csv
"""
import sys
from itertools import product
from pathlib import Path

import pandas as pd

from clustrust.core.evidence import summarize

GRID = {"z": [1.5, 2.0, 3.0], "stability": [0.65, 0.80, 0.90], "agreement": [0.65, 0.80, 0.90]}

if __name__ == "__main__":
    rows = []
    for path in sys.argv[1:]:
        prof = pd.read_csv(path)
        name = Path(path).parent.name
        for z, st, ag in product(GRID["z"], GRID["stability"], GRID["agreement"]):
            s = summarize(prof, z=z, stability=st, agreement=ag)
            rows.append({"dataset": name, "z": z, "stability": st, "agreement": ag,
                         "verdict": s["verdict"], "best_k": s["best_k"],
                         "passing": ";".join(map(str, s["candidates"]))})
    out = pd.DataFrame(rows)
    Path("docs").mkdir(exist_ok=True)
    out.to_csv("docs/threshold_sensitivity.csv", index=False)
    print(out.groupby(["dataset", "verdict"]).size().unstack(fill_value=0).to_string())
    for name, g in out.groupby("dataset"):
        print(name, "best k over the grid:", g["best_k"].value_counts(dropna=False).to_dict())