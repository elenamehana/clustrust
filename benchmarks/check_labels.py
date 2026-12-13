"""Compare consensus clusters with the true labels. Run AFTER the analysis.
Usage: python benchmarks/check_labels.py examples/<name> examples/<name>/<name>_labels.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from clustrust.core.consensus import consensus, point_confidence
from clustrust.io.loaders import load_csv, prepare

folder = Path(sys.argv[1])
truth = pd.read_csv(sys.argv[2]).iloc[:, 0].to_numpy()
cfg = json.loads((folder / "session.json").read_text(encoding="utf-8"))["settings"]
X, _ = prepare(load_csv(folder / cfg["csv_path"]), scale=cfg["scale"],
               missing=cfg.get("missing", "drop"), pca=cfg.get("pca"),
               log1p=cfg.get("log1p", False))
if len(X) != len(truth):
    raise SystemExit(f"{len(X)} rows in the data but {len(truth)} labels: rows were dropped. "
                     "Use median imputation, or align the labels first.")
true_k = len(set(truth))
for k in sorted({cfg["consensus_k"], true_k}):
    labels, C = consensus(cfg["consensus_algorithm"], X, k, n_rounds=cfg["n_rounds"], seed=cfg["seed"])
    conf = point_confidence(C, labels)
    print(f"\n=== k = {k} ({'true number of classes' if k == true_k else 'consensus k'}) ===")
    print(f"ARI = {adjusted_rand_score(truth, labels):.3f}   "
          f"NMI = {normalized_mutual_info_score(truth, labels):.3f}")
    print(pd.crosstab(truth, labels, rownames=["true"], colnames=["found"]))
    print("mean point confidence per true class:")
    print(pd.Series(conf).groupby(truth).mean().round(3).to_string())
    
    
    
   