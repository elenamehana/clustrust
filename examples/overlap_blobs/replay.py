"""Replay of a Cluster Explorer session. Generated automatically."""
import pandas as pd
from cluster_explorer.io.loaders import load_csv, prepare
from cluster_explorer.core.runner import sweep, stability_sweep
from cluster_explorer.core.calibrate import calibrated_sweep, verdict
from cluster_explorer.core.consensus import consensus

SEED = 42
ALGORITHMS = ['kmeans', 'agglomerative', 'gmm']
K_RANGE = range(2, 8 + 1)

df = load_csv("overlap_blobs.csv")
X, columns = prepare(df, scale='standard')
print("Columns used:", columns, "| rows:", len(X))

indices = sweep(X, ALGORITHMS, K_RANGE, SEED)
indices.to_csv("indices.csv", index=False)

stab = stability_sweep(X, ALGORITHMS, K_RANGE, seed=SEED)
stab.to_csv("stability.csv", index=False)

cal = calibrated_sweep(X, ALGORITHMS, K_RANGE, n_null=10, seed=SEED)
cal.to_csv("calibrated.csv", index=False)
print("Verdict:", verdict(cal))

labels, C = consensus('kmeans', X, 4, seed=SEED)
out = df.select_dtypes(include="number").dropna().copy()
out["cluster"] = labels
out.to_csv("labels.csv", index=False)
