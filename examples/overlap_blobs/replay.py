"""Replay of a ClusTrust session. Generated automatically.

Run it in the folder that contains the CSV file:  python replay.py
"""
import pandas as pd
from clustrust.io.loaders import load_csv, prepare, numeric_frame
from clustrust.core.runner import sweep, stability_sweep
from clustrust.core.evidence import evidence_profile, summarize
from clustrust.core.consensus import consensus, point_confidence
from clustrust.core.stability import cluster_jaccard

SEED = 42
ALGORITHMS = ['kmeans', 'agglomerative', 'gmm']
K_RANGE = range(2, 8 + 1)
N_ROUNDS = 100
N_NULL = 100
NULL_MODEL = 'both'
THRESHOLDS = {'z': 2.0, 'min_indices': 2, 'stability': 0.8, 'agreement': 0.8}
CONS_ALGO = 'kmeans'
CONS_K = 3
RULE = 'z'

df = load_csv('overlap_blobs.csv')
X, columns = prepare(df, scale='standard', missing='drop', pca=None, log1p=False)
print("Columns used:", columns, "| rows:", len(X))

indices = sweep(X, ALGORITHMS, K_RANGE, SEED)
indices.to_csv("indices.csv", index=False)

stab = stability_sweep(X, ALGORITHMS, K_RANGE, n_rounds=N_ROUNDS, seed=SEED)
stab.to_csv("stability.csv", index=False)

prof, cal = evidence_profile(X, ALGORITHMS, K_RANGE, n_null=N_NULL, n_rounds=N_ROUNDS,
                             seed=SEED, cons_algo=CONS_ALGO, null=NULL_MODEL)
prof.to_csv("evidence_profile.csv", index=False)
cal.to_csv("calibrated.csv", index=False)
summary = summarize(prof, rule=RULE, **THRESHOLDS)
print("Verdict:", summary["verdict"], "| best k:", summary["best_k"], "| passing:", summary["candidates"])
print(summary["reason"])

labels, C = consensus(CONS_ALGO, X, CONS_K, n_rounds=N_ROUNDS, seed=SEED)
out = numeric_frame(df, 'drop').copy()
out["cluster"] = labels
out["confidence"] = point_confidence(C, labels)
out.to_csv("labels.csv", index=False)
cluster_jaccard(CONS_ALGO, X, CONS_K, n_rounds=N_ROUNDS, seed=SEED, reference=labels).to_csv("cluster_trust.csv", index=False)
