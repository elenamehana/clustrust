"""Benchmark: does the verdict recover the true k, and say 'no clusters' on noise?

Run from the project root:
    python benchmarks/run_benchmark.py --n 2              # tiny run, to measure time
    python benchmarks/run_benchmark.py --n 50 --jobs 3    # full run (resumable)
    python benchmarks/run_benchmark.py --summarize        # table from the saved CSV
"""
import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.datasets import make_blobs, make_moons
from sklearn.preprocessing import StandardScaler

from clustrust.core.runner import sweep
from clustrust.core.evidence import evidence_profile, decide, passing_k

OUT = Path("benchmarks/benchmark_raw.csv")
SUMMARY = Path("benchmarks/benchmark_summary.csv")
SCENARIOS = ["noise_gaussian", "noise_uniform", "blobs_separated", "blobs_overlap", "moons"]
K_MAX = 6
N_POINTS = 200


def make_data(scenario, seed):
    """Return (scaled data, true k or None)."""
    rng = np.random.default_rng(seed)
    if scenario == "noise_gaussian":     # correlated Gaussian, no groups
        A = rng.normal(size=(3, 3))
        X = rng.multivariate_normal(np.zeros(3), A @ A.T + 0.1 * np.eye(3), size=N_POINTS)
        k_true = None
    elif scenario == "noise_uniform":    # uniform cube, no groups, NOT Gaussian
        X, k_true = rng.uniform(size=(N_POINTS, 3)), None
    elif scenario == "blobs_separated":
        X, _ = make_blobs(n_samples=N_POINTS, centers=4, n_features=3,
                          cluster_std=1.0, random_state=seed)
        k_true = 4
    elif scenario == "blobs_overlap":
        X, _ = make_blobs(n_samples=N_POINTS, centers=4, n_features=3,
                          cluster_std=2.5, random_state=seed)
        k_true = 4
    elif scenario == "moons":
        X, _ = make_moons(n_samples=N_POINTS, noise=0.1, random_state=seed)
        k_true = 2
    else:
        raise ValueError(scenario)
    return StandardScaler().fit_transform(X), k_true


def run_one(scenario, seed, n_null, n_rounds):
    t0 = time.time()
    X, k_true = make_data(scenario, seed)
    ks = range(2, K_MAX + 1)

    # single-index methods: k-means, pick the best k by one index (always returns a k)
    idx = sweep(X, ("kmeans",), ks, seed)
    sil_k = int(idx.loc[idx["silhouette"].idxmax(), "k"])
    ch_k = int(idx.loc[idx["calinski_harabasz"].idxmax(), "k"])
    db_k = int(idx.loc[idx["davies_bouldin"].idxmin(), "k"])
    vote_k = Counter([sil_k, ch_k, db_k]).most_common(1)[0][0]  # tie: silhouette wins

    # our method
    prof, _ = evidence_profile(X, k_range=ks, n_null=n_null, n_rounds=n_rounds, seed=seed)
    label, _ = decide(prof)
    return {"scenario": scenario, "seed": seed,
            "k_true": np.nan if k_true is None else k_true,
            "sil_k": sil_k, "ch_k": ch_k, "db_k": db_k, "vote_k": vote_k,
            "clustrust_verdict": label,
            "clustrust_ks": ";".join(map(str, passing_k(prof))),
            "seconds": round(time.time() - t0, 1)}


def run(n, seed_start, jobs, n_null, n_rounds, scenarios):
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        old = pd.read_csv(OUT)
        done = set(zip(old["scenario"], old["seed"]))
    todo = [(s, seed) for s in scenarios for seed in range(seed_start, seed_start + n)
            if (s, seed) not in done]
    print(f"{len(todo)} datasets to run ({len(done)} already saved)")
    step = max(2 * jobs, 4)
    for i in range(0, len(todo), step):
        chunk = todo[i:i + step]
        rows = Parallel(n_jobs=jobs)(
            delayed(run_one)(s, seed, n_null, n_rounds) for s, seed in chunk)
        pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        print(f"saved {i + len(chunk)}/{len(todo)}")   # safe to stop and restart


def summarize():
    df = pd.read_csv(OUT)
    rows = []
    for sc, g in df.groupby("scenario"):
        k_true = g["k_true"].iloc[0]
        has_truth = pd.notna(k_true)
        sets = g["clustrust_ks"].fillna("").apply(
            lambda s: [int(x) for x in str(s).split(";") if x])
        r = {"scenario": sc, "datasets": len(g)}
        for name, col in (("silhouette", "sil_k"), ("calinski_harabasz", "ch_k"),
                          ("davies_bouldin", "db_k"), ("majority_vote", "vote_k")):
            r[f"{name}: claims clusters"] = 1.0      # by construction: always returns a k
            if has_truth:
                r[f"{name}: correct k"] = (g[col] == k_true).mean()
        r["clustrust: claims clusters"] = (g["clustrust_verdict"] != "No evidence of clusters").mean()
        if has_truth:
            r["clustrust: true k among candidates"] = np.mean([k_true in s for s in sets])
            r["clustrust: one candidate, correct"] = np.mean([s == [k_true] for s in sets])
            r["clustrust: mean candidates"] = np.mean([len(s) for s in sets])
        rows.append(r)
    out = pd.DataFrame(rows).round(2)
    out.to_csv(SUMMARY, index=False)
    print(out.set_index("scenario").T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="datasets per scenario")
    ap.add_argument("--seed-start", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--n-null", type=int, default=10)
    ap.add_argument("--n-rounds", type=int, default=10)
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize()
    else:
        run(a.n, a.seed_start, a.jobs, a.n_null, a.n_rounds, a.scenarios)