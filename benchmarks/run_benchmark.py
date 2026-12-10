"""Sanity-check benchmark: does the verdict say 'no clusters' on noise and find the true k on blobs?

Run from the project root. Every run has a tag; results go to benchmarks/benchmark_<tag>_raw.csv.
    python benchmarks/run_benchmark.py --tag timing --n 1 --n-null 20 --n-rounds 20 --null gaussian
    python benchmarks/run_benchmark.py --tag run1 --n 10 --jobs 3 --n-null 20 --n-rounds 20 --null gaussian
    python benchmarks/run_benchmark.py --tag run1 --summarize
Running the same command again resumes where it stopped.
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

from clustrust.core.evidence import evidence_profile, summarize
from clustrust.core.runner import sweep

SCENARIOS = ["noise_gaussian", "noise_uniform", "blobs_separated", "blobs_overlap",
             "blobs_density", "blobs_aniso", "moons"]
K_MAX = 6
N_POINTS = 200


def paths(tag):
    return (Path(f"benchmarks/benchmark_{tag}_raw.csv"),
            Path(f"benchmarks/benchmark_{tag}_summary.csv"))


def make_data(scenario, seed):
    """Return (scaled data, true k or None)."""
    rng = np.random.default_rng(seed)
    if scenario == "noise_gaussian":     # correlated Gaussian, no groups
        A = rng.normal(size=(3, 3))
        X = rng.multivariate_normal(np.zeros(3), A @ A.T + 0.1 * np.eye(3), size=N_POINTS)
        k_true = None
    elif scenario == "noise_uniform":    # uniform cube, no groups, not Gaussian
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
    elif scenario == "blobs_density":
        # unequal spread AND unequal size
        X, _ = make_blobs(n_samples=[80, 60, 40, 20], centers=None, n_features=3,
                          cluster_std=[0.5, 1.0, 1.5, 2.5], random_state=seed)
        k_true = 4
    elif scenario == "blobs_aniso":      # elongated, correlated clusters
        X, _ = make_blobs(n_samples=N_POINTS, centers=4, n_features=3,
                          cluster_std=1.0, random_state=seed)
        X = X @ rng.normal(size=(3, 3))
        k_true = 4
    else:
        raise ValueError(scenario)
    return StandardScaler().fit_transform(X), k_true


def run_one(scenario, seed, n_null, n_rounds, null, prof_dir=None):
    t0 = time.time()
    X, k_true = make_data(scenario, seed)
    ks = range(2, K_MAX + 1)
    # single-index methods: k-means, best k by one index (they always return some k)
    idx = sweep(X, ("kmeans",), ks, seed)
    sil_k = int(idx.loc[idx["silhouette"].idxmax(), "k"])
    ch_k = int(idx.loc[idx["calinski_harabasz"].idxmax(), "k"])
    db_k = int(idx.loc[idx["davies_bouldin"].idxmin(), "k"])
    vote_k = Counter([sil_k, ch_k, db_k]).most_common(1)[0][0]    # tie: silhouette wins
    # ClusTrust
    prof, _ = evidence_profile(X, k_range=ks, n_null=n_null, n_rounds=n_rounds,
                               seed=seed, null=null)
    if prof_dir:
        Path(prof_dir).mkdir(parents=True, exist_ok=True)
        prof.to_csv(Path(prof_dir) / f"{scenario}_{seed}.csv", index=False)
    s = summarize(prof)
    return {"scenario": scenario, "seed": seed,
            "k_true": np.nan if k_true is None else k_true,
            "sil_k": sil_k, "ch_k": ch_k, "db_k": db_k, "vote_k": vote_k,
            "verdict": s["verdict"],
            "best_k": np.nan if s["best_k"] is None else s["best_k"],
            "passing": ";".join(map(str, s["candidates"])),
            "n_null": n_null, "n_rounds": n_rounds, "null": null,
            "seconds": round(time.time() - t0, 1)}


def run(a):
    raw, _ = paths(a.tag)
    raw.parent.mkdir(exist_ok=True)
    settings = {"n_null": a.n_null, "n_rounds": a.n_rounds, "null": a.null}
    done = set()
    if raw.exists():
        old = pd.read_csv(raw)
        for key, val in settings.items():
            if (old[key] != val).any():
                raise SystemExit(f"{raw} was made with different settings ({key}). "
                                 "Use a new --tag.")
        done = set(zip(old["scenario"], old["seed"]))
    todo = [(s, seed) for s in a.scenarios
            for seed in range(a.seed_start, a.seed_start + a.n) if (s, seed) not in done]
    print(f"{len(todo)} datasets to run ({len(done)} already saved), settings {settings}")
    step = max(2 * a.jobs, 4)
    for i in range(0, len(todo), step):
        chunk = todo[i:i + step]
        rows = Parallel(n_jobs=a.jobs)(
            delayed(run_one)(s, seed, a.n_null, a.n_rounds, a.null, f"benchmarks/profiles_{a.tag}") for s, seed in chunk)
        pd.DataFrame(rows).to_csv(raw, mode="a", header=not raw.exists(), index=False)
        print(f"saved {i + len(chunk)}/{len(todo)}")        # safe to stop and restart


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def frac(k, n):
    lo, hi = wilson(int(k), n)
    return f"{int(k)}/{n} ({lo:.2f}-{hi:.2f})"


def make_summary(tag):
    raw, out_path = paths(tag)
    df = pd.read_csv(raw)
    s = df.iloc[0]
    print(f"Settings: {s['n_null']} null sets, {s['n_rounds']} resamples, null = {s['null']}; "
          f"{N_POINTS} points per dataset, k = 2..{K_MAX}\n")
    rows = []
    for sc, g in df.groupby("scenario", sort=False):
        n = len(g)
        k_true = g["k_true"].iloc[0]
        has_truth = pd.notna(k_true)
        passing = g["passing"].fillna("").apply(
            lambda t: [int(x) for x in str(t).split(";") if x])
        r = {"scenario": sc, "datasets": n, "true k": int(k_true) if has_truth else "none",
             "single indices claim clusters": frac(n, n),     # always, by construction
             "ClusTrust claims clusters": frac((g["verdict"] != "No evidence of clusters").sum(), n),
             "ClusTrust says clear": frac((g["verdict"] == "Clear structure").sum(), n)}
        if has_truth:
            for name, col in (("silhouette", "sil_k"), ("calinski_harabasz", "ch_k"),
                              ("davies_bouldin", "db_k"), ("majority vote", "vote_k")):
                r[f"{name}: correct k"] = frac((g[col] == k_true).sum(), n)
            r["ClusTrust best k correct"] = frac((g["best_k"] == k_true).sum(), n)
            r["true k among passing k"] = frac(sum(k_true in p for p in passing), n)
            r["mean number of passing k"] = round(float(np.mean([len(p) for p in passing])), 1)
        r["median seconds per dataset"] = float(g["seconds"].median())
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    print(out.set_index("scenario").T.to_string())
    print(f"\nSaved {out_path}. Counts are hits/datasets with a 95% Wilson interval.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--n", type=int, default=10, help="datasets per scenario")
    ap.add_argument("--seed-start", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--n-null", type=int, default=20)
    ap.add_argument("--n-rounds", type=int, default=20)
    ap.add_argument("--null", default="gaussian", choices=["gaussian", "pca_uniform", "both"])
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    make_summary(args.tag) if args.summarize else run(args)