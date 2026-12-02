"""Time the parts of an evidence run.
Usage: python benchmarks/time_parts.py examples/noise/noise.csv [jobs]
"""
import sys
import time

from clustrust.core.agreement import agreement
from clustrust.core.algorithms import ALGORITHMS
from clustrust.core.calibrate import calibrated_sweep
from clustrust.core.consensus import consensus
from clustrust.core.runner import stability_sweep, sweep
from clustrust.io.loaders import load_csv, prepare


def timed(label, f):
    t = time.time()
    f()
    dt = time.time() - t
    print(f"{label:<42}{dt:8.1f} s")
    return dt


if __name__ == "__main__":
    path = sys.argv[1]
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    X, _ = prepare(load_csv(path), pca=int(sys.argv[3]) if len(sys.argv) > 3 else None)
    ks = range(2, 9)
    print(f"{len(X)} rows, {X.shape[1]} columns, k = 2..8, {len(ALGORITHMS)} algorithms\n")
    t_real = timed("one sweep on the real data", lambda: sweep(X, ALGORITHMS, ks, 42))
    t_n5 = timed("real sweep + 5 null datasets (1 job)",
                 lambda: calibrated_sweep(X, ALGORITHMS, ks, n_null=5, null="gaussian", n_jobs=1))
    per_null = (t_n5 - t_real) / 5
    per_null_par = per_null
    if jobs > 1:
        t_nj = timed(f"real sweep + 5 null datasets ({jobs} jobs)",
                     lambda: calibrated_sweep(X, ALGORITHMS, ks, n_null=5, null="gaussian", n_jobs=jobs))
        per_null_par = (t_nj - t_real) / 5
    t_stab = timed("stability, 5 resamples", lambda: stability_sweep(X, ALGORITHMS, ks, n_rounds=5))
    t_cons = timed("consensus, 5 resamples, 7 values of k",
                   lambda: [consensus("kmeans", X, k, n_rounds=5) for k in ks])
    t_agr = timed("agreement, 7 values of k", lambda: [agreement(X, k, ALGORITHMS) for k in ks])

    print("\nEstimated total for an evidence run (seconds):")
    for name, n_null, n_rounds, n_nulls_models in (("quick (20 null, 20 resamples)", 20, 20, 1),
                                                   ("literature (100 null, 100 resamples, both)", 100, 100, 2)):
        est = t_real + n_nulls_models * n_null * per_null + (n_rounds / 5) * (t_stab + t_cons) + t_agr
        line = f"  {name:<46}{est:9.0f} s ({est / 60:.0f} min)"
        if jobs > 1:
            est_j = t_real + n_nulls_models * n_null * per_null_par + (n_rounds / 5) * (t_stab + t_cons) + t_agr
            line += f" | null part with {jobs} jobs: {est_j / 60:.0f} min"
        print(line)