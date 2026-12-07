"""Judge every index against structureless null data."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from clustrust.core.algorithms import ALGORITHMS, SEED
from clustrust.core.runner import sweep
from clustrust.core.null import NULLS

INDEX_COLS = ["silhouette", "calinski_harabasz", "davies_bouldin"]


def _null_scores(X, null_name, child_seed, algorithms, k_range, seed):
    rng = np.random.default_rng(child_seed)
    return sweep(NULLS[null_name](X, rng), algorithms, k_range, seed)


def _z_table(real: pd.DataFrame, nulls: pd.DataFrame) -> pd.DataFrame:
    keys = ["algorithm", "k"]
    mean = nulls.groupby(keys)[INDEX_COLS].mean().add_suffix("_null_mean").reset_index()
    std = nulls.groupby(keys)[INDEX_COLS].std().add_suffix("_null_std").reset_index()
    out = real.merge(mean, on=keys).merge(std, on=keys)
    for c in INDEX_COLS:
        z = (out[c] - out[c + "_null_mean"]) / out[c + "_null_std"].replace(0, np.nan)
        out[c + "_z"] = -z if c == "davies_bouldin" else z   # flipped: higher is always better
    return out


def calibrated_sweep(X, algorithms=ALGORITHMS, k_range=range(2, 9), n_null: int = 20,
                     seed: int = SEED, null: str = "gaussian", n_jobs: int = 1) -> pd.DataFrame:
    """Real scores plus a z-score for each index against structureless null datasets.

    null: 'gaussian', 'pca_uniform' or 'both'. With 'both', each z-score is the smaller of the
    two, so a result must beat both nulls. (The *_null_mean and *_null_std columns then
    describe the first null only.) n_jobs > 1 runs the null datasets in parallel.
    """
    names = ["gaussian", "pca_uniform"] if null == "both" else [null]
    for n in names:
        if n not in NULLS:
            raise ValueError(f"Unknown null model: {n}")
    real = sweep(X, algorithms, k_range, seed)
    children = np.random.SeedSequence(seed).spawn(n_null)   # same results for any n_jobs
    out = None
    for name in names:
        runs = Parallel(n_jobs=n_jobs)(
            delayed(_null_scores)(X, name, c, algorithms, k_range, seed) for c in children)
        tab = _z_table(real, pd.concat(runs))
        if out is None:
            out = tab
        else:
            for c in INDEX_COLS:
                out[c + "_z"] = np.minimum(out[c + "_z"], tab[c + "_z"])
    return out


def verdict(cal: pd.DataFrame, threshold: float = 2.0) -> tuple[str, str]:
    """Indices-only verdict from the calibrated table (older version).
    It didn't use stability, PAC, or agreement. The current one is found in
    evidence.summarize and decide which is used in this software.
    """
    zcols = [c + "_z" for c in INDEX_COLS]
    by_k = cal.groupby("k")[zcols].mean()
    beating = by_k > threshold
    if not beating.to_numpy().any():
        return ("No evidence of clusters",
                f"No index beats the null data (z > {threshold}) at any k.")
    best = {c: int(by_k[c].idxmax()) for c in zcols if beating[c].any()}
    if len(set(best.values())) == 1:
        k = next(iter(best.values()))
        return ("Clear structure", f"All indices that beat the null agree on k = {k}.")
    return ("Weak or ambiguous structure",
            "Indices beat the null but disagree on k: "
            + ", ".join(f"{c[:-2]} -> {k}" for c, k in best.items()))
