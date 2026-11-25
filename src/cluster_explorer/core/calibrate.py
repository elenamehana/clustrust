"""Judge every index against structureless null data."""
import numpy as np
import pandas as pd

from cluster_explorer.core.algorithms import ALGORITHMS, SEED
from cluster_explorer.core.runner import sweep
from cluster_explorer.core.null import gaussian_null

INDEX_COLS = ["silhouette", "calinski_harabasz", "davies_bouldin"]


def calibrated_sweep(X, algorithms=ALGORITHMS, k_range=range(2, 9),
                     n_null: int = 20, seed: int = SEED) -> pd.DataFrame:
    """Real scores plus a z-score for each index against the null datasets.

    A z-score above about 2 means the real data beats structureless data.
    Davies-Bouldin is flipped so that higher z is always better.
    """
    rng = np.random.default_rng(seed)
    real = sweep(X, algorithms, k_range, seed)
    nulls = pd.concat(
        [sweep(gaussian_null(X, rng), algorithms, k_range, seed) for _ in range(n_null)]
    )
    keys = ["algorithm", "k"]
    mean = nulls.groupby(keys)[INDEX_COLS].mean().add_suffix("_null_mean").reset_index()
    std = nulls.groupby(keys)[INDEX_COLS].std().add_suffix("_null_std").reset_index()
    out = real.merge(mean, on=keys).merge(std, on=keys)
    for c in INDEX_COLS:
        z = (out[c] - out[c + "_null_mean"]) / out[c + "_null_std"].replace(0, np.nan)
        out[c + "_z"] = -z if c == "davies_bouldin" else z
    return out


def verdict(cal: pd.DataFrame, threshold: float = 2.0) -> tuple[str, str]:
    """Return (verdict, reason) from the calibrated table."""
    zcols = [c + "_z" for c in INDEX_COLS]
    by_k = cal.groupby("k")[zcols].mean()          # average over algorithms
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