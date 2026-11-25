"""Runs every algorithm for every k and collects the results in one table."""
import pandas as pd

from cluster_explorer.core.algorithms import get_labels, ALGORITHMS, SEED
from cluster_explorer.core.indices import score
from cluster_explorer.core.stability import stability


def sweep(X, algorithms=ALGORITHMS, k_range=range(2, 9), seed: int = SEED) -> pd.DataFrame:
    """Try every algorithm for every k and return one results table."""
    rows = []
    for name in algorithms:
        for k in k_range:
            labels = get_labels(name, X, k, seed)
            rows.append({"algorithm": name, "k": k, **score(X, labels)})
    return pd.DataFrame(rows)


def stability_sweep(X, algorithms=ALGORITHMS, k_range=range(2, 9),
                    n_rounds: int = 20, seed: int = SEED) -> pd.DataFrame:
    """Stability (mean and std of ARI over resamples) for every algorithm and k."""
    rows = []
    for name in algorithms:
        for k in k_range:
            mean, std = stability(name, X, k, n_rounds=n_rounds, seed=seed)
            rows.append({"algorithm": name, "k": k,
                         "stability_mean": mean, "stability_std": std})
    return pd.DataFrame(rows)