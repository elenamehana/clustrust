"""Do different algorithms find the same groups?"""
from itertools import combinations
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from cluster_explorer.core.algorithms import get_labels, ALGORITHMS, SEED


def agreement(X, k: int, algorithms=ALGORITHMS, seed: int = SEED) -> pd.DataFrame:
    """Adjusted Rand index between every pair of algorithms at a given k.
    Near 1 = same groups. Low = the groups depend on the method."""
    algos = list(algorithms)
    labels = {a: get_labels(a, X, k, seed) for a in algos}
    M = pd.DataFrame(1.0, index=algos, columns=algos)
    for a, b in combinations(algos, 2):
        M.loc[a, b] = M.loc[b, a] = adjusted_rand_score(labels[a], labels[b])
    return M