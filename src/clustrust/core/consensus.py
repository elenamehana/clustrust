"""Consensus clustering: combine many resampled clusterings into one."""
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from clustrust.core.algorithms import get_labels, SEED
from clustrust.core.defaults import value

def consensus(name: str, X: np.ndarray, k: int, n_rounds: int = 50,
              frac: float = value("subsample_fraction"), seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Return (consensus labels, co-association matrix).

    The matrix entry (i, j) is the fraction of resamples, among those that
    contained both rows, in which rows i and j were put in the same group.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    together = np.zeros((n, n))
    sampled = np.zeros((n, n))
    for _ in range(n_rounds):
        idx = rng.choice(n, size=int(frac * n), replace=False)
        labels = get_labels(name, X[idx], k, seed)
        same = (labels[:, None] == labels[None, :]).astype(float)
        together[np.ix_(idx, idx)] += same
        sampled[np.ix_(idx, idx)] += 1

    C = np.divide(together, sampled, out=np.zeros_like(together), where=sampled > 0)
    np.fill_diagonal(C, 1.0)

    Z = linkage(squareform(1.0 - C, checks=False), method="average")
    final = fcluster(Z, t=k, criterion="maxclust") - 1
    return final, C

def pac(C: np.ndarray, lo: float = 0.1, hi: float = 0.9) -> float:
    """Proportion of ambiguously clustered pairs: pairs whose co-association is
    strictly between lo and hi. Lower means clearer structure."""
    vals = C[np.triu_indices_from(C, k=1)]
    return float(np.mean((vals > lo) & (vals < hi)))


def point_confidence(C: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """For each point, its average co-association with the other members of its own
    consensus cluster (1 = always grouped with them). NaN for one-point clusters."""
    conf = np.full(len(labels), np.nan)
    for c in np.unique(labels):
        members = np.where(labels == c)[0]
        if len(members) < 2:
            continue
        sub = C[np.ix_(members, members)]
        conf[members] = (sub.sum(axis=1) - 1.0) / (len(members) - 1)  # drop the diagonal
    return conf