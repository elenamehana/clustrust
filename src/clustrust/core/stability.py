"""Stability: do the groups stay the same when the data changes a little?"""
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from clustrust.core.algorithms import get_labels, SEED
from clustrust.core.defaults import value

def stability(name: str, X: np.ndarray, k: int, n_rounds: int = 20,
              frac: float = value("subsample_fraction"), seed: int = SEED) -> tuple[float, float]:
    """Average agreement (ARI) between the full clustering and subsample clusterings.

    Returns (mean, standard deviation). Close to 1 means very stable.
    """
    rng = np.random.default_rng(seed)
    reference = get_labels(name, X, k, seed)
    scores = []
    for _ in range(n_rounds):
        idx = rng.choice(len(X), size=int(frac * len(X)), replace=False)
        sub_labels = get_labels(name, X[idx], k, seed)
        scores.append(adjusted_rand_score(reference[idx], sub_labels))
    return float(np.mean(scores)), float(np.std(scores))

def cluster_jaccard(name: str, X: np.ndarray, k: int, n_rounds: int = 50,
                    frac: float = value("subsample_fraction"), seed: int = SEED,
                    threshold: float = 0.5, reference = None) -> pd.DataFrame:
    """Cluster-wise stability. For each cluster of the full-data solution, the best-matching
    Jaccard similarity in each resample, averaged. At or below threshold = 'dissolved'."""
    rng = np.random.default_rng(seed)
    ref = get_labels(name, X, k, seed) if reference is None else np.asarray(reference)
    ids = np.unique(ref)
    totals = np.zeros(len(ids))
    for _ in range(n_rounds):
        idx = rng.choice(len(X), size=int(frac * len(X)), replace=False)
        sub = get_labels(name, X[idx], k, seed)
        ref_sub = ref[idx]
        for a, c in enumerate(ids):
            A = ref_sub == c
            best = 0.0
            for s in np.unique(sub):
                B = sub == s
                union = np.logical_or(A, B).sum()
                if union:
                    best = max(best, np.logical_and(A, B).sum() / union)
            totals[a] += best
    mean = totals / n_rounds
    return pd.DataFrame({"cluster": ids,
                         "size": [int((ref == c).sum()) for c in ids],
                         "mean_jaccard": mean,
                         "dissolved": mean <= threshold})

def jaccard_band(x: float) -> str:
    """Hennig-style reading of a cluster's mean Jaccard stability."""
    if x <= value("jaccard_dissolved"):
        return "dissolved"
    if x < value("jaccard_unstable"):
        return "unstable"
    if x < value("jaccard_stable"):
        return "pattern only"
    if x < value("jaccard_highly_stable"):
        return "stable"
    return "highly stable"