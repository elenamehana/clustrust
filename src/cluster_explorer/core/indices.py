"""Validity indices: scores that judge how good a clustering is."""
import numpy as np
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)


def score(X: np.ndarray, labels: np.ndarray) -> dict:
    """Three quality scores for one clustering."""
    return {
        "silhouette": float(silhouette_score(X, labels)),                # higher is better
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),  # higher is better
        "davies_bouldin": float(davies_bouldin_score(X, labels)),        # lower is better
    }