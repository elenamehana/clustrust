"""Clustering algorithms behind one common function."""
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture

SEED = 42  # one global seed used for every random step

ALGORITHMS = ("kmeans", "agglomerative", "gmm")


def get_labels(name: str, X: np.ndarray, k: int, seed: int = SEED) -> np.ndarray:
    """Run one algorithm with k clusters and return the group of each row."""
    if name == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
    if name == "agglomerative":
        return AgglomerativeClustering(n_clusters=k).fit_predict(X)
    if name == "gmm":
        return GaussianMixture(n_components=k, random_state=seed).fit(X).predict(X)
    raise ValueError(f"Unknown algorithm: {name}")