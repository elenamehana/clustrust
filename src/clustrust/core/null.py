"""Null reference data: same mean and correlations as the real data, but no clusters."""
import numpy as np


def gaussian_null(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One structureless dataset: a single Gaussian with the data's mean and covariance."""
    mean = X.mean(axis=0)
    cov = np.atleast_2d(np.cov(X, rowvar=False))
    return rng.multivariate_normal(mean, cov, size=len(X))


def uniform_pca_null(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uniform data in the box around X after rotating it onto its principal axes
    (the gap statistic's reference data, Tibshirani et al. 2001)."""
    mean = X.mean(axis=0)
    Xc = X - mean
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    R = Xc @ Vt.T
    U = rng.uniform(R.min(axis=0), R.max(axis=0), size=R.shape)
    return U @ Vt + mean


NULLS = {"gaussian": gaussian_null, "pca_uniform": uniform_pca_null}