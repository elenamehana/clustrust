"""Null reference data: same mean and correlations as the real data, but no clusters."""
import numpy as np


def gaussian_null(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One structureless dataset: a single Gaussian with the data's mean and covariance."""
    mean = X.mean(axis=0)
    cov = np.atleast_2d(np.cov(X, rowvar=False))
    return rng.multivariate_normal(mean, cov, size=len(X))