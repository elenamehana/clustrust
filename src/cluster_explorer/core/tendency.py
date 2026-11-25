"""Does the data have group structure at all, before any clustering?"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from cluster_explorer.core.algorithms import SEED
from cluster_explorer.core.null import gaussian_null


def hopkins(X: np.ndarray, rng: np.random.Generator, m: int | None = None) -> float:
    """Hopkins statistic: about 0.5 for evenly spread data, towards 1 for clustered data."""
    n, d = X.shape
    m = m or max(10, min(int(0.1 * n), n - 1))
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    U = rng.uniform(X.min(axis=0), X.max(axis=0), size=(m, d))
    u = nn.kneighbors(U, n_neighbors=1)[0].sum()
    idx = rng.choice(n, size=m, replace=False)
    w = nn.kneighbors(X[idx], n_neighbors=2)[0][:, 1].sum()  # skip the point itself
    return float(u / (u + w))


def tendency_check(X: np.ndarray, n_null: int = 20, seed: int = SEED) -> dict:
    """Hopkins on the real data versus structureless Gaussian null data, plus the dip test."""
    rng = np.random.default_rng(seed)
    real = hopkins(X, rng)
    nulls = np.array([hopkins(gaussian_null(X, rng), rng) for _ in range(n_null)])
    z = (real - nulls.mean()) / (nulls.std() or np.nan)
    out = {"hopkins": real, "null_mean": float(nulls.mean()),
           "null_std": float(nulls.std()), "hopkins_z": float(z),
           "dip": None, "dip_p": None}
    try:
        from diptest import diptest
        pc1 = PCA(n_components=1).fit_transform(X).ravel()
        out["dip"], out["dip_p"] = (float(v) for v in diptest(pc1))
    except ImportError:
        pass  # dip test is optional
    return out

'''
Hopkins on Gaussian data is not exactly 0.5, 
because the statistic assumes uniform data. 
That is why the result is compared with the null 
instead of with 0.5. The dip test is only applied 
to the first principal component, so it can miss 
structure that isn't visible along that direction.
'''