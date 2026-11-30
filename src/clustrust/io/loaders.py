"""Load a CSV file and prepare it for clustering."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler

SCALERS = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler}


def load_csv(path: str) -> pd.DataFrame:
    """Read a CSV file into a table."""
    return pd.read_csv(path)


def numeric_frame(df: pd.DataFrame, missing: str = "drop", columns=None) -> pd.DataFrame:
    """Numeric columns only, with missing values dropped or filled with the median.

    The rows of this table line up one-to-one with the rows of the array from prepare().
    """
    num = df.select_dtypes(include="number")
    if columns is not None:
        num = num[list(columns)]
    if num.shape[1] == 0:
        raise ValueError("The file has no numeric columns to cluster.")
    if missing == "drop":
        return num.dropna()
    if missing == "median":
        return num.fillna(num.median())
    raise ValueError(f"Unknown missing-value option: {missing}")


def prepare(df: pd.DataFrame, scale="standard", missing: str = "drop",
            pca=None, columns=None, log1p=False) -> tuple[np.ndarray, list[str]]:
    """Return (data array, column names) ready for clustering.

    scale: "standard", "robust", "minmax", "none" (True/False also accepted).
    pca:   None, a number of components (int) or a variance fraction (float < 1).
    """
    if scale is True:
        scale = "standard"
    if scale is False:
        scale = "none"
    num = numeric_frame(df, missing, columns)
    X = num.to_numpy(dtype=float)
    names = list(num.columns)
    if log1p:
        if (X < 0).any():
            raise ValueError("log1p needs non-negative values; this file has negative numbers.")
        X = np.log1p(X)
    if scale != "none":
        if scale not in SCALERS:
            raise ValueError(f"Unknown scaler: {scale}")
        X = SCALERS[scale]().fit_transform(X)
    if pca is not None:
        X = PCA(n_components=pca, random_state=42).fit_transform(X)
        names = [f"PC{i + 1}" for i in range(X.shape[1])]
    return X, names