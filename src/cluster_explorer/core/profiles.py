"""Describe what each cluster looks like."""
import numpy as np
import pandas as pd


def cluster_profiles(df: pd.DataFrame, labels: np.ndarray) -> tuple[pd.DataFrame, pd.Series]:
    """Return (mean of each feature per cluster with sizes, feature separation scores).

    df must be the numeric table the labels were computed on (use numeric_frame).
    The separation score is eta-squared: the share of a feature's variance explained
    by cluster membership (0 = useless, 1 = perfectly separates the clusters).
    """
    labels = np.asarray(labels)
    means = df.groupby(labels).mean()
    means.insert(0, "size", df.groupby(labels).size())
    overall = df.mean()
    ss_total = ((df - overall) ** 2).sum().replace(0, np.nan)
    ss_between = sum(len(g) * (g.mean() - overall) ** 2 for _, g in df.groupby(labels))
    return means, (ss_between / ss_total).sort_values(ascending=False)