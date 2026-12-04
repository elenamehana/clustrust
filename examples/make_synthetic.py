"""Create the synthetic example data: two structureless controls and overlapping blobs.
Run from the project root:  python examples/make_synthetic.py

Writes, for each dataset, examples/<name>/<name>.csv; overlap_blobs also gets
overlap_blobs_labels.csv with the true generating group of every row (a "reference"
column, like the labels of the case studies). Use the labels only after the analysis.

  noise          500 points, 2 variables, standard Gaussian, no groups (true k: none)
  noise_uniform  500 points, 3 variables, uniform in a cube, no groups (true k: none)
  overlap_blobs  500 points, 2 variables, 4 true groups, cluster_std = 2.5 (true k = 4)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

N = 500


def save(name, X, columns, y=None):
    folder = Path("examples") / name
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(X, columns=columns).to_csv(folder / f"{name}.csv", index=False)
    if y is not None:
        pd.Series(np.asarray(y).ravel(), name="reference").to_csv(
            folder / f"{name}_labels.csv", index=False)
    print("wrote", folder, X.shape)


# 1. Structureless Gaussian noise: one cloud, no groups
save("noise", np.random.default_rng(0).normal(size=(N, 2)), ["x1", "x2"])

# 2. Structureless uniform noise: a cube, no groups, and not Gaussian
#    (this is the case where a Gaussian null alone is fooled)
save("noise_uniform", np.random.default_rng(1).uniform(size=(N, 3)), ["x1", "x2", "x3"])

# 3. Overlapping blobs: four true groups that overlap, so indices disagree on k
X, y = make_blobs(n_samples=N, centers=4, n_features=2, cluster_std=2.5, random_state=42)
save("overlap_blobs", X, ["x1", "x2"], y)
