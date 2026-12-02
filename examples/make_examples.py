"""Download the case-study data from the UCI repository and prepare it.
Run from the project root:  python examples/make_examples.py      (needs: pip install ucimlrepo)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo


def save(name, X, y=None):
    folder = Path("examples") / name
    folder.mkdir(parents=True, exist_ok=True)
    X.to_csv(folder / f"{name}.csv", index=False)
    if y is not None:
        pd.Series(np.asarray(y).ravel(), name="reference").to_csv(
            folder / f"{name}_labels.csv", index=False)
    print("wrote", folder, X.shape)


# 1. Wine (UCI id 109): three cultivars
w = fetch_ucirepo(id=109).data
wine = w.features.copy()
save("wine", wine, w.targets.iloc[:, 0])

# 2. Wholesale customers (UCI id 292); Channel is kept only as an optional reference
c = fetch_ucirepo(id=292).data.original
print("wholesale columns:", c.columns.tolist())
save("wholesale", c.drop(columns=["Channel", "Region"]), c["Channel"])

# 3. Structureless control: every Wine column shuffled independently
rng = np.random.default_rng(7)
shuffled = wine.apply(lambda col: pd.Series(rng.permutation(col.to_numpy()), index=col.index))
save("wine_shuffled", shuffled)

