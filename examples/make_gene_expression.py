"""Prepare the gene expression data from the manually downloaded UCI archive.
Run from the project root:  python examples/make_gene_expression.py
Expects: examples/gene_expression/raw/TCGA-PANCAN-HiSeq-801x20531.tar.gz
"""
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

folder = Path("examples/gene_expression")
raw = folder / "raw"
archive = raw / "TCGA-PANCAN-HiSeq-801x20531.tar.gz"
if not archive.exists():
    raise SystemExit(f"Put the downloaded archive at {archive}")

with tarfile.open(archive) as t:
    t.extractall(raw)

data_csv = next(raw.rglob("data.csv"), None)
labels_csv = next(raw.rglob("labels.csv"), None)
if data_csv is None or labels_csv is None:
    raise SystemExit("data.csv or labels.csv not found; files are: "
                     + ", ".join(str(p) for p in raw.rglob("*")))

X = pd.read_csv(data_csv)
if X.iloc[:, 0].dtype == object:          # first column holds sample ids
    X = X.iloc[:, 1:]
X = X.astype(float)
y = pd.read_csv(labels_csv).iloc[:, -1]
print("shape:", X.shape, "| classes:", y.value_counts().to_dict())
assert len(X) == len(y), "data and labels differ in length"

print("largest value:", X.to_numpy().max())
if X.to_numpy().max() > 100:               # looks like counts: log-transform
    X = np.log1p(X)
    print("applied log1p")

top = X.var().sort_values(ascending=False).index[:500]    # 500 most variable genes (our choice)
X[top].to_csv(folder / "gene_expression.csv", index=False)
y.rename("reference").to_csv(folder / "gene_expression_labels.csv", index=False)
print("wrote", folder / "gene_expression.csv", X[top].shape)