# ClusTrust

A desktop tool and Python library that answers two questions about clustering:
**how many clusters are in my data, and can I trust them?**
It runs several algorithms, scores them with validity indices, tests stability by
resampling, and compares everything against structureless data, so the honest
answer can be "no evidence of clusters".

![No clusters found](paper/figures/verdict_noise.png)
![Ambiguous structure](paper/figures/verdict_blobs.png)

## Install

Requires Python 3.10 or later.

```
git clone https://github.com/elenamehana/clustrust.git
cd clustrust
pip install -e ".[full]"
```

## Start the graphical interface

```
python -m clustrust
```

Click **Load CSV**, choose the algorithms and the range of k, then run the
analyses. **Run calibrated analysis** gives the verdict.

## Quick start from Python

```python
from clustrust.io.loaders import load_csv, prepare
from clustrust.core.evidence import evidence_profile, decide

df = load_csv("examples/overlap_blobs/overlap_blobs.csv")
X, columns = prepare(df)
prof, cal = evidence_profile(X, k_range=range(2, 7), n_null=20)
print(prof.round(3))
print(decide(prof))
```

## Reproducibility

One global random seed is used for every random step. **Export session** saves
the settings, package versions, results and a `replay.py` script that repeats
the analysis. See `examples/` for two worked examples.

## Limitations

Numeric data only; three algorithms (k-means, agglomerative, Gaussian mixture);
the verdict thresholds are adjustable defaults, not validated constants.

## Tests

```
pip install -e ".[full,dev]"
pytest
```

## License and citation

MIT License. If you use this software, please cite it (see `CITATION.cff`).