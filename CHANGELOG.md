# Changelog

## 0.1.0 - [release date]
First public release.

- Core library: k-means, agglomerative clustering and Gaussian mixture; silhouette,
  Calinski-Harabasz and Davies-Bouldin indices.
- Resampling stability, consensus clustering, PAC, per-point confidence, per-cluster
  Jaccard stability and agreement between algorithms.
- Null calibration against structureless data (Gaussian, uniform over principal
  components, or both; the default requires beating both).
- Evidence profile per k and a verdict (clear structure, weak or ambiguous structure,
  no evidence of clusters) with adjustable thresholds and documented parameter sources.
- Tendency check (Hopkins statistic against null data, dip test on the first principal component).
- Tkinter interface with Indices, Stability, Consensus, Evidence, Evidence plots,
  Tendency and Profiles tabs, tooltips, and background runs.
- Session export: `session.json` (settings, parameter sources, package versions, verdict),
  `replay.py` and CSV result tables.
- Case studies in `examples/`: wine, wholesale customers, gene expression, shuffled wine,
  Gaussian noise, uniform noise and overlapping blobs, with scripts to re-create the data.
- Benchmarks: sanity benchmark on generated data and threshold sensitivity analysis.