# Changelog

All notable changes to `clustrust` will be documented in this file.

## [0.1.2] - 2026-12-16
### Changed
- Regenerated case-study sessions and sensitivity benchmark outputs under the updated z-score selection rule (`k_rule = "z"`).

## [0.1.1] - 2026-12-12
### Changed
- Changed the preferred-k selection rule from lowest PAC to highest mean calibrated z-score (controlled via the `k_rule` parameter).
- Recomputed verdicts and case-study summaries for `overlap_blobs` and `gene_expression` to reflect the updated rule.
- Added held-out 700-dataset simulation benchmark reports (`benchmarks/report_recomputed.csv`) and archived initial Gaussian-only pilot runs (`benchmarks/archive/`).

## [0.1.0] - 2026-12-04
### Added
- **Core library:** K-means, agglomerative clustering, and Gaussian mixture models; silhouette, Calinski-Harabasz, and Davies-Bouldin indices.
- **Stability & consensus:** Resampling stability, consensus clustering, PAC, per-point confidence, per-cluster Jaccard stability, and cross-algorithm agreement.
- **Null calibration:** Calibration against structureless data (Gaussian, uniform over principal components, or both; the default requires beating both).
- **Evidence & verdicts:** Evidence profiles per *k* and overall verdicts (clear structure, weak or ambiguous structure, no evidence of clusters) with adjustable thresholds and documented parameter sources.
- **Tendency checks:** Hopkins statistic against null data and Hartigan's dip test on the first principal component.
- **GUI:** Tkinter interface featuring Indices, Stability, Consensus, Evidence, Evidence plots, Tendency, and Profiles tabs, alongside tooltips and background runs.
- **Session export:** Reproducible exports including `session.json` (settings, parameter sources, package versions, verdict), `replay.py`, and CSV result tables.
- **Case studies:** Example datasets in `examples/` (`wine`, `wholesale`, `gene_expression`, `wine_shuffled`, `noise`, `noise_uniform`, and `overlap_blobs`) with generation scripts.
- **Benchmarks:** Sanity benchmark on generated data and threshold sensitivity analysis.
