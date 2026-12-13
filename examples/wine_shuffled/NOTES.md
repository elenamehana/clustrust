# Dataset Notes: Wine Shuffled (Structureless Control)

## 1. Dataset Provenance & Changes
- **Source:** Derived from UCI Machine Learning Repository — [Wine Dataset (ID: 109)](https://uci.edu) (`DOI: 10.24432/C5PC7J`)
- **Size:** 178 instances × 13 continuous chemical features (unlabeled structureless control)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Changes Made:** Removed the cultivar label column and independently permuted every feature column using NumPy's `default_rng(7)` (`rng.permutation(col.to_numpy())`), preserving each feature's marginal distribution while destroying all inter-feature correlations and row-level class structure. Standard scaling (z-score standardization) was applied across all 13 variables (`PCA components = 0`, no log transform, missing values set to drop).

---

## 2. Single-Index Answers vs. ClusTrust Verdict
- **Single-Index Best $k$ (raw scores):**
  - **Silhouette:** $k = 6$ (`0.074`, meaning: `none`, null-calibrated $z = -1.3$; best null-calibrated $z = -0.6$ at $k = 8$)
  - **Calinski–Harabasz:** $k = 2$ (`14.8`, null-calibrated $z = -2.8$; best null-calibrated $z = -2.2$ at $k = 8$)
  - **Davies–Bouldin:** $k = 7$ (`2.305`, null-calibrated $z = -0.2$; tied for best null-calibrated $z = -0.2$ with $k = 6$)
- **ClusTrust Verdict:** **No evidence of clusters** (*"No index beats the null data ($z > 2.0$) at any $k$."*)
- **Preferred $k$:** **None** (no valid structure at any $k \in [2, 8]$; at $k = 3$: Resampling stability = `0.20`, Algorithm agreement = `0.11`, PAC = `0.823`)
- **Passing $k$:** **None** (`passes: no` for every $k \in [2, 8]$)

---

## 3. Clustering Tendency & Verdict Agreement
- **Tendency Result:**
  - **Hopkins Statistic:** `0.603` vs. structureless null baseline `0.606 ± 0.015` ($z = -0.2$)
  - **Hartigan's Dip Test (on PC1):** $p = 0.609$ (strongly unimodal; PCA scatter shows an isotropic, featureless cloud)
- **Agreement with Verdict:** **Yes (complete agreement).** Both the Hopkins statistic ($z = -0.2$ relative to its null baseline) and Hartigan's Dip Test ($p = 0.609$) confirm the absence of clustering tendency, directly matching ClusTrust's **"No evidence of clusters"** verdict.

---

## 4. Cluster Trust & Dissolved Clusters (Forced Consensus at $k = 3$, K-Means)
- *Note: Because evidence analysis found no clusters, forcing $k = 3$ partitions random noise rather than real groups.*
- **Cluster 0 ($n = 106$):** Jaccard = `0.53` (**unstable**), Mean confidence = `0.46`
- **Cluster 1 ($n = 32$):** Jaccard = `0.34` (**dissolved**), Mean confidence = `0.59`
- **Cluster 2 ($n = 40$):** Jaccard = `0.49` (**dissolved**), Mean confidence = `0.62`
- **Dissolved Clusters:** **Clusters 1 and 2** (`[1, 2]`), with Cluster 0 also rated **unstable** (`0.53`). All three groups fail trust thresholds, and PAC is `0.823` (extreme assignment ambiguity).

---

## 5. External Validation Against True Labels (ARI & Cross-Table)
- **ARI & Cross-Table:** **N/A — Unlabeled structureless control.** Because every feature column was independently permuted, row-level correspondence with the original Wine cultivars no longer exists, and no ground-truth labels apply. ClusTrust's rejection of all $k \in [2, 8]$ (`No evidence of clusters`) is the expected ground-truth outcome.

---

## 6. Surprising Findings & Interpretation
- **Negative null-calibrated $z$-scores ($z = -3.2$ to $-0.2$):** The shuffled dataset scores *worse* than ClusTrust's parametric null baseline across all $k$. Because independent column permutation preserves heavy tails and skewness in the original Wine marginals without any covariance structure, random partitions score lower than Gaussian/uniform reference nulls.
- **Uncalibrated single-index metrics still pick "winners" ($k = 6, 2, 7$) despite pure noise:** Without null calibration or stability gating, raw Silhouette (`0.074` at $k=6$), Calinski–Harabasz (`14.8` at $k=2$), and Davies–Bouldin (`2.305` at $k=7$) all nominate arbitrary $k$ values that disagree with each other. ClusTrust's null-calibrated z-scores, low stability (`0.20–0.26`), and low agreement (`0.11–0.43`) successfully prevent false-positive cluster discovery.

---

## 7. Run Configuration & Reproducibility
- **Preset Used:** Literature run settings (`seed = 42`, algorithms = `kmeans, agglomerative, gmm`, $k \in [2, 8]$, `100` resamples, `100` null sets, `Null model = both`, `z cutoff = 2.0`, `Indices needed = 2`, `Stability min = 0.8`, `Agreement min = 0.8`, `Consensus algorithm = kmeans`, `Consensus k = 3`)
- **Run Time:** `~3000 s` total (`8 s` indices, `868 s` stability)
- **Replay Matched:** Yes — verified via `python replay.py` against the saved GUI run (`evidence_profile_gui.csv`), reproducing identical verdicts, metrics, and cluster outputs with `seed = 42`.
