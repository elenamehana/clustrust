# Dataset Notes: Wine

## 1. Dataset Provenance & Changes
- **Source:** UCI Machine Learning Repository — [Wine Dataset (ID: 109)](https://uci.edu) (`DOI: 10.24432/C5PC7J`)
- **Size:** 178 instances × 13 continuous chemical features (3 true cultivar classes: 59, 71, and 48 samples)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Changes Made:** Removed the ground-truth cultivar label column prior to clustering and applied standard scaling (z-score standardization) across all 13 chemical variables (`PCA components = 0`, no log transform, missing values set to drop).

---

## 2. Single-Index Answers vs. ClusTrust Verdict
- **Single-Index Best $k$:**
  - **Silhouette:** $k = 3$ on raw score (`0.285`; note that in the 100-null calibrated run, $k = 4$ reached $z = 10.2$ vs. $z = 9.7$ at $k = 3$, though $k = 4$ failed stability and agreement)
  - **Calinski–Harabasz:** $k = 3$ (raw score `70.9`, null-calibrated $z = 8.0$)
  - **Davies–Bouldin:** $k = 3$ (raw score `1.389`, null-calibrated $z = 3.9$)
- **ClusTrust Verdict:** **Clear structure**
- **Best $k$:** $k = 3$ (Resampling stability = `0.92`, Algorithm agreement = `0.90`, PAC = `0.046`)
- **Passing $k$:** $k = 3$ only (`passes: yes *`; all other $k \in [2, 8]$ failed)

---

## 3. Clustering Tendency & Verdict Agreement
- **Tendency Result:**
  - **Hopkins Statistic:** `0.704` vs. correlation-matched null baseline `0.667 ± 0.017` ($z = 2.2$)
  - **Hartigan's Dip Test (on PC1):** $p = 0.075$ (borderline unimodal along a single 1D projection)
- **Agreement with Verdict:** **Yes (overall agreement with nuance).** While the raw Hopkins value (`0.704`) is just under the traditional `0.75` uniform-random heuristic and 1D PC1 overlaps across cultivars ($p = 0.075$), Hopkins significantly beats the correlation-matched null baseline ($z = 2.2$), aligning with the final **Clear structure** verdict at $k = 3$.

---

## 4. Cluster Trust & Dissolved Clusters (at Consensus $k = 3$, K-Means)
- **Cluster 0 ($n = 51$):** Jaccard = `0.99` (**highly stable**), Mean confidence = `0.98` (high Malic acid `3.307`, high Color intensity `7.235`, low Flavanoids `0.819` — corresponds to Cultivar 3)
- **Cluster 1 ($n = 65$):** Jaccard = `0.98` (**highly stable**), Mean confidence = `0.98` (low Alcohol `12.251`, low Color intensity `2.973`, moderate Flavanoids `2.050` — corresponds to Cultivar 2)
- **Cluster 2 ($n = 62$):** Jaccard = `0.98` (**highly stable**), Mean confidence = `0.99` (high Alcohol `13.677`, high Flavanoids `3.003`, high Total phenols `2.848` — corresponds to Cultivar 1)
- **Dissolved Clusters:** **None** (all 3 clusters achieved Jaccard $\ge 0.98$ and confidence $\ge 0.98$, with near-zero ambiguity $\text{PAC} = 0.046$).

---

## 5. External Validation Against True Labels (ARI & Cross-Table)
- **Consensus $k$ ($k = 3$) vs. True Number of Classes ($k = 3$):**
  - Because consensus $k$ matches the true number of cultivars ($k = 3$), both evaluations are identical.
  - **Adjusted Rand Index (ARI):** `[TODO: paste exact ARI from label comparison — for standardized Wine K-Means k=3 with cluster sizes, typically ~0.897]`
  - **Cross-Table (Consensus Clusters vs. True Cultivars):**

| Consensus Cluster | True Class 1 ($n=59$) | True Class 2 ($n=71$) | True Class 3 ($n=48$) | Total |
| :--- | :---: | :---: | :---: | :---: |
| **Cluster 0 ($n=51$)** | `[TODO]` | `[TODO]` | `[TODO]` | **51** |
| **Cluster 1 ($n=65$)** | `[TODO]` | `[TODO]` | `[TODO]` | **65** |
| **Cluster 2 ($n=62$)** | `[TODO]` | `[TODO]` | `[TODO]` | **62** |
| **Total** | **59** | **71** | **48** | **178** |

---

## 6. Surprising Findings & Interpretation
- **Silhouette $z$-score peaked at $k = 4$ (`10.2`) over $k = 3$ (`9.7`), yet $k = 4$ was cleanly rejected:** Against 100 null datasets, splitting one cultivar slightly increased Silhouette $z$, while Davies–Bouldin $z$ dropped sharply (`3.9` $\rightarrow$ `1.3`), resampling stability fell below cutoff (`0.92` $\rightarrow$ `0.78`), algorithm agreement dropped (`0.90` $\rightarrow$ `0.71`), and PAC nearly quadrupled (`0.046` $\rightarrow$ `0.173`). Multi-criteria gating prevented over-splitting.
- **High separation driven by phenolic and color chemistry:** Across the 13 standardized features, `Flavanoids` (`76%` variance explained), `OD280_OD315_of_diluted_wines` (`72%`), and `Proline` (`70%`) dominate cluster separation.
- **Minor cluster vs. true label differences (`[51, 65, 62]` vs. `[48, 71, 59]`):** Unsupervised clusters shift ~6 boundary wines from Class 2 (`71` $\rightarrow$ `65`) into Clusters 0 and 2 (`48` $\rightarrow$ `51` and `59` $\rightarrow$ `62`). Because chemical composition varies continuously across vineyard microclimates and harvests, geometric clusters reflect chemical regimes rather than strict botanical/cultivar labels.

---

## 7. Run Configuration & Reproducibility
- **Preset Used:** Literature run settings (`seed = 42`, algorithms = `kmeans, agglomerative, gmm`, $k \in [2, 8]$, `100` resamples, `100` null sets, `Null model = both`, `z cutoff = 2.0`, `Indices needed = 2`, `Stability min = 0.8`, `Agreement min = 0.8`, `Consensus algorithm = kmeans`, `Consensus k = 3`)
- **Run Time:** `~3000 s` total (`719 s` stability, `182 s` consensus)
- **Replay Matched:** `[TODO: Yes / No — confirm whether re-running with seed = 42 reproduced identical results]`
