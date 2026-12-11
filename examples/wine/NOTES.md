# Dataset Notes: Wine

## 1. Dataset Provenance & Changes
- **Source:** UCI Machine Learning Repository — [Wine Dataset (ID: 109)](https://uci.edu) (`DOI: 10.24432/C5PC7J`)
- **Size:** 178 instances × 13 continuous chemical features (3 true cultivar classes: Class 1 = 59, Class 2 = 71, Class 3 = 48)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Changes Made:** Removed the ground-truth cultivar label column prior to clustering and applied standard scaling (z-score standardization) across all 13 chemical variables (`PCA components = 0`, no log transform, missing values set to drop).

---

## 2. Single-Index Answers vs. ClusTrust Verdict
- **Single-Index Best $k$:**
  - **Silhouette:** $k = 3$ on raw score (`0.285`; in the 100-null calibrated run, $k = 4$ reached $z = 10.2$ vs. $z = 9.7$ at $k = 3$, though $k = 4$ failed stability and agreement)
  - **Calinski–Harabasz:** $k = 3$ (raw score `70.9`, null-calibrated $z = 8.0$)
  - **Davies–Bouldin:** $k = 3$ (raw score `1.389`, null-calibrated $z = 3.9$)
- **ClusTrust Verdict:** **Clear structure**
- **Preferred $k$:** $k = 3$ (Resampling stability = `0.92`, Algorithm agreement = `0.90`, PAC = `0.046`)
- **Passing $k$:** $k = 3$ only (`passes: yes *`; all other $k \in [2, 8]$ failed)

---

## 3. Clustering Tendency & Verdict Agreement
- **Tendency Result:**
  - **Hopkins Statistic:** `0.704` vs. correlation-matched null baseline `0.667 ± 0.017` ($z = 2.2$)
  - **Hartigan's Dip Test (on PC1):** $p = 0.075$ (borderline unimodal along a single 1D projection)
- **Agreement with Verdict:** **Yes (overall agreement with nuance).** While the raw Hopkins value (`0.704`) is slightly below the traditional `0.75` uniform-random heuristic and 1D PC1 overlaps across cultivars ($p = 0.075$), Hopkins significantly beats the correlation-matched null baseline ($z = 2.2$), aligning with the final **Clear structure** verdict at $k = 3$.

---

## 4. Cluster Trust & Dissolved Clusters (at Consensus $k = 3$, K-Means)
- **Cluster 0 ($n = 51$):** Jaccard = `0.99` (**highly stable**), Mean confidence = `0.98` (corresponds to True Class 3: 48/48 Class 3 samples + 3 boundary Class 2 samples)
- **Cluster 1 ($n = 65$):** Jaccard = `0.98` (**highly stable**), Mean confidence = `0.98` (corresponds to True Class 2: 65/71 pure Class 2 samples)
- **Cluster 2 ($n = 62$):** Jaccard = `0.98` (**highly stable**), Mean confidence = `0.99` (corresponds to True Class 1: 59/59 Class 1 samples + 3 boundary Class 2 samples)
- **Dissolved Clusters:** **None** (all 3 clusters achieved Jaccard $\ge 0.98$ and confidence $\ge 0.98$, with near-zero ambiguity $\text{PAC} = 0.046$).

---

## 5. External Validation Against True Labels (ARI & Cross-Table)
- **Consensus $k$ ($k = 3$) vs. True Number of Classes ($k = 3$):**
  - Because consensus $k$ equals the true number of cultivars ($k = 3$), both evaluations are identical.
  - **Adjusted Rand Index (ARI):** `0.897` (**NMI:** `0.876`)
  - **Mean Point Confidence per True Class:** Class 1 = `0.992`, Class 2 = `0.970`, Class 3 = `0.992`
  - **Cross-Table (Found Consensus Clusters vs. True Cultivars):**

| True Class \ Found Cluster | Cluster 0 ($n=51$) | Cluster 1 ($n=65$) | Cluster 2 ($n=62$) | Total |
| :--- | :---: | :---: | :---: | :---: |
| **True Class 1** | 0 | 0 | **59** | **59** |
| **True Class 2** | 3 | **65** | 3 | **71** |
| **True Class 3** | **48** | 0 | 0 | **48** |
| **Total** | **51** | **65** | **62** | **178** |

---

## 6. Surprising Findings & Interpretation
- **Silhouette $z$-score peaked at $k = 4$ (`10.2`) over $k = 3$ (`9.7`), yet $k = 4$ was cleanly rejected:** Against 100 null datasets, splitting one cultivar slightly increased Silhouette $z$, while Davies–Bouldin $z$ dropped sharply (`3.9` $\rightarrow$ `1.3`), resampling stability fell below cutoff (`0.92` $\rightarrow$ `0.78`), algorithm agreement dropped (`0.90` $\rightarrow$ `0.71`), and PAC nearly quadrupled (`0.046` $\rightarrow$ `0.173`). Multi-criteria gating prevented over-splitting.
- **100% recall on True Classes 1 and 3, with only 6/178 boundary wines shifted from Class 2:** Every single wine from Class 1 (`59/59`) and Class 3 (`48/48`) landed cleanly in its own cluster (`confidence = 0.992`), while 6 wines from Class 2 (which has a lower mean confidence of `0.970`) split evenly between Cluster 0 (`3`) and Cluster 2 (`3`). Because chemical composition varies continuously across vineyard microclimates and harvests, unsupervised geometric clusters naturally assign intermediate Class 2 wines to adjacent chemical regimes.

---

## 7. Run Configuration & Reproducibility
- **Preset Used:** Literature run settings (`seed = 42`, algorithms = `kmeans, agglomerative, gmm`, $k \in [2, 8]$, `100` resamples, `100` null sets, `Null model = both`, `z cutoff = 2.0`, `Indices needed = 2`, `Stability min = 0.8`, `Agreement min = 0.8`, `Consensus algorithm = kmeans`, `Consensus k = 3`)
- **Run Time:** `~3000 s` total (`719 s` stability, `182 s` consensus)
- **Replay Matched:** Yes — verified via `python replay.py` against the saved GUI run (`evidence_profile_gui.csv`), reproducing identical verdicts, metrics, and cluster outputs with `seed = 42`.
