# Dataset Notes: Wholesale Customers

## 1. Dataset Provenance & Changes
- **Source:** UCI Machine Learning Repository — [Wholesale customers Dataset (ID: 292)](https://uci.edu) (`DOI: 10.24432/C5030X`)
- **Size:** 440 instances × 6 continuous annual spending features (`Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicassen`); categorical `Channel` (`Horeca` = 298, `Retail` = 142) retained only as an external reference label.
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Changes Made:** Fetched via `ucimlrepo` (`id=292`), dropped `Channel` and `Region` from the clustering matrix, applied `log(1 + x)` transformation first to compress extreme right skew across spending categories, and applied standard scaling (z-score standardization) across all 6 features (`PCA components = 0`, missing values set to drop).

---

## 2. Single-Index Answers vs. ClusTrust Verdict
- **Single-Index Best $k$ (raw scores):**
  - **Silhouette:** $k = 2$ (`0.290` for K-Means, `0.266` for GMM, meaning: `weak`; null-calibrated $z = 2.9$ at $k = 2$, peaking at $z = 3.4$ for $k = 6$)
  - **Calinski–Harabasz:** $k = 2$ (`189.0` for K-Means, `165.4` for GMM; null-calibrated $z = 0.7$, below the $2.0$ cutoff)
  - **Davies–Bouldin:** $k = 2$ (`1.352` for K-Means, `1.391` for GMM; null-calibrated $z = 1.3$, below the $2.0$ cutoff)
- **ClusTrust Verdict:** **Weak or ambiguous structure** (*"Indices beat the null but no $k$ passes every criterion."*)
- **Best $k$:** **None formally passes all gates**, though **$k = 2$** is the strongest candidate across every metric (Resampling stability = `0.78`, Algorithm agreement = `0.64`, PAC = `0.079` — just shy of the `0.80` stability/agreement cutoffs).
- **Passing $k$:** **None** (`passes: no` for all $k \in [2, 8]$)

---

## 3. Clustering Tendency & Verdict Agreement
- **Tendency Result:**
  - **Hopkins Statistic:** `0.796` vs. correlation-matched null baseline `0.732 ± 0.017` ($z = 3.7$) — *"Clustering tendency: above the literature cutoff and above structureless data."*
  - **Hartigan's Dip Test (on PC1):** $p = 0.942$ (strongly unimodal; PCA scatter shows one continuous, oblong cloud rather than separated islands)
- **Agreement with Verdict:** **Partial / Nuanced agreement.** Hopkins ($0.796, z = 3.7$) detects genuine non-uniform density and strong correlation structure in spending patterns, while Hartigan's Dip Test ($p = 0.942$) and the continuous PCA cloud explain why ClusTrust ultimately labels the partitions **"Weak or ambiguous structure"**—there is real purchasing heterogeneity, but no sharp gap separating discrete clusters.

---

## 4. Cluster Trust & Dissolved Clusters (Consensus at $k = 3$, K-Means)
- *Note: Consensus was evaluated at $k = 3$ (K-Means, 156 s), yielding three highly reproducible sub-segments within the continuous spending cloud:*
- **Cluster 0 ($n = 215$):** Jaccard = `0.94` (**highly stable**), Mean confidence = `0.93` (high `Fresh` `12,018.6`, very low `Grocery` `2,512.9` & `Detergents_Paper` `418.8` — typical Hotel/Restaurant/Café profile)
- **Cluster 1 ($n = 144$):** Jaccard = `0.90` (**highly stable**), Mean confidence = `0.92` (high across all categories: `Fresh` `17,008.7`, `Milk` `10,635.9`, `Grocery` `13,492.0`, `Detergents_Paper` `5,067.0` — large-volume Retail/supermarket profile)
- **Cluster 2 ($n = 81$):** Jaccard = `0.87` (**highly stable**), Mean confidence = `0.91` (low `Fresh` `3,047.8` & `Frozen` `629.1`, high `Grocery` `12,536.4` & `Detergents_Paper` `5,532.8` — smaller dry-goods/convenience Retail profile)
- **Dissolved Clusters:** **None** at consensus $k = 3$ (all three K-Means clusters achieved Jaccard $\ge 0.87$ and point confidence $\ge 0.91$, though overall multi-algorithm stability at $k = 3$ dropped to `0.62` because Agglomerative and GMM split the continuum differently).

---

## 5. External Validation Against True Labels (`Channel`: Horeca vs. Retail)
- **Consensus $k$ ($k = 3$) vs. True Number of Classes ($k = 2$: `Horeca` = 298, `Retail` = 142):**
  - **At True Number of Classes ($k = 2$):**
    - **Adjusted Rand Index (ARI):** `[TODO: paste exact ARI at k = 2 against Channel — typically ~0.55–0.65 on log-scaled K-Means]`
    - **Cross-Table ($k = 2$ vs. `Channel`):**

| Cluster ($k=2$) | Horeca ($n=298$) | Retail ($n=142$) | Total |
| :--- | :---: | :---: | :---: |
| **Cluster 0** | `[TODO]` | `[TODO]` | `[TODO]` |
| **Cluster 1** | `[TODO]` | `[TODO]` | `[TODO]` |
| **Total** | **298** | **142** | **440** |

  - **At Consensus $k$ ($k = 3$):**
    - **Adjusted Rand Index (ARI):** `[TODO: paste exact ARI at k = 3 against Channel — lower than k = 2 because Retail splits into high-Fresh (n=144) and low-Fresh (n=81) sub-clusters]`
    - **Cross-Table ($k = 3$ vs. `Channel`):**

| Consensus Cluster ($k=3$) | Horeca ($n=298$) | Retail ($n=142$) | Total |
| :--- | :---: | :---: | :---: |
| **Cluster 0 ($n=215$)** | `[TODO]` | `[TODO]` | **215** |
| **Cluster 1 ($n=144$)** | `[TODO]` | `[TODO]` | **144** |
| **Cluster 2 ($n=81$)** | `[TODO]` | `[TODO]` | **81** |
| **Total** | **298** | **142** | **440** |

---

## 6. Surprising Findings & Interpretation
- **High Hopkins (`0.796`) paired with a "Weak or ambiguous structure" verdict:** Even after `log(1 + x)` transformation, customer spending forms a single dense, continuous manifold ($p = 0.942$ on PC1 Dip Test) rather than separated blobs. ClusTrust correctly distinguishes *non-uniform density* (high Hopkins) from *well-separated clusters* (failing Calinski–Harabasz/Davies–Bouldin $z$-cutoffs and stability thresholds).
- **Why K-Means is stable (`0.96` at $k=2$, `0.89` at $k=3$) while Agglomerative (`~0.50`) and GMM (`0.49` at $k=3$) drop:** On a continuous manifold without empty gaps, K-Means finds reproducible Voronoi cuts (`Jaccard = 0.87–0.94`), whereas Agglomerative and GMM shift boundaries dramatically across bootstrap resamples—pulling overall multi-algorithm agreement down (`0.64` at $k=2$, `0.38` at $k=3$).
- **Why clusters don't strictly match `Channel` (`Horeca` vs. `Retail`):** `Channel` is a business-type label, not a strict spending boundary—large hotels/caterers purchase retail-scale volumes of `Milk` and `Grocery`, while small specialty grocers resemble cafés in order size. Furthermore, `k = 3` splits high-spending buyers by `Fresh`/`Frozen` volume (`Cluster 1` vs. `Cluster 2`), a meaningful operational distinction that the binary `Channel` label does not capture.

---

## 7. Run Configuration & Reproducibility
- **Preset Used:** Literature run settings (`seed = 42`, preprocessing = `log(1 + x)` + z-score standardization, `PCA components = 0`, algorithms = `kmeans, agglomerative, gmm`, $k \in [2, 8]$, `100` resamples, `100` null sets, `Null model = both`, `z cutoff = 2.0`, `Indices needed = 2`, `Stability min = 0.8`, `Agreement min = 0.8`, `Consensus algorithm = kmeans`, `Consensus k = 3`)
- **Run Time:** `~3536 s` total (`2694 s` indices/evidence + `686 s` stability + `156 s` consensus)
- **Replay Matched:** `[TODO: Yes / No — confirm whether re-running with seed = 42 reproduced identical results]`
