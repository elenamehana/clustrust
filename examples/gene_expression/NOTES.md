# Dataset Notes: Gene Expression Cancer RNA-Seq (TCGA Pan-Cancer)

## 1. Dataset Provenance & Changes
- **Source:** UCI Machine Learning Repository — [gene expression cancer RNA-Seq Dataset (ID: 401)](https://uci.edu) (`DOI: 10.24432/C5R88H`)
- **Size:** 801 instances × 500 most variable genes (filtered from 20,531 original RNA-Seq gene expression features; 5 true cancer classes: `BRCA` = 300, `KIRC` = 146, `COAD` = 78, `LUAD` = 141, `PRAD` = 136)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Changes Made:** Prepared via `examples/make_gene_expression.py` from `TCGA-PANCAN-HiSeq-801x20531.tar.gz`: removed sample IDs, checked max value (`<= 100`, so `log1p` was skipped), and retained the top `500` highest-variance genes (`gene_expression.csv`), storing true tumor labels separately (`gene_expression_labels.csv`). In ClusTrust, applied standard scaling (z-score standardization) followed by **PCA dimensionality reduction (`PCA components = 20`)** prior to clustering (`missing values = drop`).

---

## 2. Single-Index Answers vs. ClusTrust Verdict
- **Single-Index Best $k$ (raw scores & null-calibrated $z$-scores):**
  - **Silhouette:** $k = 5$ on raw score (`0.537` for K-Means & Agglomerative, meaning: `reasonable`, null-calibrated $z = 53.3$; null-calibrated $z$ peaks at $k = 6$ with $z = 61.9$, raw `0.508`)
  - **Calinski–Harabasz:** $k = 5$ on raw score (`703.0` for K-Means, `699.4` for Agglomerative; null-calibrated $z$ peaks at $k = 7$ with $z = 123.6$)
  - **Davies–Bouldin:** $k = 5$ on raw score (`0.756` for K-Means & Agglomerative; null-calibrated $z$ peaks at $k = 6$ with $z = 14.0$)
- **ClusTrust Verdict:** **Weak or ambiguous structure** *(label triggered because multiple $k \in [3, 8]$ pass every criterion simultaneously rather than a single unique $k$, even though $z$-scores reach `8.2–123.6` and $\text{PAC} \le 0.041$)*
- **Preferred $k$:** **$k = 7$** selected under the default **`z` rule** (highest mean null-calibrated $z$-score = `64.73`: Calinski–Harabasz $z = 123.6$, Silhouette $z = 58.9$, Davies–Bouldin $z = 11.7$; Resampling stability = `0.92`, Algorithm agreement = `0.82`, PAC = `0.009`), while **$k = 5$** matches the true number of cancer types (`stability = 0.94`, `agreement = 0.86`, `PAC = 0.000`) and **$k = 6$** achieves peak stability/agreement (`stability = 0.98`, `agreement = 0.99`, `PAC = 0.000`). *(Under the legacy `pac` tie-break rule, $k = 3$ was selected as the smallest $k$ tied at `PAC = 0.000`.)*
- **Passing $k$:** **$k \in \{3, 4, 5, 6, 7, 8\}$** (`passes: yes` for all six values; only $k = 2$ failed due to GMM instability: `stability = 0.77`, `agreement = 0.47`).

---

## 3. Clustering Tendency & Verdict Agreement
- **Tendency Result:**
  - **Hopkins Statistic:** `0.797` vs. correlation-matched null baseline `0.652 ± 0.011` ($z = 12.4$) — *"Clustering tendency: above the literature cutoff and above structureless data."*
  - **Hartigan's Dip Test (on PC1):** $p = 0.000$ (strongly multimodal; PC1 vs. PC2 scatter shows clearly separated tumor islands, with `KIRC` isolated on the far right at $\text{PC1} \in [15, 30]$ and distinct sub-clouds along $\text{PC2}$)
- **Agreement with Verdict:** **Strong tendency confirmed, with multi-scale hierarchy.** Both Hopkins ($z = 12.4$) and Hartigan's Dip Test ($p = 0.000$) confirm unmistakable multi-cluster structure. ClusTrust's *"Weak or ambiguous structure"* tag reflects **multi-$k$ ambiguity** (all $k = 3 \dots 8$ pass every threshold cleanly) rather than weak separation.

---

## 4. Cluster Trust & Dissolved Clusters (Consensus at $k = 7$, K-Means)
- *Note: Consensus was evaluated at $k = 7$ (the preferred $k$ under the default `z` rule), keeping the four non-breast cancer cohorts intact while subdividing `BRCA` into three reproducible sub-clusters:*
- **Cluster 0 ($n = 136$):** Jaccard = `1.00` (**highly stable**), Mean confidence = `1.00` (pure `PRAD` cluster: `136/136` `PRAD` samples)
- **Cluster 1 ($n = 78$):** Jaccard = `1.00` (**highly stable**), Mean confidence = `1.00` (pure `COAD` cluster: `78/78` `COAD` samples)
- **Cluster 2 ($n = 138$):** Jaccard = `1.00` (`0.996`, **highly stable**), Mean confidence = `1.00` (`0.995`, pure `LUAD` cluster: `138/141` `LUAD` samples)
- **Cluster 3 ($n = 145$):** Jaccard = `0.99` (**highly stable**), Mean confidence = `0.99` (pure `KIRC` cluster: `145/146` `KIRC` samples)
- **Cluster 4 ($n = 54$):** Jaccard = `1.00` (`0.999`, **highly stable**), Mean confidence = `1.00` (`0.999`, `BRCA` subtype 1: `50` `BRCA` + `3` `LUAD` + `1` `KIRC`)
- **Cluster 5 ($n = 142$):** Jaccard = `0.96` (`0.965`, **highly stable**), Mean confidence = `0.97` (`0.972`, pure `BRCA` subtype 2: `142` `BRCA` samples)
- **Cluster 6 ($n = 108$):** Jaccard = `0.96` (`0.955`, **highly stable**), Mean confidence = `0.98` (`0.979`, pure `BRCA` subtype 3: `108` `BRCA` samples)
- **Dissolved Clusters:** **None** (every cluster achieved Jaccard $\ge 0.96$ and confidence $\ge 0.97$, with $\text{PAC} = 0.009$).

---

## 5. External Validation Against True Labels (`BRCA`, `KIRC`, `COAD`, `LUAD`, `PRAD`)
- **At Consensus $k$ ($k = 7$):**
  - **Adjusted Rand Index (ARI):** `0.722` (**NMI:** `0.874`)
  - **Mean Point Confidence per True Class:** `BRCA` = `0.979`, `COAD` = `1.000`, `KIRC` = `0.990`, `LUAD` = `0.995`, `PRAD` = `1.000`
  - **Cross-Table ($k = 7$ vs. True Tumor Types):**

| True Class \ Found Cluster | Cluster 0 ($n=136$) | Cluster 1 ($n=78$) | Cluster 2 ($n=138$) | Cluster 3 ($n=145$) | Cluster 4 ($n=54$) | Cluster 5 ($n=142$) | Cluster 6 ($n=108$) | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BRCA** | 0 | 0 | 0 | 0 | **50** | **142** | **108** | **300** |
| **COAD** | 0 | **78** | 0 | 0 | 0 | 0 | 0 | **78** |
| **KIRC** | 0 | 0 | 0 | **145** | 1 | 0 | 0 | **146** |
| **LUAD** | 0 | 0 | **138** | 0 | 3 | 0 | 0 | **141** |
| **PRAD** | **136** | 0 | 0 | 0 | 0 | 0 | 0 | **136** |
| **Total** | **136** | **78** | **138** | **145** | **54** | **142** | **108** | **801** |

- **At True Number of Classes ($k = 5$):**
  - **Adjusted Rand Index (ARI):** `0.992` (**NMI:** `0.990` — **799 / 801 samples** assigned to their exact tumor type)
  - **Mean Point Confidence per True Class:** `BRCA` = `1.000`, `COAD` = `1.000`, `KIRC` = `1.000`, `LUAD` = `1.000`, `PRAD` = `1.000`
  - **Cross-Table ($k = 5$ vs. True Tumor Types):**

| True Class \ Found Cluster | Cluster 0 ($n=136$) | Cluster 1 ($n=78$) | Cluster 2 ($n=140$) | Cluster 3 ($n=145$) | Cluster 4 ($n=302$) | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BRCA** | 0 | 0 | 0 | 0 | **300** | **300** |
| **COAD** | 0 | **78** | 0 | 0 | 0 | **78** |
| **KIRC** | 0 | 0 | 0 | **145** | 1 | **146** |
| **LUAD** | 0 | 0 | **140** | 0 | 1 | **141** |
| **PRAD** | **136** | 0 | 0 | 0 | 0 | **136** |
| **Total** | **136** | **78** | **140** | **145** | **302** | **801** |

---

## 6. Surprising Findings & Interpretation
- **Why ClusTrust labeled unmistakable multi-cluster data as "Weak or ambiguous structure" (`preferred k = 7`) while $k = 5$ achieved `ARI = 0.992`:** Cancer gene expression exhibits strong multi-scale hierarchical structure—from 3 broad tissue/lineage macro-clusters (`k = 3`), to the 5 distinct primary tumor types (`k = 5`, where every raw internal metric peaks and `ARI = 0.992`), to intrinsic molecular subtypes within `BRCA` (`k = 7`, where Calinski–Harabasz $z$ peaks at `123.6` and mean calibrated $z$ reaches `64.73`, splitting `BRCA` into three stable sub-clusters of sizes `50`, `142`, and `108` while leaving `PRAD`, `COAD`, `LUAD`, and `KIRC` intact). Because six different values of $k$ (`3..8`) passed every ClusTrust threshold simultaneously, ClusTrust flagged multi-$k$ ambiguity rather than picking a single winner, and the default `z` rule selected the highest-$z$ hierarchical resolution ($k = 7$).
- **Near-perfect recovery at $k = 5$ (`799 / 801` exact matches, `1.000` confidence across every tumor type):** Only 2 outlier samples (1 `KIRC` and 1 `LUAD`) cross into the `BRCA` cluster (Cluster 4), demonstrating that selecting the top 500 most variable genes followed by 20-component PCA preserves virtually 100% of the biological signal separating the five cancer cohorts.

---

## 7. Run Configuration & Reproducibility
- **Preset Used:** Literature run settings (`seed = 42`, preprocessing = z-score standardization + `PCA components = 20`, no log transform in UI since values $\le 100$, missing values = drop, algorithms = `kmeans, agglomerative, gmm`, $k \in [2, 8]$, `100` resamples, `100` null sets, `Null model = both`, `z cutoff = 2.0`, `Indices needed = 2`, `Stability min = 0.8`, `Agreement min = 0.8`, `Preferred-k rule = z`, `Consensus algorithm = kmeans`, `Consensus k = 7`)
- **Run Time:** `3462 s` total (`9 s` indices, `797 s` stability, remaining time for null simulations & consensus)
- **Replay Matched:** Yes — verified via `python replay.py` against the saved GUI run (`evidence_profile_gui.csv`), reproducing identical `PC1`–`PC20` features, `Weak or ambiguous structure` verdict, `preferred k = 7` (`rule = "z"`), `passing = [3, 4, 5, 6, 7, 8]`, and index favourites (`6, 7, 6`) with `seed = 42`.
