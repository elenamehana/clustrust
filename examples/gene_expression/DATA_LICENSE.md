# Data License

- **Source URL:** https://doi.org/10.24432/C5R88H
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0) — https://creativecommons.org
- **Citation:** Fiorini, S. (2016). *gene expression cancer RNA-Seq* [Dataset]. UCI Machine Learning Repository. (DOI: 10.24432/C5R88H)
- **Modifications:** Extracted `data.csv` and `labels.csv` from `TCGA-PANCAN-HiSeq-801x20531.tar.gz` via `examples/make_gene_expression.py`. Dropped sample ID column, verified scale (no `log1p` triggered since max value $\le 100$), selected the **500 most variable genes** (`gene_expression.csv`, shape `801 × 500`), and saved the 5 cancer type labels separately as `gene_expression_labels.csv` (`BRCA`, `KIRC`, `COAD`, `LUAD`, `PRAD`).
