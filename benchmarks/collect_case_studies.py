"""One summary row per case study, from the exported sessions in examples/."""
import json
from pathlib import Path

import pandas as pd

from clustrust.core.tendency import tendency_check
from clustrust.io.loaders import load_csv, prepare

rows = []
for folder in sorted(Path("examples").iterdir()):
    sj = folder / "session.json"
    if not sj.exists():
        continue
    rep = json.loads(sj.read_text(encoding="utf-8"))
    cfg, ver = rep["settings"], rep.get("verdict") or {}
    X, _ = prepare(load_csv(folder / cfg["csv_path"]), scale=cfg["scale"],
                   missing=cfg.get("missing", "drop"), pca=cfg.get("pca"),
                   log1p=cfg.get("log1p", False))
    t = tendency_check(X, n_null=cfg["n_null"], seed=cfg["seed"])
    row = {"dataset": folder.name, "rows": len(X), "features": X.shape[1],
           "preset": cfg.get("preset"), "n_null": cfg["n_null"],
           "n_rounds": cfg.get("n_rounds"), "null": cfg.get("null"),
           "hopkins": round(t["hopkins"], 3), "hopkins_null": round(t["null_mean"], 3),
           "hopkins_z": round(t["hopkins_z"], 1),
           "dip_p": None if t["dip_p"] is None else round(t["dip_p"], 3),
           "verdict": ver.get("label"), "best_k": ver.get("best_k"),
           "passing_k": ";".join(map(str, ver.get("candidates") or []))}
    ind = folder / "indices.csv"
    if ind.exists():
        d = pd.read_csv(ind)
        d = d[d["algorithm"] == ("kmeans" if "kmeans" in set(d["algorithm"]) else d["algorithm"].iloc[0])]
        row["silhouette best k"] = int(d.loc[d["silhouette"].idxmax(), "k"])
        row["calinski_harabasz best k"] = int(d.loc[d["calinski_harabasz"].idxmax(), "k"])
        row["davies_bouldin best k"] = int(d.loc[d["davies_bouldin"].idxmin(), "k"])
    rows.append(row)

Path("docs").mkdir(exist_ok=True)
out = pd.DataFrame(rows)
out.to_csv("docs/case_studies_summary.csv", index=False)
print(out.T.to_string())