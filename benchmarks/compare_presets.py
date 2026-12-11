"""Does a cheaper run size reach the same conclusion as the literature preset?
Re-runs every example folder with cheaper settings and compares with the saved literature
evidence_profile.csv. Resumes if interrupted. Run it when nothing else uses the CPU.
Usage: python benchmarks/compare_presets.py
"""
import json
import time
from pathlib import Path

import pandas as pd

from clustrust.core.evidence import evidence_profile, summarize
from clustrust.io.loaders import load_csv, prepare

VARIANTS = {"quick": dict(n_null=20, n_rounds=20, null="gaussian"),
            "quick_both": dict(n_null=20, n_rounds=20, null="both")}
OUT = Path("docs/preset_agreement.csv")


def jaccard(a, b):
    a, b = set(a), set(b)
    return 1.0 if not (a | b) else len(a & b) / len(a | b)


OUT.parent.mkdir(exist_ok=True)
rows = pd.read_csv(OUT).to_dict("records") if OUT.exists() else []
done = {(r["dataset"], r["preset"]) for r in rows}

for folder in sorted(Path("examples").iterdir()):
    sj, ref_path = folder / "session.json", folder / "evidence_profile.csv"
    if not (sj.exists() and ref_path.exists()):
        continue
    cfg = json.loads(sj.read_text(encoding="utf-8"))["settings"]
    X, _ = prepare(load_csv(folder / cfg["csv_path"]), scale=cfg["scale"],
                   missing=cfg.get("missing", "drop"), pca=cfg.get("pca"),
                   log1p=cfg.get("log1p", False))
    thr, ref = cfg["thresholds"], pd.read_csv(ref_path)
    s_ref = summarize(ref, **thr)
    zc = [c for c in ref.columns if c.endswith("_z")]
    for name, v in VARIANTS.items():
        if (folder.name, name) in done:
            continue
        t0 = time.time()
        prof, _ = evidence_profile(X, algorithms=cfg["algorithms"],
                                   k_range=range(cfg["k_min"], cfg["k_max"] + 1),
                                   seed=cfg["seed"], cons_algo=cfg["consensus_algorithm"], **v)
        sec = round(time.time() - t0)
        s = summarize(prof, **thr)
        rows.append({
            "dataset": folder.name, "preset": name, "seconds": sec,
            "verdict_literature": s_ref["verdict"], "verdict": s["verdict"],
            "same_verdict": s["verdict"] == s_ref["verdict"],
            "passing_literature": ";".join(map(str, s_ref["candidates"])),
            "passing": ";".join(map(str, s["candidates"])),
            "passing_jaccard": round(jaccard(s["candidates"], s_ref["candidates"]), 2),
            "best_k_literature": s_ref["best_k"], "best_k": s["best_k"],
            "z_decisions_agree": round(float(((prof[zc] > thr["z"]).to_numpy()
                                              == (ref[zc] > thr["z"]).to_numpy()).mean()), 3),
            "max_abs_stability_diff": round(float((prof["stability"] - ref["stability"]).abs().max()), 3)})
        print(rows[-1])
        pd.DataFrame(rows).to_csv(OUT, index=False)