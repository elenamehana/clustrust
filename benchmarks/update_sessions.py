"""Apply the declared k rule to the saved example profiles; update session.json and replay.py."""
import json
from pathlib import Path
import pandas as pd
from clustrust.core.evidence import summarize
from clustrust.io.export import script_text

for f in sorted(Path("examples").iterdir()):
    sj, ep = f / "session.json", f / "evidence_profile.csv"
    if not (sj.exists() and ep.exists()):
        continue
    rep = json.loads(sj.read_text(encoding="utf-8"))
    cfg = rep["settings"]
    s = summarize(pd.read_csv(ep), rule="z", **cfg["thresholds"])
    old = rep.get("verdict")
    cfg["k_rule"] = "z"
    rep["verdict_previous_pac_rule"] = old
    rep["verdict"] = {"label": s["verdict"], "reason": s["reason"],
                      "best_k": s["best_k"], "candidates": s["candidates"]}
    sj.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    (f / "replay.py").write_text(script_text(cfg), encoding="utf-8")
    print(f.name, "|", old and old["label"], old and old["best_k"], "->", s["verdict"], s["best_k"])