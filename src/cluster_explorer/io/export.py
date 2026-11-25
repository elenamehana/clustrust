"""Export a session: JSON settings, environment capture and a runnable replay script."""
import json
import platform
import sys
from datetime import datetime
from importlib import metadata


def environment() -> dict:
    """Python version and the versions of the main libraries."""
    pkgs = ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "cluster-explorer"]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = "not installed"
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "packages": versions}


def build_config(csv_path, columns, scale, algorithms, kmin, kmax, seed, n_null,
                 cons_algo, cons_k) -> dict:
    return {"csv_path": csv_path, "columns": list(columns), "scale": scale,
            "algorithms": list(algorithms), "k_min": kmin, "k_max": kmax,
            "seed": seed, "n_null": n_null,
            "consensus_algorithm": cons_algo, "consensus_k": cons_k}


def save_json(config: dict, path: str, verdict_text=None, reason=None) -> None:
    report = {"created": datetime.now().isoformat(timespec="seconds"),
              "settings": config, "environment": environment()}
    if verdict_text is not None:
        report["verdict"] = {"label": verdict_text, "reason": reason}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def script_text(config: dict) -> str:
    """Python code that repeats the analysis exactly."""
    c = config
    return f'''"""Replay of a Cluster Explorer session. Generated automatically."""
import pandas as pd
from cluster_explorer.io.loaders import load_csv, prepare
from cluster_explorer.core.runner import sweep, stability_sweep
from cluster_explorer.core.calibrate import calibrated_sweep, verdict
from cluster_explorer.core.consensus import consensus

SEED = {c["seed"]!r}
ALGORITHMS = {c["algorithms"]!r}
K_RANGE = range({c["k_min"]!r}, {c["k_max"]!r} + 1)

df = load_csv({c["csv_path"]!r})
X, columns = prepare(df, scale={c["scale"]!r})
print("Columns used:", columns, "| rows:", len(X))

indices = sweep(X, ALGORITHMS, K_RANGE, SEED)
indices.to_csv("indices.csv", index=False)

stab = stability_sweep(X, ALGORITHMS, K_RANGE, seed=SEED)
stab.to_csv("stability.csv", index=False)

cal = calibrated_sweep(X, ALGORITHMS, K_RANGE, n_null={c["n_null"]!r}, seed=SEED)
cal.to_csv("calibrated.csv", index=False)
print("Verdict:", verdict(cal))

labels, C = consensus({c["consensus_algorithm"]!r}, X, {c["consensus_k"]!r}, seed=SEED)
out = df.select_dtypes(include="number").dropna().copy()
out["cluster"] = labels
out.to_csv("labels.csv", index=False)
'''


def save_script(config: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(script_text(config))