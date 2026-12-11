"""Export a session: JSON settings, parameter sources, environment and a replay script."""
import json
import platform
import sys
from datetime import datetime
from importlib import metadata

from clustrust.core.defaults import DEFAULTS, value


def environment() -> dict:
    pkgs = ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "joblib", "diptest", "clustrust"]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = "not installed"
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": versions}


def default_thresholds() -> dict:
    return {"z": value("z_cutoff"), "min_indices": value("min_indices"),
            "stability": value("stability_ari"), "agreement": value("agreement_ari")}


def build_config(csv_path, columns, scale, algorithms, kmin, kmax, seed, n_null,
                 cons_algo, cons_k, missing="drop", pca=None, log1p=False,
                 n_rounds=None, null=None, thresholds=None, preset=None,  k_rule=None) -> dict:
    return {"csv_path": csv_path, "columns": list(columns), "scale": scale,
            "missing": missing, "pca": pca, "log1p": log1p,
            "algorithms": list(algorithms), "k_min": kmin, "k_max": kmax, "seed": seed,
            "n_null": n_null,
            "n_rounds": value("n_rounds") if n_rounds is None else n_rounds,
            "null": value("null_model") if null is None else null,
            "thresholds": dict(thresholds) if thresholds else default_thresholds(),
            "preset": preset,
            "k_rule": value("k_rule") if k_rule is None else k_rule,
           "consensus_algorithm": cons_algo, "consensus_k": cons_k}


def parameter_provenance(used: dict) -> dict:
    """For each adjustable parameter: the value used, the default, and where the default comes from."""
    names = {"z": "z_cutoff", "min_indices": "min_indices", "stability": "stability_ari",
             "agreement": "agreement_ari", "n_rounds": "n_rounds", "n_null": "n_null",
             "null": "null_model", "subsample_fraction": "subsample_fraction", "k_rule": "k_rule"}
    out = {}
    for key, dname in names.items():
        d = DEFAULTS[dname]
        out[key] = {"used": used.get(key, d["value"]), "default": d["value"],
                    "kind": d["kind"], "source": d["source"]}
    return out


def save_json(config: dict, path: str, summary=None) -> None:
    used = {**config.get("thresholds", {}), "n_rounds": config.get("n_rounds"),
            "n_null": config.get("n_null"), "null": config.get("null"),
            "subsample_fraction": value("subsample_fraction"),
            "k_rule": config.get("k_rule")}
    report = {"created": datetime.now().isoformat(timespec="seconds"),
              "settings": config, "parameters": parameter_provenance(used),
              "environment": environment()}
    if summary is not None:
        report["verdict"] = {"label": summary["verdict"], "reason": summary["reason"],
                             "best_k": summary["best_k"], "candidates": summary["candidates"]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)


def script_text(config: dict) -> str:
    """Python code that repeats the analysis exactly."""
    c = config
    thr = c.get("thresholds") or default_thresholds()
    return f'''"""Replay of a ClusTrust session. Generated automatically.

Run it in the folder that contains the CSV file:  python replay.py
"""
import pandas as pd
from clustrust.io.loaders import load_csv, prepare, numeric_frame
from clustrust.core.runner import sweep, stability_sweep
from clustrust.core.evidence import evidence_profile, summarize
from clustrust.core.consensus import consensus, point_confidence
from clustrust.core.stability import cluster_jaccard

SEED = {c["seed"]!r}
ALGORITHMS = {c["algorithms"]!r}
K_RANGE = range({c["k_min"]!r}, {c["k_max"]!r} + 1)
N_ROUNDS = {c.get("n_rounds", value("n_rounds"))!r}
N_NULL = {c["n_null"]!r}
NULL_MODEL = {c.get("null", value("null_model"))!r}
THRESHOLDS = {thr!r}
CONS_ALGO = {c["consensus_algorithm"]!r}
CONS_K = {c["consensus_k"]!r}
RULE = {c.get("k_rule", value("k_rule"))!r}

df = load_csv({c["csv_path"]!r})
X, columns = prepare(df, scale={c["scale"]!r}, missing={c.get("missing", "drop")!r}, pca={c.get("pca")!r}, log1p={c.get("log1p", False)!r})
print("Columns used:", columns, "| rows:", len(X))

indices = sweep(X, ALGORITHMS, K_RANGE, SEED)
indices.to_csv("indices.csv", index=False)

stab = stability_sweep(X, ALGORITHMS, K_RANGE, n_rounds=N_ROUNDS, seed=SEED)
stab.to_csv("stability.csv", index=False)

prof, cal = evidence_profile(X, ALGORITHMS, K_RANGE, n_null=N_NULL, n_rounds=N_ROUNDS,
                             seed=SEED, cons_algo=CONS_ALGO, null=NULL_MODEL)
prof.to_csv("evidence_profile.csv", index=False)
cal.to_csv("calibrated.csv", index=False)
summary = summarize(prof, rule=RULE, **THRESHOLDS)
print("Verdict:", summary["verdict"], "| best k:", summary["best_k"], "| passing:", summary["candidates"])
print(summary["reason"])

labels, C = consensus(CONS_ALGO, X, CONS_K, n_rounds=N_ROUNDS, seed=SEED)
out = numeric_frame(df, {c.get("missing", "drop")!r}).copy()
out["cluster"] = labels
out["confidence"] = point_confidence(C, labels)
out.to_csv("labels.csv", index=False)
cluster_jaccard(CONS_ALGO, X, CONS_K, n_rounds=N_ROUNDS, seed=SEED, reference=labels).to_csv("cluster_trust.csv", index=False)
'''


def save_script(config: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(script_text(config))