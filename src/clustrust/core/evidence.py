"""Evidence profile: combine calibrated indices, stability, PAC and agreement per k."""
from collections import Counter

import numpy as np
import pandas as pd

from clustrust.core.algorithms import ALGORITHMS, SEED
from clustrust.core.calibrate import calibrated_sweep, INDEX_COLS
from clustrust.core.runner import stability_sweep
from clustrust.core.consensus import consensus, pac
from clustrust.core.agreement import agreement
from clustrust.core.defaults import value

DEFAULTS = {"z": value("z_cutoff"), "min_indices": value("min_indices"),
            "stability": value("stability_ari"), "agreement": value("agreement_ari")}


def evidence_profile(X, algorithms=ALGORITHMS, k_range=range(2, 9), n_null=None,
                     n_rounds=None, seed: int = SEED, cons_algo: str = "kmeans",
                     null=None, n_jobs: int = 1):
    """Return (per-k table, calibrated table). None means: use the literature default."""
    n_null = value("n_null") if n_null is None else n_null
    n_rounds = value("n_rounds") if n_rounds is None else n_rounds
    null = value("null_model") if null is None else null
    cal = calibrated_sweep(X, algorithms, k_range, n_null=n_null, seed=seed,
                           null=null, n_jobs=n_jobs)
    stab = stability_sweep(X, algorithms, k_range, n_rounds=n_rounds, seed=seed)
    zcols = [c + "_z" for c in INDEX_COLS]
    prof = cal.groupby("k")[zcols].mean()
    prof["stability"] = stab.groupby("k")["stability_mean"].mean()
    pacs, agrees = [], []
    for k in prof.index:
        _, C = consensus(cons_algo, X, int(k), n_rounds=n_rounds, seed=seed)
        pacs.append(pac(C, value("pac_low"), value("pac_high")))
        if len(algorithms) > 1:
            M = agreement(X, int(k), algorithms, seed).to_numpy()
            agrees.append(M[np.triu_indices_from(M, k=1)].mean())
        else:
            agrees.append(np.nan)
    prof["pac"] = pacs
    prof["agreement"] = agrees
    return prof.reset_index(), cal


def criteria(prof: pd.DataFrame, **overrides) -> pd.DataFrame:
    """For each k: does it pass the index, stability and agreement criteria?"""
    p = {**DEFAULTS, **overrides}
    zcols = [c for c in prof.columns if c.endswith("_z")]
    out = pd.DataFrame({"k": prof["k"].astype(int).to_numpy()})
    out["indices"] = ((prof[zcols] > p["z"]).sum(axis=1) >= p["min_indices"]).to_numpy()
    out["stability"] = (prof["stability"] >= p["stability"]).to_numpy()
    # with one algorithm there is nothing to compare, so agreement is not required
    out["agreement"] = ((prof["agreement"] >= p["agreement"]) | prof["agreement"].isna()).to_numpy()
    out["passes"] = out[["indices", "stability", "agreement"]].all(axis=1).astype(bool)
    return out


def passing_k(prof: pd.DataFrame, **overrides) -> list[int]:
    crit = criteria(prof, **overrides)
    return crit.loc[crit["passes"], "k"].tolist()


def summarize(prof: pd.DataFrame, rule=None, **overrides) -> dict:
    """Verdict, reason, preferred k and the passing set.

    Passing k = at least min_indices indices beat the null, stability and agreement above
    their minima. The passing set is the primary output; the preferred k is chosen by `rule`
    (default value('k_rule'), 'z'). Clear structure: one k passes, or the preferred k is unique
    and also favoured by most indices.
    """
    rule = rule or value("k_rule")
    p = {**DEFAULTS, **overrides}
    zcols = [c for c in prof.columns if c.endswith("_z")]
    if not (prof[zcols] > p["z"]).to_numpy().any():
        return {"verdict": "No evidence of clusters", "best_k": None, "candidates": [],
                "rule": rule,
                "reason": f"No index beats the null data (z > {p['z']}) at any k."}
    crit = criteria(prof, **overrides)
    passing = crit.loc[crit["passes"], "k"].tolist()
    if not passing:
        detail = []
        for _, row in crit.iterrows():
            failed = [n for n in ("indices", "stability", "agreement") if not row[n]]
            if len(failed) <= 1:
                detail.append(f"k={int(row['k'])} fails only {failed[0]}")
        msg = "Indices beat the null but no k passes every criterion."
        if detail:
            msg += " Closest: " + "; ".join(detail) + "."
        return {"verdict": "Weak or ambiguous structure", "reason": msg, "rule": rule,
                "best_k": None, "candidates": []}
    best, unique = _choose(prof, passing, rule)
    votes = {}
    for c in zcols:
        try:
            votes[c[:-2]] = int(prof.loc[prof[c].idxmax(), "k"])
        except ValueError:
            pass
    top_k, top_n = Counter(votes.values()).most_common(1)[0] if votes else (None, 0)
    index_k = top_k if top_n >= p["min_indices"] else None
    out = {"best_k": best, "candidates": passing, "rule": rule}
    if len(passing) == 1:
        return {**out, "verdict": "Clear structure",
                "reason": f"k = {best} is the only k that beats the null on at least "
                          f"{p['min_indices']} indices and is stable and consistent across algorithms."}
    if unique and index_k == best:
        others = [k for k in passing if k != best]
        return {**out, "verdict": "Clear structure",
                "reason": f"k = {best} is the preferred k (rule: {rule}) among the k that pass "
                          f"every criterion and is favoured by most indices. Also acceptable: {others}."}
    return {**out, "verdict": "Weak or ambiguous structure",
            "reason": f"Several k pass every criterion: {passing}. Preferred k ({rule}): k = {best}. "
                      "Index favourites: " + ", ".join(f"{n} -> {k}" for n, k in votes.items()) + "."}

def decide(prof: pd.DataFrame, **overrides) -> tuple[str, str]:
    """Return (verdict, reason). Thresholds can be overridden."""
    s = summarize(prof, **overrides)
    return s["verdict"], s["reason"]

RULES = ("z", "pac", "vote", "smallest_stable")


def _choose(prof, passing, rule):
    """(preferred k, is it unique?) among the passing k. Ties go to the smaller k."""
    sub = prof[prof["k"].isin(passing)]
    zc = [c for c in prof.columns if c.endswith("_z")]
    ks = sub["k"].astype(int).to_numpy()
    if rule == "z":
        s = sub[zc].mean(axis=1).to_numpy(float)
    elif rule == "pac":
        s = -sub["pac"].to_numpy(float)
    elif rule == "vote":
        favs = Counter(int(sub.loc[sub[c].idxmax(), "k"]) for c in zc)
        s = np.array([favs.get(int(k), 0) for k in ks], float)
    elif rule == "smallest_stable":
        ok = (sub["stability"] >= 0.85).to_numpy()
        s = np.where(ok, -ks.astype(float), -np.inf) if ok.any() else -ks.astype(float)
    else:
        raise ValueError(f"Unknown k rule: {rule}")
    tied = np.isclose(s, s.max())
    return int(ks[tied].min()), int(tied.sum()) == 1


def pick_k(prof, passing, rule=None):
    """Preferred k among the passing k under one rule (None if nothing passes)."""
    return _choose(prof, passing, rule or value("k_rule"))[0] if passing else None

