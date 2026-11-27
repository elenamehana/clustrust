"""Evidence profile: combine calibrated indices, stability, PAC and agreement per k."""
import numpy as np
import pandas as pd

from cluster_explorer.core.algorithms import ALGORITHMS, SEED
from cluster_explorer.core.calibrate import calibrated_sweep, INDEX_COLS
from cluster_explorer.core.runner import stability_sweep
from cluster_explorer.core.consensus import consensus, pac
from cluster_explorer.core.agreement import agreement

DEFAULTS = {"z": 2.0, "min_indices": 2, "stability": 0.8, "pac": 0.2, "agreement": 0.7}


def evidence_profile(X, algorithms=ALGORITHMS, k_range=range(2, 9), n_null: int = 20,
                     n_rounds: int = 20, seed: int = SEED, cons_algo: str = "kmeans"):
    """Return (per-k table, calibrated table). One row per k."""
    cal = calibrated_sweep(X, algorithms, k_range, n_null=n_null, seed=seed)
    stab = stability_sweep(X, algorithms, k_range, n_rounds=n_rounds, seed=seed)
    zcols = [c + "_z" for c in INDEX_COLS]
    prof = cal.groupby("k")[zcols].mean()
    prof["stability"] = stab.groupby("k")["stability_mean"].mean()
    pacs, agrees = [], []
    for k in prof.index:
        _, C = consensus(cons_algo, X, int(k), n_rounds=n_rounds, seed=seed)
        pacs.append(pac(C))
        if len(algorithms) > 1:
            M = agreement(X, int(k), algorithms, seed).to_numpy()
            agrees.append(M[np.triu_indices_from(M, k=1)].mean())
        else:
            agrees.append(np.nan)
    prof["pac"] = pacs
    prof["agreement"] = agrees
    return prof.reset_index(), cal


def decide(prof: pd.DataFrame, **overrides) -> tuple[str, str]:
    """Return (verdict, reason) from the per-k table. Thresholds can be overridden."""
    p = {**DEFAULTS, **overrides}
    zcols = [c for c in prof.columns if c.endswith("_z")]
    n_beating = (prof[zcols] > p["z"]).sum(axis=1)
    p_idx = n_beating >= p["min_indices"]
    if not (n_beating > 0).any():
        return ("No evidence of clusters",
                f"No index beats the null data (z > {p['z']}) at any k.")
    p_stab = prof["stability"] >= p["stability"]
    p_pac = prof["pac"] <= p["pac"]
    # with one algorithm there is nothing to compare, so agreement is not required
    p_agr = (prof["agreement"] >= p["agreement"]) | prof["agreement"].isna()
    passing = prof[p_idx & p_stab & p_pac & p_agr]["k"].astype(int).tolist()
    if len(passing) == 1:
        return ("Clear structure",
                f"k = {passing[0]} beats the null on at least {p['min_indices']} indices "
                f"and is stable, unambiguous and consistent across algorithms.")
    if len(passing) > 1:
        return ("Weak or ambiguous structure",
                f"Several k pass every criterion: {passing}. The data does not pick one.")
    detail = []
    for k, row in prof.set_index("k").iterrows():
        failed = [name for name, ok in (("indices", p_idx[prof["k"] == k].iloc[0]),
                                        ("stability", p_stab[prof["k"] == k].iloc[0]),
                                        ("PAC", p_pac[prof["k"] == k].iloc[0]),
                                        ("agreement", p_agr[prof["k"] == k].iloc[0])) if not ok]
        if len(failed) <= 1:
            detail.append(f"k={int(k)} fails only {failed[0] if failed else 'nothing'}")
    msg = "Indices beat the null but no k passes every criterion."
    if detail:
        msg += " Closest: " + "; ".join(detail) + "."
    return ("Weak or ambiguous structure", msg)