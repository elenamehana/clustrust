"""Default values for every adjustable parameter, and where each one comes from.

kind: 'literature'  = published rule, or the default of a widely used package
      'convention'  = common statistical convention, not specific to clustering
      'ours'        = our own choice, declared as such in the paper
Every value can be changed by the user. 'note' holds the reasoning behind a choice.
"""
DEFAULTS = {
    "hopkins_tendency": {"value": 0.75, "kind": "literature",
                         "source": "Lawson & Jurs 1990 (H > 0.75: clustering tendency, 90% confidence)", 
                         "note": "The 0.75 rule assumes a uniform baseline. On Gaussian noise H was 0.78, "
                         "so ClusTrust also requires H to beat structureless data with the same "
                         "means and correlations."},
    "jaccard_dissolved": {"value": 0.50, "kind": "literature",
                          "source": "Hennig 2008; fpc clusterboot default"},
    "jaccard_stable": {"value": 0.75, "kind": "literature",
                       "source": "Hennig 2007; fpc documentation"},
    "stability_ari": {"value": 0.80, "kind": "literature",
                      "source": "Steinley 2004 'good' band, applied to agreement between resamples by analogy"},
    "agreement_ari": {"value": 0.80, "kind": "literature",
                      "source": "Steinley 2004 'good' band, applied to agreement between algorithms by analogy"},
    "pac_low": {"value": 0.10, "kind": "literature", "source": "Senbabaoglu et al. 2014"},
    "pac_high": {"value": 0.90, "kind": "literature", "source": "Senbabaoglu et al. 2014"},
    "pac_rule": {"value": "lowest", "kind": "literature",
                 "source": "Senbabaoglu et al. 2014: the k with the lowest PAC is preferred"},
    "min_indices": {"value": 2, "kind": "literature",
                    "source": "Majority rule across indices, as in NbClust (Charrad et al. 2014; verify)"},
    "n_rounds": {"value": 100, "kind": "literature",
                 "source": "Hennig 2007; fpc clusterboot default B = 100"},
    "n_null": {"value": 100, "kind": "literature",
               "source": "clusGap default B = 100 (Tibshirani, Walther & Hastie 2001)"},
    "null_model": {"value": "both", "kind": "ours",
                   "source": "Gaussian null: Senbabaoglu et al. 2014, SigClust (Liu et al. 2008); "
                             "uniform-over-principal-components null: Tibshirani et al. 2001",
                   "note": "In a pilot the Gaussian null alone flagged uniform noise as structured, so by "
                           "default a result must beat both nulls."},
    "z_cutoff": {"value": 2.0, "kind": "convention",
                 "source": "Two standard deviations; no clustering-specific value exists"},
    "subsample_fraction": {
        "value": 0.80, "kind": "literature",
        "source": "Ben-Hur, Elisseeff & Guyon 2002 (fraction not much smaller than 1); "
                  "Wilkerson & Hayes 2010 (ConsensusClusterPlus default pItem = 0.8)",
        "note": "We use 0.8 rather than the half-of-the-data default of fpc's optional subset scheme "
                "(fpc's default scheme is the bootstrap). A larger fraction keeps more points of small "
                "clusters in every resample, so they are less likely to be lost by chance; the cost is "
                "that resamples overlap more, so stability values are somewhat higher.",
    },"jaccard_unstable": {
  "value": 0.60,
  "kind": "literature",
  "source": "Hennig 2008 / fpc & clustrd documentation: below 0.6 should not be trusted"
},
"jaccard_highly_stable": {
  "value": 0.85,
  "kind": "literature",
  "source": "Hennig 2008 / fpc & clustrd documentation: 0.85 or more is highly stable"
}, 
    "k_rule": {"value": "z", "kind": "ours",
               "source": "Chosen on tuning seeds 1000-1049 of the simulation benchmark "
                         "(--null both, 50 datasets x 5 structured scenarios), declared before "
                         "the report seeds 2000-2099. Alternatives: lowest PAC "
                         "(Senbabaoglu et al. 2014), index vote, smallest stable k.",
               "note": "Highest mean calibrated z among the passing k. A tie-break, not a "
                       "point estimate: the passing set is the primary output."},
}

PRESETS = {
    "quick": {"n_rounds": 20, "n_null": 20, "null_model": "gaussian"},
    "literature": {k: DEFAULTS[k]["value"] for k in ("n_rounds", "n_null", "null_model")},
}


def value(name: str):
    return DEFAULTS[name]["value"]