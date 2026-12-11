import numpy as np
import pandas as pd
import pytest, json
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score

from clustrust.core.algorithms import get_labels
from clustrust.core.indices import score, silhouette_band
from clustrust.core.stability import stability, cluster_jaccard, jaccard_band
from clustrust.io.loaders import numeric_frame, prepare
from clustrust.core.runner import sweep, stability_sweep
from clustrust.core.consensus import consensus, pac, point_confidence
from clustrust.core.calibrate import calibrated_sweep
from clustrust.io.export import build_config, script_text, save_json
from clustrust.core.agreement import agreement
from clustrust.core.tendency import hopkins, tendency_check
from clustrust.core.profiles import cluster_profiles
from clustrust.core.null import uniform_pca_null
from clustrust.core.defaults import DEFAULTS, PRESETS, value
from clustrust.core.evidence import evidence_profile, decide, passing_k, summarize, pick_k

@pytest.fixture
def easy_data():
    X, _ = make_blobs(n_samples=300, centers=4, random_state=42)
    return StandardScaler().fit_transform(X)


def test_finds_four_clusters_on_easy_data(easy_data):
    results = sweep(easy_data)
    best = results.sort_values("silhouette", ascending=False).iloc[0]
    assert best["k"] == 4


def test_sweep_has_expected_shape(easy_data):
    results = sweep(easy_data, k_range=range(2, 5))
    assert len(results) == 3 * 3  # 3 algorithms x 3 values of k
    assert {"algorithm", "k", "silhouette"} <= set(results.columns)


def test_score_returns_three_indices(easy_data):
    labels = get_labels("kmeans", easy_data, 4)
    s = score(easy_data, labels)
    assert set(s) == {"silhouette", "calinski_harabasz", "davies_bouldin"}


def test_unknown_algorithm_raises(easy_data):
    with pytest.raises(ValueError):
        get_labels("not_an_algorithm", easy_data, 3)


def test_same_seed_gives_same_result(easy_data):
    a = get_labels("kmeans", easy_data, 4, seed=1)
    b = get_labels("kmeans", easy_data, 4, seed=1)
    assert np.array_equal(a, b)


def test_stability_is_high_for_true_k(easy_data):
    mean, std = stability("kmeans", easy_data, 4, n_rounds=5)
    assert mean > 0.9

def test_prepare_keeps_numeric_columns_only():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0], "name": ["x", "y", "z"]})
    X, cols = prepare(df)
    assert cols == ["a", "b"]
    assert X.shape == (3, 2)
    
def test_consensus_matches_truth_on_easy_data():
    X, truth = make_blobs(n_samples=300, centers=4, random_state=42)
    X = StandardScaler().fit_transform(X)
    labels, C = consensus("kmeans", X, 4, n_rounds=20)
    assert C.shape == (300, 300)
    assert adjusted_rand_score(truth, labels) > 0.9
    
def test_stability_sweep_shape(easy_data):
    res = stability_sweep(easy_data, algorithms=("kmeans",), k_range=range(2, 5), n_rounds=3)
    assert len(res) == 3
    assert res["stability_mean"].between(-1, 1).all()
   
def test_replay_script_is_valid_python():
    cfg = build_config("data.csv", ["x1", "x2"], "standard", ["kmeans"], 2, 6, 42, 10,
                       "kmeans", 4)
    compile(script_text(cfg), "replay.py", "exec")
    
def test_pac_is_lower_for_real_structure_than_for_noise(easy_data):
    noise = np.random.default_rng(0).normal(size=(300, 3))
    _, C_easy = consensus("kmeans", easy_data, 4, n_rounds=20)
    _, C_noise = consensus("kmeans", noise, 4, n_rounds=20)
    assert pac(C_easy) < pac(C_noise)


def test_point_confidence_high_on_easy_data(easy_data):
    labels, C = consensus("kmeans", easy_data, 4, n_rounds=20)
    conf = point_confidence(C, labels)
    assert conf.shape == (300,)
    assert np.nanmean(conf) > 0.9


def test_cluster_jaccard_stable_on_easy_data(easy_data):
    res = cluster_jaccard("kmeans", easy_data, 4, n_rounds=10)
    assert len(res) == 4
    assert (res["mean_jaccard"] > 0.9).all()
    assert not res["dissolved"].any()


def test_algorithms_agree_on_easy_data(easy_data):
    M = agreement(easy_data, 4, algorithms=("kmeans", "gmm"))
    assert M.loc["kmeans", "gmm"] > 0.9


def test_hopkins_higher_for_clustered_data(easy_data):
    rng = np.random.default_rng(0)
    noise = np.random.default_rng(1).uniform(size=(300, 3))
    assert hopkins(easy_data, rng) > hopkins(noise, rng)


def test_tendency_check_returns_z(easy_data):
    out = tendency_check(easy_data, n_null=5)
    assert out["hopkins_z"] > 2


def test_profiles_find_the_separating_feature():
    df = pd.DataFrame({"good": [0, 0, 0, 10, 10, 10], "bad": [1, 5, 3, 2, 4, 3]})
    means, sep = cluster_profiles(df, np.array([0, 0, 0, 1, 1, 1]))
    assert sep.index[0] == "good"
    assert list(means["size"]) == [3, 3]


def test_prepare_median_keeps_all_rows_and_pca_reduces_columns():
    df = pd.DataFrame({"a": [1.0, None, 3.0, 4.0], "b": [4.0, 5.0, 6.0, 8.0],
                       "c": [1.0, 0.0, 2.0, 5.0]})
    X, cols = prepare(df, missing="median", pca=2)
    assert X.shape == (4, 2)
    assert cols == ["PC1", "PC2"]
    assert len(numeric_frame(df, "drop")) == 3

def test_evidence_on_noise_says_no_clusters():
    X = np.random.default_rng(0).normal(size=(200, 3))
    prof, _ = evidence_profile(X, algorithms=("kmeans", "gmm"), k_range=range(2, 5),
                               n_null=8, n_rounds=8)
    assert decide(prof)[0] == "No evidence of clusters"


def test_evidence_on_easy_blobs_is_not_no_clusters(easy_data):
    prof, _ = evidence_profile(easy_data, algorithms=("kmeans", "gmm"),
                               k_range=range(2, 6), n_null=8, n_rounds=8)
    assert decide(prof)[0] != "No evidence of clusters"
    assert {"stability", "pac", "agreement"} <= set(prof.columns)
    
def _prof(rows):
    return pd.DataFrame(rows, columns=["k", "silhouette_z", "calinski_harabasz_z",
                                       "davies_bouldin_z", "stability", "pac", "agreement"])


def test_decide_clear_structure_when_one_k_passes():
    prof = _prof([[2, 5, 5, 5, 0.5, 0.5, 0.5],
                  [3, 10, 10, 10, 0.95, 0.05, 0.9],
                  [4, 1, 1, 1, 0.9, 0.3, 0.9]])
    assert decide(prof)[0] == "Clear structure"

def test_decide_names_the_closest_k_when_none_passes():
    prof = _prof([[3, 10, 10, 10, 0.5, 0.05, 0.9],
                  [4, 1, 1, 1, 0.5, 0.5, 0.5]])
    v, reason = decide(prof)
    assert v == "Weak or ambiguous structure"
    assert "k=3 fails only stability" in reason
    
def test_passing_k_lists_k_that_pass():
    prof = pd.DataFrame(
        [[2, 5, 5, 5, 0.5, 0.5, 0.5], [3, 10, 10, 10, 0.95, 0.05, 0.9]],
        columns=["k", "silhouette_z", "calinski_harabasz_z", "davies_bouldin_z",
                 "stability", "pac", "agreement"])
    assert passing_k(prof) == [3]
    
import pytest

def test_pac_by_hand():
    C = np.array([[1.0, 0.05, 0.5],
                  [0.05, 1.0, 0.95],
                  [0.5, 0.95, 1.0]])
    # pairs are 0.05, 0.5 and 0.95: only 0.5 lies strictly between 0.1 and 0.9
    assert pac(C) == pytest.approx(1 / 3)


def test_point_confidence_by_hand():
    C = np.array([[1.0, 0.05, 0.2],
                  [0.05, 1.0, 0.1],
                  [0.2, 0.1, 1.0]])
    conf = point_confidence(C, np.array([0, 0, 1]))
    assert conf[0] == pytest.approx(0.05) and conf[1] == pytest.approx(0.05)
    assert np.isnan(conf[2])      # one-point cluster
    
def test_every_default_has_a_kind_and_source():
    for d in DEFAULTS.values():
        assert d["kind"] in {"literature", "convention", "ours"}
        assert d["source"]
    assert value("subsample_fraction") == 0.8
    assert DEFAULTS["subsample_fraction"]["kind"] == "literature"
    assert DEFAULTS["subsample_fraction"]["note"]
    assert PRESETS["literature"]["n_rounds"] == 100


def test_uniform_pca_null_keeps_shape_and_is_new_data():
    X = np.random.default_rng(0).normal(size=(100, 3))
    N = uniform_pca_null(X, np.random.default_rng(1))
    assert N.shape == X.shape and not np.allclose(N, X)


def test_calibrated_sweep_with_both_nulls(easy_data):
    cal = calibrated_sweep(easy_data, algorithms=("kmeans",), k_range=range(2, 4),
                           n_null=3, null="both")
    assert len(cal) == 2 and "silhouette_z" in cal.columns


def test_calibrated_sweep_rejects_unknown_null(easy_data):
    with pytest.raises(ValueError):
        calibrated_sweep(easy_data, algorithms=("kmeans",), k_range=range(2, 4),
                         n_null=2, null="nonsense")

def test_prepare_log1p_transforms_and_rejects_negatives():
    df = pd.DataFrame({"a": [0.0, 10.0, 1000.0], "b": [1.0, 2.0, 3.0]})
    X, _ = prepare(df, scale="none", log1p=True)
    assert X[2, 0] == pytest.approx(np.log1p(1000.0))
    with pytest.raises(ValueError):
        prepare(pd.DataFrame({"a": [-1.0, 2.0]}), log1p=True)
    
def test_bands():
    assert silhouette_band(0.8) == "strong" and silhouette_band(0.3) == "weak"
    assert silhouette_band(0.1) == "none"
    assert jaccard_band(0.4) == "dissolved" and jaccard_band(0.55) == "unstable"
    assert jaccard_band(0.7) == "pattern only" and jaccard_band(0.8) == "stable"
    assert jaccard_band(0.9) == "highly stable"


def test_cluster_jaccard_accepts_reference_labels(easy_data):
    ref = get_labels("kmeans", easy_data, 4)
    res = cluster_jaccard("kmeans", easy_data, 4, n_rounds=5, reference=ref)
    assert len(res) == 4 and (res["mean_jaccard"] > 0.9).all()


def test_replay_script_uses_evidence_profile():
    cfg = build_config("data.csv", ["x1"], "robust", ["kmeans"], 2, 6, 42, 10, "kmeans", 4,
                       missing="median", pca=2, log1p=True, n_rounds=20, null="both",
                       thresholds={"z": 2.5, "min_indices": 2, "stability": 0.8, "agreement": 0.8})
    text = script_text(cfg)
    compile(text, "replay.py", "exec")
    for needle in ("evidence_profile", "summarize", "log1p=True", "both", "2.5", "pca=2", "RULE"):
        assert needle in text


def test_save_json_records_parameter_sources(tmp_path):
    cfg = build_config("data.csv", ["x1"], "standard", ["kmeans"], 2, 6, 42, 10, "kmeans", 4)
    path = tmp_path / "session.json"
    save_json(cfg, str(path), {"verdict": "No evidence of clusters", "reason": "r",
                               "best_k": None, "candidates": []})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["parameters"]["stability"]["source"]
    assert data["verdict"]["label"] == "No evidence of clusters"
    
def test_summarize_breaks_pac_ties_towards_the_smaller_k():
    prof = _prof([[4, 10, 10, 10, 0.95, 0.0, 0.9], [3, 10, 10, 10, 0.95, 0.0, 0.9]])
    assert summarize(prof)["best_k"] == 3
    
def test_decide_ambiguous_when_several_k_pass():          # identical rows: tie, not unique
    prof = _prof([[3, 10, 10, 10, 0.95, 0.05, 0.9], [4, 10, 10, 10, 0.95, 0.05, 0.9]])
    assert decide(prof)[0] == "Weak or ambiguous structure"

def test_decide_ambiguous_when_lowest_pac_is_not_the_index_favourite():
    prof = _prof([[3, 10, 10, 10, 0.95, 0.02, 0.9], [4, 9, 9, 20, 0.95, 0.01, 0.9]])
    assert summarize(prof, rule="pac")["verdict"] == "Weak or ambiguous structure"

def test_decide_clear_when_lowest_pac_and_index_majority_agree():
    prof = _prof([[3, 10, 10, 10, 0.95, 0.02, 0.9], [4, 12, 12, 9, 0.95, 0.01, 0.9]])
    s = summarize(prof, rule="pac")
    assert s["verdict"] == "Clear structure" and s["best_k"] == 4

def test_z_rule_picks_highest_mean_z_and_ties_go_to_smaller_k():
    prof = _prof([[3, 10, 10, 10, 0.95, 0.5, 0.9], [4, 20, 20, 20, 0.95, 0.0, 0.9],
                  [5, 20, 20, 20, 0.95, 0.0, 0.9]])
    assert pick_k(prof, [3, 4, 5], "z") == 4
    assert pick_k(prof, [3, 4, 5], "pac") == 4          # also tied: smaller k
    assert summarize(prof)["rule"] == "z"

def test_pick_k_rules_and_unknown_rule():
    prof = _prof([[3, 10, 10, 10, 0.90, 0.02, 0.9], [4, 5, 5, 5, 0.95, 0.01, 0.9]])
    assert pick_k(prof, [3, 4], "z") == 3 and pick_k(prof, [3, 4], "pac") == 4
    assert pick_k(prof, [3, 4], "smallest_stable") == 3
    assert pick_k(prof, [], "z") is None
    with pytest.raises(ValueError):
        pick_k(prof, [3, 4], "nonsense")