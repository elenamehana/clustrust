import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score

from cluster_explorer.core.algorithms import get_labels
from cluster_explorer.core.indices import score
from cluster_explorer.core.stability import stability, cluster_jaccard
from cluster_explorer.io.loaders import numeric_frame, prepare
from cluster_explorer.core.runner import sweep, stability_sweep
from cluster_explorer.core.consensus import consensus, pac, point_confidence
from cluster_explorer.core.calibrate import calibrated_sweep, verdict
from cluster_explorer.io.export import build_config, script_text
from cluster_explorer.core.agreement import agreement
from cluster_explorer.core.tendency import hopkins, tendency_check
from cluster_explorer.core.profiles import cluster_profiles
from cluster_explorer.core.evidence import evidence_profile, decide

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
    
def test_null_data_gets_no_clusters_verdict():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    cal = calibrated_sweep(X, algorithms=("kmeans",), k_range=range(2, 6), n_null=10)
    assert verdict(cal)[0] == "No evidence of clusters"


def test_blobs_get_a_structure_verdict():
    X, _ = make_blobs(n_samples=300, centers=4, random_state=42)
    X = StandardScaler().fit_transform(X)
    cal = calibrated_sweep(X, algorithms=("kmeans",), k_range=range(2, 6), n_null=10)
    assert verdict(cal)[0] != "No evidence of clusters"
    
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


def test_decide_ambiguous_when_several_k_pass():
    prof = _prof([[3, 10, 10, 10, 0.95, 0.05, 0.9],
                  [4, 10, 10, 10, 0.95, 0.05, 0.9]])
    assert decide(prof)[0] == "Weak or ambiguous structure"


def test_decide_names_the_closest_k_when_none_passes():
    prof = _prof([[3, 10, 10, 10, 0.5, 0.05, 0.9],
                  [4, 1, 1, 1, 0.5, 0.5, 0.5]])
    v, reason = decide(prof)
    assert v == "Weak or ambiguous structure"
    assert "k=3 fails only stability" in reason