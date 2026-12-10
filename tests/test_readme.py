from pathlib import Path
import pandas as pd
import clustrust.core.evidence as ev

def test_paper_snippet(monkeypatch):
    # 1. Point to the folder containing wine.csv
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.chdir(repo_root / "examples" / "wine")

    # 2. Fake evidence_profile so no heavy clustering math runs
    def fake_evidence_profile(X, k_range=range(2, 9)):
        dummy_prof = pd.DataFrame({
            "k": list(k_range),
            "silhouette_z": [0.0] * len(k_range),
            "calinski_harabasz_z": [0.0] * len(k_range),
            "davies_bouldin_z": [0.0] * len(k_range),
            "stability": [0.5] * len(k_range),
            "pac": [0.5] * len(k_range),
            "agreement": [0.5] * len(k_range),
        })
        return dummy_prof, {}

    monkeypatch.setattr(ev, "evidence_profile", fake_evidence_profile)

    # 3. Snippet from paper
    from clustrust.io.loaders import load_csv, prepare
    from clustrust.core.evidence import (evidence_profile,
    summarize)
    X, cols = prepare(load_csv("wine.csv"), scale="standard")
    prof, cal = evidence_profile(X, k_range=range(2, 9))
    print(summarize(prof)) # verdict, reason, best k
