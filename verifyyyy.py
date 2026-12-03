# -*- coding: utf-8 -*-
"""

import numpy as np
from clustrust.core.calibrate import calibrated_sweep, verdict

X = np.random.default_rng(0).normal(size=(500, 2))   # data with NO clusters
cal = calibrated_sweep(X, k_range=range(2, 7), n_null=10)
print(verdict(cal))
print(cal[["algorithm", "k", "silhouette", "silhouette_z"]].head(10))



import pandas as pd
from sklearn.preprocessing import StandardScaler
from clustrust.core.calibrate import calibrated_sweep, verdict

X = StandardScaler().fit_transform(pd.read_csv("overlap_blobs.csv").to_numpy())
cal = calibrated_sweep(X, k_range=range(2, 7), n_null=10)
print(verdict(cal))
print(cal[["algorithm", "k", "silhouette", "silhouette_z"]].head(10))

import numpy as np, pandas as pd
pd.DataFrame(np.random.default_rng(0).normal(size=(500, 2)), columns=["x1", "x2"]).to_csv("noise.csv", index=False)


import pandas as pd
from sklearn.preprocessing import StandardScaler
from clustrust.core.evidence import evidence_profile, decide

X = StandardScaler().fit_transform(pd.read_csv("examples/noise/noise.csv").to_numpy())
prof, cal = evidence_profile(X, k_range=range(2, 7), n_null=10, n_rounds=15)
prof.round(3).to_csv("examples/noise/evidence_profile.csv", index=False)
print(decide(prof))


import pandas as pd
df = pd.read_csv("benchmarks/benchmark_run1_raw.csv")
df["correct"] = df["best_k"] == df["k_true"]
print(df.groupby(["scenario", "verdict"]).agg(n=("seed", "size"), best_k_correct=("correct", "sum")))
print(df.groupby("scenario")["best_k"].value_counts().unstack(fill_value=0))

import numpy as np, pandas as pd
pd.DataFrame(np.random.default_rng(1).uniform(size=(500, 3)),
             columns=["x1", "x2", "x3"]).to_csv("examples/noise_uniform/noise_uniform.csv", index=False)

"""
