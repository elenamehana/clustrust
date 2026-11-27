# -*- coding: utf-8 -*-
"""

import numpy as np
from cluster_explorer.core.calibrate import calibrated_sweep, verdict

X = np.random.default_rng(0).normal(size=(500, 2))   # data with NO clusters
cal = calibrated_sweep(X, k_range=range(2, 7), n_null=10)
print(verdict(cal))
print(cal[["algorithm", "k", "silhouette", "silhouette_z"]].head(10))



import pandas as pd
from sklearn.preprocessing import StandardScaler
from cluster_explorer.core.calibrate import calibrated_sweep, verdict

X = StandardScaler().fit_transform(pd.read_csv("overlap_blobs.csv").to_numpy())
cal = calibrated_sweep(X, k_range=range(2, 7), n_null=10)
print(verdict(cal))
print(cal[["algorithm", "k", "silhouette", "silhouette_z"]].head(10))

import numpy as np, pandas as pd
pd.DataFrame(np.random.default_rng(0).normal(size=(500, 2)), columns=["x1", "x2"]).to_csv("noise.csv", index=False)

"""
import pandas as pd
from sklearn.preprocessing import StandardScaler
from cluster_explorer.core.evidence import evidence_profile, decide

X = StandardScaler().fit_transform(pd.read_csv("C:/Users/ABM/Documents/cluster-explorer/examples/noise/noise.csv").to_numpy())
# for the second run use "overlap_blobs" instead (put the file in Spyder's working folder)

prof, cal = evidence_profile(X, k_range=range(2, 7), n_null=10, n_rounds=15)
#pd.set_option("display.max_columns", None)
#pd.set_option("display.width", 200)
#print(prof.round(3))
#print(decide(prof))
prof.round(3).to_csv("evidence_noise.csv", index=False)