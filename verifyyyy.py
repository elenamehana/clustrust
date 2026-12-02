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


"""
import numpy as np, pandas as pd
pd.DataFrame(np.random.default_rng(1).uniform(size=(500, 3)),
             columns=["x1", "x2", "x3"]).to_csv("examples/noise_uniform/noise_uniform.csv", index=False)