"""Same exams, same inputs, same settings: sklearn gradient boosting against XGBoost, LightGBM and CatBoost."""
import numpy as np, pandas as pd, runpy, io, contextlib, warnings
warnings.filterwarnings("ignore")
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path("all_inputs.py")
M, exam1, exam2, FEED, REACTOR, PHYS = g["M"], g["exam1"], g["exam2"], g["FEED"], g["REACTOR"], g["PHYS"]
def make(lib, n, d):
    if lib == "sklearn": return GradientBoostingRegressor(n_estimators=n, max_depth=d, learning_rate=0.05, subsample=0.8, random_state=0)
    if lib == "XGBoost": return XGBRegressor(n_estimators=n, max_depth=d, learning_rate=0.05, subsample=0.8, min_child_weight=1, reg_lambda=1.0, random_state=0, n_jobs=1, verbosity=0)
    if lib == "LightGBM": return LGBMRegressor(n_estimators=n, max_depth=d, num_leaves=2 ** d, learning_rate=0.05, subsample=0.8, subsample_freq=1, min_child_samples=2, min_data_in_bin=1, random_state=0, n_jobs=1, verbose=-1)
    if lib == "CatBoost": return CatBoostRegressor(iterations=n, depth=d, learning_rate=0.05, subsample=0.8, bootstrap_type="Bernoulli", random_seed=0, verbose=0, thread_count=1)
class MB(M):
    def __init__(s, lib, phys, cols, n, depth): super().__init__(phys, cols, n, depth); s.lib = lib
    def _g_fit(s, D, y):
        base = 0
        if s.phys: s.lin = LinearRegression().fit(D[PHYS], y - D.ln_eq); base = s.lin.predict(D[PHYS]) + D.ln_eq
        s.m = make(s.lib, s.n, s.depth).fit(D[s.cols], np.asarray(y - base))
ROLES = {"way 3 · AI alone, feed settings": (False, FEED, 300, 3), "way 4 · AI alone, gas in reactor": (False, REACTOR, 300, 3), "way 5 · Physics + AI (adopted)": (True, PHYS, 100, 1)}
rows = []
for role, (ph, cols, n, d) in ROLES.items():
    for lib in ["sklearn", "XGBoost", "LightGBM", "CatBoost"]:
        mk = lambda: MB(lib, ph, cols, n, d); a, b = exam1(mk), exam2(mk)
        rows.append(dict(role=role, library=lib, n1=len(a), ex1_median=round(np.median(a), 2), ex1_mean=round(a.mean(), 2), n2=len(b), ex2_median=round(np.median(b), 2), ex2_mean=round(b.mean(), 2), ex2_worst=round(b.max(), 1), ex2_w10=int((b <= 10).sum())))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("boost_compare_scores.csv", index=False)
