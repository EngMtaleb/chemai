import os
"""Attack round on the activity sensor for a catalyst charge never seen (exam 2).
Rule, written before the run: a hybrid variant is chosen ONLY by an inner test on the training charges
(fit on one training charge, calibrate the other with its first control run, score it; both directions).
The 25 test experiments never choose anything. Every variant's test score is reported."""
import sys, importlib.util, itertools, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings("ignore")
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "methanol_activity")
spec = importlib.util.spec_from_file_location("ss", HERE + "/soft_sensor.py"); ss = importlib.util.module_from_spec(spec); spec.loader.exec_module(ss)
PHYS, REACTOR = ss.PHYS, ss.REACTOR

def learner(kind):
    if kind == "gbr_orig": return GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0), REACTOR + ["p_bar"]
    if kind == "gbr_stumps": return GradientBoostingRegressor(n_estimators=100, max_depth=1, learning_rate=0.05, subsample=0.8, random_state=0), PHYS
    if kind == "gp": return make_pipeline(StandardScaler(), GaussianProcessRegressor(ConstantKernel(0.05) * RBF(length_scale=[1.0] * 4) + WhiteKernel(0.01), normalize_y=False, n_restarts_optimizer=2, random_state=0)), PHYS
    if kind == "quad": return make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=3.0)), PHYS
    raise ValueError(kind)

class Hyb:
    """ln(rate/activity) = rate law + lam * learner(residual) + offset of the charge."""
    def __init__(self, kind, lam): self.kind, self.lam = kind, lam
    def _g_fit(self, D, y):
        self.lin = LinearRegression().fit(D[PHYS], y - D.ln_eq)
        if self.lam > 0:
            self.m, self.cols = learner(self.kind)
            self.m.fit(D[self.cols], y - (self.lin.predict(D[PHYS]) + D.ln_eq))
    def g(self, D):
        out = self.lin.predict(D[PHYS]) + D.ln_eq.to_numpy()
        return out + (self.lam * self.m.predict(D[self.cols]) if self.lam > 0 else 0)
    def fit(self, D):
        y = D.ln_rate_per_activity.to_numpy(); off = pd.Series(0.0, index=D.index)
        for _ in range(3):
            self._g_fit(D, y - off.to_numpy()); res = pd.Series(y - self.g(D), index=D.index)
            self.offset = res.groupby(D.charge).mean().to_dict(); off = D.charge.map(self.offset)
        return self
    def calibrate(self, c, base): self.offset[c] = float(np.log(base.rate_meoh_mol_h_kg.iloc[0]) - self.g(base)[0])
    def ln_f(self, D): return self.g(D) + D.charge.map(self.offset).to_numpy()

D = ss.prepare(pd.read_csv(HERE + "/out/model_table.csv", parse_dates=["t0", "t1"])); T = pd.read_csv(HERE + "/out/activity_timeline.csv", parse_dates=["t0", "t1"])
L = D[D.activity.notna()]; U = L[(L.settled == 1) & (L.feed_type == "co_and_co2")].reset_index(drop=True)
def base_of(c): return L[L.segment_id == T[(T.charge == c) & (T.is_base == 1)].segment_id.iloc[0]]
def run(make, tr, c):
    te = U[U.charge == c]; rest = te[te.ref_point == 0]; m = make().fit(tr); m.calibrate(c, base_of(c))
    e = np.log(rest.rate_meoh_mol_h_kg / np.exp(m.ln_f(rest)) / rest.activity); return e.groupby(rest.eid).mean()
KINDS, LAMS = ["gbr_orig", "gbr_stumps", "gp", "quad"], [0.25, 0.5, 0.75, 1.0]
CFG = [("physics", 0.0)] + list(itertools.product(KINDS, LAMS))
charges = [c for c in sorted(U.charge.unique()) if (U[(U.charge == c)].ref_point == 0).sum() >= 3]
print("charges", charges, {c: int(U[(U.charge == c) & (U.ref_point == 0)].eid.nunique()) for c in charges})
test, inner_pick = {cfg: [] for cfg in CFG}, {}
chosen = {"best_of_all": [], **{k: [] for k in KINDS}}
for c in charges:
    tr = U[U.charge != c]; tc = sorted(tr.charge.unique())
    inner = {}
    for cfg in CFG:
        mk = (lambda cfg=cfg: Hyb(cfg[0] if cfg[0] != "physics" else "quad", cfg[1]))
        test[cfg].append(run(mk, tr, c))
        sc = []
        for a in tc:
            b_tr = tr[tr.charge != a]
            if (U[(U.charge == a)].ref_point == 0).sum() < 3 or len(b_tr) < 8: continue
            sc.append(np.median(ss.pct(run(mk, b_tr, a).to_numpy())))
        inner[cfg] = np.mean(sc) if sc else np.nan
    best = min(inner, key=lambda k: inner[k]); inner_pick[c] = (best, {k: round(v, 1) for k, v in inner.items()})
    chosen["best_of_all"].append(test[best][-1])
    for k in KINDS:
        bk = min([cfg for cfg in CFG if cfg[0] in (k, "physics")], key=lambda q: inner[q]); chosen[k].append(test[bk][-1])
    print("test charge", c, "inner pick:", best)
def summ(lst):
    e = ss.pct(pd.concat(lst).to_numpy()); return dict(n=len(e), median=round(np.median(e), 1), mean=round(np.mean(e), 1), within10=int((e <= 10).sum()), worst=round(e.max(), 0))
rows = [dict(variant=f"{k} lam={l}", **summ(v)) for (k, l), v in test.items()] + [dict(variant="CHOSEN by inner test: " + k, **summ(v)) for k, v in chosen.items()]
R = pd.DataFrame(rows); R.to_csv("attack_hybrid_scores.csv", index=False); print(R.to_string(index=False))
for c, (b, inn) in inner_pick.items(): print(c, b, inn)
