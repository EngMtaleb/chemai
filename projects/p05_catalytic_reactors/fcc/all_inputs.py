import numpy as np, pandas as pd, runpy, io, contextlib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path("attack_hybrid.py")
ss, U, T, L, base_of = g["ss"], g["U"], g["T"], g["L"], g["base_of"]
FEED, REACTOR, PHYS = ss.FEED, ss.REACTOR, ss.PHYS
ALL = list(dict.fromkeys(FEED + REACTOR + PHYS))
class M:
    def __init__(s, phys, cols, n, depth): s.phys, s.cols, s.n, s.depth = phys, cols, n, depth
    def _g_fit(s, D, y):
        base = 0
        if s.phys: s.lin = LinearRegression().fit(D[PHYS], y - D.ln_eq); base = s.lin.predict(D[PHYS]) + D.ln_eq
        s.m = GradientBoostingRegressor(n_estimators=s.n, max_depth=s.depth, learning_rate=0.05, subsample=0.8, random_state=0).fit(D[s.cols], y - base) if s.cols else None
    def g(s, D):
        out = (s.lin.predict(D[PHYS]) + D.ln_eq.to_numpy()) if s.phys else 0
        return out + (s.m.predict(D[s.cols]) if s.m is not None else 0)
    def fit(s, D):
        y = D.ln_rate_per_activity.to_numpy(); off = pd.Series(0.0, index=D.index)
        for _ in range(3):
            s._g_fit(D, y - off.to_numpy()); res = pd.Series(y - s.g(D), index=D.index); s.offset = res.groupby(D.charge).mean().to_dict(); off = D.charge.map(s.offset)
        return s
    def calibrate(s, c, base): s.offset[c] = float(np.log(base.rate_meoh_mol_h_kg.iloc[0]) - s.g(base)[0])
    def ln_f(s, D): return s.g(D) + D.charge.map(s.offset).to_numpy()
first = T[T.order_in_experiment == 1].sort_values("t1").groupby("charge").eid.first().to_dict()
def exam1(mk):
    out = {}
    for e in U.eid.unique():
        tr, te = U[U.eid != e], U[(U.eid == e) & (U.ref_point == 0)]
        if len(te) == 0 or te.charge.iloc[0] not in set(tr.charge): continue
        m = mk().fit(tr); out[e] = float(np.mean(np.log(te.rate_meoh_mol_h_kg) - m.ln_f(te) - np.log(te.activity)))
    return ss.pct(np.array(list(out.values())))
def exam2(mk):
    out = []
    for c in sorted(U.charge.unique()):
        tr, te = U[U.charge != c], U[(U.charge == c) & (U.ref_point == 0) & (U.eid != first[c])]
        if te.eid.nunique() < 3: continue
        m = mk().fit(tr); m.calibrate(c, base_of(c)); e = np.log(te.rate_meoh_mol_h_kg) - m.ln_f(te) - np.log(te.activity); out.append(e.groupby(te.eid).mean())
    return ss.pct(pd.concat(out).to_numpy())
V = {"physics": lambda: M(True, None, 0, 0), "AI alone, feed settings": lambda: M(False, FEED, 300, 3), "AI alone, gas in reactor": lambda: M(False, REACTOR, 300, 3), "AI alone, ALL inputs": lambda: M(False, ALL, 300, 3),
     "Physics + AI old (depth 2, raw pressures)": lambda: M(True, REACTOR + ["p_bar"], 200, 2), "Physics + AI simple (stumps, law variables)": lambda: M(True, PHYS, 100, 1), "Physics + AI simple, ALL inputs": lambda: M(True, ALL, 100, 1)}
rows = []
for k, mk in V.items():
    a, b = exam1(mk), exam2(mk); rows.append(dict(model=k, n1=len(a), ex1_median=round(np.median(a), 2), ex1_mean=round(a.mean(), 2), ex1_worst=round(a.max(), 1), ex1_w10=int((a <= 10).sum()), n2=len(b), ex2_median=round(np.median(b), 2), ex2_mean=round(b.mean(), 2), ex2_worst=round(b.max(), 1), ex2_w10=int((b <= 10).sum())))
R = pd.DataFrame(rows); R.to_csv("all_inputs_scores.csv", index=False); print(R.to_string(index=False))
