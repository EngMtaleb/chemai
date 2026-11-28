"""The staleness test of page 43 (exam 2, fresh charge), repeated with way 6 (Physics + AI) as the sensor."""
import numpy as np, pandas as pd, runpy, io, contextlib
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path("all_inputs.py")
M, ss, U, T, L, base_of, PHYS, first_e = g["M"], g["ss"], g["U"], g["T"], g["L"], g["base_of"], g["PHYS"], g["first"]
def signed(mk):
    out = []
    for c in sorted(U.charge.unique()):
        tr, te = U[U.charge != c], U[(U.charge == c) & (U.ref_point == 0) & (U.eid != first_e[c])]
        if te.eid.nunique() < 3: continue
        m = mk().fit(tr); m.calibrate(c, base_of(c)); e = np.log(te.rate_meoh_mol_h_kg) - m.ln_f(te) - np.log(te.activity); out.append(e.groupby(te.eid).mean())
    return pd.concat(out)
first = T[T.order_in_experiment == 1].sort_values("t1"); last = T[T.order_in_experiment == T.periods_in_experiment].set_index("eid")
chain = {c: gg.eid.tolist() for c, gg in first.groupby("charge")}; truth = L[L.ref_point == 0].groupby("eid").activity.mean()
rows = []
for name, mk in {"way 5 physics": lambda: M(True, None, 0, 0), "way 6 Physics + AI": lambda: M(True, PHYS, 100, 1)}.items():
    es = signed(mk); E = pd.DataFrame({"eid": es.index, "err_sensor": es.to_numpy()}); E["truth"] = truth.reindex(E.eid).to_numpy(); E["sensor"] = np.exp(E.err_sensor) * E.truth
    E["charge"] = E.eid.map(first.set_index("eid").charge); E["pos"] = [chain[c].index(e) for e, c in zip(E.eid, E.charge)]
    rows.append(dict(sensor=name, age=0, method="sensor alone", n=len(E), median=round(np.median(ss.pct(E.err_sensor)), 2)))
    for lag in (1, 2, 4, 8):
        E["held"] = [last.loc[chain[r.charge][max(r.pos - lag, 0)], "activity"] if r.pos > 0 else np.nan for r in E.itertuples()]
        v = E.dropna(subset=["held"]).reset_index(drop=True); eh = np.log(v.held / v.truth); fused = []
        for i in range(len(v)):
            o = np.arange(len(v)) != i; wh, ws = 1 / np.mean(eh[o] ** 2), 1 / np.mean(v.err_sensor[o] ** 2)
            fused.append((wh * np.log(v.held[i]) + ws * np.log(v.sensor[i])) / (wh + ws) - np.log(v.truth[i]))
        rows.append(dict(sensor=name, age=lag, method="held / held+sensor", n=len(v), held=round(np.median(ss.pct(eh)), 2), median=round(np.median(ss.pct(np.array(fused))), 2)))
R = pd.DataFrame(rows); R.to_csv("stale6_scores.csv", index=False); print(R.to_string(index=False))
