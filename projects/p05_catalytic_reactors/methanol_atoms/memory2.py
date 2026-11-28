"""Project 8, phase 12: two-time-scale memory of the gas, and the settled value of every period.

    python memory2.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import classic
import memory as M

HERE = os.path.dirname(os.path.abspath(__file__))
LATE = M.LATE_MIN / 60.0
X0 = np.array([np.log(0.4), np.log(4.0), 0.02, 0.02, 0.0])          # ln tau1 (h), ln tau2 (h), G1, G2, stand-by state


def experiments():
    """Per experiment: the list of periods with their times (hours from the first period), gas ratio and curve."""
    D, G = M.load()
    D["x1"] = np.log(D.p_co_bar.clip(lower=1e-3) / D.p_co2_bar.clip(lower=1e-3))
    out = {}
    for e, d in D.groupby("eid"):
        if e not in G:
            continue
        g, t_ref, per = G[e], d.t0.iloc[0], []
        for r in d.itertuples():
            w = g[(g.t >= r.t0) & (g.t <= r.t1)]
            h = (w.t - r.t0).dt.total_seconds().to_numpy() / 3600
            per.append(dict(seg=r.segment_id, start=(r.t0 - t_ref).total_seconds() / 3600, end=(r.t1 - t_ref).total_seconds() / 3600,
                            x1=r.x1, h=h, y=np.log(w.y_meoh.to_numpy())))
        out[e] = dict(periods=per, mixed=bool((d.feed_type == "co_and_co2").all()), charge=int(d.charge.iloc[0]))
    return D, out


def correction(per, theta):
    """For each period: ln(rate / settled rate) at its GC times, with the two states carried through the experiment."""
    tau, gain, s = np.exp(theta[:2]), theta[2:4], np.array([theta[4], theta[4]])
    out, clock = [], per[0]["start"]
    for p in per:
        s = p["x1"] + (s - p["x1"]) * np.exp(-(p["start"] - clock) / tau)       # the gap: already under the gas of this period
        dev = (s - p["x1"])[None, :] * np.exp(-p["h"][:, None] / tau[None, :])
        out.append(dev @ gain)
        s = p["x1"] + (s - p["x1"]) * np.exp(-(p["end"] - p["start"]) / tau)
        clock = p["end"]
    return out


def residuals(theta, exps):
    res = []
    for e in exps:
        for p, c in zip(e["periods"], correction(e["periods"], theta)):
            late = p["h"] >= LATE
            if late.sum() >= M.NEED_POINTS:
                r = (p["y"] - c)[late]
                res.append(r - r.mean())
    return np.concatenate(res)


SLOW_MAX = [100.0]          # upper bound of the slow time constant (h); 0 switches the slow state off


def fit(exps):
    best = None
    one = SLOW_MAX[0] <= 0
    hi2 = np.log(1.0) if one else np.log(SLOW_MAX[0])
    for t1, t2 in ((0.3, 3.0), (0.6, 8.0), (0.2, 1.5)):               # a few starts: the problem has more than one basin
        x0 = X0.copy(); x0[:2] = np.log([t1, min(t2, np.exp(hi2) * 0.9)])
        lo = [np.log(0.05), np.log(0.5), -1, -1e-12 if one else -1, -8]
        hi = [np.log(2.0), hi2, 1, 1e-12 if one else 1, 8]
        if one:
            x0[3] = 0.0
        sol = least_squares(residuals, x0, args=(exps,), bounds=(lo, hi))
        if best is None or sol.cost < best.cost:
            best = sol
    return best.x


def slope(h, y):
    late = h >= LATE
    if late.sum() < M.NEED_POINTS or h[late][-1] - h[late][0] < M.NEED_MIN / 60:
        return np.nan
    return 100 * np.polyfit(h[late], y[late], 1)[0]


def out_of_fold(E, groups=8):
    """Each experiment corrected with numbers fitted on the other groups. Returns one row per period."""
    names = sorted(e for e in E if E[e]["mixed"])
    rows, thetas = [], []
    for k in range(groups):
        test = names[k::groups]
        theta = fit([E[e] for e in names if e not in test])
        thetas.append(theta)
        for e in test:
            for p, c in zip(E[e]["periods"], correction(E[e]["periods"], theta)):
                late = p["h"] >= LATE
                use = late if late.sum() >= M.NEED_POINTS else np.ones(len(p["h"]), bool)
                rows.append(dict(segment_id=p["seg"], eid=e, drift_before=slope(p["h"], p["y"]), drift_after=slope(p["h"], p["y"] - c),
                                 ln_mean=float(np.log(np.mean(np.exp(p["y"])))) if len(p["y"]) else np.nan,
                                 ln_settled=float(np.mean((p["y"] - c)[use])) if use.sum() else np.nan,
                                 ln_late_mean=float(np.mean(p["y"][use])) if use.sum() else np.nan,
                                 factor_all=float(np.exp(-np.mean(c))) if len(c) else np.nan))
    T = pd.DataFrame(rows)
    T["factor"] = np.exp(T.ln_settled - T.ln_late_mean)               # settled rate / measured rate (late part of the period)
    return T, np.array(thetas)


def settled_table(D, T):
    """The modelling table of phase 1 with settled rates: each period by its own factor, its activity by the mean
    factor of the control runs of its experiment."""
    U = classic.load(f"{HERE}/data/model_table.csv")
    f = T.set_index("segment_id").factor
    ctrl = D[D.ref_point == 1].assign(f=lambda d: d.segment_id.map(f)).groupby("eid").f.mean()
    fp = U.segment_id.map(f).fillna(1.0).to_numpy()
    fa = U.eid.map(ctrl).fillna(1.0).to_numpy()
    V_ = U.copy()
    V_["rate_fresh"] = U.rate_fresh.to_numpy() * fp / fa
    return U, V_, fp, fa


def repeats_settled(U):
    out = []
    for _, g in U[U.ref_point == 0].groupby("eid"):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g.iloc[i], g.iloc[j]
                if abs(a.t_k - b.t_k) <= 1.0 and all(abs(np.log(a[c] / b[c])) <= 0.02 for c in ("p_co_bar", "p_co2_bar", "p_h2_bar")):
                    out.append(100 * abs(a.rate_fresh - b.rate_fresh) / (0.5 * (a.rate_fresh + b.rate_fresh)))
    return np.array(out)


def scores(U):
    test = (U.ref_point == 0).to_numpy()
    truth = U.rate_fresh.to_numpy()
    pl = classic.power_law_loeo(U)
    gr = classic.calibrated(classic.graaf(U.t_k.to_numpy(), classic.gas(U)) * 3600, U)
    return dict(power_law=classic.err(pl[test], truth[test]), graaf=classic.err(gr[test], truth[test]))


def sensor(T):
    """Activity read from the rate, on settled and on unsettled CO + CO2 periods, before and after the correction of
    the rate over the whole period. The power law is fitted on the settled periods of the other experiments."""
    D = pd.read_csv(f"{HERE}/data/model_table.csv")
    A = D[(D.feed_type == "co_and_co2") & D.activity.notna()].reset_index(drop=True).copy()
    for c in ("co", "co2", "h2"):
        A["ln_p_" + c] = np.log(A[f"p_{c}_bar"])
    A["ln_eq"] = np.log((1 - A.eq_co).clip(lower=0.05))
    A["f"] = A.segment_id.map(T.set_index("segment_id").factor_all).fillna(1.0)
    X = lambda d: np.column_stack([d.inv_t, d.ln_p_co, d.ln_p_co2, d.ln_p_h2] + [(d.charge == c).astype(float) for c in sorted(A.charge.unique())])
    rows = []
    for e in A.eid.unique():
        tr, te = A[(A.eid != e) & (A.settled == 1)], A[A.eid == e]
        b = np.linalg.lstsq(X(tr), np.log(tr.rate_meoh_mol_h_kg / tr.activity) - tr.ln_eq, rcond=None)[0]
        fresh = np.exp(X(te) @ b + te.ln_eq.to_numpy())
        for raw, lab in ((te.rate_meoh_mol_h_kg.to_numpy(), "before"), ((te.rate_meoh_mol_h_kg * te.f).to_numpy(), "after")):
            rows.append(pd.DataFrame(dict(segment_id=te.segment_id, settled=te.settled, ref_point=te.ref_point, when=lab,
                                          err=100 * np.abs(raw / fresh / te.activity.to_numpy() - 1), size=100 * np.abs(te.f.to_numpy() - 1))))
    R = pd.concat(rows)
    R = R[R.ref_point == 0]                                          # at the reference point the label is the reading itself
    return R.groupby(["settled", "when"]).err.agg(["median", "mean", "count"]), R


def main():
    D, E = experiments()
    T, thetas = out_of_fold(E)
    U, S, fp, fa = settled_table(D, T)
    full = fit([E[e] for e in E if E[e]["mixed"]])
    res = dict(periods=T, thetas=thetas, theta=full,
               tau=np.exp(full[:2]), gains=full[2:4], standby=full[4],
               n1=dict(periods=int(T.drift_before.notna().sum()), before=float(T.drift_before.abs().median()), after=float(T.drift_after.abs().median())),
               n2=dict(before=repeats_settled(U), after=repeats_settled(S)),
               n3=dict(before=scores(U), after=scores(S)),
               size=dict(period=float(np.median(100 * np.abs(fp[(U.ref_point == 0).to_numpy()] - 1))),
                         activity=float(np.median(100 * np.abs(fa[(U.ref_point == 0).to_numpy()] - 1))),
                         corrected=int((fp != 1).sum()), of=len(U)))
    res["sensor"], res["sensor_rows"] = sensor(T)
    return res


if __name__ == "__main__":
    r = main()
    print("tau (h)", np.round(r["tau"], 2), "gains", np.round(r["gains"], 4), "stand-by", round(float(r["standby"]), 2))
    print("N1", r["n1"]); print("N2", np.median(r["n2"]["before"]).round(2), np.median(r["n2"]["after"]).round(2), len(r["n2"]["after"]))
    print("N3", r["n3"]); print("size", r["size"])
