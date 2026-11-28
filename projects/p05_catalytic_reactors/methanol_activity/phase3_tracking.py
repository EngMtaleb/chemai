#!/usr/bin/env python3
"""Phase 3: following the activity inside an experiment, and from one experiment to the next.

Usage:
    python phase3_tracking.py CLEAN_DIR

Protocol and rules: PROGRAM.md, "Phase 3 - protocol". Built on the phase 2 model mixing_refit, using only
its predictions for experiments it was not trained on (phase2_cache/mixing_refit.pkl).

Writes phase3_forecast.csv, phase3_transitions.csv and phase3_transition_scores.csv.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HORIZONS = {15: 10, 30: 20, 60: 40}          # minutes -> GC samples (one sample is about 92 s)
MIN_HISTORY = 5
ALPHAS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0)
BETAS = (0.0, 0.02, 0.05, 0.1)
DAMP = 0.9


def pct(x):
    return 100 * (np.exp(np.abs(np.asarray(x, dtype=float))) - 1)


def ape(log_ratio):
    """Plain absolute percentage error of a prediction whose ln(predicted / measured) is given."""
    return 100 * np.abs(np.exp(np.asarray(log_ratio, dtype=float)) - 1)


def gbr():
    return GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)


# ---- part A -------------------------------------------------------------------------------------------
def smooth(x, alpha, beta):
    """Level and damped trend after each sample (Holt). beta = 0 gives plain exponential smoothing."""
    level, trend = np.empty(len(x)), np.zeros(len(x))
    level[0] = x[0]
    for i in range(1, len(x)):
        prev = level[i - 1] + DAMP * trend[i - 1]
        level[i] = prev + alpha * (x[i] - prev)
        trend[i] = DAMP * trend[i - 1] + beta * (level[i] - level[i - 1] - DAMP * trend[i - 1]) if beta else 0.0
    return level, trend


def pairs(series, k):
    """Index pairs (now, k samples later) that are really k sampling intervals apart."""
    t = series["t"]
    i = np.arange(MIN_HISTORY, len(t) - k)
    dt = (t[i + k] - t[i]) / np.timedelta64(1, "s")
    ok = (dt > 0.8 * k * 92) & (dt < 1.25 * k * 92)
    return i[ok], i[ok] + k


def damped_sum(k):
    return DAMP * (1 - DAMP ** k) / (1 - DAMP)


def forecast_errors(series_list, k, alpha, beta):
    out = []
    for s in series_list:
        i, j = pairs(s, k)
        if len(i) == 0:
            continue
        level, trend = smooth(s["x"], alpha, beta)
        out.append(level[i] + damped_sum(k) * trend[i] - s["x"][j])
    return np.concatenate(out) if out else np.array([])


def features(s, i, k):
    x = s["x"]
    lvl, _ = smooth(x, 0.3, 0.0)
    back = np.maximum(i - 10, 0)
    return np.column_stack([x[i], lvl[i], x[i] - x[back], s["min"][i], np.full(len(i), s["a0"]), s["ctl"][i]])


def part_a(P, fold_of):
    series = {}
    for e, g in P[P.scored].sort_values("t").groupby("eid"):
        if len(g) > MIN_HISTORY + 10:
            series[e] = dict(eid=e, t=g.t.to_numpy(), x=np.log(g.measured / g.simulated.clip(lower=1e-9)).to_numpy(),
                             min=((g.t - g.t.iloc[0]).dt.total_seconds() / 60).to_numpy(),
                             ctl=g.control.to_numpy().astype(float), a0=float(g.a0.iloc[0]) if "a0" in g else 1.0)
    rows, per_exp = [], []
    for minutes, k in HORIZONS.items():
        err = {m: [] for m in ("open_loop", "last_gap", "smoothed", "trend", "boosted")}
        owner = []
        for f in sorted(set(fold_of.values())):
            train = [s for e, s in series.items() if fold_of[e] != f]
            test = [s for e, s in series.items() if fold_of[e] == f]
            a_best = min(ALPHAS, key=lambda a: ape(forecast_errors(train, 20, a, 0.0)).mean())
            ab_best = min(((a, b) for a in ALPHAS for b in BETAS),
                          key=lambda ab: ape(forecast_errors(train, 20, ab[0], ab[1])).mean())
            Xtr, ytr = [], []
            for s in train:
                i, j = pairs(s, k)
                if len(i):
                    Xtr.append(features(s, i, k)); ytr.append(s["x"][j] - s["x"][i])
            model = gbr().fit(np.vstack(Xtr), np.concatenate(ytr))
            for s in test:
                i, j = pairs(s, k)
                if len(i) == 0:
                    continue
                x = s["x"]
                lv1, _ = smooth(x, a_best, 0.0)
                lv2, tr2 = smooth(x, ab_best[0], ab_best[1])
                err["open_loop"].append(-x[j])
                err["last_gap"].append(x[i] - x[j])
                err["smoothed"].append(lv1[i] - x[j])
                err["trend"].append(lv2[i] + damped_sum(k) * tr2[i] - x[j])
                err["boosted"].append(x[i] + model.predict(features(s, i, k)) - x[j])
                owner.append(np.full(len(i), s["eid"]))
        owner = np.concatenate(owner)
        for m, parts in err.items():
            e = ape(np.concatenate(parts))
            by = pd.Series(e).groupby(owner).mean()
            rows.append(dict(horizon_min=minutes, method=m, n_forecasts=len(e), n_experiments=len(by), mape=e.mean(),
                             median_ape=np.median(e), mape_per_experiment=by.mean(),
                             experiments_above_10=int((by > 10).sum()), worst_experiment=by.max()))
            if minutes == 30:
                per_exp.append(by.rename(m))
    A = pd.DataFrame(rows)
    ref = A[A.horizon_min == 30].set_index("method").mape
    A["passes_rule_A"] = A.method.map(lambda m: bool(ref[m] <= 0.9 * ref["open_loop"] and ref[m] <= 0.9 * ref["last_gap"])
                                      if m not in ("open_loop", "last_gap") else False)
    return A, pd.concat(per_exp, axis=1)


# ---- part B -------------------------------------------------------------------------------------------
def part_b(clean_dir, P):
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    E = pd.read_csv(os.path.join(clean_dir, "experiments.csv"), parse_dates=["t_start", "t_end"]).set_index("eid")
    first = T[T.order_in_experiment == 1].sort_values("t1")
    last = T[T.order_in_experiment == T.periods_in_experiment].set_index("eid")
    S = P[P.scored & ~P.control].copy()
    S["x"] = np.log(S.measured / S.simulated.clip(lower=1e-9))
    rows = []
    for c, g in first.groupby("charge"):
        ids = g.eid.tolist()
        for a, b in zip(ids[:-1], ids[1:]):
            la, fb = last.loc[a], g.set_index("eid").loc[b]
            w = S[(S.eid == a) & (S.t > la.t1) & (S.t > E.loc[a, "t_end"] - pd.Timedelta(minutes=30))]
            a_first = T[(T.eid == a) & (T.order_in_experiment == 1)].activity.iloc[0]
            sens = a_first * np.exp(w.x.mean()) if len(w) >= 5 else np.nan
            rows.append(dict(charge=c, eid_from=a, eid_to=b, a_last=la.activity, a_next=fb.activity,
                             idle_d=(fb.t0 - E.loc[a, "t_end"]).total_seconds() / 86400,
                             h_after=(E.loc[a, "t_end"] - la.t1).total_seconds() / 3600,
                             missing_between=int(b[5:]) - int(a[5:]) - 1, a_sensor_end=sens))
    J = pd.DataFrame(rows)
    J["target"] = np.log(J.a_next / J.a_last)
    J["has_sensor"] = J.a_sensor_end.notna().astype(float)
    J["sensor_delta"] = np.log(J.a_sensor_end / J.a_last).fillna(0.0)
    J["sqrt_idle"], J["ln_a"] = np.sqrt(J.idle_d.clip(lower=0)), np.log(J.a_last)
    base = ["idle_d", "sqrt_idle", "h_after", "ln_a", "missing_between"]
    pred = {m: np.full(len(J), np.nan) for m in ("hold", "sensor_end", "ridge", "boosted", "ridge_sensor")}
    pred["hold"][:] = 0.0
    pred["sensor_end"][:] = J.sensor_delta
    for c in J.charge.unique():
        tr, te = J[J.charge != c], J[J.charge == c]
        if len(tr) < 10:
            continue
        for m, cols, mk in (("ridge", base, lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11)))),
                            ("boosted", base, gbr),
                            ("ridge_sensor", base + ["sensor_delta", "has_sensor"],
                             lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11))))):
            pred[m][te.index] = mk().fit(tr[cols], tr.target).predict(te[cols])
    scores = []
    for m, p in pred.items():
        J["err_" + m] = p - J.target
        for label, sel in (("all unseen charges", J.index), ("only transitions with a sensor reading", J.index[J.has_sensor == 1])):
            e = pct(J.loc[sel, "err_" + m].dropna())
            scores.append(dict(method=m, subset=label, n=len(e), median_abs_pct=np.median(e), mean_abs_pct=e.mean(),
                               within_10_pct=int((e <= 10).sum()), worst_pct=e.max()))
    B = pd.DataFrame(scores)
    ref = B[(B.method == "hold") & (B.subset == "all unseen charges")].iloc[0]
    B["passes_rule_B"] = (B.subset == "all unseen charges") & (B.method != "hold") \
        & (B.median_abs_pct < ref.median_abs_pct) & (B.mean_abs_pct < ref.mean_abs_pct)
    return J, B


def main(clean_dir):
    P, _ = pd.read_pickle(os.path.join(clean_dir, "phase2_cache", "mixing_refit.pkl"))
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"))
    P["a0"] = P.eid.map(T[T.order_in_experiment == 1].set_index("eid").activity)
    fold_of = P.groupby("eid").fold.first().to_dict()
    A, per_exp = part_a(P, fold_of)
    J, B = part_b(clean_dir, P)
    A.to_csv(os.path.join(clean_dir, "phase3_forecast.csv"), index=False)
    per_exp.to_csv(os.path.join(clean_dir, "phase3_forecast_by_experiment.csv"))
    J.to_csv(os.path.join(clean_dir, "phase3_transitions.csv"), index=False)
    B.to_csv(os.path.join(clean_dir, "phase3_transition_scores.csv"), index=False)
    pd.set_option("display.width", 230)
    print("PART A - forecast of the methanol measurement inside an experiment")
    print(A.round(2).to_string(index=False))
    worst = per_exp.sort_values("open_loop", ascending=False).head(6)
    print("the six experiments the open loop gets most wrong, MAPE at 30 min:")
    print(worst.round(1).to_string())
    print("\nPART B - the first control run of the next experiment (charge never seen)")
    print(B.round(2).to_string(index=False))
    print("transitions: %d | with a sensor reading at the end of the previous experiment: %d"
          % (len(J), int(J.has_sensor.sum())))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
