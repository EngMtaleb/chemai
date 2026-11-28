#!/usr/bin/env python3
"""Step 5: a soft sensor for catalyst activity, tested on experiments it has not seen.

Usage:
    python soft_sensor.py CLEAN_DIR

Idea
    A steady period gives the methanol rate r and the gas the catalyst sees. With a model of the
    rate at activity 1, f(T, partial pressures), the activity follows without a control run:
        activity = r / f
    Four models of ln f are compared:
        ml_feed     gradient boosting on what the operator sets (T, P, space velocity, feed fractions)
        ml_reactor  gradient boosting on what the catalyst sees (T, p_CO, p_CO2, p_H2)
        physics     Arrhenius x power law in p_CO, p_CO2, p_H2 x distance from equilibrium
        hybrid      physics + gradient boosting on what physics leaves unexplained   (headline model)
    Every model has one offset per catalyst charge. A new charge gets its offset from its first
    control run, which defines activity = 1 anyway.

Declared test (fixed before the results below were produced; an earlier quick trial exists and is
reported in the write-up)
    * Modelling set: settled periods, feed with both CO and CO2, experiments that have a control run.
    * Leave one experiment out: the model never sees any period of the experiment it is scored on.
    * The sensor is scored only on periods that are NOT control runs, against the control-run
      activity of the same experiment.
    * Leave one charge out: train on the other charges, calibrate on the first control run only.
    * Baselines on the same experiments: mean activity of the other experiments; a deactivation law
      in time fitted on the other experiments; the last control run of the previous experiment.
    * Hyper-parameters are fixed here and not tuned on any test fold.
    * 90 % range: from the errors of an inner leave-one-experiment-out loop that excludes the
      scored experiment (conformal).
    * Envelope: a period is "outside" when its distance to the nearest training period, in
      (1/T, ln p_CO, ln p_CO2, ln p_H2), exceeds the 95th percentile of that distance in training.

Outputs: sensor_periods.csv, sensor_experiments.csv, sensor_scores.csv, sensor_charge_out.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")
FEED = ["t_reactor_c", "p_bar", "whsv_mol_h_kg", "x_co", "x_co2", "x_h2"]
REACTOR = ["t_reactor_c", "p_co_bar", "p_co2_bar", "p_h2_bar"]
PHYS = ["inv_t", "ln_p_co", "ln_p_co2", "ln_p_h2"]
MODELS = ["ml_feed", "ml_reactor", "physics", "hybrid"]
HEADLINE = "hybrid"


def gbr(n=300, depth=3):
    return GradientBoostingRegressor(n_estimators=n, max_depth=depth, learning_rate=0.05, subsample=0.8,
                                     random_state=0)


class RateModel:
    """ln(rate / activity) = g(conditions) + offset of the catalyst charge."""

    def __init__(self, kind):
        self.kind = kind

    def _g_fit(self, D, y):
        if self.kind in ("ml_feed", "ml_reactor"):
            self.m = gbr().fit(D[FEED if self.kind == "ml_feed" else REACTOR], y)
        else:
            self.lin = LinearRegression().fit(D[PHYS], y - D.ln_eq)
            if self.kind == "hybrid":
                res = y - (self.lin.predict(D[PHYS]) + D.ln_eq)
                self.m = gbr(200, 2).fit(D[REACTOR + ["p_bar"]], res)

    def g(self, D):
        if self.kind in ("ml_feed", "ml_reactor"):
            return self.m.predict(D[FEED if self.kind == "ml_feed" else REACTOR])
        out = self.lin.predict(D[PHYS]) + D.ln_eq.to_numpy()
        if self.kind == "hybrid":
            out = out + self.m.predict(D[REACTOR + ["p_bar"]])
        return out

    def fit(self, D):
        y = D.ln_rate_per_activity.to_numpy()
        off = pd.Series(0.0, index=D.index)
        for _ in range(3):                      # alternate: conditions model, then charge offsets
            self._g_fit(D, y - off.to_numpy())
            res = pd.Series(y - self.g(D), index=D.index)
            self.offset = res.groupby(D.charge).mean().to_dict()
            off = D.charge.map(self.offset)
        return self

    def calibrate(self, charge, base_row):
        """Offset of an unseen charge from its first control run (activity = 1 by definition)."""
        self.offset[charge] = float(np.log(base_row.rate_meoh_mol_h_kg.iloc[0]) - self.g(base_row)[0])

    def ln_f(self, D):
        return self.g(D) + D.charge.map(self.offset).to_numpy()


def prepare(D):
    D = D.copy()
    for c in ("co", "co2", "h2"):
        D["ln_p_" + c] = np.log(D["p_%s_bar" % c].clip(lower=1e-4))
    D["ln_eq"] = np.log((1 - D.eq_co).clip(lower=0.05))
    return D


def nn_distance(train, test):
    mu, sd = train[PHYS].mean(), train[PHYS].std()
    a, b = ((train[PHYS] - mu) / sd).to_numpy(), ((test[PHYS] - mu) / sd).to_numpy()
    d_test = np.sqrt(((b[:, None, :] - a[None, :, :]) ** 2).sum(-1)).min(1)
    dd = np.sqrt(((a[:, None, :] - a[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(dd, np.inf)
    # distance to the nearest period of ANOTHER experiment, so repeats inside one experiment do not count
    other = train.eid.to_numpy()[:, None] != train.eid.to_numpy()[None, :]
    d_train = np.where(other, dd, np.inf).min(1)
    return d_test, np.percentile(d_train, 95)


def law(t, k, m):
    return (1 + k * t) ** (-m)


def fit_law(t, a):
    try:
        p, _ = curve_fit(law, t, a, p0=[1.0, 0.5], bounds=([1e-3, 0.05], [50, 5]), maxfev=5000)
        return p
    except Exception:
        return None


def pct(x):
    return 100 * (np.exp(np.abs(x)) - 1)


def score(err_ln, truth=None, est=None):
    e = pct(np.asarray(err_ln))
    out = dict(n=len(e), median_abs_pct=np.median(e), mean_abs_pct=np.mean(e),
               within_10_pct=int((e <= 10).sum()), within_20_pct=int((e <= 20).sum()))
    if truth is not None:
        out["rank_corr"] = spearmanr(truth, est)[0]
    return out


def sensor_loeo(U, kinds, eids=None):
    """Leave one experiment out. Returns one row per period with ln f of every model."""
    rows = []
    for e in (eids if eids is not None else U.eid.unique()):
        tr, te = U[U.eid != e], U[U.eid == e]
        if te.charge.iloc[0] not in set(tr.charge):
            continue
        rec = te[["segment_id", "eid", "charge", "ref_point", "activity", "rate_meoh_mol_h_kg", "t1"]].copy()
        for kname in kinds:
            rec["lnf_" + kname] = RateModel(kname).fit(tr).ln_f(te)
        d, thr = nn_distance(tr, te)
        rec["nn_dist"], rec["nn_limit"] = d, thr
        rows.append(rec)
    R = pd.concat(rows, ignore_index=True)
    for kname in kinds:
        R["act_" + kname] = R.rate_meoh_mol_h_kg / np.exp(R["lnf_" + kname])
        R["err_" + kname] = np.log(R["act_" + kname] / R.activity)
    R["outside"] = (R.nn_dist > R.nn_limit).astype(int)
    return R


def per_experiment(R, kinds):
    N = R[R.ref_point == 0]
    X = N.groupby("eid").agg(charge=("charge", "first"), n_periods=("activity", "size"),
                             activity=("activity", "mean"), outside=("outside", "max"))
    for kname in kinds:
        X["est_" + kname] = np.exp(N.groupby("eid")["act_" + kname].apply(lambda s: np.log(s).mean()))
        X["err_" + kname] = np.log(X["est_" + kname] / X.activity)
    return X.reset_index()


def main(clean_dir):
    D = prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    L = D[D.activity.notna()]
    U = L[(L.settled == 1) & (L.feed_type == "co_and_co2")].reset_index(drop=True)

    # ---- 1) leave one experiment out ----------------------------------------------------------------
    R = sensor_loeo(U, MODELS)
    X = per_experiment(R, MODELS)

    # baselines for the same experiments
    first = T[T.order_in_experiment == 1].set_index("eid")
    last = T[T.order_in_experiment == T.periods_in_experiment].set_index("eid")
    chain = {c: g.sort_values("t1").eid.tolist() for c, g in first.reset_index().groupby("charge")}
    b_mean, b_time, b_prev = [], [], []
    for r in X.itertuples():
        others = first[first.index != r.eid]
        b_mean.append(others.activity.mean())
        same = others[others.charge == r.charge]
        pool = same if len(same) >= 5 else others
        p = fit_law(pool.tos_published_d.to_numpy(), pool.activity.to_numpy())
        b_time.append(law(first.loc[r.eid, "tos_published_d"], *p) if p is not None else np.nan)
        ids = chain[r.charge]
        i = ids.index(r.eid)
        b_prev.append(last.loc[ids[i - 1], "activity"] if i > 0 else np.nan)
    X["est_mean_of_others"], X["est_time_law"], X["est_previous_control_run"] = b_mean, b_time, b_prev
    for b in ("mean_of_others", "time_law", "previous_control_run"):
        X["err_" + b] = np.log(X["est_" + b] / X.activity)

    scores = []
    N = R[R.ref_point == 0]
    for kname in MODELS:
        scores.append(dict(test="rate of a period, activity known (leave one experiment out)", method=kname,
                           **score(N["lnf_" + kname] - np.log(N.rate_meoh_mol_h_kg / N.activity))))
    for kname in MODELS + ["mean_of_others", "time_law", "previous_control_run"]:
        v = X.dropna(subset=["err_" + kname])
        scores.append(dict(test="activity of an experiment (leave one experiment out)", method=kname,
                           **score(v["err_" + kname], v.activity, v["est_" + kname])))
    inside = X[X.outside == 0]
    for kname in MODELS:
        scores.append(dict(test="activity of an experiment, inside the envelope only", method=kname,
                           **score(inside["err_" + kname], inside.activity, inside["est_" + kname])))

    # ---- 2) 90 % range by an inner loop (headline model) ------------------------------------------------
    lo, hi = [], []
    for e in X.eid:
        inner = per_experiment(sensor_loeo(U[U.eid != e], [HEADLINE]), [HEADLINE])
        q = np.quantile(np.abs(inner["err_" + HEADLINE]), min(1.0, 0.9 * (1 + 1 / len(inner))))
        est = X.loc[X.eid == e, "est_" + HEADLINE].iloc[0]
        lo.append(est * np.exp(-q)); hi.append(est * np.exp(q))
    X["lo90"], X["hi90"] = lo, hi
    X["covered"] = ((X.activity >= X.lo90) & (X.activity <= X.hi90)).astype(int)

    # ---- 3) leave one charge out, calibrated on the first control run -------------------------------------
    co = []
    for c in sorted(U.charge.unique()):
        tr, te = U[U.charge != c], U[U.charge == c].sort_values("t1")
        base = L[L.segment_id == T[(T.charge == c) & (T.is_base == 1)].segment_id.iloc[0]]   # activity = 1
        rest = te[te.ref_point == 0]
        if len(rest) < 3:
            continue
        rec = rest[["segment_id", "eid", "charge", "activity", "rate_meoh_mol_h_kg"]].copy()
        for kname in MODELS:
            m = RateModel(kname).fit(tr)
            m.calibrate(c, base)
            rec["err_" + kname] = np.log(rest.rate_meoh_mol_h_kg / np.exp(m.ln_f(rest)) / rest.activity)
        co.append(rec)
    CO = pd.concat(co, ignore_index=True)
    for c, g in CO.groupby("charge"):
        for kname in MODELS:
            ex = g.groupby("eid")["err_" + kname].mean()
            scores.append(dict(test="activity of an experiment, charge %d never seen (one calibration run)" % c,
                               method=kname, **score(ex)))

    # ---- 4) periods the declared set leaves out -------------------------------------------------------------
    final = {kname: RateModel(kname).fit(U) for kname in MODELS}
    extra = []
    for name, sel in (("not settled, CO+CO2 feed", L[(L.settled == 0) & (L.feed_type == "co_and_co2") & (L.ref_point == 0)]),
                      ("single carbon source (CO only or CO2 only)", L[(L.feed_type != "co_and_co2") & (L.ref_point == 0)])):
        if len(sel) == 0:
            continue
        rr, flag = [], []
        for e, g in sel.groupby("eid"):                 # the experiment itself is never in training
            m = RateModel(HEADLINE).fit(U[U.eid != e])
            if g.charge.iloc[0] in m.offset:
                rr.extend(np.log(g.rate_meoh_mol_h_kg / np.exp(m.ln_f(g)) / g.activity))
                d, thr = nn_distance(U[U.eid != e], g)
                flag.extend(d > thr)
        rr, flag = np.array(rr), np.array(flag)
        scores.append(dict(test="activity from one period: " + name, method=HEADLINE, **score(rr)))
        for lab, sel2 in (("flagged outside the envelope", flag), ("not flagged", ~flag)):
            if sel2.sum():
                scores.append(dict(test="activity from one period: %s - %s" % (name, lab), method=HEADLINE,
                                   **score(rr[sel2])))
    Sc = pd.DataFrame(scores)

    R.to_csv(os.path.join(clean_dir, "sensor_periods.csv"), index=False)
    X.to_csv(os.path.join(clean_dir, "sensor_experiments.csv"), index=False)
    CO.to_csv(os.path.join(clean_dir, "sensor_charge_out.csv"), index=False)
    Sc.to_csv(os.path.join(clean_dir, "sensor_scores.csv"), index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print("modelling set: %d periods, %d experiments | scored experiments: %d (%d periods)"
          % (len(U), U.eid.nunique(), len(X), len(N)))
    print(Sc.round(3).to_string(index=False))
    print("90 %% range of the %s model: covers %d of %d experiments; median half-width %.0f %%"
          % (HEADLINE, X.covered.sum(), len(X), 100 * np.median((X.hi90 / X["est_" + HEADLINE]) - 1)))
    print("outside the envelope: %d of %d experiments; %s median error inside %.1f %%, outside %.1f %%"
          % (X.outside.sum(), len(X), HEADLINE, np.median(pct(X[X.outside == 0]["err_" + HEADLINE])),
             np.median(pct(X[X.outside == 1]["err_" + HEADLINE])) if X.outside.sum() else np.nan))
    lin = final["physics"].lin
    print("physics model on all data: activation energy %.0f kJ/mol, orders CO %.2f, CO2 %.2f, H2 %.2f; offsets %s"
          % (-lin.coef_[0] * 8.314, lin.coef_[1], lin.coef_[2], lin.coef_[3],
             {k: round(v, 3) for k, v in final["physics"].offset.items()}))
    worst = X.assign(e=pct(X["err_" + HEADLINE])).sort_values("e", ascending=False).head(6)
    print(worst[["eid", "charge", "n_periods", "activity", "est_" + HEADLINE, "e", "outside"]].round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
