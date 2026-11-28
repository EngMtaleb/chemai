#!/usr/bin/env python3
"""Step 6: what the sensor is worth in operation, and how it follows the catalyst inside a run.

Usage:
    python tracking.py CLEAN_DIR

Three questions
    A. How stale can the last control run be? For each experiment the activity is taken from the
       control run made L experiments earlier (L = 1, 2, 4, 8), with and without the sensor.
       The sensor used here is the hardest one: kinetics learned on the OTHER catalyst charges,
       one calibration run on this charge, no later control run.
    B. Inside experiments with two control runs: does the sensor see the change between them?
    C. A trace: activity at every GC sample of two long experiments, from a model that never saw them.

Reads model_table.csv, activity_timeline.csv, sensor_charge_out.csv, sensor_periods.csv,
inlet_clean.parquet, outlet_gc_clean.csv.  Writes tracking_staleness.csv, tracking_within.csv,
tracking_trace.csv.
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

LAGS = (1, 2, 4, 8)
SENSOR = "physics"            # the model that transferred best to an unseen charge
TRACE = ("MeOH_026", "MeOH_038")
MOLAR_MASS_N2 = 28.0134


def pct(x):
    return 100 * (np.exp(np.abs(np.asarray(x, dtype=float))) - 1)


def main(clean_dir):
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("soft_sensor", os.path.join(here, "soft_sensor.py"))
    ss = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ss      # so that compiled functions can be reloaded from the cache
    spec.loader.exec_module(ss)

    D = ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    CO = pd.read_csv(os.path.join(clean_dir, "sensor_charge_out.csv"))
    R = pd.read_csv(os.path.join(clean_dir, "sensor_periods.csv"), parse_dates=["t1"])
    L = D[D.activity.notna()]
    U = L[(L.settled == 1) & (L.feed_type == "co_and_co2")].reset_index(drop=True)

    # ---- A. staleness of the last control run ------------------------------------------------------
    first = T[T.order_in_experiment == 1].sort_values("t1")
    last = T[T.order_in_experiment == T.periods_in_experiment].set_index("eid")
    chain = {c: g.eid.tolist() for c, g in first.groupby("charge")}
    truth = L[L.ref_point == 0].groupby("eid").activity.mean()
    sens = np.exp(CO.groupby("eid")["err_" + SENSOR].mean()) * truth.reindex(CO.eid.unique())
    E = pd.DataFrame({"eid": sens.index, "truth": truth.reindex(sens.index).to_numpy(), "sensor": sens.to_numpy()})
    E["charge"] = E.eid.map(first.set_index("eid").charge)
    E["pos"] = [chain[c].index(e) for e, c in zip(E.eid, E.charge)]
    E["err_sensor"] = np.log(E.sensor / E.truth)
    # deactivation law learned on the other charges, applied with no control run after the first
    fs = first.set_index("eid")
    law_est = []
    for r in E.itertuples():
        pool = first[first.charge != r.charge]
        p = ss.fit_law(pool.tos_published_d.to_numpy(), pool.activity.to_numpy())
        law_est.append(ss.law(fs.loc[r.eid, "tos_published_d"], *p))
    E["time_law_other_charges"] = law_est
    E["err_time_law_other_charges"] = np.log(E.time_law_other_charges / E.truth)
    for lag in LAGS:
        held = []
        for r in E.itertuples():
            ids = chain[r.charge]
            held.append(last.loc[ids[max(r.pos - lag, 0)], "activity"] if r.pos > 0 else np.nan)
        E["held_%d" % lag] = held
        E["err_held_%d" % lag] = np.log(E["held_%d" % lag] / E.truth)
    rows = []
    v = E.dropna(subset=["held_1"]).reset_index(drop=True)
    for lag in LAGS:
        fused = []
        for i in range(len(v)):                       # weights from the other experiments only
            o = v.drop(index=i)
            w_h, w_s = 1 / np.mean(o["err_held_%d" % lag] ** 2), 1 / np.mean(o.err_sensor ** 2)
            fused.append((w_h * np.log(v["held_%d" % lag][i]) + w_s * np.log(v.sensor[i])) / (w_h + w_s))
        v["err_fused_%d" % lag] = np.array(fused) - np.log(v.truth)
        for name, col in (("last control run held", "err_held_%d" % lag), ("held + sensor", "err_fused_%d" % lag)):
            e = pct(v[col])
            rows.append(dict(control_run_age_experiments=lag, method=name, n=len(v), median_abs_pct=np.median(e),
                             mean_abs_pct=e.mean(), within_10_pct=int((e <= 10).sum()), worst_pct=e.max()))
    for name, col in (("sensor alone (no control run after the first)", "err_sensor"),
                      ("deactivation law from the other charges", "err_time_law_other_charges")):
        e = pct(v[col])
        rows.append(dict(control_run_age_experiments=0, method=name, n=len(v), median_abs_pct=np.median(e),
                         mean_abs_pct=e.mean(), within_10_pct=int((e <= 10).sum()), worst_pct=e.max()))
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(clean_dir, "tracking_staleness.csv"), index=False)
    v.to_csv(os.path.join(clean_dir, "tracking_staleness_experiments.csv"), index=False)

    # ---- B. change between two control runs of one experiment ---------------------------------------------
    rows = []
    for e, g in T[T.periods_in_experiment > 1].groupby("eid"):
        g = g.sort_values("t1")
        t_a, t_b = g.t1.iloc[0], g.t1.iloc[-1]
        mid = R[(R.eid == e) & (R.ref_point == 0) & (R.t1 > t_a) & (R.t1 < t_b)].sort_values("t1")
        rows.append(dict(eid=e, hours_between=(t_b - t_a).total_seconds() / 3600,
                         control_first=g.activity.iloc[0], control_last=g.activity.iloc[-1],
                         measured_change_pct=100 * (g.activity.iloc[-1] / g.activity.iloc[0] - 1),
                         sensor_periods_between=len(mid),
                         sensor_first=mid["act_" + ss.HEADLINE].iloc[0] if len(mid) else np.nan,
                         sensor_last=mid["act_" + ss.HEADLINE].iloc[-1] if len(mid) else np.nan))
    B = pd.DataFrame(rows)
    B["sensor_vs_first_control_pct"] = 100 * (B.sensor_last / B.control_first - 1)
    B.to_csv(os.path.join(clean_dir, "tracking_within.csv"), index=False)

    # ---- C. trace at every GC sample, model never saw the experiment ----------------------------------------
    gc = pd.read_csv(os.path.join(clean_dir, "outlet_gc_clean.csv"), parse_dates=["t"])
    gc = gc[gc.eid.isin(TRACE) & (gc.t_quality == "ok") & (gc.f_no_inlet == 0) & (gc.f_ysum_low == 0)]
    inl = pd.read_parquet(os.path.join(clean_dir, "inlet_clean.parquet"),
                          columns=["eid", "t", "p_bar", "t_reactor_c", "n_n2_mol_h", "x_co", "x_co2", "x_n2"])
    S = pd.read_csv(os.path.join(clean_dir, "steady_segments.csv"), parse_dates=["t0", "t1"])
    mass = S.groupby("charge").catalyst_mass_g_used.first().to_dict()
    charge_of = S.groupby("eid").charge.first().to_dict()
    out = []
    for e in TRACE:
        g = gc[gc.eid == e].sort_values("t").copy()
        a = inl[inl.eid == e].set_index("t").drop(columns="eid").rolling("60s").mean().reset_index()
        g["t"], a["t"] = g.t.astype("datetime64[ns]"), a.t.astype("datetime64[ns]")
        m = pd.merge_asof(g, a, on="t", direction="nearest", tolerance=pd.Timedelta(seconds=5)).dropna(subset=["p_bar"])
        ys = m[["y_meoh", "y_co2", "y_co", "y_h2", "y_h2o", "y_n2"]].sum(axis=1)
        X = pd.DataFrame({"eid": e, "t": m.t, "charge": charge_of[e], "t_reactor_c": m.t_reactor_c, "p_bar": m.p_bar,
                          "x_co": m.x_co, "x_co2": m.x_co2, "x_n2": m.x_n2})
        for c in ("co", "co2", "h2", "meoh"):
            X["p_%s_bar" % c] = m["y_" + c] / ys * m.p_bar
        X["t_k"] = X.t_reactor_c + 273.15
        X["inv_t"] = 1000 / X.t_k
        X["eq_co"] = X.p_meoh_bar / (X.p_co_bar * X.p_h2_bar ** 2) / 10 ** (5139.0 / X.t_k - 12.621)
        X["rate_meoh_mol_h_kg"] = 1000 * m.y_meoh * (m.n_n2_mol_h / m.y_n2) / mass[charge_of[e]]
        X = ss.prepare(X)
        model = ss.RateModel(ss.HEADLINE).fit(U[U.eid != e])
        X["activity_sensor"] = X.rate_meoh_mol_h_kg / np.exp(model.ln_f(X))
        seg = S[S.eid == e]
        X["in_constant_period"] = [int(((seg.t0 <= t) & (seg.t1 >= t)).any()) for t in X.t]
        X["min_since_change"] = [((t - seg.t0[(seg.t0 <= t) & (seg.t1 >= t)]).dt.total_seconds() / 60).min()
                                 if ((seg.t0 <= t) & (seg.t1 >= t)).any() else np.nan for t in X.t]
        X["co_and_co2_feed"] = ((X.x_co > 0.002) & (X.x_co2 > 0.002)).astype(int)
        d, thr = ss.nn_distance(U[U.eid != e], X)
        X["outside_envelope"] = (d > thr).astype(int)
        X["hours"] = (X.t - X.t.iloc[0]).dt.total_seconds() / 3600
        out.append(X[["eid", "t", "hours", "activity_sensor", "rate_meoh_mol_h_kg", "t_reactor_c", "p_bar", "x_co",
                      "x_co2", "in_constant_period", "min_since_change", "co_and_co2_feed", "outside_envelope"]])
    C = pd.concat(out, ignore_index=True)
    C.to_csv(os.path.join(clean_dir, "tracking_trace.csv"), index=False)

    pd.set_option("display.width", 250)
    print("A. experiments scored: %d (charge %s)" % (len(v), v.charge.value_counts().to_dict()))
    print(A.round(2).to_string(index=False))
    print("\nB. experiments with two control runs:")
    print(B.round(3).to_string(index=False))
    print("\nC. trace:")
    for e in TRACE:
        x = C[(C.eid == e) & (C.in_constant_period == 1) & (C.outside_envelope == 0) & (C.min_since_change >= 30)]
        ctl = T[T.eid == e].sort_values("t1")
        print("  %s: %d GC samples in the envelope | sensor first hour %.3f, last hour %.3f | control runs: %s"
              % (e, len(x), x[x.hours <= x.hours.min() + 1].activity_sensor.median(),
                 x[x.hours >= x.hours.max() - 1].activity_sensor.median(),
                 ", ".join("%.3f at %.1f h" % (a, h) for a, h in zip(ctl.activity, ctl.elapsed_in_file_h))))
    print("\ncontrol runs: %d, %.1f h in total, median %.0f min each" % (len(T), T.dur_min.sum() / 60, T.dur_min.median()))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
