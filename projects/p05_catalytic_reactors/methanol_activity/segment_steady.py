#!/usr/bin/env python3
"""Step 2: find the steady periods of every experiment and close the element balances on them.

Usage:
    python segment_steady.py CLEAN_DIR

CLEAN_DIR is the output folder of clean_methanol.py. This script reads
inlet_clean.parquet, outlet_gc_clean.csv and experiments.csv and adds:

    steady_segments.csv   one row per constant-input period of at least 28 min
    time_budget.csv       hours of each experiment by operating mode
    defects_log.csv       entries with codes SS-* and BAL-* are (re)written; others untouched

Definitions
    constant input   every molar feed flow, the pressure and the reactor temperature stay
                     within a tolerance of the period mean (30-s averages), for >= 28 min
                     (a planned 30-min hold loses a bin or two at its edges), with a
                     reactive feed (N2 fraction below 0.95)
    final window     the last 15 min of a constant-input period; outlet values are the mean
                     of the usable GC rows inside it
    settled          the methanol fraction drifts by no more than SETTLED_PCT_H over the
                     last 20 min of the period
    balances         N2 is the inert tracer: n_out = n_N2,in / y_N2,out
"""
import os
import sys

import numpy as np
import pandas as pd

BIN = "30s"
MIN_SEG_MIN = 28.0
TOL_FLOW_REL = 0.015      # of the total molar flow
TOL_FLOW_ABS = 0.002      # mol/h
TOL_P_BAR = 0.25
TOL_T_K = 1.0
INERT_XN2 = 0.95
WIN_MIN = 15.0            # final window for outlet means
DRIFT_MIN = 20.0          # span used to measure the outlet drift
MIN_GC_WIN = 5
SETTLED_PCT_H = 4.0       # |drift| limit, % of the methanol fraction per hour
REF_FEED = dict(x_co=(0.203, 0.213), x_co2=(0.0236, 0.0276), x_h2=(0.598, 0.613))
FLOWS = ["n_co2_mol_h", "n_co_mol_h", "n_h2_mol_h", "n_n2_mol_h"]
Y = ["y_meoh", "y_co2", "y_co", "y_h2", "y_h2o", "y_n2"]
STEP2_PREFIXES = ("SS-", "BAL-")

DEFECTS = []


def defect(code, severity, scope, where, count, description, action):
    if count == 0:
        return
    DEFECTS.append(dict(code=code, severity=severity, scope=scope, where=where,
                        count=count, description=description, action=action))


def regular_cycles(s, min_amp):
    """Longest run of regularly spaced up-crossings of the mid level (forced periodic operation)."""
    s = s.dropna()
    if len(s) < 60:
        return None
    lo, hi = s.quantile(0.05), s.quantile(0.95)
    if hi - lo < min_amp:
        return None
    mid, h = (hi + lo) / 2, 0.15 * (hi - lo)
    state, ups = 0, []
    for t, v in s.items():
        if state <= 0 and v > mid + h:
            if state == -1:
                ups.append(t)
            state = 1
        elif state >= 0 and v < mid - h:
            state = -1
    if len(ups) < 3:
        return None
    d = np.diff([u.value for u in ups]) / 6e10          # minutes
    reg = np.abs(d / np.median(d) - 1) < 0.2
    best = cur = end = 0
    for i, r in enumerate(reg):
        cur = cur + 1 if r else 0
        if cur > best:
            best, end = cur, i
    if best < 2:
        return None
    seg = d[end - best + 1:end + 1]
    return dict(n_cycles=best + 1, period_min=float(np.median(seg)),
                t_first=ups[end - best + 1], t_last=ups[end + 1])


def within_tolerance(r, centre):
    """Boolean per 30-s bin: all inputs within tolerance of `centre` (a frame or a row)."""
    ok = ((r[FLOWS] - centre[FLOWS]).abs().le(TOL_FLOW_REL * r.n_total_mol_h + TOL_FLOW_ABS, axis=0)).all(axis=1)
    ok &= (r.p_bar - centre.p_bar).abs() < TOL_P_BAR
    ok &= (r.t_reactor_c - centre.t_reactor_c).abs() < TOL_T_K
    return ok


def main(clean_dir):
    exp = pd.read_csv(os.path.join(clean_dir, "experiments.csv"))
    inlet = pd.read_parquet(os.path.join(clean_dir, "inlet_clean.parquet"))
    gc = pd.read_csv(os.path.join(clean_dir, "outlet_gc_clean.csv"), parse_dates=["t"])
    gc["usable"] = (gc.t_quality == "ok") & (gc.f_no_inlet == 0) & (gc.f_ysum_low == 0)
    mass_used = exp.groupby("charge").catalyst_mass_g_published.agg(lambda s: s.mode().iloc[0]).to_dict()
    charge_of = exp.set_index("eid").charge.to_dict()
    ref_point = {}        # per charge: pressure and flow of the reference point, from its first period

    cols = FLOWS + ["n_total_mol_h", "x_co2", "x_co", "x_h2", "x_n2", "flow_nl_min", "p_bar",
                    "t_reactor_c", "stirrer_rpm"]
    segs, budget = [], []
    for eid, a in inlet.groupby("eid", sort=True):
        g_all = gc[gc.eid == eid]
        a = a.set_index("t")
        # ---- forced periodic operation (whole experiment, 10-s means) ---------------------
        r10 = a[cols].resample("10s").mean()
        best = None
        for sig, amp in (("flow_nl_min", 0.4), ("n_co_mol_h", 0.2), ("n_co2_mol_h", 0.05),
                         ("n_h2_mol_h", 0.4), ("x_co", 0.02), ("x_co2", 0.01)):
            c = regular_cycles(r10[sig], amp)
            if c and (best is None or c["n_cycles"] > best["n_cycles"]):
                best = c
        periodic = best if best and best["n_cycles"] >= 4 else None

        mode_h = dict(constant=0.0, periodic=0.0, inert=0.0, other=0.0)
        k = 0
        for block, ab in a.groupby("block"):
            r = ab[cols].resample(BIN).mean().dropna(subset=["n_total_mol_h"])
            if len(r) == 0:
                continue
            label = pd.Series("other", index=r.index)
            label[r.x_n2 >= INERT_XN2] = "inert"
            if len(r) >= 10:
                ok = within_tolerance(r, r.rolling("10min").median())
                run = (ok != ok.shift()).cumsum()
                last_end = -1
                for _, g in r[ok].groupby(run[ok]):
                    i0, i1 = r.index.get_loc(g.index[0]), r.index.get_loc(g.index[-1])
                    centre = g.mean()
                    # the rolling median lags a step change: walk the start back to the true change
                    inside = within_tolerance(r, centre).to_numpy()
                    while i0 - 1 > last_end and inside[i0 - 1]:
                        i0 -= 1
                    seg = r.iloc[i0:i1 + 1]
                    t0, t1 = seg.index[0], seg.index[-1] + pd.Timedelta(BIN)
                    dur = (t1 - t0).total_seconds() / 60
                    if dur < MIN_SEG_MIN or seg.x_n2.mean() >= INERT_XN2:
                        continue
                    last_end = i1
                    label.iloc[i0:i1 + 1] = "constant"
                    k += 1
                    m = seg.mean()
                    row = dict(segment_id="%s_S%02d" % (eid, k), eid=eid, charge=charge_of[eid], block=int(block),
                               t0=t0, t1=t1, dur_min=dur,
                               prev_mode="start_of_block" if i0 == 0 else
                               ("inert" if r.x_n2.iloc[i0 - 1] >= INERT_XN2 else "reactive"))
                    for c in cols:
                        row[c] = m[c]
                    row["t_reactor_sd_k"] = seg.t_reactor_c.std()
                    row["p_sd_bar"] = seg.p_bar.std()
                    if m.x_co + m.x_co2 < 0.002:
                        row["feed_type"] = "no_carbon"
                    elif m.x_co2 < 0.002:
                        row["feed_type"] = "co_only"
                    elif m.x_co < 0.002:
                        row["feed_type"] = "co2_only"
                    else:
                        row["feed_type"] = "co_and_co2"
                    # ---- outlet: final window and drift ---------------------------------------
                    g = g_all[(g_all.t > t0) & (g_all.t <= t1) & g_all.usable]
                    w = g[g.t > t1 - pd.Timedelta(minutes=WIN_MIN)]
                    d = g[g.t > t1 - pd.Timedelta(minutes=DRIFT_MIN)]
                    row.update(n_gc_segment=len(g), n_gc_window=len(w))
                    if len(w) >= MIN_GC_WIN and row["feed_type"] != "no_carbon":
                        for c in Y:
                            row[c] = w[c].mean()
                        row["y_sum"] = w[Y].sum(axis=1).mean()
                        row["y_meoh_rel_sd_pct"] = 100 * w.y_meoh.std() / w.y_meoh.mean()
                        hrs = (d.t - d.t.iloc[0]).dt.total_seconds() / 3600
                        row["meoh_drift_pct_h"] = 100 * np.polyfit(hrs, d.y_meoh, 1)[0] / d.y_meoh.mean()
                        wi = ab[(ab.index > w.t.iloc[0] - pd.Timedelta(minutes=1)) & (ab.index <= t1)]
                        nin = wi[FLOWS].mean()
                        n_out = nin.n_n2_mol_h / row["y_n2"]
                        row["n_out_mol_h"] = n_out
                        row["f_meoh_mol_h"] = row["y_meoh"] * n_out
                        row["f_h2o_mol_h"] = row["y_h2o"] * n_out
                        c_in = nin.n_co_mol_h + nin.n_co2_mol_h
                        row["carbon_conversion"] = row["f_meoh_mol_h"] / c_in
                        row["bal_c"] = (row["y_co"] + row["y_co2"] + row["y_meoh"]) * n_out / c_in
                        row["bal_h"] = (2 * row["y_h2"] + 4 * row["y_meoh"] + 2 * row["y_h2o"]) * n_out / (2 * nin.n_h2_mol_h)
                        row["bal_o"] = ((row["y_co"] + 2 * row["y_co2"] + row["y_meoh"] + row["y_h2o"]) * n_out
                                        / (nin.n_co_mol_h + 2 * nin.n_co2_mol_h))
                        # tracer-free check: normalised GC fraction over feed fraction
                        ntot = nin.sum()
                        yn = {c: row[c] / row["y_sum"] for c in Y}
                        contraction = 1 / (1 - 2 * yn["y_meoh"])          # expected for an inert
                        row["n2_out_over_in"] = yn["y_n2"] / (nin.n_n2_mol_h / ntot)
                        row["n2_expected"] = contraction
                        row["h2_out_over_in"] = yn["y_h2"] / (nin.n_h2_mol_h / ntot)
                        row["h2_expected"] = contraction * (1 - (2 * row["f_meoh_mol_h"] + row["f_h2o_mol_h"]) / nin.n_h2_mol_h)
                        row["catalyst_mass_g_used"] = mass_used[charge_of[eid]]
                        row["rate_meoh_mol_h_kg"] = 1000 * row["f_meoh_mol_h"] / mass_used[charge_of[eid]]
                        row["settled"] = int(abs(row["meoh_drift_pct_h"]) <= SETTLED_PCT_H)
                    segs.append(row)
            if periodic is not None:
                inp = (label.index >= periodic["t_first"]) & (label.index <= periodic["t_last"]) & (label != "constant").to_numpy()
                label[inp] = "periodic"
            for mname, n in label.value_counts().items():
                mode_h[mname] += n * 30 / 3600
        budget.append(dict(eid=eid, charge=charge_of[eid], n_segments=k,
                           periodic_cycles=periodic["n_cycles"] if periodic else 0,
                           periodic_period_min=periodic["period_min"] if periodic else np.nan,
                           h_constant=mode_h["constant"], h_periodic=mode_h["periodic"],
                           h_inert=mode_h["inert"], h_other=mode_h["other"]))

    S = pd.DataFrame(segs)
    B = pd.DataFrame(budget)
    S["has_outlet"] = S.y_meoh.notna().astype(int)
    S["settled"] = S.settled.fillna(0).astype(int)
    S["ref_feed"] = (S.x_co.between(*REF_FEED["x_co"]) & S.x_co2.between(*REF_FEED["x_co2"])
                     & S.x_h2.between(*REF_FEED["x_h2"])).astype(int)
    # the reference point of a charge = its most repeated pressure/flow pair at the reference feed
    S["ref_point"] = 0
    for ch, g in S[S.ref_feed == 1].groupby("charge"):
        pair = pd.Series(list(zip(g.p_bar.round(0), g.flow_nl_min.round(1))), index=g.index)
        top = pair.value_counts().index[0]
        core = g[pair == top]
        p0, f0, t0 = core.p_bar.median(), core.flow_nl_min.median(), core.t_reactor_c.median()
        ref_point[ch] = (p0, f0, t0, len(core))
        same = ((g.p_bar - p0).abs() < 0.7) & ((g.flow_nl_min / f0 - 1).abs() < 0.03) \
            & ((g.t_reactor_c - t0).abs() < 2.5)
        S.loc[g.index[same], "ref_point"] = 1

    # ---- defects found in this step ------------------------------------------------------------
    none = sorted(set(exp.eid) - set(S.eid))
    defect("SS-NONE", "info", "dataset", "all experiments", len(none),
           "experiments with no constant-input period of %g min: %s" % (MIN_SEG_MIN, " ".join(none)),
           "not used for steady-state work; see time_budget.csv for their operating mode")
    no_c = S[S.feed_type == "no_carbon"]
    defect("SS-NO-CARBON", "info", "dataset", "steady_segments.csv", len(no_c),
           "constant-input periods fed with H2 and N2 only, no CO or CO2 (a catalyst treatment, "
           "not synthesis): %s" % " ".join(no_c.segment_id),
           "kept with empty outlet and balance columns (has_outlet = 0)")
    no_out = S[(S.has_outlet == 0) & (S.feed_type != "no_carbon")]
    defect("SS-NO-GC", "minor", "dataset", "steady_segments.csv", len(no_out),
           "synthesis periods with fewer than %d usable GC rows in the final %g min: %s"
           % (MIN_GC_WIN, WIN_MIN, " ".join(no_out.segment_id)), "kept with empty outlet columns (has_outlet = 0)")
    V = S[S.has_outlet == 1]
    uns = V[V.settled == 0]
    defect("SS-NOT-SETTLED", "major", "dataset", "steady_segments.csv", len(uns),
           "periods whose methanol fraction still drifts by more than %g %%/h at the end "
           "(%d of %d periods with outlet data; drift from %.1f to %.1f %%/h)"
           % (SETTLED_PCT_H, len(uns), len(V), V.meoh_drift_pct_h.min(), V.meoh_drift_pct_h.max()),
           "flagged settled = 0; balances still reported")
    T = V[V.settled == 1]
    for el, col, sev in (("carbon", "bal_c", "minor"), ("hydrogen", "bal_h", "major"), ("oxygen", "bal_o", "minor")):
        q = T[col]
        by = ", ".join("charge %d: %.3f" % (c, v) for c, v in T.groupby("charge")[col].median().items())
        defect("BAL-" + el[0].upper(), sev, "dataset", "settled periods", len(T),
               "%s balance out/in with N2 as tracer: median %.3f, range %.3f to %.3f (%s)"
               % (el, q.median(), q.min(), q.max(), by),
               "reported per period; no correction applied")
    defect("BAL-N2", "major", "dataset", "settled periods", len(T),
           "normalised GC N2 fraction over feed N2 fraction: median %.3f where mole contraction alone "
           "gives %.3f; the same ratio for H2: median %.3f where %.3f is expected"
           % (T.n2_out_over_in.median(), T.n2_expected.median(), T.h2_out_over_in.median(), T.h2_expected.median()),
           "reported per period; GC calibration bias to be handled in the model step")

    # ---- write ------------------------------------------------------------------------------------
    S.to_csv(os.path.join(clean_dir, "steady_segments.csv"), index=False)
    B.to_csv(os.path.join(clean_dir, "time_budget.csv"), index=False)
    log_path = os.path.join(clean_dir, "defects_log.csv")
    log = pd.read_csv(log_path)
    log = log[~log.code.str.startswith(STEP2_PREFIXES)]
    log = pd.concat([log, pd.DataFrame(DEFECTS)], ignore_index=True)
    log.to_csv(log_path, index=False)

    print("constant-input periods: %d in %d experiments | with outlet data: %d | settled: %d"
          % (len(S), S.eid.nunique(), len(V), len(T)))
    print("hours by mode:", B[["h_constant", "h_periodic", "h_inert", "h_other"]].sum().round(1).to_dict())
    print("reference point per charge (bar, NL/min, degC, periods in the modal pair):",
          {k: tuple(round(float(x), 2) for x in v) for k, v in ref_point.items()})
    print("periods at the reference point per charge:", S[S.ref_point == 1].groupby("charge").size().to_dict())
    print(pd.DataFrame(DEFECTS)[["code", "count", "description"]].to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
