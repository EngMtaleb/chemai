#!/usr/bin/env python3
"""Step 3: catalyst activity at the reference point, checked against the published values.

Usage:
    python activity_timeline.py CLEAN_DIR

Reads steady_segments.csv, activity_published.csv, experiments.csv, time_budget.csv and
inlet_clean.parquet from CLEAN_DIR and adds:

    activity_timeline.csv             one row per period at the reference point of its charge
    activity_vs_published.csv         one row per published activity value, with the matched period
    activity_between_experiments.csv  activity change from the end of one file to the start of the next
    defects_log.csv                   entries with codes ACT-* are (re)written; others untouched

Definitions
    activity     methanol molar flow at the reference point divided by the same flow in the
                 first reference-point period of the catalyst charge (the definition that
                 reproduces the published table)
    runtime_d        calendar days since the first inlet timestamp of the charge (exact, from the logs)
    tos_published_d  time on stream of the experiment as published (one value per experiment)
    tos_logged_d     days of reactive feed found in the deposited files up to the end of the period
                     (exact, but a lower bound: operation outside the files is not counted)
"""
import os
import sys

import numpy as np
import pandas as pd

REPRODUCED_PCT = 2.0
DEFECTS = []


def defect(code, severity, scope, where, count, description, action):
    if count == 0:
        return
    DEFECTS.append(dict(code=code, severity=severity, scope=scope, where=where,
                        count=count, description=description, action=action))


def main(clean_dir):
    S = pd.read_csv(os.path.join(clean_dir, "steady_segments.csv"), parse_dates=["t0", "t1"])
    A = pd.read_csv(os.path.join(clean_dir, "activity_published.csv"))
    E = pd.read_csv(os.path.join(clean_dir, "experiments.csv"), parse_dates=["t_start", "t_end"])
    charge_t0 = E.groupby("charge").t_start.min().to_dict()
    ex = E.set_index("eid")

    # ---- timeline of computed activity -------------------------------------------------------
    R = S[(S.ref_point == 1) & (S.has_outlet == 1)].sort_values("t1").copy()
    R["activity"] = R.f_meoh_mol_h / R.groupby("charge").f_meoh_mol_h.transform("first")
    R["is_base"] = (R.groupby("charge").cumcount() == 0).astype(int)
    R["runtime_d"] = [(r.t1 - charge_t0[r.charge]).total_seconds() / 86400 for r in R.itertuples()]
    R["tos_published_d"] = R.eid.map(ex.tos_d_published)
    # reactive time logged before each period: earlier files of the charge + this file up to the period end
    budget = pd.read_csv(os.path.join(clean_dir, "time_budget.csv")).set_index("eid")
    reactive_h = budget.h_constant + budget.h_periodic + budget.h_other
    order = E.sort_values(["charge", "t_start"])
    before_h = (order.eid.map(reactive_h).groupby(order.charge).cumsum() - order.eid.map(reactive_h))
    before_h.index = order.eid
    inl = pd.read_parquet(os.path.join(clean_dir, "inlet_clean.parquet"), columns=["eid", "t", "block", "x_n2"])
    inl = inl[inl.eid.isin(R.eid.unique())]
    inl["dt"] = inl.groupby(["eid", "block"]).t.diff().dt.total_seconds().fillna(0.0)
    inl["dt_reactive"] = inl.dt.where(inl.x_n2 < 0.95, 0.0)
    by_eid = {k: g for k, g in inl.groupby("eid")}
    R["elapsed_in_file_h"] = [(r.t1 - ex.loc[r.eid, "t_start"]).total_seconds() / 3600 for r in R.itertuples()]
    R["tos_logged_d"] = [(before_h[r.eid] + by_eid[r.eid].loc[by_eid[r.eid].t <= r.t1, "dt_reactive"].sum() / 3600) / 24
                         for r in R.itertuples()]
    R["order_in_experiment"] = R.groupby("eid").cumcount() + 1
    R["periods_in_experiment"] = R.groupby("eid").eid.transform("size")
    for c in ("p_bar", "flow_nl_min", "t_reactor_c"):
        R["d_" + c] = R[c] - R.groupby("charge")[c].transform("median")
    keep = ["segment_id", "eid", "charge", "t0", "t1", "dur_min", "runtime_d", "tos_published_d", "tos_logged_d",
            "elapsed_in_file_h", "activity", "is_base",
            "settled", "meoh_drift_pct_h", "y_meoh_rel_sd_pct", "order_in_experiment", "periods_in_experiment",
            "f_meoh_mol_h", "y_meoh", "p_bar", "flow_nl_min", "t_reactor_c", "d_p_bar", "d_flow_nl_min",
            "d_t_reactor_c", "bal_c", "bal_h", "prev_mode"]
    T = R[keep].reset_index(drop=True)

    # ---- match every published value to the period nearest in time ---------------------------------
    rows = []
    A = A.copy()
    A["row_in_experiment"] = A.groupby("eid").cumcount() + 1
    for a in A.itertuples():
        target = charge_t0[a.charge] + pd.Timedelta(days=a.runtime_d)
        d = dict(eid=a.eid, charge=a.charge, row_in_experiment=a.row_in_experiment, runtime_d_published=a.runtime_d,
                 tos_d_published=a.tos_d, activity_published=a.activity,
                 target_minus_file_start_h=(target - ex.loc[a.eid, "t_start"]).total_seconds() / 3600,
                 target_minus_file_end_h=(target - ex.loc[a.eid, "t_end"]).total_seconds() / 3600)
        c = T[T.eid == a.eid]
        if pd.isna(a.activity):
            d["status"] = "no published value"
        elif len(c) == 0:
            d["status"] = "no reference-point period in the file"
        else:
            j = (c.t1 - target).abs().idxmin()
            # a published value given at the file start refers to the first control run
            if d["target_minus_file_start_h"] <= 0.01:
                j = c.index[0]
            d.update(segment_id=c.loc[j, "segment_id"], activity_computed=c.loc[j, "activity"],
                     settled=int(c.loc[j, "settled"]))
            d["diff_pct"] = 100 * (d["activity_computed"] / a.activity - 1)
            other = c.drop(index=j)
            if abs(d["diff_pct"]) <= REPRODUCED_PCT:
                d["status"] = "reproduced"
            elif len(other) and (100 * (other.activity / a.activity - 1)).abs().min() <= REPRODUCED_PCT:
                k = (other.activity / a.activity - 1).abs().idxmin()
                d["status"] = "another period of the file matches"
                d["other_segment_id"] = other.loc[k, "segment_id"]
                d["other_activity"] = other.loc[k, "activity"]
            elif d["target_minus_file_start_h"] < -3:
                d["status"] = "measured before the deposited file starts"
            elif abs(d["diff_pct"]) <= 5:
                d["status"] = "within 5 %"
            else:
                d["status"] = "not reproduced"
        rows.append(d)
    M = pd.DataFrame(rows)

    # ---- what the timeline shows ---------------------------------------------------------------------
    pub = M[M.activity_published.notna()]
    cmp_ = pub[pub.diff_pct.notna()]
    rep = cmp_[cmp_.status == "reproduced"]
    bad = pub[pub.status != "reproduced"]
    defect("ACT-NOT-REPRODUCED", "major", "dataset", "activity_vs_published.csv", len(bad),
           "published activity values not reproduced within %g %% (%d of %d reproduced, median |difference| "
           "%.2f %% over the %d comparable): %s"
           % (REPRODUCED_PCT, len(rep), len(pub), cmp_.diff_pct.abs().median(), len(cmp_),
              "; ".join("%s row %d: %s" % (r.eid, r.row_in_experiment, r.status) for r in bad.itertuples())),
           "listed with status; computed timeline used where a period exists")
    off = cmp_[(cmp_.charge == 5) & (cmp_.runtime_d_published > 80)]
    defect("ACT-OFFSET", "minor", "charge", "charge 5 after day 80", len(off),
           "computed activity is consistently above the published one late in charge 5 "
           "(difference from %.1f to %.1f %%)" % (off.diff_pct.min(), off.diff_pct.max()),
           "none; reported")
    # published time on stream against the logs
    e = E.sort_values(["charge", "t_start"]).copy()
    e["tos_step_h"] = (e.groupby("charge").tos_d_published.shift(-1) - e.tos_d_published) * 24
    v = e.dropna(subset=["tos_step_h"])
    dev = v.tos_step_h - v.span_h
    defect("ACT-TOS", "major", "dataset", "experiments.csv", int((dev.abs() > 1).sum()),
           "from one experiment to the next, the published time on stream advances by an amount that differs "
           "from the file length by more than 1 h in %d of %d cases: %d advance more (operation that is not in "
           "the deposit) and %d advance less; largest +%.0f h (%s) and %.0f h (%s)"
           % ((dev.abs() > 1).sum(), len(v), (dev > 1).sum(), (dev < -1).sum(), dev.max(), v.eid[dev.idxmax()],
              dev.min(), v.eid[dev.idxmin()]),
           "three time axes kept side by side: runtime_d (exact), tos_logged_d (exact lower bound), "
           "tos_published_d (as published)")
    # changes between consecutive experiments and inside experiments
    first = T[T.order_in_experiment == 1].set_index("eid")
    last = T[T.order_in_experiment == T.periods_in_experiment].set_index("eid")
    jumps = []
    for ch, g in e[e.eid.isin(first.index)].groupby("charge"):
        ids = g.eid.tolist()
        for i in range(len(ids) - 1):
            a0, a1 = last.loc[ids[i]], first.loc[ids[i + 1]]
            jumps.append(dict(charge=ch, eid_from=ids[i], eid_to=ids[i + 1],
                              idle_d=(a1.t0 - a0.t1).total_seconds() / 86400,
                              change_pct=100 * (a1.activity / a0.activity - 1)))
    J = pd.DataFrame(jumps)
    up = J[J.change_pct > REPRODUCED_PCT]
    defect("ACT-UNLOGGED", "major", "dataset", "between experiments", len(up),
           "activity is higher at the start of an experiment than at the end of the previous one by more "
           "than %g %% (%d of %d transitions, largest +%.0f %% from %s to %s): something between the "
           "files restores activity and is not logged"
           % (REPRODUCED_PCT, len(up), len(J), J.change_pct.max(), J.loc[J.change_pct.idxmax(), "eid_from"],
              J.loc[J.change_pct.idxmax(), "eid_to"]),
           "none possible; transitions listed by this script's printout")
    W = T[T.periods_in_experiment > 1]
    within = (W.groupby("eid").activity.last() / W.groupby("eid").activity.first() - 1) * 100

    T.to_csv(os.path.join(clean_dir, "activity_timeline.csv"), index=False)
    M.to_csv(os.path.join(clean_dir, "activity_vs_published.csv"), index=False)
    J.to_csv(os.path.join(clean_dir, "activity_between_experiments.csv"), index=False)
    log_path = os.path.join(clean_dir, "defects_log.csv")
    log = pd.read_csv(log_path)
    log = pd.concat([log[~log.code.str.startswith("ACT-")], pd.DataFrame(DEFECTS)], ignore_index=True)
    log.to_csv(log_path, index=False)

    pd.set_option("display.width", 250)
    print("reference-point periods: %d in %d experiments | settled: %d" % (len(T), T.eid.nunique(), T.settled.sum()))
    print(T.groupby("charge").agg(points=("activity", "size"), experiments=("eid", "nunique"),
                                  runtime_last_d=("runtime_d", "max"), tos_published_last_d=("tos_published_d", "max"),
                                  tos_logged_last_d=("tos_logged_d", "max"),
                                  activity_last=("activity", "last"), activity_min=("activity", "min")).round(3).to_string())
    print("published values: %d | comparable: %d | reproduced within %g %%: %d | median |diff| %.2f %%"
          % (len(pub), len(cmp_), REPRODUCED_PCT, len(rep), cmp_.diff_pct.abs().median()))
    print(pub.status.value_counts().to_string())
    print("between experiments: %d transitions | activity up by >%g %%: %d | down by >%g %%: %d"
          % (len(J), REPRODUCED_PCT, len(up), REPRODUCED_PCT, (J.change_pct < -REPRODUCED_PCT).sum()))
    print("inside experiments with two reference periods (%d): change from %.1f to %.1f %%"
          % (len(within), within.min(), within.max()))
    print(pd.DataFrame(DEFECTS)[["code", "count", "description"]].to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
