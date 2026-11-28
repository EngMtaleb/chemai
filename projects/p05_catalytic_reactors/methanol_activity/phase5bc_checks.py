#!/usr/bin/env python3
"""Phase 5b and 5c: can the element balances or the other GC channels say whether the water offset is the instrument;
and a 90 % range for water that covers 90 %.

Usage:
    python phase5bc_checks.py CLEAN_DIR

Needs phase4e_samples.pkl and phase4i_samples.pkl. Protocol and rule: PROGRAM.md, "Phase 5".
Writes phase5b_epochs.csv and phase5c_ranges.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

EPOCHS = [("A: to Aug 2024", "2024-07-01", "2024-09-01"), ("B: Sep-Oct 2024", "2024-09-01", "2024-11-01"),
          ("C: from 19 Nov 2024", "2024-11-16", "2025-01-15")]
TEST = ["MeOH_%03d" % i for i in (25, 27, 33, 41, 42, 44, 53, 54, 76, 79)]


def wq(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / np.sum(w)
    return float(x[o][min(np.searchsorted(c, q), len(x) - 1)])


def part_b(clean_dir):
    S = pd.read_csv(os.path.join(clean_dir, "steady_segments.csv"), parse_dates=["t0", "t1"])
    S = S[(S.settled == 1) & (S.has_outlet == 1) & (S.feed_type == "co_and_co2") & (S.charge == 6)].copy()
    o_in = S.n_co_mol_h + 2 * S.n_co2_mol_h
    h_in = 2 * S.n_h2_mol_h
    S["closure_o_in_water_units"] = (1 - S.bal_o).abs() * o_in / S.f_h2o_mol_h
    S["closure_h_in_water_units"] = (1 - S.bal_h).abs() * h_in / S.f_h2o_mol_h
    print("5b - settled periods of charge 6: %d" % len(S))
    print("the oxygen balance misses by a median of %.1f times the water flow; the hydrogen balance by %.0f times"
          % (S.closure_o_in_water_units.median(), S.closure_h_in_water_units.median()))
    P = pd.read_pickle(os.path.join(clean_dir, "phase4e_samples.pkl"))
    P = P[(P.variant == "reversible_shift") & P.ok_h2o]
    off = np.log(P.sim_h2o / P.meas_h2o).groupby(P.eid).mean()
    rows = []
    for name, a, b in EPOCHS:
        s = S[(S.t0 >= a) & (S.t0 < b)]
        e = off[off.index.isin(s.eid.unique())]
        rows.append(dict(epoch=name, periods=len(s), experiments=s.eid.nunique(), water_offset_of_model=e.mean(),
                         n2_read_over_expected=(s.n2_out_over_in / s.n2_expected).mean(),
                         n2_read_over_expected_sd=(s.n2_out_over_in / s.n2_expected).std(),
                         h2_read_over_expected=(s.h2_out_over_in / s.h2_expected).mean(),
                         h2_read_over_expected_sd=(s.h2_out_over_in / s.h2_expected).std(), carbon_balance=s.bal_c.mean(), carbon_balance_sd=s.bal_c.std(),
                         oxygen_balance=s.bal_o.mean(), hydrogen_balance=s.bal_h.mean(), sum_of_fractions=s.y_sum.mean(),
                         sum_of_fractions_sd=s.y_sum.std()))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(clean_dir, "phase5b_epochs.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R.round(4).T.to_string())


def part_c(clean_dir):
    P = pd.read_pickle(os.path.join(clean_dir, "phase4i_samples.pkl"))
    rows = []
    for label, v in (("benchmarked system", "baseline"), ("with correction layer", "ml_guard_else_simple")):
        G = P[(P.variant == v) & P.ok_h2o].copy()
        G["a"] = np.log(G.sim_h2o / G.meas_h2o).abs()
        res = {k: [] for k in ("as_before", "per_experiment_quantile", "wider_outside_guard")}
        wid = {k: [] for k in res}
        for k in sorted(G.fold.unique()):
            cal, te = G[G.fold != k], G[G.fold == k]
            w = (1.0 / cal.groupby("eid").eid.transform("size")).to_numpy()
            q0 = wq(cal.a.to_numpy(), w, 0.9)
            per = cal.groupby("eid").a.quantile(0.9).to_numpy()
            q1 = float(np.quantile(per, 0.9))
            ci = cal[cal.in_h2o]
            wi = (1.0 / ci.groupby("eid").eid.transform("size")).to_numpy()
            q_in = wq(ci.a.to_numpy(), wi, 0.9)
            q2 = np.where(te.in_h2o.to_numpy(), q_in, q1)
            for name, q in (("as_before", q0), ("per_experiment_quantile", q1), ("wider_outside_guard", q2)):
                res[name].append(te.a.to_numpy() <= q)
                wid[name].append(np.broadcast_to(100 * (np.exp(q) - 1), len(te)))
        eid = np.concatenate([G[G.fold == k].eid.to_numpy() for k in sorted(G.fold.unique())])
        for name in res:
            ins, wd = np.concatenate(res[name]), np.concatenate(wid[name])
            rows.append(dict(system=label, range=name, coverage_pct=100 * ins.mean(),
                             coverage_per_experiment_pct=100 * pd.Series(ins).groupby(eid).mean().mean(),
                             coverage_without_026_pct=100 * ins[eid != "MeOH_026"].mean(),
                             mean_half_width_pct=float(wd.mean()), passes=bool(88 <= 100 * ins.mean() <= 92)))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(clean_dir, "phase5c_ranges.csv"), index=False)
    print("\n5c - 90 % range of water, development folds")
    print(R.round(1).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    part_b(sys.argv[1])
    part_c(sys.argv[1])
