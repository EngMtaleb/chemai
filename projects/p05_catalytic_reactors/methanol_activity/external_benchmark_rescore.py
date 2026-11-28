#!/usr/bin/env python3
"""Score the frozen benchmark predictions again with the sample filter and error of the authors' code.

Usage:
    python external_benchmark_rescore.py CLEAN_DIR

Nothing is fitted. Reads benchmark_samples.pkl and benchmark2_samples.pkl, writes benchmark_rescored.csv.
Protocol: PROGRAM.md, "Re-scoring the frozen predictions with the authors' own filter".
"""
import os
import sys

import numpy as np
import pandas as pd

SIX = ["meoh", "co", "co2", "h2", "h2o", "n2"]
NAME = dict(meoh="CH3OH", co="CO", co2="CO2", h2="H2", h2o="H2O", n2="N2")
DROP_FIRST = 19
CUT_S = {"MeOH_027": 19700.0, "MeOH_044": 15102.0}
EPS = 1e-3
PUBLISHED = {"published: hybrid model": [10.00, 9.05, 6.68, 6.33, 10.20, 8.65],
             "published: mechanistic model": [12.70, 8.72, 6.79, 6.45, 11.00, 8.75]}
ROWS = [("no_measurement_model", "first run, no measurement model"), ("with_measurement_model", "first run (the benchmarked system)"),
        ("second_past", "second run, local factor from the past"), ("second_both_all", "second run, local factor both sides")]


def authors_samples(clean_dir, experiments):
    """The GC samples the authors score, with their measured values (clamped at zero, normalised to sum one)."""
    g = pd.read_csv(os.path.join(clean_dir, "outlet_gc_clean.csv"), parse_dates=["t"])
    g = g[g.eid.isin(experiments)].sort_values(["eid", "t"]).reset_index(drop=True)
    g["k"] = g.groupby("eid").cumcount()
    g = g[g.k >= DROP_FIRST].copy()
    g["since"] = g.t_s - g.groupby("eid").t_s.transform("min")
    for e, cut in CUT_S.items():
        g = g[~((g.eid == e) & (g.since > cut))]
    y = g[["y_" + s for s in SIX]]
    g = g[y.notna().all(axis=1)].copy()
    y = g[["y_" + s for s in SIX]].clip(lower=0.0)
    y = y.div(y.sum(axis=1), axis=0)
    for s in SIX:
        g["x_" + s] = y["y_" + s]
    return g[["eid", "t", "k", "since"] + ["x_" + s for s in SIX]]


def main(clean_dir):
    P1 = pd.read_pickle(os.path.join(clean_dir, "benchmark_samples.pkl"))
    path2 = os.path.join(clean_dir, "benchmark2_samples.pkl")
    rows_to_score = ROWS if os.path.exists(path2) else ROWS[:2]       # the second run is optional
    P = P1
    if os.path.exists(path2):
        keep = ["eid", "t"] + [v + "_" + s for v in ("second_past", "second_both_all") for s in SIX]
        P = P1.merge(pd.read_pickle(path2)[keep], on=["eid", "t"], how="left")
    A = authors_samples(clean_dir, sorted(P.eid.unique()))
    M = A.merge(P, on=["eid", "t"], how="left")
    have = M["no_measurement_model_meoh"].notna()
    print("samples the authors score: %d in %d experiments | with a saved prediction: %d (%.1f %%)"
          % (len(M), M.eid.nunique(), int(have.sum()), 100 * have.mean()))
    print("without a prediction, per experiment:", M[~have].groupby("eid").size().to_dict())
    M = M[have].copy()
    rows, per_exp = [], []
    for v, label in rows_to_score:
        pred = M[[v + "_" + s for s in SIX]].clip(lower=0.0)
        pred = pred.div(pred.sum(axis=1), axis=0)
        r = dict(row=label)
        ape = {}
        for s in SIX:
            ape[s] = 100 * (pred[v + "_" + s] - M["x_" + s]).abs() / (M["x_" + s] + EPS)
            r[NAME[s]] = float(ape[s].mean())
        r["total_six"] = float(np.mean([r[NAME[s]] for s in SIX]))
        r["total_four"] = float(np.mean([r[NAME[s]] for s in ("meoh", "co", "co2", "h2o")]))
        rows.append(r)
        if v == "with_measurement_model":
            E = pd.DataFrame({NAME[s]: ape[s].groupby(M.eid).mean() for s in SIX})
            E["total_six"] = E.mean(axis=1)
            E["samples"] = M.groupby("eid").size()
            per_exp = E
    R = pd.DataFrame(rows).set_index("row")
    for k, v in PUBLISHED.items():
        R.loc[k] = v + [np.mean(v), np.mean([v[0], v[1], v[2], v[4]])]
    R.to_csv(os.path.join(clean_dir, "benchmark_rescored.csv"))
    pd.set_option("display.width", 250)
    print("\nMAPE in percent, the authors' samples and error (%d samples)" % len(M))
    print(R.round(2).to_string())
    print("\nper experiment, the benchmarked system:")
    print(per_exp.round(2).to_string())
    w = R.loc["first run (the benchmarked system)"]
    print("\nRULE (total <= 8.49 and methanol <= 10.00): %s" % bool(w.total_six <= 8.49 and w.CH3OH <= 10.00))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
