#!/usr/bin/env python3
"""Phase 2, second part: reading the activity from the dynamic model.

Usage:
    python phase2_inside.py CLEAN_DIR [variant]

The simulation runs with the activity of the first control run. Where the measurement drifts away from
it, the catalyst has changed: over a window, mean ln(measured / simulated) is, to first order,
ln(activity now / activity at the first control run).

A. Experiments with two control runs: activity just before the last control run, read from the 30 minutes
   before it, against what that control run then measured. Baseline: assume nothing changed.
B. Experiments with periodic operation: activity read during the forcing, against the control run.
C. All experiments: activity read from every sample that is not a control run.

Reads phase2_cache/<variant>.pkl (default mixing_refit) and activity_timeline.csv.
Writes phase2_inside.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

WINDOW_MIN = 30


def pct(x):
    return 100 * (np.exp(np.abs(np.asarray(x, dtype=float))) - 1)


def main(clean_dir, variant="mixing_refit"):
    P, _ = pd.read_pickle(os.path.join(clean_dir, "phase2_cache", variant + ".pkl"))
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    P["gap"] = np.log(P.simulated.clip(lower=1e-9) / P.measured)
    S = P[P.scored & ~P.control]
    rows = []
    for e, g in T[T.periods_in_experiment > 1].groupby("eid"):
        g = g.sort_values("t1")
        a_first, a_last, t_last = g.activity.iloc[0], g.activity.iloc[-1], g.t0.iloc[-1]
        w = S[(S.eid == e) & (S.t > t_last - pd.Timedelta(minutes=WINDOW_MIN)) & (S.t <= t_last)]
        row = dict(eid=e, control_first=a_first, control_last=a_last,
                   measured_change_pct=100 * (a_last / a_first - 1), samples_in_window=len(w))
        if len(w) >= 5:
            row["sensor_before_last"] = a_first * np.exp(-w.gap.mean())
            row["sensor_change_pct"] = 100 * (row["sensor_before_last"] / a_first - 1)
            row["sensor_error_pct"] = float(pct(np.log(row["sensor_before_last"] / a_last)))
        row["hold_error_pct"] = float(pct(np.log(a_first / a_last)))
        rows.append(row)
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(clean_dir, "phase2_inside.csv"), index=False)
    pd.set_option("display.width", 220)
    print("model:", variant)
    print("A. experiments with two control runs")
    print(A.round(3).to_string(index=False))
    v = A.dropna(subset=["sensor_error_pct"])
    print("   with a usable window: %d of %d | sensor: median %.1f %% mean %.1f %% | assume no change: median %.1f %% mean %.1f %%"
          % (len(v), len(A), v.sensor_error_pct.median(), v.sensor_error_pct.mean(), v.hold_error_pct.median(),
             v.hold_error_pct.mean()))
    same = np.sign(v.sensor_change_pct) == np.sign(v.measured_change_pct)
    big = v[v.measured_change_pct.abs() > 5]
    print("   direction right in %d of %d; among changes above 5 %%: %d of %d"
          % (same.sum(), len(v), (np.sign(big.sensor_change_pct) == np.sign(big.measured_change_pct)).sum(), len(big)))
    per = S[S.periodic].groupby("eid").gap.mean()
    print("B. periodic operation: %d experiments | activity read during the forcing: median error %.1f %%, mean %.1f %%, worst %.1f %%"
          % (len(per), np.median(pct(per)), pct(per).mean(), pct(per).max()))
    al = S.groupby("eid").gap.mean()
    e = pct(al)
    print("C. all non-control samples: %d experiments | median %.1f %%, mean %.1f %%, within 10 %%: %d | worst five: %s"
          % (len(al), np.median(e), e.mean(), (e <= 10).sum(),
             ", ".join("%s %.0f %%" % (k.replace("MeOH_", ""), x) for k, x in
                       sorted(zip(al.index, e), key=lambda z: -z[1])[:5])))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
