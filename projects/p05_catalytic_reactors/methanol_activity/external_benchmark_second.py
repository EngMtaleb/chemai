#!/usr/bin/env python3
"""Second (and last) run on the published split: the first-run system plus the calendar-local factors of phase 4g.

Usage:
    python external_benchmark_second.py CLEAN_DIR [--mock]

Protocol: PROGRAM.md, "Second run on the published split". Writes benchmark2_samples.pkl and benchmark2_scores.csv.
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("phase4g_water", os.path.join(HERE, "phase4g_water.py"))
g4 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = g4      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(g4)
eb, p2, p4, ss = g4.eb, g4.p2, g4.p4, g4.ss
ROWS = ["with_measurement_model", "second_past", "second_both_all"]
LABEL = {"with_measurement_model": "first run (unchanged system)", "second_past": "second run: local factor, past only, water",
         "second_both_all": "second run: local factor, both sides, water + CO + CO2"}


def score(P, experiments=None):
    if experiments is not None:
        P = P[P.eid.isin(experiments)]
    rows = []
    for mask in ("std", "wide"):
        for v in ROWS:
            r = dict(mask=mask, variant=v)
            for s in eb.SIX:
                q = P[P["ok_%s_%s" % (mask, s)]]
                e = 100 * (q[v + "_" + s] / q["meas_" + s] - 1).abs()
                r[eb.NAME[s]] = float(e.mean())
            r["total_six"] = float(np.mean([r[eb.NAME[s]] for s in eb.SIX]))
            r["total_four"] = float(np.mean([r[eb.NAME[s]] for s in ("meoh", "co", "co2", "h2o")]))
            rows.append(r)
    return pd.DataFrame(rows)


def main(clean_dir, mock=False):
    T, how = eb.timeline_with_missing(clean_dir, eb.TEST + eb.TRAIN)
    E = pd.read_csv(os.path.join(clean_dir, "experiments.csv"), parse_dates=["t_start", "t_end"]).set_index("eid")
    start, end, charge_of = E.t_start.to_dict(), E.t_end.to_dict(), E.charge.to_dict()
    train = [e for e in eb.TRAIN if e in E.index and e not in how and e in set(T.eid)]
    test = [e for e in eb.TEST if e in set(T.eid)]
    if mock:
        test, train = train[3::5], [e for i, e in enumerate(train) if i % 5 != 3]
    blocks, _ = p2.build_blocks(clean_dir, timeline=T[T.eid.isin(train + test)])
    blocks = eb.add_fractions(p4.add_species(blocks, clean_dir), clean_dir)
    D = ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    Um = D[D.activity.notna() & (D.settled == 1) & (D.feed_type == "co_and_co2") & D.eid.isin(train)].reset_index(drop=True)
    tr = [b for b in blocks if b["eid"] in train]
    te = [b for b in blocks if b["eid"] in test]
    model, fac, g = eb.fit(tr, Um)
    P = eb.predict(te, model, fac, g)
    s_tr = g4.run(tr, model["kin"], model["off"], model["th"], model["kappa"], model["gamma"], model["veff"])
    offs = {sp: g4.experiment_offsets(tr, s_tr, sp) for sp in ("h2o", "co", "co2")}
    used = []
    for s in eb.SIX:
        P["second_past_" + s] = P["with_measurement_model_" + s]
        P["second_both_all_" + s] = P["with_measurement_model_" + s]
    for e in test:
        m = P.eid == e
        c = charge_of[e]
        past = g4.local_factor(e, charge_of, start, end, offs["h2o"], True)
        row = dict(eid=e, water_past=past)
        if past is not None:
            P.loc[m, "second_past_h2o"] *= np.exp(past)
        for sp in ("h2o", "co", "co2"):
            both = g4.local_factor(e, charge_of, start, end, offs[sp], False)
            base = 0.0 if sp == "h2o" else fac.get((sp, c), fac[(sp, None)])
            row[sp + "_both"] = both
            if both is not None:
                P.loc[m, "second_both_all_" + sp] *= np.exp(both - base)
        used.append(row)
    tag = "mock_" if mock else ""
    P.to_pickle(os.path.join(clean_dir, tag + "benchmark2_samples.pkl"))
    R = score(P)
    R.to_csv(os.path.join(clean_dir, tag + "benchmark2_scores.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = [eb.NAME[s] for s in eb.SIX] + ["total_six", "total_four"]
    for mask, label in (("std", "mask (i): ours"), ("wide", "mask (ii): wide")):
        t = R[R["mask"] == mask].set_index("variant")[cols].rename(index=LABEL)
        for k, v in eb.PUBLISHED.items():
            t.loc[k] = v + [np.mean(v), np.mean([v[0], v[1], v[2], v[4]])]
        print("\n%s - MAPE %%" % label)
        print(t.round(2).to_string())
    by = []
    for e, q in P.groupby("eid"):
        m = q.ok_std_h2o
        by.append(dict(eid=e, **{v.replace("with_measurement_model", "first_run"): float((100 * (q[v + "_h2o"] / q.meas_h2o - 1).abs())[m].mean()) for v in ROWS}))
    print("\nwater per experiment, mask (i):")
    print(pd.DataFrame(by).round(1).to_string(index=False))
    print("\nlocal factors used (ln):")
    print(pd.DataFrame(used).round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(sys.argv[1], mock=len(sys.argv) == 3 and sys.argv[2] == "--mock")
