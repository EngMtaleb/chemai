#!/usr/bin/env python3
"""External benchmark: the final system on the train/test split of the paper that published the dataset.

Usage:
    python external_benchmark.py CLEAN_DIR            the one real run
    python external_benchmark.py CLEAN_DIR --mock     debugging split inside the training experiments

Protocol and rule: PROGRAM.md, "External benchmark on the authors' split".
Writes benchmark_samples.pkl (frozen predictions), benchmark_scores.csv, benchmark_by_experiment.csv.
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("phase4e_reversible", os.path.join(HERE, "phase4e_reversible.py"))
p4e = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p4e      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(p4e)
p4d, p4c, p4, p2, ss = p4e.p4d, p4e.p4c, p4e.p4, p4e.p2, p4e.ss

TEST = ["MeOH_%03d" % i for i in (25, 27, 33, 41, 42, 44, 53, 54, 76, 79)]
TRAIN = ["MeOH_%03d" % i for i in list(range(19, 25)) + [26] + list(range(28, 33)) + list(range(34, 41)) + [43]
         + list(range(45, 53)) + [55, 73, 74, 77, 81, 83]]
SIX = ["meoh", "co", "co2", "h2", "h2o", "n2"]
COL = dict(co=0, co2=1, h2=2, n2=3, meoh=4, h2o=5)          # column of each species in the simulated composition
NAME = dict(meoh="CH3OH", co="CO", co2="CO2", h2="H2", h2o="H2O", n2="N2")
FLOOR = dict(meoh=0.001, h2o=0.001, co=0.005, co2=0.005, h2=0.005, n2=0.005)
PUBLISHED = {"published: hybrid model": [10.00, 9.05, 6.68, 6.33, 10.20, 8.65],
             "published: mechanistic model": [12.70, 8.72, 6.79, 6.45, 11.00, 8.75]}
VARIANTS = ["no_measurement_model", "as_built", "with_measurement_model"]


def timeline_with_missing(clean_dir, wanted):
    """activity_timeline plus one row for wanted experiments that have no control run but can be given an activity."""
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    E = pd.read_csv(os.path.join(clean_dir, "experiments.csv"), parse_dates=["t_start"]).set_index("eid")
    A = pd.read_csv(os.path.join(clean_dir, "activity_published.csv")).set_index("eid").activity
    rows, how = [], {}
    for e in wanted:
        if e in set(T.eid) or e not in E.index:
            continue
        t0, c = E.t_start[e], E.charge[e]
        if e in A.index and np.isfinite(A[e]):
            a, how[e] = float(A[e]), "published value"
        else:
            before = T[(T.charge == c) & (T.t1 < t0)].sort_values("t1")
            if len(before) == 0:
                continue
            a, how[e] = float(before.activity.iloc[-1]), "held from %s" % before.eid.iloc[-1]
        rows.append(dict(eid=e, charge=c, t0=t0, t1=t0, activity=a, is_base=0, order_in_experiment=1))
    return pd.concat([T, pd.DataFrame(rows)], ignore_index=True) if rows else T, how


def add_fractions(blocks, clean_dir):
    gc = pd.read_csv(os.path.join(clean_dir, "outlet_gc_clean.csv"), parse_dates=["t"]).set_index(["eid", "t"])
    for b in blocks:
        g = gc.loc[[(b["eid"], pd.Timestamp(t)) for t in b["t"]]]
        wide = np.ones(len(g), bool)
        wide[0] = False
        b["x"] = {s: g["y_" + s].to_numpy() for s in SIX}
        b["ok_std"] = {s: (b["ok"][s] if s in b["ok"] else b["scored"]) & (b["x"][s] >= FLOOR[s]) for s in SIX}
        b["ok_wide"] = {s: wide & (b["x"][s] >= FLOOR[s]) for s in SIX}
    return blocks


def compositions(blocks, kin, off, th, kappa, gamma, veff):
    """Simulated mole fractions at the GC sample times (n x 6), same model as phase4e_reversible.run."""
    mo, mk = float(np.mean(list(off.values()))), float(np.mean(list(kappa.values())))
    out = []
    for b in blocks:
        k = kin.copy()
        k[0] += off.get(b["charge"], mo)
        w = np.array([th[0] + gamma * np.log(b["a0"]), th[1], th[2], th[3]])
        out.append(p4e.simulate4(b["nco"], b["nco2"], b["nh2"], b["nn2"], b["temp"], b["p"], b["a0"], b["y06"], b["vol"],
                                 b["mcat"], k, w, kappa.get(b["charge"], mk), veff, p2.DT_S / 3600)[b["idx"]])
    return out


def fit(tr, Um):
    """The fitting procedure of phase 4e, variant reversible_shift, on the given training blocks."""
    kin, off = p2.kinetics(Um)
    kin, off, dyn = p2.fit_refit(tr, 0, kin, off, p2.fit_dynamic(tr, 0, kin, off))
    veff = float(dyn[0])
    F = p4d.water_training_frame(tr, p4d.simulate(tr, kin, off, veff))
    d = F.y - F.ln_weq
    k0 = {c: float(np.average(d[F.charge == c], weights=F.w[F.charge == c])) for c in F.charge.unique()}
    charges = sorted(k0)

    def unpack(th):
        return np.array(th[:4]), {c: float(np.exp(th[4 + i])) for i, c in enumerate(charges)}, th[-1]
    x0 = [2.0, -6.0, 1.0, 0.5] + [k0[c] + 0.3 for c in charges] + [0.1]
    lo = [-6, -25, 0, 0] + [np.log(0.5)] * len(charges) + [-0.5]
    hi = [12, 10, 2, 2] + [np.log(20.0)] * len(charges) + [1.5]
    f = least_squares(lambda th: p4c.residuals(tr, p4e.run(tr, kin, off, *unpack(th), veff), ["h2o", "co2", "co"]),
                      np.clip(x0, lo, hi), bounds=(lo, hi), loss="soft_l1", f_scale=0.05, max_nfev=60, diff_step=1e-2)
    th, kap, gam = unpack(f.x)
    fac = p4.response_factors(tr, p4e.run(tr, kin, off, th, kap, gam, veff), ["co", "co2"])
    model = dict(kin=kin, off=off, th=th, kappa=kap, gamma=float(gam), veff=veff)
    # factor of the N2 and H2 mole fractions per charge, on the training experiments
    acc = {}
    for b, y in zip(tr, compositions(tr, **model)):
        for s in ("n2", "h2"):
            m = b["ok_std"][s] & (y[:, COL[s]] > 1e-9)
            if m.any():
                acc.setdefault((s, b["charge"]), []).append(np.log(b["x"][s][m] / y[m, COL[s]]))
    g = {k: float(np.mean(np.concatenate(v))) for k, v in acc.items()}
    for s in ("n2", "h2"):
        g[(s, None)] = float(np.mean([v for (s_, c), v in g.items() if s_ == s]))
    return model, fac, g


def predict(te, model, fac, g):
    rows = []
    for b, y in zip(te, compositions(te, **model)):
        c = b["charge"]
        f = {s: fac.get((s, c), fac[(s, None)]) for s in ("co", "co2")}
        gn, gh = g.get(("n2", c), g[("n2", None)]), g.get(("h2", c), g[("h2", None)])
        full = dict(meoh=gn, h2o=gn, n2=gn, co=gn + f["co"], co2=gn + f["co2"], h2=gh)
        d = dict(eid=b["eid"], charge=c, t=b["t"], activity_input=b["a0"])
        for s in SIX:
            sim = y[:, COL[s]]
            d["meas_" + s] = b["x"][s]
            d["ok_std_" + s], d["ok_wide_" + s] = b["ok_std"][s], b["ok_wide"][s]
            d["no_measurement_model_" + s] = sim
            d["as_built_" + s] = sim * np.exp(f.get(s, 0.0))
            d["with_measurement_model_" + s] = sim * np.exp(full[s])
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def score(P, experiments=None):
    if experiments is not None:
        P = P[P.eid.isin(experiments)]
    rows = []
    for mask in ("std", "wide"):
        for v in VARIANTS:
            for den in ("measured", "model"):
                r = dict(mask=mask, variant=v, denominator=den)
                for s in SIX:
                    q = P[P["ok_%s_%s" % (mask, s)]]
                    e = 100 * (q[v + "_" + s] - q["meas_" + s]).abs() / (q["meas_" + s] if den == "measured" else q[v + "_" + s])
                    r[NAME[s]] = float(e.mean())
                    r[NAME[s] + "_per_experiment"] = float(e.groupby(q.eid).mean().mean())
                    r["n_" + NAME[s]] = int(len(q))
                r["total_six"] = float(np.mean([r[NAME[s]] for s in SIX]))
                r["total_four"] = float(np.mean([r[NAME[s]] for s in ("meoh", "co", "co2", "h2o")]))
                rows.append(r)
    return pd.DataFrame(rows)


def main(clean_dir, mock=False):
    T, how = timeline_with_missing(clean_dir, TEST + TRAIN)
    E = pd.read_csv(os.path.join(clean_dir, "experiments.csv"))
    train = [e for e in TRAIN if e in set(E.eid) and e not in how and e in set(T.eid)]
    test = [e for e in TEST if e in set(T.eid)]
    if mock:                                             # debugging only: the real test experiments are never simulated
        test, train = train[3::5], [e for i, e in enumerate(train) if i % 5 != 3]
    blocks, _ = p2.build_blocks(clean_dir, timeline=T[T.eid.isin(train + test)])
    blocks = add_fractions(p4.add_species(blocks, clean_dir), clean_dir)
    D = ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    Um = D[D.activity.notna() & (D.settled == 1) & (D.feed_type == "co_and_co2") & D.eid.isin(train)].reset_index(drop=True)
    tr = [b for b in blocks if b["eid"] in train]
    te = [b for b in blocks if b["eid"] in test]
    print("training experiments: %d (of %d in the paper's list; not in the dataset: %s; no activity input: %s)"
          % (len(train), len(TRAIN), [e for e in TRAIN if e not in set(E.eid)],
             [e for e in TRAIN if e in set(E.eid) and e not in train]))
    print("test experiments: %d | activity input where there is no control run: %s" % (len(test), {e: how[e] for e in test if e in how}))
    model, fac, g = fit(tr, Um)
    P = predict(te, model, fac, g)
    tag = "mock_" if mock else ""
    P.to_pickle(os.path.join(clean_dir, tag + "benchmark_samples.pkl"))
    R = score(P)
    R.to_csv(os.path.join(clean_dir, tag + "benchmark_scores.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = [NAME[s] for s in SIX] + ["total_six", "total_four"]
    for mask, label in (("std", "mask (i): ours"), ("wide", "mask (ii): wide")):
        t = R[(R["mask"] == mask) & (R.denominator == "measured")].set_index("variant")[cols]
        for k, v in PUBLISHED.items():
            t.loc[k] = v + [np.mean(v), np.mean([v[0], v[1], v[2], v[4]])]
        print("\n%s - MAPE %%, %d samples of methanol" % (label, int(R[(R["mask"] == mask)].n_CH3OH.iloc[0])))
        print(t.round(2).to_string())
    print("\nother reading of the denominator (model value), with_measurement_model:")
    print(R[(R.variant == "with_measurement_model") & (R.denominator == "model")].set_index("mask")[cols].round(2).to_string())
    by = []
    for e, q in P.groupby("eid"):
        r = dict(eid=e, charge=int(q.charge.iloc[0]), activity_input=float(q.activity_input.iloc[0]), samples=len(q))
        for s in SIX:
            m = q["ok_std_" + s]
            r[NAME[s]] = float((100 * (q["with_measurement_model_" + s] / q["meas_" + s] - 1).abs())[m].mean()) if m.any() else np.nan
        r["total_six"] = float(np.nanmean([r[NAME[s]] for s in SIX]))
        by.append(r)
    B = pd.DataFrame(by)
    B.to_csv(os.path.join(clean_dir, tag + "benchmark_by_experiment.csv"), index=False)
    print("\nper experiment, with_measurement_model, mask (i):")
    print(B.round(2).to_string(index=False))
    if not mock:
        rest = [e for e in test if e not in how]
        R2 = score(P, rest)
        print("\nwithout the experiments that have no control run (%d left), with_measurement_model:" % len(rest))
        print(R2[(R2.variant == "with_measurement_model") & (R2.denominator == "measured")].set_index("mask")[cols].round(2).to_string())
        full = R[(R.variant == "with_measurement_model") & (R.denominator == "measured")].set_index("mask")
        ok = {m: bool(full.total_six[m] <= 8.49 and full.CH3OH[m] <= 10.00) for m in ("std", "wide")}
        raw = R[(R.variant == "no_measurement_model") & (R.denominator == "measured")].set_index("mask").total_six
        print("\nRULE: with_measurement_model total <= 8.49 and methanol <= 10.00 -> mask (i): %s, mask (ii): %s" % (ok["std"], ok["wide"]))
        print("      no_measurement_model total: mask (i) %.2f, mask (ii) %.2f" % (raw["std"], raw["wide"]))
    print("fitted: volume factor %.2f, gamma %.2f, kappa %s, N2 factor %s, H2 factor %s"
          % (model["veff"], model["gamma"], {int(c): round(v, 2) for c, v in model["kappa"].items()},
             {int(c): round(float(np.exp(v)), 3) for (s, c), v in g.items() if s == "n2" and c is not None},
             {int(c): round(float(np.exp(v)), 3) for (s, c), v in g.items() if s == "h2" and c is not None}))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(sys.argv[1], mock=len(sys.argv) == 3 and sys.argv[2] == "--mock")
