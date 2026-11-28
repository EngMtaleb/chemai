#!/usr/bin/env python3
"""Phase 5a: the dynamic four-species system and its correction layer on a catalyst charge never seen.

Usage:
    python phase5a_new_charge.py CLEAN_DIR

Protocol and rule: PROGRAM.md, "Phase 5". Cached per charge in CLEAN_DIR/phase5a_cache.
Writes phase5a_scores.csv and phase5a_samples.pkl.
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("phase4h_guarded", os.path.join(HERE, "phase4h_guarded.py"))
h4 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = h4      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(h4)
g4, eb, p2, p4, ss = h4.g4, h4.eb, h4.p2, h4.p4, h4.ss
SP = ["meoh", "co", "co2", "h2o"]
NAME = dict(meoh="CH3OH", co="CO", co2="CO2", h2o="H2O")
VARIANTS = ["no_calibration", "one_run_calibration", "one_run_calibration + layer"]
WINDOW_MIN = 15     # the first implementation used the whole control run, start-up included; corrected, see PROGRAM.md


def calibrate(te, model, fac, charge, window):
    """Per-charge numbers of a new charge from the samples of its first control run only."""
    eid, t0, t1 = window
    cal = [b for b in te if b["eid"] == eid]
    masks = [(b["t"] >= np.datetime64(t0)) & (b["t"] <= np.datetime64(t1)) for b in cal]
    off, kap = dict(model["off"]), dict(model["kappa"])
    off[charge], kap[charge] = float(np.mean(list(off.values()))), float(np.mean(list(kap.values())))

    def gap(sp, sims):
        v = [np.log(b["meas"][sp][m & b["ok"][sp]] / np.maximum(s[sp][m & b["ok"][sp]], 1e-9)) for b, s, m in zip(cal, sims, masks)]
        v = np.concatenate(v) if v else np.array([])
        return float(v.mean()) if len(v) else 0.0
    for _ in range(8):
        sims = g4.run(cal, model["kin"], off, model["th"], kap, model["gamma"], model["veff"])
        off[charge] += gap("meoh", sims)
        kap[charge] = float(np.clip(kap[charge] * np.exp(gap("h2o", sims)), 0.3, 30.0))
    sims = g4.run(cal, model["kin"], off, model["th"], kap, model["gamma"], model["veff"])
    f = dict(fac)
    f[("co", charge)], f[("co2", charge)] = gap("co", sims), gap("co2", sims)
    n = int(sum((m & b["ok"]["meoh"]).sum() for b, m in zip(cal, masks)))
    return off, kap, f, n, (gap("meoh", sims), gap("h2o", sims))


def main(clean_dir):
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    blocks, _ = p2.build_blocks(clean_dir)
    blocks = eb.add_fractions(p4.add_species(blocks, clean_dir), clean_dir)
    D = ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    U = D[D.activity.notna() & (D.settled == 1) & (D.feed_type == "co_and_co2")].reset_index(drop=True)
    cache = os.path.join(clean_dir, "phase5a_cache")
    os.makedirs(cache, exist_ok=True)
    parts, notes = [], []
    for c in sorted({b["charge"] for b in blocks}):
        path = os.path.join(cache, "charge%d.pkl" % c)
        if os.path.exists(path):
            P, note = pd.read_pickle(path)
        else:
            tr = [b for b in blocks if b["charge"] != c]
            te = [b for b in blocks if b["charge"] == c]
            model, fac, _ = eb.fit(tr, U[U.charge != c].reset_index(drop=True))
            fac = dict(fac); fac.update({("meoh", None): 0.0, ("h2o", None): 0.0})
            base = (model["kin"], model["off"], model["th"], model["kappa"], model["gamma"], model["veff"])
            w = T[(T.charge == c) & (T.is_base == 1)].iloc[0]
            t_cal = w.t1 - pd.Timedelta(minutes=WINDOW_MIN)      # the settled end of the control run, as for the activity itself
            off, kap, fcal, n_cal, left = calibrate(te, model, fac, c, (w.eid, t_cal, w.t1))
            s_none = g4.run(te, *base)
            s_cal = g4.run(te, model["kin"], off, model["th"], kap, model["gamma"], model["veff"])
            A = p4.collect(te, s_none, fac, c, "no_calibration")
            B = p4.collect(te, s_cal, fcal, c, "one_run_calibration")
            L = B.copy(); L["variant"] = "one_run_calibration + layer"
            # the guarded boosting of phase 4i, trained on the other charges
            s_tr = g4.run(tr, *base)
            Ftr = np.vstack([g4.features(b, s) for b, s in zip(tr, s_tr)])
            Fte = np.vstack([g4.features(b, s) for b, s in zip(te, s_cal)])
            Ctr = p4.collect(tr, s_tr, fac, c, "train")
            inside_any = {}
            for sp in SP:
                ok = Ctr["ok_" + sp].to_numpy()
                Xtr = Ftr[ok]
                ytr = np.log(Ctr["meas_" + sp].to_numpy()[ok] / np.maximum(Ctr["sim_" + sp].to_numpy()[ok], 1e-9))
                eid_tr = Ctr.eid.to_numpy()[ok]
                wtr = (1.0 / pd.Series(eid_tr).map(pd.Series(eid_tr).value_counts())).to_numpy()
                lo, hi = Xtr.min(axis=0), Xtr.max(axis=0)
                corr = np.clip(h4.boosting(Xtr, ytr, wtr).predict(np.clip(Fte, lo, hi)), np.quantile(ytr, 0.01), np.quantile(ytr, 0.99))
                sd, nn, thr = h4.distance_guard(Xtr, eid_tr)
                inside = nn.kneighbors(Fte[:, h4.OPER] / sd)[0][:, 0] <= thr
                L["sim_" + sp] = np.where(inside, B["sim_" + sp].to_numpy() * np.exp(corr), B["sim_" + sp].to_numpy())
                inside_any[sp] = inside
            P = pd.concat([A, B, L], ignore_index=True)
            in_cal = (P.eid == w.eid) & (P.t >= t_cal) & (P.t <= w.t1)
            P["calibration_sample"] = in_cal
            P["charge"] = c
            P["inside_guard"] = np.tile(inside_any["meoh"], 3)
            note = dict(charge=c, calibration_experiment=w.eid, calibration_samples=n_cal,
                        offset_average=float(np.mean(list(model["off"].values()))), offset_calibrated=off[c],
                        kappa_average=float(np.mean(list(model["kappa"].values()))), kappa_calibrated=kap[c],
                        co_factor=fcal[("co", c)], co2_factor=fcal[("co2", c)], gap_left_meoh=left[0], gap_left_h2o=left[1])
            pd.to_pickle((P, note), path)
        parts.append(P); notes.append(note)
        print("charge %d done" % c, flush=True)
    P = pd.concat(parts, ignore_index=True)
    P.to_pickle(os.path.join(clean_dir, "phase5a_samples.pkl"))
    # reference: the five-fold numbers of phase 4e on the same experiments
    E = pd.read_csv(os.path.join(clean_dir, "experiments.csv")).set_index("eid").charge
    ref = pd.read_pickle(os.path.join(clean_dir, "phase4e_samples.pkl"))
    ref = ref[ref.variant == "reversible_shift"].assign(charge=lambda d: d.eid.map(E), variant="five folds, charge seen (phase 4e)")
    Q = P[~P.calibration_sample]
    rows = []
    for (c, v), g in pd.concat([ref, Q], ignore_index=True).groupby(["charge", "variant"], sort=False):
        r = dict(charge=int(c), variant=v, experiments=int(g.eid.nunique()))
        for sp in SP:
            q = g[g["ok_" + sp]]
            r[NAME[sp]] = float((100 * (q["sim_" + sp] / q["meas_" + sp] - 1).abs()).mean())
        r["total"] = float(np.mean([r[NAME[sp]] for sp in SP]))
        rows.append(r)
    R = pd.DataFrame(rows).sort_values(["charge"], kind="stable")
    R.to_csv(os.path.join(clean_dir, "phase5a_scores.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R.round(2).to_string(index=False))
    print("\ncalibration:")
    print(pd.DataFrame(notes).round(3).to_string(index=False))
    seen = R[R.variant.str.startswith("five folds")].set_index("charge")
    cal = R[R.variant == "one_run_calibration"].set_index("charge")
    lay = R[R.variant == "one_run_calibration + layer"].set_index("charge")
    print("\nrule, charges 5 and 6:")
    for sp in SP:
        n = NAME[sp]
        ratio = [cal.loc[c, n] / seen.loc[c, n] for c in (5, 6)]
        print("%-6s unseen/seen = %.2f, %.2f -> carries over: %s | layer raises the error on a large charge: %s"
              % (n, ratio[0], ratio[1], max(ratio) <= 1.5, any(lay.loc[c, n] > cal.loc[c, n] for c in (5, 6))))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
