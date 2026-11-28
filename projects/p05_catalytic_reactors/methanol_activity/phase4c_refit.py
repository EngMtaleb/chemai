#!/usr/bin/env python3
"""Phase 4c: the water law (and then everything) refitted on whole trajectories.

Usage:
    python phase4c_refit.py CLEAN_DIR

Protocol and rule: PROGRAM.md, "Phase 4c". Cached per fold in CLEAN_DIR/phase4c_cache.
Writes phase4c_scores.csv and phase4c_samples.pkl.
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
spec = importlib.util.spec_from_file_location("phase4b_water", os.path.join(HERE, "phase4b_water.py"))
p4b = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p4b      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(p4b)
p4, p2, ss = p4b.p4, p4b.p2, p4b.ss
SP = p4.SPECIES


def run(blocks, kin, off, wat, woff, gamma, veff):
    """wat = [w0, slope in 1000/T, order CO, order CO2, order H2]; woff = offset per charge; gamma = activity exponent."""
    mo, mw = float(np.mean(list(off.values()))), float(np.mean(list(woff.values())))
    out = []
    for b in blocks:
        k = kin.copy()
        k[0] += off.get(b["charge"], mo)
        w = np.array([wat[0] + woff.get(b["charge"], mw) + gamma * np.log(b["a0"]), wat[1], wat[2], wat[3], wat[4]])
        y = p4b.simulate3(b["nco"], b["nco2"], b["nh2"], b["nn2"], b["temp"], b["p"], b["a0"], b["y06"], b["vol"],
                          b["mcat"], k, w, veff, p2.DT_S / 3600)[b["idx"]]
        n2 = np.maximum(y[:, 3], 1e-9)
        out.append(dict(meoh=y[:, 4] / n2, co=y[:, 0] / n2, co2=y[:, 1] / n2, h2o=y[:, 5] / n2))
    return out


def residuals(blocks, sims, species):
    f = p4.response_factors(blocks, sims, ["co", "co2"])
    res = []
    for sp in species:
        per = {}
        for b, s in zip(blocks, sims):
            m = b["ok"][sp]
            if m.any():
                r = np.log(b["meas"][sp][m] / np.maximum(s[sp][m], 1e-9)) - f.get((sp, b["charge"]), f.get((sp, None), 0.0))
                per.setdefault(b["eid"], []).append(r)
        parts = [np.concatenate(v) / np.sqrt(sum(len(x) for x in v)) for v in per.values()]
        r = np.clip(np.nan_to_num(np.concatenate(parts), nan=10.0, posinf=10.0, neginf=-10.0), -10, 10)
        res.append(r / np.sqrt(len(parts)))
    return np.concatenate(res)


def score(P):
    rows = []
    for v, g in P.groupby("variant"):
        for sp in SP:
            s = g[g["ok_" + sp]]
            ape = 100 * (s["sim_" + sp] / s["meas_" + sp] - 1).abs()
            by = ape.groupby(s.eid).mean()
            rows.append(dict(variant=v, species=sp, n=len(s), mape=ape.mean(), median_ape=ape.median(),
                             mape_per_experiment=by.mean(), experiments_within_15=int((by <= 15).sum()),
                             n_experiments=len(by)))
        for sp in SP:
            e = p4.last_gap_errors(g, sp)
            rows.append(dict(variant=v + " + last gap (30 min ahead)", species=sp, n=len(e), mape=np.nanmean(e),
                             median_ape=np.nanmedian(e)))
    return pd.DataFrame(rows)


def main(clean_dir):
    U, L, T = p4b.part1.__globals__["water_table"](clean_dir)[1], None, pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    blocks, _ = p2.build_blocks(clean_dir)
    blocks = p4.add_species(blocks, clean_dir)
    fold = p2.folds_of(T)
    D = ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    Lm = D[D.activity.notna()]
    Um = Lm[(Lm.settled == 1) & (Lm.feed_type == "co_and_co2")].reset_index(drop=True)
    cache = os.path.join(clean_dir, "phase4c_cache")
    os.makedirs(cache, exist_ok=True)
    parts, pars = [], []
    for k in range(p2.N_FOLDS):
        path = os.path.join(cache, "fold%d.pkl" % k)
        if os.path.exists(path):
            P, par = pd.read_pickle(path)
        else:
            tr = [b for b in blocks if fold[b["eid"]] != k]
            te = [b for b in blocks if fold[b["eid"]] == k]
            kin, off = p2.kinetics(Um[Um.eid.map(fold) != k])
            kin, off, dyn = p2.fit_refit(tr, 0, kin, off, p2.fit_dynamic(tr, 0, kin, off))
            veff = float(dyn[0])
            wm = p4b.WaterModel("own_exponent").fit(U[U.eid.map(fold) != k])
            c = wm.coefficients()
            wat0, woff0, g0 = c[:5].copy(), dict(wm.offset), float(c[5])
            charges = sorted(woff0)
            mch = sorted(off)

            def collect(name, kin_, off_, wat, woff, gam, ve):
                f = p4.response_factors(tr, run(tr, kin_, off_, wat, woff, gam, ve), ["co", "co2"])
                f.update({("meoh", None): 0.0, ("h2o", None): 0.0})
                return p4.collect(te, run(te, kin_, off_, wat, woff, gam, ve), f, k, name)

            out = [collect("water_own_exponent", kin, off, wat0, woff0, g0, veff)]

            # water law only
            def unpack_w(th):
                return np.array([wat0[0], th[0], th[1], th[2], th[3]]), {ch: th[5 + i] for i, ch in enumerate(charges)}, th[4]
            x0 = [wat0[1], wat0[2], wat0[3], wat0[4], g0] + [woff0[ch] for ch in charges]
            lo = [-20, -2, -2, -2, -0.5] + [-15] * len(charges)
            hi = [20, 3, 3, 3, 1.5] + [15] * len(charges)
            fw = least_squares(lambda th: residuals(tr, run(tr, kin, off, *unpack_w(th), veff), ["h2o", "co2", "co"]),
                               np.clip(x0, lo, hi), bounds=(lo, hi), loss="soft_l1", f_scale=0.05, max_nfev=40, diff_step=1e-3)
            wat1, woff1, g1 = unpack_w(fw.x)
            out.append(collect("water_refit", kin, off, wat1, woff1, g1, veff))

            # everything together
            nw = len(fw.x)

            def unpack_all(th):
                w = unpack_w(th[:nw])
                kin_ = np.array(th[nw:nw + 5])
                off_ = {ch: th[nw + 5 + i] for i, ch in enumerate(mch)}
                return kin_, off_, w[0], w[1], w[2], float(np.exp(th[-1]))
            xa = list(fw.x) + list(kin) + [off[ch] for ch in mch] + [np.log(veff)]
            la = lo + [-60, -30, -2, -2, -2] + [-15] * len(mch) + [np.log(0.5)]
            ha = hi + [60, 30, 3, 3, 3] + [15] * len(mch) + [np.log(4.0)]
            fa = least_squares(lambda th: residuals(tr, run(tr, *unpack_all(th)), SP), np.clip(xa, la, ha), bounds=(la, ha),
                               loss="soft_l1", f_scale=0.05, max_nfev=40, diff_step=1e-3)
            out.append(collect("joint_refit", *unpack_all(fa.x)))
            P = pd.concat(out, ignore_index=True)
            par = dict(water_refit=[float(v) for v in fw.x[:5]], joint=[float(v) for v in fa.x[:5]],
                       joint_kin=[float(v) for v in fa.x[nw:nw + 5]], veff_joint=float(np.exp(fa.x[-1])))
            pd.to_pickle((P, par), path)
        parts.append(P); pars.append(par)
        print("fold %d done" % k, flush=True)
    P = pd.concat(parts, ignore_index=True)
    P.to_pickle(os.path.join(clean_dir, "phase4c_samples.pkl"))
    R = score(P)
    R.to_csv(os.path.join(clean_dir, "phase4c_scores.csv"), index=False)
    pd.set_option("display.width", 230)
    print(R[~R.variant.str.contains("last gap")].round(2).to_string(index=False))
    tot = R.groupby("variant").mape.mean()
    print("\ntotal (mean of the four species):")
    print(tot.round(2).to_string())
    base, meoh = tot["water_own_exponent"], R[R.species == "meoh"].set_index("variant").mape
    for v in ("water_refit", "joint_refit"):
        print("%s: total %.2f (needs <= %.2f), methanol %.2f (needs <= 6.27) -> %s"
              % (v, tot[v], 0.9 * base, meoh[v], "passes" if tot[v] <= 0.9 * base and meoh[v] <= 6.27 else "fails"))
    for name in ("water_refit", "joint"):
        a = np.median(np.array([p[name] for p in pars]), axis=0)
        print("%s water law (median over folds): activation energy %.0f kJ/mol, orders CO %.2f, CO2 %.2f, H2 %.2f, activity exponent %.2f"
              % (name, -a[0] * 8.314, a[1], a[2], a[3], a[4]))
    jk = np.median(np.array([p["joint_kin"] for p in pars]), axis=0)
    print("joint methanol law: activation energy %.0f kJ/mol, orders CO %.2f, CO2 %.2f, H2 %.2f; volume factor %.2f"
          % (-jk[1] * 8.314, jk[2], jk[3], jk[4], np.median([p["veff_joint"] for p in pars])))
    for v in ("water_refit", "joint_refit"):
        g = P[(P.variant == v) & P.ok_h2o]
        by = (100 * (g.sim_h2o / g.meas_h2o - 1).abs()).groupby(g.eid).mean()
        print("%s, water: worst experiments %s" % (v, by.sort_values(ascending=False).head(4).round(0).to_dict()))
    e79 = P[(P.eid == "MeOH_079")]
    for v in ("joint_refit",):
        e = e79[e79.variant == v]
        print("MeOH_079 with %s:" % v, {sp: round(float((100 * (e["sim_" + sp] / e["meas_" + sp] - 1).abs())[e["ok_" + sp]].mean()), 2) for sp in SP})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
