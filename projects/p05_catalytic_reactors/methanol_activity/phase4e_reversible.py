#!/usr/bin/env python3
"""Phase 4e: water from a reversible shift reaction inside the reactor balance.

Usage:
    python phase4e_reversible.py CLEAN_DIR

Protocol and rule: PROGRAM.md, "Phase 4e". Cached per fold in CLEAN_DIR/phase4e_cache.
Writes phase4e_scores.csv and phase4e_samples.pkl.
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("phase4d_equilibrium", os.path.join(HERE, "phase4d_equilibrium.py"))
p4d = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p4d      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(p4d)
p4c, p4, p2, ss = p4d.p4c, p4d.p4, p4d.p2, p4d.ss
SP = p4.SPECIES


@njit(cache=True)
def simulate4(nco, nco2, nh2, nn2, temp_k, p_bar, a0, y0, vol_m3, mcat_kg, kin, wat, kappa, veff, dt_h):
    """Six species. wat = [w0 (activity term included), slope in 1000/T, order CO2, order H2]."""
    n = len(temp_k)
    out = np.empty((n, 6))
    y = y0.copy()
    for i in range(n):
        t, p = temp_k[i], p_bar[i]
        ng = p * 1e5 * vol_m3 * veff / (8.314 * t)
        fin = nco[i] + nco2[i] + nh2[i] + nn2[i]
        sub = max(1, int(np.ceil(dt_h / (0.2 * ng / max(fin, 1e-6)))))
        h = dt_h / sub
        keq1 = 10.0 ** (5139.0 / t - 12.621)
        keq2 = kappa * 10.0 ** (-2073.0 / t + 2.029)
        for _ in range(sub):
            pco, pco2, ph2 = max(y[0] * p, 1e-3), max(y[1] * p, 1e-3), max(y[2] * p, 1e-3)
            eq1 = min(max(1.0 - y[4] * p / (pco * ph2 * ph2) / keq1, 0.05), 1.0)
            r1 = mcat_kg * a0 * np.exp(kin[0] + kin[1] * 1000.0 / t + kin[2] * np.log(pco) + kin[3] * np.log(pco2)
                                       + kin[4] * np.log(ph2)) * eq1
            fout = fin - 2.0 * r1
            y[0] += h * (nco[i] - fout * y[0] - r1) / ng
            y[1] += h * (nco2[i] - fout * y[1]) / ng
            y[2] += h * (nh2[i] - fout * y[2] - 2.0 * r1) / ng
            y[3] += h * (nn2[i] - fout * y[3]) / ng
            y[4] += h * (-fout * y[4] + r1) / ng
            y[5] += h * (-fout * y[5]) / ng
            # shift reaction, applied as a separate step that can reach but never cross its equilibrium
            w_eq = keq2 * y[1] * y[2] / max(y[0], 1e-6)
            drive = min(max(1.0 - y[5] / max(w_eq, 1e-12), -50.0), 1.0)
            step = h * mcat_kg * np.exp(wat[0] + wat[1] * (1000.0 / t - 1.99) + wat[2] * np.log(pco2)
                                        + wat[3] * np.log(ph2)) * drive / ng
            gap = w_eq - y[5]
            if gap >= 0.0:
                step = min(max(step, 0.0), gap)
            else:
                step = max(min(step, 0.0), gap)
            step = min(step, 0.9 * y[1])
            y[0] += step
            y[1] -= step
            y[2] -= step
            y[5] += step
            for k in range(6):
                if y[k] < 0.0:
                    y[k] = 0.0
        out[i] = y
    return out


def run(blocks, kin, off, th, kappa, gamma, veff):
    """th = [w0, slope, order CO2, order H2]; kappa = dict per charge."""
    mo, mk = float(np.mean(list(off.values()))), float(np.mean(list(kappa.values())))
    out = []
    for b in blocks:
        k = kin.copy()
        k[0] += off.get(b["charge"], mo)
        w = np.array([th[0] + gamma * np.log(b["a0"]), th[1], th[2], th[3]])
        y = simulate4(b["nco"], b["nco2"], b["nh2"], b["nn2"], b["temp"], b["p"], b["a0"], b["y06"], b["vol"], b["mcat"],
                      k, w, kappa.get(b["charge"], mk), veff, p2.DT_S / 3600)[b["idx"]]
        n2 = np.maximum(y[:, 3], 1e-9)
        out.append(dict(meoh=y[:, 4] / n2, co=y[:, 0] / n2, co2=y[:, 1] / n2, h2o=y[:, 5] / n2))
    return out


def main(clean_dir):
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    blocks, _ = p2.build_blocks(clean_dir)
    blocks = p4.add_species(blocks, clean_dir)
    fold = p2.folds_of(T)
    D = ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    Lm = D[D.activity.notna()]
    Um = Lm[(Lm.settled == 1) & (Lm.feed_type == "co_and_co2")].reset_index(drop=True)
    cache = os.path.join(clean_dir, "phase4e_cache")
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
            F = p4d.water_training_frame(tr, p4d.simulate(tr, kin, off, veff))
            d = F.y - F.ln_weq
            k0 = {c: float(np.average(d[F.charge == c], weights=F.w[F.charge == c])) for c in F.charge.unique()}
            charges = sorted(k0)
            out, par = [], {}
            for name, free_gamma in (("reversible_shift", True), ("reversible_shift_common", False)):
                def unpack(th):
                    kap = {c: float(np.exp(th[4 + i])) for i, c in enumerate(charges)}
                    return np.array(th[:4]), kap, (th[-1] if free_gamma else 1.0)
                x0 = [2.0, -6.0, 1.0, 0.5] + [k0[c] + 0.3 for c in charges] + ([0.1] if free_gamma else [])
                lo = [-6, -25, 0, 0] + [np.log(0.5)] * len(charges) + ([-0.5] if free_gamma else [])
                hi = [12, 10, 2, 2] + [np.log(20.0)] * len(charges) + ([1.5] if free_gamma else [])
                f = least_squares(lambda th: p4c.residuals(tr, run(tr, kin, off, *unpack(th), veff), ["h2o", "co2", "co"]),
                                  np.clip(x0, lo, hi), bounds=(lo, hi), loss="soft_l1", f_scale=0.05, max_nfev=60, diff_step=1e-2)
                th, kap, gam = unpack(f.x)
                fac = p4.response_factors(tr, run(tr, kin, off, th, kap, gam, veff), ["co", "co2"])
                fac.update({("meoh", None): 0.0, ("h2o", None): 0.0})
                out.append(p4.collect(te, run(te, kin, off, th, kap, gam, veff), fac, k, name))
                par[name] = dict(th=[float(v) for v in th], kappa={int(c): v for c, v in kap.items()}, gamma=float(gam))
            P = pd.concat(out, ignore_index=True)
            pd.to_pickle((P, par), path)
        parts.append(P); pars.append(par)
        print("fold %d done" % k, flush=True)
    P = pd.concat(parts, ignore_index=True)
    P.to_pickle(os.path.join(clean_dir, "phase4e_samples.pkl"))
    R = p4c.score(P)
    R.to_csv(os.path.join(clean_dir, "phase4e_scores.csv"), index=False)
    pd.set_option("display.width", 230)
    print(R[~R.variant.str.contains("last gap")].round(2).to_string(index=False))
    tot = R.groupby("variant").mape.mean()
    print("\ntotal (mean of the four species):")
    print(tot.round(2).to_string())
    meoh = R[R.species == "meoh"].set_index("variant").mape
    v = "reversible_shift"
    print("%s: total %.2f (needs <= 9.50), methanol %.2f (needs <= 6.27) -> %s"
          % (v, tot[v], meoh[v], "passes" if tot[v] <= 9.50 and meoh[v] <= 6.27 else "fails"))
    for v in ("reversible_shift", "reversible_shift_common"):
        th = np.median(np.array([p[v]["th"] for p in pars]), axis=0)
        print("%s (median over folds): ln k at 503 K %.2f, activation energy %.0f kJ/mol, orders CO2 %.2f, H2 %.2f, "
              "activity exponent %.2f, kappa %s"
              % (v, th[0], -th[1] * 8.314, th[2], th[3], np.median([p[v]["gamma"] for p in pars]),
                 {c: round(float(np.median([p[v]["kappa"][c] for p in pars if c in p[v]["kappa"]])), 2) for c in (5, 6, 12)}))
        g = P[(P.variant == v) & P.ok_h2o]
        by = (100 * (g.sim_h2o / g.meas_h2o - 1).abs()).groupby(g.eid).mean()
        print("   water: MeOH_026 %.1f %% | worst: %s" % (by["MeOH_026"], by.sort_values(ascending=False).head(4).round(0).to_dict()))
    e = P[(P.eid == "MeOH_079") & (P.variant == "reversible_shift")]
    print("MeOH_079 with reversible_shift:", {sp: round(float((100 * (e["sim_" + sp] / e["meas_" + sp] - 1).abs())[e["ok_" + sp]].mean()), 2) for sp in SP})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
