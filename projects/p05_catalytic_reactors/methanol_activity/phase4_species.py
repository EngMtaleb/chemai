#!/usr/bin/env python3
"""Phase 4a: the dynamic model extended to CH3OH, CO, CO2 and H2O (two reactions).

Usage:
    python phase4_species.py CLEAN_DIR

Protocol and rule: PROGRAM.md, "Phase 4a". Five folds by experiment, the same as phase 2.
Results are cached per fold in CLEAN_DIR/phase4_cache. Writes phase4_scores.csv and phase4_samples.pkl.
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
spec = importlib.util.spec_from_file_location("phase2_dynamic", os.path.join(HERE, "phase2_dynamic.py"))
p2 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p2      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(p2)
SPECIES = ["meoh", "co", "co2", "h2o"]
FLOOR = dict(meoh=0.001, h2o=0.001, co=0.005, co2=0.005)
RW_START = np.array([1.0, -6.0, 0.5, 0.5, 0.8])   # ln rate at 503 K, slope in 1000/T, orders in CO2 and H2, CO2 share


@njit(cache=True)
def simulate2(nco, nco2, nh2, nn2, temp_k, p_bar, a0, y0, vol_m3, mcat_kg, kin, rw, veff, dt_h, use_rwgs):
    """Six species: CO, CO2, H2, N2, CH3OH, H2O. Returns the fractions at every grid step (n x 6)."""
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
        keq2 = 10.0 ** (-2073.0 / t + 2.029)
        for _ in range(sub):
            pco, pco2, ph2 = max(y[0] * p, 1e-3), max(y[1] * p, 1e-3), max(y[2] * p, 1e-3)
            pm, pw = y[4] * p, y[5] * p
            eq1 = min(max(1.0 - pm / (pco * ph2 * ph2) / keq1, 0.05), 1.0)
            r1 = mcat_kg * a0 * np.exp(kin[0] + kin[1] * 1000.0 / t + kin[2] * np.log(pco) + kin[3] * np.log(pco2)
                                       + kin[4] * np.log(ph2)) * eq1
            r2, phi = 0.0, 0.0
            if use_rwgs:
                phi = rw[4]                                  # share of the methanol made from CO2 (it also makes water)
                drive = min(max(1.0 - pco * pw / (pco2 * ph2) / keq2, -50.0), 1.0)
                r2 = mcat_kg * a0 * np.exp(rw[0] + rw[1] * (1000.0 / t - 1.99) + rw[2] * np.log(pco2) + rw[3] * np.log(ph2)) * drive
            fout = fin - 2.0 * r1
            y[0] += h * (nco[i] - fout * y[0] - (1.0 - phi) * r1 + r2) / ng
            y[1] += h * (nco2[i] - fout * y[1] - phi * r1 - r2) / ng
            y[2] += h * (nh2[i] - fout * y[2] - (2.0 + phi) * r1 - r2) / ng
            y[3] += h * (nn2[i] - fout * y[3]) / ng
            y[4] += h * (-fout * y[4] + r1) / ng
            y[5] += h * (-fout * y[5] + phi * r1 + r2) / ng
            for k in range(6):
                if y[k] < 0.0:
                    y[k] = 0.0
        out[i] = y
    return out


def add_species(blocks, clean_dir):
    """Attach the measured CO, CO2 and H2O ratios and a six-species starting composition to the phase 2 blocks."""
    gc = pd.read_csv(os.path.join(clean_dir, "outlet_gc_clean.csv"), parse_dates=["t"]).set_index(["eid", "t"])
    for b in blocks:
        g = gc.loc[[(b["eid"], pd.Timestamp(t)) for t in b["t"]]]
        tot = g[["y_co", "y_co2", "y_h2", "y_n2", "y_meoh"]].sum(axis=1).to_numpy() + g.y_h2o.clip(lower=0).to_numpy()
        b["meas"] = dict(meoh=(g.y_meoh / g.y_n2).to_numpy(), co=(g.y_co / g.y_n2).to_numpy(),
                         co2=(g.y_co2 / g.y_n2).to_numpy(), h2o=(g.y_h2o / g.y_n2).to_numpy())
        b["ok"] = {s: b["scored"] & (g["y_" + s].to_numpy() >= FLOOR[s]) for s in SPECIES}
        r0 = g.iloc[0]
        b["y06"] = np.array([r0.y_co, r0.y_co2, r0.y_h2, r0.y_n2, r0.y_meoh, max(r0.y_h2o, 0.0)]) / tot[0]
    return blocks


def run2(blocks, kin, off, rw, veff, use_rwgs=True):
    out = []
    mean_off = float(np.mean(list(off.values())))
    for b in blocks:
        o = off.get(b["charge"], mean_off)
        k, w = kin.copy(), rw.copy()
        k[0] += o
        w[0] += o
        y = simulate2(b["nco"], b["nco2"], b["nh2"], b["nn2"], b["temp"], b["p"], b["a0"], b["y06"], b["vol"],
                      b["mcat"], k, w, veff, p2.DT_S / 3600, use_rwgs)[b["idx"]]
        n2 = np.maximum(y[:, 3], 1e-9)
        out.append(dict(meoh=y[:, 4] / n2, co=y[:, 0] / n2, co2=y[:, 1] / n2, h2o=y[:, 5] / n2))
    return out


def response_factors(blocks, sims, species):
    """ln(measured / simulated), averaged per species and charge on the given blocks."""
    acc = {}
    for b, s in zip(blocks, sims):
        for sp in species:
            m = b["ok"][sp] & (s[sp] > 1e-9)
            if m.any():
                acc.setdefault((sp, b["charge"]), []).append(np.log(b["meas"][sp][m] / s[sp][m]))
    f = {k: float(np.mean(np.concatenate(v))) for k, v in acc.items()}
    for sp in species:                                   # a charge with no training data gets the mean factor
        vals = [v for (s_, _), v in f.items() if s_ == sp]
        f[(sp, None)] = float(np.mean(vals)) if vals else 0.0
    return f


def fit_rwgs(train, kin, off, veff):
    def fun(rw):
        sims = run2(train, kin, off, rw, veff)
        f = response_factors(train, sims, ["co", "co2"])
        f[("h2o", None)] = 0.0              # water has no free factor: it fixes the scale of the shift reaction
        res = []
        for sp in ("co", "co2", "h2o"):
            parts = []
            for b, s in zip(train, sims):
                m = b["ok"][sp]
                if m.any():
                    parts.append(np.log(b["meas"][sp][m] / np.maximum(s[sp][m], 1e-9)) - f.get((sp, b["charge"]), f[(sp, None)]))
            r = np.clip(np.nan_to_num(np.concatenate(parts), nan=10.0, posinf=10.0, neginf=-10.0), -10, 10)
            res.append(r / np.sqrt(len(r)))
        return np.concatenate(res)
    f = least_squares(fun, RW_START, loss="soft_l1", f_scale=0.05, max_nfev=40, diff_step=1e-2,
                      bounds=([-6, -25, 0, 0, 0], [8, 5, 2, 2, 1]))
    return f.x


def collect(test, sims, factors, fold, variant):
    rows = []
    for b, s in zip(test, sims):
        d = dict(eid=b["eid"], fold=fold, variant=variant, t=b["t"])
        for sp in SPECIES:
            d["meas_" + sp] = b["meas"][sp]
            d["sim_" + sp] = s[sp] * np.exp(factors.get((sp, b["charge"]), factors.get((sp, None), 0.0)))
            d["ok_" + sp] = b["ok"][sp]
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def last_gap_errors(P, sp, k=20):
    """Absolute percentage error of a forecast k samples ahead that carries the present gap forward."""
    out = []
    for _, g in P[P["ok_" + sp]].sort_values("t").groupby("eid"):
        x = np.log(g["meas_" + sp].to_numpy() / np.maximum(g["sim_" + sp].to_numpy(), 1e-9))
        t = g.t.to_numpy()
        i = np.arange(5, len(x) - k)
        if len(i) == 0:
            continue
        dt = (t[i + k] - t[i]) / np.timedelta64(1, "s")
        ok = (dt > 0.8 * k * 92) & (dt < 1.25 * k * 92)
        out.append(100 * np.abs(np.exp(x[i[ok]] - x[i[ok] + k]) - 1))
    return np.concatenate(out) if out else np.array([np.nan])


def main(clean_dir):
    blocks, T = p2.build_blocks(clean_dir)
    blocks = add_species(blocks, clean_dir)
    fold = p2.folds_of(T)
    D = p2.ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    L = D[D.activity.notna()]
    U = L[(L.settled == 1) & (L.feed_type == "co_and_co2")].reset_index(drop=True)
    cache = os.path.join(clean_dir, "phase4_cache")
    os.makedirs(cache, exist_ok=True)
    parts, pars = [], []
    for k in range(p2.N_FOLDS):
        path = os.path.join(cache, "fold%d.pkl" % k)
        if os.path.exists(path):
            P, par = pd.read_pickle(path)
        else:
            tr = [b for b in blocks if fold[b["eid"]] != k]
            te = [b for b in blocks if fold[b["eid"]] == k]
            kin, off = p2.kinetics(U[U.eid.map(fold) != k])
            dyn0 = p2.fit_dynamic(tr, 0, kin, off)
            kin, off, dyn = p2.fit_refit(tr, 0, kin, off, dyn0)          # stage 1: exactly mixing_refit
            veff = float(dyn[0])
            f0 = response_factors(tr, run2(tr, kin, off, RW_START, veff, False), ["co", "co2"])
            f0.update({("meoh", None): 0.0, ("h2o", None): 0.0})
            a = collect(te, run2(te, kin, off, RW_START, veff, False), f0, k, "methanol_only")
            rw = fit_rwgs(tr, kin, off, veff)                            # stage 2: water-gas shift
            f1 = response_factors(tr, run2(tr, kin, off, rw, veff), ["co", "co2"])
            f1.update({("meoh", None): 0.0, ("h2o", None): 0.0})
            b_ = collect(te, run2(te, kin, off, rw, veff), f1, k, "two_reactions")
            P, par = pd.concat([a, b_], ignore_index=True), dict(rw=rw.tolist(), veff=veff, factors={"%s|%s" % kk: v for kk, v in f1.items()})
            pd.to_pickle((P, par), path)
        parts.append(P); pars.append(par)
        print("fold %d done" % k, flush=True)
    P = pd.concat(parts, ignore_index=True)
    P.to_pickle(os.path.join(clean_dir, "phase4_samples.pkl"))

    rows = []
    for v, g in P.groupby("variant"):
        for sp in SPECIES:
            s = g[g["ok_" + sp]]
            ape = 100 * (s["sim_" + sp] / s["meas_" + sp] - 1).abs()
            rows.append(dict(variant=v, species=sp, n=len(s), mape=ape.mean(), median_ape=ape.median(),
                             mape_per_experiment=ape.groupby(s.eid).mean().mean()))
    g = P[P.variant == "two_reactions"]
    for sp in SPECIES:
        e = last_gap_errors(g, sp)
        rows.append(dict(variant="two_reactions + last gap (30 min ahead)", species=sp, n=len(e), mape=np.nanmean(e),
                         median_ape=np.nanmedian(e), mape_per_experiment=np.nan))
    R = pd.DataFrame(rows)
    tot = R.groupby("variant").mape.mean().rename("total_mape")
    R.to_csv(os.path.join(clean_dir, "phase4_scores.csv"), index=False)
    pd.set_option("display.width", 220)
    print(R.round(2).to_string(index=False))
    print("\ntotal (mean of the four species):")
    print(tot.round(2).to_string())
    rw = np.array([p["rw"] for p in pars])
    print("water-gas shift (median over folds): ln k at 503 K %.2f, activation energy %.0f kJ/mol, order CO2 %.2f, order H2 %.2f; "
          "share of methanol made from CO2 %.2f (folds: %s); volume factor %.2f"
          % (np.median(rw[:, 0]), -np.median(rw[:, 1]) * 8.314, np.median(rw[:, 2]), np.median(rw[:, 3]), np.median(rw[:, 4]),
             np.round(rw[:, 4], 2).tolist(), np.median([p["veff"] for p in pars])))
    fac = pd.DataFrame([p["factors"] for p in pars]).median()
    print("GC response factors, measured/simulated (median over folds):", {k: round(float(np.exp(v)), 3) for k, v in fac.items() if "None" not in k})
    e79 = P[(P.eid == "MeOH_079") & (P.variant == "two_reactions")]
    print("MeOH_079 (named as held out in the paper):", {sp: round(float((100 * (e79["sim_" + sp] / e79["meas_" + sp] - 1).abs())[e79["ok_" + sp]].mean()), 2) for sp in SPECIES})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
