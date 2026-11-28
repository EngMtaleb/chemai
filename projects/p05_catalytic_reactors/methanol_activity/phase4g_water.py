#!/usr/bin/env python3
"""Phase 4g: candidates for the water error, on development folds that exclude the published test experiments.

Usage:
    python phase4g_water.py CLEAN_DIR

Protocol and rule: PROGRAM.md, "Phase 4g". Cached per fold in CLEAN_DIR/phase4g_cache.
Writes phase4g_scores.csv and phase4g_samples.pkl.
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import least_squares
from sklearn.ensemble import GradientBoostingRegressor

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("external_benchmark", os.path.join(HERE, "external_benchmark.py"))
eb = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = eb      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(eb)
p4e, p4c, p4, p2, ss = eb.p4e, eb.p4c, eb.p4, eb.p2, eb.ss
SP = p4.SPECIES
K_NEAR = 3
# name -> (index in the extra vector, start, low, high); extra = [phi, kappa slope, kappa activity power, ln tau_w (h), K inhibition]
PHYS = dict(co2_path=(0, 0.1, 0.0, 1.0), kappa_temperature=(1, 0.0, -15.0, 15.0), kappa_activity=(2, 0.0, -1.0, 1.0),
            water_holdup=(3, np.log(0.1), np.log(0.005), np.log(3.0)), water_inhibition=(4, 1.0, 0.0, 50.0))
EX0 = np.array([0.0, 0.0, 0.0, -np.inf, 0.0])


@njit(cache=True)
def simulate5(nco, nco2, nh2, nn2, temp_k, p_bar, a0, y0, vol_m3, mcat_kg, kin, wat, kappa, veff, dt_h, phi, ks, tau, kinh):
    """simulate4 of phase 4e with four optional changes; with phi = ks = kinh = 0 and tau <= 0 it is identical to it."""
    n = len(temp_k)
    out = np.empty((n, 6))
    y = y0.copy()
    q = y0[5]
    for i in range(n):
        t, p = temp_k[i], p_bar[i]
        ng = p * 1e5 * vol_m3 * veff / (8.314 * t)
        fin = nco[i] + nco2[i] + nh2[i] + nn2[i]
        sub = max(1, int(np.ceil(dt_h / (0.2 * ng / max(fin, 1e-6)))))
        if tau > 0.0:
            sub = max(sub, int(np.ceil(dt_h / (0.2 * tau))))
        h = dt_h / sub
        keq1 = 10.0 ** (5139.0 / t - 12.621)
        keq2 = kappa * np.exp(ks * (1000.0 / t - 1.99)) * 10.0 ** (-2073.0 / t + 2.029)
        for _ in range(sub):
            pco, pco2, ph2 = max(y[0] * p, 1e-3), max(y[1] * p, 1e-3), max(y[2] * p, 1e-3)
            eq1 = min(max(1.0 - y[4] * p / (pco * ph2 * ph2) / keq1, 0.05), 1.0)
            r1 = mcat_kg * a0 * np.exp(kin[0] + kin[1] * 1000.0 / t + kin[2] * np.log(pco) + kin[3] * np.log(pco2)
                                       + kin[4] * np.log(ph2)) * eq1
            fout = fin - 2.0 * r1
            y[0] += h * (nco[i] - fout * y[0] - (1.0 - phi) * r1) / ng
            y[1] += h * (nco2[i] - fout * y[1] - phi * r1) / ng
            y[2] += h * (nh2[i] - fout * y[2] - (2.0 + phi) * r1) / ng
            y[3] += h * (nn2[i] - fout * y[3]) / ng
            y[4] += h * (-fout * y[4] + r1) / ng
            y[5] += h * (-fout * y[5] + phi * r1) / ng
            w_eq = keq2 * y[1] * y[2] / max(y[0], 1e-6)
            drive = min(max(1.0 - y[5] / max(w_eq, 1e-12), -50.0), 1.0)
            step = h * mcat_kg * np.exp(wat[0] + wat[1] * (1000.0 / t - 1.99) + wat[2] * np.log(pco2)
                                        + wat[3] * np.log(ph2)) * drive / ng / (1.0 + kinh * y[5] * p)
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
            if tau > 0.0:
                q += h * (y[5] - q) / tau
        out[i] = y
        if tau > 0.0:
            out[i, 5] = q
    return out


def run(blocks, kin, off, th, kappa, gamma, veff, ex=EX0):
    mo, mk = float(np.mean(list(off.values()))), float(np.mean(list(kappa.values())))
    tau = float(np.exp(ex[3])) if np.isfinite(ex[3]) else -1.0
    out = []
    for b in blocks:
        k = kin.copy()
        k[0] += off.get(b["charge"], mo)
        w = np.array([th[0] + gamma * np.log(b["a0"]), th[1], th[2], th[3]])
        y = simulate5(b["nco"], b["nco2"], b["nh2"], b["nn2"], b["temp"], b["p"], b["a0"], b["y06"], b["vol"], b["mcat"],
                      k, w, kappa.get(b["charge"], mk) * b["a0"] ** ex[2], veff, p2.DT_S / 3600, ex[0], ex[1], tau, ex[4])[b["idx"]]
        n2 = np.maximum(y[:, 3], 1e-9)
        out.append(dict(meoh=y[:, 4] / n2, co=y[:, 0] / n2, co2=y[:, 1] / n2, h2o=y[:, 5] / n2, y=y))
    return out


def fit_candidate(tr, m, name):
    """Refit the water parameters of the final model together with the one extra parameter of the candidate."""
    j, start, lo_e, hi_e = PHYS[name]
    charges = sorted(m["kappa"])

    def unpack(x):
        ex = EX0.copy()
        ex[j] = x[-1]
        return np.array(x[:4]), {c: float(np.exp(x[4 + i])) for i, c in enumerate(charges)}, x[4 + len(charges)], ex
    x0 = list(m["th"]) + [np.log(m["kappa"][c]) for c in charges] + [m["gamma"], start]
    lo = [-6, -25, 0, 0] + [np.log(0.5)] * len(charges) + [-0.5, lo_e]
    hi = [12, 10, 2, 2] + [np.log(20.0)] * len(charges) + [1.5, hi_e]

    def fun(x):
        th, kap, gam, ex = unpack(x)
        return p4c.residuals(tr, run(tr, m["kin"], m["off"], th, kap, gam, m["veff"], ex), ["h2o", "co2", "co"])
    f = least_squares(fun, np.clip(x0, lo, hi), bounds=(lo, hi), loss="soft_l1", f_scale=0.05, max_nfev=60, diff_step=1e-2)
    th, kap, gam, ex = unpack(f.x)
    return dict(th=th, kappa=kap, gamma=float(gam), ex=ex, value=float(f.x[-1]))


def features(b, s):
    i = b["idx"]
    tot = b["nco"][i] + b["nco2"][i] + b["nh2"][i] + b["nn2"][i]
    y = s["y"]
    return np.column_stack([b["temp"][i], b["p"][i], tot, b["nco"][i] / tot, b["nco2"][i] / tot, b["nh2"][i] / tot,
                            np.full(len(i), b["a0"]), y[:, 0], y[:, 1], y[:, 2], y[:, 4], np.log(np.maximum(y[:, 5], 1e-6))])


def experiment_offsets(blocks, sims, sp):
    """Mean ln(measured / simulated) per experiment."""
    acc = {}
    for b, s in zip(blocks, sims):
        m = b["ok"][sp] & (s[sp] > 1e-9)
        if m.any():
            acc.setdefault(b["eid"], []).append(np.log(b["meas"][sp][m] / s[sp][m]))
    return {e: float(np.mean(np.concatenate(v))) for e, v in acc.items()}


def local_factor(e, charge_of, start, end, offs, past_only):
    """Mean offset of the K_NEAR training experiments of the same charge nearest in time (or most recent before)."""
    c = [(x, o) for x, o in offs.items() if charge_of[x] == charge_of[e]]
    if past_only:
        c = [(x, o) for x, o in c if end[x] <= start[e]]
        c.sort(key=lambda r: start[e] - end[r[0]])
    else:
        c.sort(key=lambda r: abs((start[r[0]] - start[e]).total_seconds()))
    return float(np.mean([o for _, o in c[:K_NEAR]])) if c else None


def collect(te, sims, fac, fold, name, per_exp=None):
    P = p4.collect(te, sims, fac, fold, name)
    if per_exp:                                   # per_exp[sp][eid] replaces the factor of that species for that experiment
        for sp, d in per_exp.items():
            base = P.eid.map({b["eid"]: fac.get((sp, b["charge"]), fac.get((sp, None), 0.0)) for b in te})
            new = P.eid.map(d)
            P["sim_" + sp] = P["sim_" + sp] * np.exp(new.where(new.notna(), base) - base)
    return P


def score(P):
    rows = []
    for v, g in P.groupby("variant", sort=False):
        r = dict(variant=v)
        for sp in SP:
            q = g[g["ok_" + sp]]
            ape = 100 * (q["sim_" + sp] / q["meas_" + sp] - 1).abs()
            r[sp] = float(ape.mean())
            if sp == "h2o":
                by = ape.groupby(q.eid).mean()
                r.update(h2o_median=float(ape.median()), h2o_per_experiment=float(by.mean()), h2o_within_15=int((by <= 15).sum()),
                         h2o_experiments=int(len(by)), h2o_without_026=float(ape[q.eid != "MeOH_026"].mean()))
        r["total"] = float(np.mean([r[sp] for sp in SP]))
        rows.append(r)
    return pd.DataFrame(rows)


def main(clean_dir):
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    T = T[~T.eid.isin(eb.TEST)]
    E = pd.read_csv(os.path.join(clean_dir, "experiments.csv"), parse_dates=["t_start", "t_end"]).set_index("eid")
    start, end, charge_of = E.t_start.to_dict(), E.t_end.to_dict(), E.charge.to_dict()
    blocks, _ = p2.build_blocks(clean_dir, timeline=T)
    blocks = eb.add_fractions(p4.add_species(blocks, clean_dir), clean_dir)
    fold = p2.folds_of(T)
    D = ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    U = D[D.activity.notna() & (D.settled == 1) & (D.feed_type == "co_and_co2") & D.eid.isin(fold)].reset_index(drop=True)
    cache = os.path.join(clean_dir, "phase4g_cache")
    os.makedirs(cache, exist_ok=True)
    parts, notes = [], []
    for k in range(p2.N_FOLDS):
        path = os.path.join(cache, "fold%d.pkl" % k)
        if os.path.exists(path):
            P, note = pd.read_pickle(path)
        else:
            tr = [b for b in blocks if fold[b["eid"]] != k]
            te = [b for b in blocks if fold[b["eid"]] == k]
            m, fac, _ = eb.fit(tr, U[U.eid.map(fold) != k])
            fac = dict(fac); fac.update({("meoh", None): 0.0, ("h2o", None): 0.0})
            base = (m["kin"], m["off"], m["th"], m["kappa"], m["gamma"], m["veff"])
            s_tr, s_te = run(tr, *base), run(te, *base)
            out, note = [collect(te, s_te, fac, k, "baseline")], {}
            for name in PHYS:
                c = fit_candidate(tr, m, name)
                args = (m["kin"], m["off"], c["th"], c["kappa"], c["gamma"], m["veff"], c["ex"])
                f2 = p4.response_factors(tr, run(tr, *args), ["co", "co2"])
                f2.update({("meoh", None): 0.0, ("h2o", None): 0.0})
                out.append(collect(te, run(te, *args), f2, k, name))
                note[name] = c["value"]
            # gradient boosting on the log error of water
            Xtr = np.vstack([features(b, s)[b["ok"]["h2o"]] for b, s in zip(tr, s_tr)])
            ytr = np.concatenate([np.log(b["meas"]["h2o"][b["ok"]["h2o"]] / np.maximum(s["h2o"][b["ok"]["h2o"]], 1e-9)) for b, s in zip(tr, s_tr)])
            wtr = np.concatenate([np.full(int(b["ok"]["h2o"].sum()), 1.0) for b in tr])
            n_e = pd.Series(np.concatenate([[b["eid"]] * int(b["ok"]["h2o"].sum()) for b in tr]))
            wtr = (1.0 / n_e.map(n_e.value_counts())).to_numpy()
            gb = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, min_samples_leaf=20,
                                           random_state=0).fit(Xtr, ytr, sample_weight=wtr)
            lo_, hi_ = Xtr.min(axis=0), Xtr.max(axis=0)
            Pm = collect(te, s_te, fac, k, "residual_ml")
            corr = np.concatenate([np.clip(gb.predict(np.clip(features(b, s), lo_, hi_)), np.quantile(ytr, 0.01), np.quantile(ytr, 0.99))
                                   for b, s in zip(te, s_te)])
            Pm["sim_h2o"] = Pm["sim_h2o"] * np.exp(corr)
            out.append(Pm)
            # factors local in calendar time
            offs = {sp: experiment_offsets(tr, s_tr, sp) for sp in ("h2o", "co", "co2")}
            tests = sorted({b["eid"] for b in te})
            for name, past, species in (("local_factor_past", True, ["h2o"]), ("local_factor_both", False, ["h2o"]),
                                        ("local_factor_both_all", False, ["h2o", "co", "co2"])):
                per = {sp: {e: local_factor(e, charge_of, start, end, offs[sp], past) for e in tests} for sp in species}
                per = {sp: {e: v for e, v in d.items() if v is not None} for sp, d in per.items()}
                out.append(collect(te, s_te, fac, k, name, per))
            P = pd.concat(out, ignore_index=True)
            pd.to_pickle((P, note), path)
        parts.append(P); notes.append(note)
        print("fold %d done" % k, flush=True)
    P = pd.concat(parts, ignore_index=True)
    P.to_pickle(os.path.join(clean_dir, "phase4g_samples.pkl"))
    R = score(P).set_index("variant")
    b = R.loc["baseline"]
    R["water_change_pct"] = 100 * (R.h2o / b.h2o - 1)
    R["passes"] = (R.h2o <= 0.9 * b.h2o) & (R.meoh <= 1.03 * b.meoh) & (R.h2o_within_15 >= b.h2o_within_15)
    R.to_csv(os.path.join(clean_dir, "phase4g_scores.csv"))
    pd.set_option("display.width", 250)
    print("development experiments: %d, water samples: %d" % (P.eid.nunique(), int(P[P.variant == "baseline"].ok_h2o.sum())))
    print(R[["h2o", "water_change_pct", "h2o_median", "h2o_per_experiment", "h2o_within_15", "h2o_without_026", "meoh", "co", "co2", "total", "passes"]].round(2).to_string())
    print("\nfitted extra parameter, median over folds:", {n: round(float(np.median([x[n] for x in notes])), 3) for n in PHYS})
    print("rule: water <= %.2f, methanol <= %.2f, experiments within 15 %% >= %d" % (0.9 * b.h2o, 1.03 * b.meoh, b.h2o_within_15))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
