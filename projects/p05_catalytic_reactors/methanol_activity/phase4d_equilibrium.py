#!/usr/bin/env python3
"""Phase 4d: water as the shift equilibrium of the simulated gas, times one constant per charge.

Usage:
    python phase4d_equilibrium.py CLEAN_DIR

Protocol and rule: PROGRAM.md, "Phase 4d". Writes phase4d_scores.csv and phase4d_samples.pkl.
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("phase4c_refit", os.path.join(HERE, "phase4c_refit.py"))
p4c = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p4c      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(p4c)
p4, p2, ss = p4c.p4, p4c.p2, p4c.ss
SP = p4.SPECIES


def simulate(blocks, kin, off, veff):
    """Phase 2 model (CO2 inert, no water). Returns per block the ratios to nitrogen and ln of the equilibrium water ratio."""
    mo = float(np.mean(list(off.values())))
    out = []
    for b in blocks:
        k = kin.copy()
        k[0] += off.get(b["charge"], mo)
        y = p4.simulate2(b["nco"], b["nco2"], b["nh2"], b["nn2"], b["temp"], b["p"], b["a0"], b["y06"], b["vol"], b["mcat"],
                         k, p4.RW_START, veff, p2.DT_S / 3600, False)[b["idx"]]
        t = b["temp"][b["idx"]]
        n2 = np.maximum(y[:, 3], 1e-9)
        keq = 10.0 ** (-2073.0 / t + 2.029)
        weq = keq * np.maximum(y[:, 1], 1e-9) * y[:, 2] / np.maximum(y[:, 0], 1e-6)
        out.append(dict(meoh=y[:, 4] / n2, co=y[:, 0] / n2, co2=y[:, 1] / n2, ln_weq=np.log(np.maximum(weq / n2, 1e-12)),
                        inv_t=1000.0 / t - 1.99))
    return out


def water_training_frame(blocks, sims):
    rows = []
    for b, s in zip(blocks, sims):
        m = b["ok"]["h2o"]
        if m.any():
            rows.append(pd.DataFrame(dict(eid=b["eid"], charge=b["charge"], y=np.log(b["meas"]["h2o"][m]),
                                          ln_weq=s["ln_weq"][m], inv_t=s["inv_t"][m])))
    F = pd.concat(rows, ignore_index=True)
    F["w"] = 1.0 / F.groupby("eid").eid.transform("size")          # equal weight per experiment
    return F


def main(clean_dir):
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    blocks, _ = p2.build_blocks(clean_dir)
    blocks = p4.add_species(blocks, clean_dir)
    fold = p2.folds_of(T)
    D = ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    Lm = D[D.activity.notna()]
    Um = Lm[(Lm.settled == 1) & (Lm.feed_type == "co_and_co2")].reset_index(drop=True)

    # steady periods: how close is the measured water to (constant x equilibrium)?
    S = pd.read_csv(os.path.join(clean_dir, "steady_segments.csv"))
    u = S[S.segment_id.isin(Um.segment_id) & (S.y_h2o > 0)].copy()
    u["ln_w"] = np.log(u.y_h2o)
    u["ln_eq"] = np.log(10 ** (-2073 / (u.t_reactor_c + 273.15) + 2.029) * u.y_co2 * u.y_h2 / u.y_co / u.y_sum)
    slope, icpt = np.polyfit(u.ln_eq, u.ln_w, 1)
    print("steady periods (%d): ln(water) = %.2f * ln(equilibrium water) + c | ratio measured/equilibrium: median %.2f, "
          "5th to 95th percentile %.2f to %.2f | by charge: %s"
          % (len(u), slope, np.exp(u.ln_w - u.ln_eq).median(), np.exp(u.ln_w - u.ln_eq).quantile(.05),
             np.exp(u.ln_w - u.ln_eq).quantile(.95),
             {int(c): round(float(np.exp((g.ln_w - g.ln_eq).median())), 2) for c, g in u.groupby("charge")}))

    parts, kap, rel = [], [], []
    for k in range(p2.N_FOLDS):
        tr = [b for b in blocks if fold[b["eid"]] != k]
        te = [b for b in blocks if fold[b["eid"]] == k]
        kin, off = p2.kinetics(Um[Um.eid.map(fold) != k])
        kin, off, dyn = p2.fit_refit(tr, 0, kin, off, p2.fit_dynamic(tr, 0, kin, off))
        veff = float(dyn[0])
        s_tr, s_te = simulate(tr, kin, off, veff), simulate(te, kin, off, veff)
        fac = p4.response_factors(tr, s_tr, ["co", "co2"])
        F = water_training_frame(tr, s_tr)
        d = F.y - F.ln_weq
        kappa = {c: float(np.average(d[F.charge == c], weights=F.w[F.charge == c])) for c in F.charge.unique()}
        kap.append(kappa)
        mean_k = float(np.mean(list(kappa.values())))
        # relaxed: exponent on the equilibrium term and a temperature slope, offsets per charge
        dummies = pd.get_dummies(F.charge).astype(float)
        X = np.column_stack([F.ln_weq, F.inv_t, dummies.to_numpy()])
        lr = LinearRegression(fit_intercept=False).fit(X, F.y, sample_weight=F.w)
        e, bt = lr.coef_[0], lr.coef_[1]
        roff = dict(zip(dummies.columns, lr.coef_[2:]))
        rel.append((e, bt))
        for name in ("shift_equilibrium", "shift_equilibrium_relaxed"):
            rows = []
            for b, s in zip(te, s_te):
                if name == "shift_equilibrium":
                    lw = s["ln_weq"] + kappa.get(b["charge"], mean_k)
                else:
                    lw = e * s["ln_weq"] + bt * s["inv_t"] + roff.get(b["charge"], float(np.mean(list(roff.values()))))
                dd = dict(eid=b["eid"], fold=k, variant=name, t=b["t"])
                for sp in ("meoh", "co", "co2"):
                    dd["meas_" + sp], dd["ok_" + sp] = b["meas"][sp], b["ok"][sp]
                    dd["sim_" + sp] = s[sp] * np.exp(fac.get((sp, b["charge"]), fac.get((sp, None), 0.0)) if sp != "meoh" else 0.0)
                dd["meas_h2o"], dd["ok_h2o"], dd["sim_h2o"] = b["meas"]["h2o"], b["ok"]["h2o"], np.exp(lw)
                rows.append(pd.DataFrame(dd))
            parts.append(pd.concat(rows, ignore_index=True))
        print("fold %d done" % k, flush=True)
    P = pd.concat(parts, ignore_index=True)
    P.to_pickle(os.path.join(clean_dir, "phase4d_samples.pkl"))
    R = p4c.score(P)
    R.to_csv(os.path.join(clean_dir, "phase4d_scores.csv"), index=False)
    pd.set_option("display.width", 230)
    print(R[~R.variant.str.contains("last gap")].round(2).to_string(index=False))
    tot = R.groupby("variant").mape.mean()
    print("\ntotal (mean of the four species):")
    print(tot.round(2).to_string())
    for v in ("shift_equilibrium", "shift_equilibrium_relaxed"):
        print("%s: total %.2f (needs <= 12.88) -> %s" % (v, tot[v], "passes" if tot[v] <= 12.88 else "fails"))
    print("constant per charge, measured water / equilibrium water (median over folds):",
          {int(c): round(float(np.exp(np.median([k_[c] for k_ in kap if c in k_]))), 2) for c in sorted({c for k_ in kap for c in k_})})
    print("relaxed form (median over folds): exponent on the equilibrium term %.2f, temperature slope %.2f per 1000/T"
          % (np.median([r[0] for r in rel]), np.median([r[1] for r in rel])))
    for v in ("shift_equilibrium", "shift_equilibrium_relaxed"):
        g = P[(P.variant == v) & P.ok_h2o]
        ape = 100 * (g.sim_h2o / g.meas_h2o - 1).abs()
        by = ape.groupby(g.eid).mean()
        print("%s, water: MeOH_026 %.1f %% | worst: %s" % (v, by["MeOH_026"], by.sort_values(ascending=False).head(4).round(0).to_dict()))
    e = P[(P.eid == "MeOH_079") & (P.variant == "shift_equilibrium")]
    print("MeOH_079 with shift_equilibrium:", {sp: round(float((100 * (e["sim_" + sp] / e["meas_" + sp] - 1).abs())[e["ok_" + sp]].mean()), 2) for sp in SP})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
