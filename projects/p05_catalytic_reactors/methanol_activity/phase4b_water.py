#!/usr/bin/env python3
"""Phase 4b: does water follow the methanol activity? Steady periods first, then the dynamic model.

Usage:
    python phase4b_water.py CLEAN_DIR [--steady-only]

Protocol and rules: PROGRAM.md, "Phase 4b". Writes phase4b_steady.csv and phase4b_scores.csv.
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd
from numba import njit
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("phase4_species", os.path.join(HERE, "phase4_species.py"))
p4 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p4      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(p4)
p2 = p4.p2
ss = p2.ss
PHYS = ss.PHYS
MODELS = ["common_factor", "own_exponent", "relative_to_methanol", "boosted"]


def pct(x):
    return 100 * (np.exp(np.abs(np.asarray(x, dtype=float))) - 1)


class WaterModel:
    """ln(water rate) from the gas the catalyst sees and the methanol activity, one offset per charge."""

    def __init__(self, kind):
        self.kind = kind

    def _xy(self, D):
        cols = PHYS + (["ln_a"] if self.kind != "common_factor" else [])
        y = D.ln_rw - (D.ln_a if self.kind == "common_factor" else 0) - (D.ln_rm if self.kind == "relative_to_methanol" else 0)
        return D[cols], y.to_numpy()

    def _back(self, D, pred):
        return pred + (D.ln_a if self.kind == "common_factor" else 0) + (D.ln_rm if self.kind == "relative_to_methanol" else 0)

    def fit(self, D):
        X, y = self._xy(D)
        off = np.zeros(len(D))
        for _ in range(3 if self.kind == "boosted" else 8):
            self.m = (ss.gbr(200, 2) if self.kind == "boosted" else LinearRegression()).fit(X, y - off)
            res = pd.Series(y - self.m.predict(X), index=D.index)
            self.offset = res.groupby(D.charge).mean().to_dict()
            off = D.charge.map(self.offset).to_numpy()
        return self

    def calibrate(self, charge, base_row):
        X, y = self._xy(base_row)
        self.offset[charge] = float(y[0] - self.m.predict(X)[0])

    def predict(self, D):
        X, _ = self._xy(D)
        return self._back(D, self.m.predict(X) + D.charge.map(self.offset).to_numpy())

    def coefficients(self):
        """[intercept, slope in 1000/T, order CO, order CO2, order H2, exponent of the activity]."""
        c = list(self.m.coef_)
        return np.array([self.m.intercept_] + c[:4] + [c[4] if len(c) > 4 else 1.0])


def water_table(clean_dir):
    D = ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    S = pd.read_csv(os.path.join(clean_dir, "steady_segments.csv"))[["segment_id", "f_h2o_mol_h", "catalyst_mass_g_used"]]
    D = D.merge(S, on="segment_id")
    D["rate_h2o"] = 1000 * D.f_h2o_mol_h / D.catalyst_mass_g_used
    L = D[D.activity.notna() & (D.rate_h2o > 0)].copy()
    L["ln_rw"], L["ln_rm"], L["ln_a"] = np.log(L.rate_h2o), np.log(L.rate_meoh_mol_h_kg), np.log(L.activity)
    return L, L[(L.settled == 1) & (L.feed_type == "co_and_co2")].reset_index(drop=True)


def part1(clean_dir):
    L, U = water_table(clean_dir)
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"))
    # how water moves with the methanol activity at one fixed operating point
    ref = U[U.ref_point == 1]
    for c, g in ref.groupby("charge"):
        if len(g) >= 8:
            slope, icpt = np.polyfit(g.ln_a, g.ln_rw, 1)
            print("reference point, charge %d: %d control runs, activity %.2f to %.2f | water rate %.2f to %.2f mol/h/kg | "
                  "ln(water) = %.2f * ln(activity) + c, scatter %.1f %%"
                  % (c, len(g), g.activity.min(), g.activity.max(), g.rate_h2o.min(), g.rate_h2o.max(), slope,
                     100 * (np.exp(np.std(g.ln_rw - slope * g.ln_a - icpt)) - 1)))
    first = T[T.order_in_experiment == 1].sort_values("t1").groupby("charge").eid.first().to_dict()
    rows = []
    for name in MODELS:
        one = []
        for e in U.eid.unique():
            tr, te = U[U.eid != e], U[U.eid == e]
            if te.charge.iloc[0] in set(tr.charge):
                one.append(pd.Series(WaterModel(name).fit(tr).predict(te) - te.ln_rw, index=te.index))
        one = pd.concat(one)
        two = []
        for c in sorted(U.charge.unique()):
            tr, te = U[U.charge != c], U[(U.charge == c) & (U.eid != first[c])]
            base = L[L.segment_id == T[(T.charge == c) & (T.is_base == 1)].segment_id.iloc[0]]
            if te.eid.nunique() < 3 or len(base) == 0:
                continue
            m = WaterModel(name).fit(tr)
            m.calibrate(c, base)
            two.append(pd.Series(m.predict(te) - te.ln_rw, index=te.index))
        two = pd.concat(two)
        rows.append(dict(model=name, n_one_out=len(one), median_one_out=np.median(pct(one)), mean_one_out=pct(one).mean(),
                         n_new_charge=len(two), median_new_charge=np.median(pct(two)), mean_new_charge=pct(two).mean()))
    R = pd.DataFrame(rows).set_index("model")
    cf, oe = R.loc["common_factor"], R.loc["own_exponent"]
    R["passes_rule_1"] = False
    R.loc["own_exponent", "passes_rule_1"] = bool(oe.mean_one_out <= 0.9 * cf.mean_one_out and oe.mean_new_charge <= 0.9 * cf.mean_new_charge)
    for nme in ("relative_to_methanol", "boosted"):
        R.loc[nme, "passes_rule_1"] = bool(R.loc[nme].mean_one_out <= 0.9 * oe.mean_one_out and R.loc[nme].mean_new_charge <= 0.9 * oe.mean_new_charge)
    R = R.reset_index()
    R.to_csv(os.path.join(clean_dir, "phase4b_steady.csv"), index=False)
    full = WaterModel("own_exponent").fit(U)
    c = full.coefficients()
    print(R.round(2).to_string(index=False))
    print("own_exponent on all periods: exponent of the methanol activity %.2f | orders CO %.2f, CO2 %.2f, H2 %.2f | activation energy %.0f kJ/mol"
          % (c[5], c[2], c[3], c[4], -c[1] * 8.314))
    return U, L, T


@njit(cache=True)
def simulate3(nco, nco2, nh2, nn2, temp_k, p_bar, a0, y0, vol_m3, mcat_kg, kin, wat, veff, dt_h):
    """As phase 4a, but water comes from one net reaction CO2 + H2 -> CO + H2O with its own power law.
    wat = [w0 (already including the charge offset and the activity term), slope in 1000/T, orders CO, CO2, H2]."""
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
        for _ in range(sub):
            pco, pco2, ph2 = max(y[0] * p, 1e-3), max(y[1] * p, 1e-3), max(y[2] * p, 1e-3)
            eq1 = min(max(1.0 - y[4] * p / (pco * ph2 * ph2) / keq1, 0.05), 1.0)
            r1 = mcat_kg * a0 * np.exp(kin[0] + kin[1] * 1000.0 / t + kin[2] * np.log(pco) + kin[3] * np.log(pco2)
                                       + kin[4] * np.log(ph2)) * eq1
            r2 = mcat_kg * np.exp(wat[0] + wat[1] * 1000.0 / t + wat[2] * np.log(pco) + wat[3] * np.log(pco2)
                                  + wat[4] * np.log(ph2))
            r2 = min(r2, 0.5 * nco2[i] + 1e-9)                      # cannot use more CO2 than is fed
            fout = fin - 2.0 * r1
            y[0] += h * (nco[i] - fout * y[0] - r1 + r2) / ng
            y[1] += h * (nco2[i] - fout * y[1] - r2) / ng
            y[2] += h * (nh2[i] - fout * y[2] - 2.0 * r1 - r2) / ng
            y[3] += h * (nn2[i] - fout * y[3]) / ng
            y[4] += h * (-fout * y[4] + r1) / ng
            y[5] += h * (-fout * y[5] + r2) / ng
            for k in range(6):
                if y[k] < 0.0:
                    y[k] = 0.0
        out[i] = y
    return out


def run3(blocks, kin, off, wm, veff):
    c = wm.coefficients()
    mean_w = float(np.mean(list(wm.offset.values())))
    mean_off = float(np.mean(list(off.values())))
    out = []
    for b in blocks:
        k = kin.copy()
        k[0] += off.get(b["charge"], mean_off)
        w = np.array([c[0] + wm.offset.get(b["charge"], mean_w) + c[5] * np.log(b["a0"]), c[1], c[2], c[3], c[4]])
        y = simulate3(b["nco"], b["nco2"], b["nh2"], b["nn2"], b["temp"], b["p"], b["a0"], b["y06"], b["vol"], b["mcat"],
                      k, w, veff, p2.DT_S / 3600)[b["idx"]]
        n2 = np.maximum(y[:, 3], 1e-9)
        out.append(dict(meoh=y[:, 4] / n2, co=y[:, 0] / n2, co2=y[:, 1] / n2, h2o=y[:, 5] / n2))
    return out


def part2(clean_dir, U, T):
    blocks, _ = p2.build_blocks(clean_dir)
    blocks = p4.add_species(blocks, clean_dir)
    fold = p2.folds_of(T)
    D = ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    Lm = D[D.activity.notna()]
    Um = Lm[(Lm.settled == 1) & (Lm.feed_type == "co_and_co2")].reset_index(drop=True)
    parts = []
    for k in range(p2.N_FOLDS):
        tr = [b for b in blocks if fold[b["eid"]] != k]
        te = [b for b in blocks if fold[b["eid"]] == k]
        kin, off = p2.kinetics(Um[Um.eid.map(fold) != k])
        dyn0 = p2.fit_dynamic(tr, 0, kin, off)
        kin, off, dyn = p2.fit_refit(tr, 0, kin, off, dyn0)              # methanol: exactly mixing_refit
        veff = float(dyn[0])
        for name in ("common_factor", "own_exponent"):
            wm = WaterModel(name).fit(U[U.eid.map(fold) != k])
            f = p4.response_factors(tr, run3(tr, kin, off, wm, veff), ["co", "co2"])
            f.update({("meoh", None): 0.0, ("h2o", None): 0.0})
            parts.append(p4.collect(te, run3(te, kin, off, wm, veff), f, k, "water_" + name))
        print("fold %d done" % k, flush=True)
    P = pd.concat(parts, ignore_index=True)
    P.to_pickle(os.path.join(clean_dir, "phase4b_samples.pkl"))
    rows = []
    for v, g in P.groupby("variant"):
        for sp in p4.SPECIES:
            s = g[g["ok_" + sp]]
            ape = 100 * (s["sim_" + sp] / s["meas_" + sp] - 1).abs()
            rows.append(dict(variant=v, species=sp, n=len(s), mape=ape.mean(), median_ape=ape.median(),
                             mape_per_experiment=ape.groupby(s.eid).mean().mean()))
        for sp in p4.SPECIES:
            e = p4.last_gap_errors(g, sp)
            rows.append(dict(variant=v + " + last gap (30 min ahead)", species=sp, n=len(e), mape=np.nanmean(e),
                             median_ape=np.nanmedian(e), mape_per_experiment=np.nan))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(clean_dir, "phase4b_scores.csv"), index=False)
    print(R.round(2).to_string(index=False))
    print("\ntotal (mean of the four species):")
    print(R.groupby("variant").mape.mean().round(2).to_string())
    e79 = P[(P.eid == "MeOH_079") & (P.variant == "water_own_exponent")]
    print("MeOH_079 with water_own_exponent:", {sp: round(float((100 * (e79["sim_" + sp] / e79["meas_" + sp] - 1).abs())[e79["ok_" + sp]].mean()), 2) for sp in p4.SPECIES})
    g = P[(P.variant == "water_own_exponent") & P.ok_h2o]
    ape = 100 * (g.sim_h2o / g.meas_h2o - 1).abs()
    by = ape.groupby(g.eid).mean()
    print("water, own exponent: experiments with MAPE <= 15 %%: %d of %d | worst: %s"
          % ((by <= 15).sum(), len(by), by.sort_values(ascending=False).head(4).round(0).to_dict()))


def main(clean_dir, steady_only=False):
    U, L, T = part1(clean_dir)
    if not steady_only:
        part2(clean_dir, U, T)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == "--steady-only")
