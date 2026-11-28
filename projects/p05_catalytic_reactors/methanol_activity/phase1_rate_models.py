#!/usr/bin/env python3
"""Phase 1: which steady-state rate model should the sensor use?

Usage:
    python phase1_rate_models.py CLEAN_DIR [--only name,name]

Every model predicts ln(rate / activity) from what the catalyst sees, with one offset per charge.
Two tests, the same as phase 0:
    one experiment left out at a time            (27 scored experiments)
    a charge never seen, one calibration run     (25 scored experiments)
Rule (PROGRAM.md, fixed before this run): a model replaces the power law only if its mean error is
at least 10 % lower in both tests and its worst case is not more than 5 points higher.

Results are cached per model in CLEAN_DIR/phase1_cache, so an interrupted run resumes.
Writes phase1_scores.csv.
"""
import importlib.util
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("soft_sensor", os.path.join(HERE, "soft_sensor.py"))
ss = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ss      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(ss)
PHYS, REACTOR = ss.PHYS, ss.REACTOR
R_GAS = 8.314e-3  # kJ/mol/K


# ---- the conditions models: fit(D, y) and predict(D), both in ln(rate / activity) --------------------
class PowerLaw:
    def fit(self, D, y):
        self.m = LinearRegression().fit(D[PHYS], y - D.ln_eq)
        return self

    def predict(self, D):
        return self.m.predict(D[PHYS]) + D.ln_eq.to_numpy()


class Quadratic:
    """Power law with curvature: second-order terms in (1/T, ln p), ridge penalty chosen inside the fold."""

    def fit(self, D, y):
        self.sc, self.pf = StandardScaler().fit(D[PHYS]), PolynomialFeatures(2, include_bias=False)
        Z = self.pf.fit_transform(self.sc.transform(D[PHYS]))
        self.m = RidgeCV(alphas=np.logspace(-3, 2, 12)).fit(Z, y - D.ln_eq)
        return self

    def predict(self, D):
        return self.m.predict(self.pf.transform(self.sc.transform(D[PHYS]))) + D.ln_eq.to_numpy()


class LHHW:
    """Graaf-type Langmuir-Hinshelwood rate for CO and CO2 hydrogenation, refitted (7 parameters)."""

    @staticmethod
    def rate(theta, D):
        lk1, e1, lk3, e3, lkco, lkco2, lkw = theta
        t = D.t_k.to_numpy()
        arr = 1 / (R_GAS * t) - 1 / (R_GAS * 503.15)
        k1, k3 = np.exp(lk1 - e1 * arr), np.exp(lk3 - e3 * arr)
        kco, kco2, kw = np.exp(lkco), np.exp(lkco2), np.exp(lkw)
        pco, pco2, ph2 = D.p_co_bar.to_numpy(), D.p_co2_bar.to_numpy(), D.p_h2_bar.to_numpy()
        pm, pw = D.p_meoh_bar.to_numpy(), np.clip(D.p_h2o_bar.to_numpy(), 0, None)
        keq1, keq3 = 10 ** (5139.0 / t - 12.621), 10 ** (3066.0 / t - 10.592)
        r1 = k1 * kco * (pco * ph2 ** 1.5 - pm / (ph2 ** 0.5 * keq1))
        r3 = k3 * kco2 * (pco2 * ph2 ** 1.5 - pm * pw / (ph2 ** 1.5 * keq3))
        den = (1 + kco * pco + kco2 * pco2) * (ph2 ** 0.5 + kw * pw)
        return np.clip((r1 + r3) / den, 1e-6, None)

    def fit(self, D, y):
        best = None
        for start in ([0, 80, 0, 60, -2, -1, 0], [1, 100, -1, 40, -1, 0, 1], [-1, 60, 1, 90, -3, -2, -1]):
            f = least_squares(lambda th: np.log(self.rate(th, D)) - y, start, loss="soft_l1", f_scale=0.1,
                              bounds=([-15, 0, -15, 0, -8, -8, -8], [15, 250, 15, 250, 6, 6, 8]), max_nfev=400)
            if best is None or f.cost < best.cost:
                best = f
        self.theta = best.x
        self.shift = float(np.mean(y - np.log(self.rate(self.theta, D))))
        return self

    def predict(self, D):
        return np.log(self.rate(self.theta, D)) + self.shift


class Trees:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, D, y):
        self.m = (ss.gbr() if self.kind == "gbr" else
                  ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, random_state=0)).fit(D[REACTOR], y)
        return self

    def predict(self, D):
        return self.m.predict(D[REACTOR])


class GP:
    """Gaussian process on (1/T, ln p). With on_residual=True it only corrects the power law."""

    def __init__(self, on_residual):
        self.on_residual = on_residual

    def fit(self, D, y):
        self.base = PowerLaw().fit(D, y) if self.on_residual else None
        res = y - (self.base.predict(D) if self.on_residual else y.mean())
        self.mu = 0.0 if self.on_residual else float(y.mean())
        self.sc = StandardScaler().fit(D[PHYS])
        k = ConstantKernel(0.1, (1e-3, 10)) * RBF([1.0] * len(PHYS), (0.3, 30)) + WhiteKernel(0.01, (1e-4, 1))
        self.m = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=1, random_state=0)
        self.m.fit(self.sc.transform(D[PHYS]), res)
        return self

    def predict(self, D):
        out = self.m.predict(self.sc.transform(D[PHYS]))
        return out + (self.base.predict(D) if self.on_residual else self.mu)


class Ensemble:
    """Plain average of the power law, the Langmuir-Hinshelwood model and the power law + GP."""

    def fit(self, D, y):
        self.parts = [PowerLaw().fit(D, y), LHHW().fit(D, y), GP(True).fit(D, y)]
        return self

    def predict(self, D):
        return np.mean([p.predict(D) for p in self.parts], axis=0)


class TabPFN:
    """Tabular foundation model. Needs the gated weights, so it runs in Colab, not in every environment."""

    def fit(self, D, y):
        from tabpfn import TabPFNRegressor
        self.m = TabPFNRegressor(device="auto").fit(D[PHYS].to_numpy(), y)
        return self

    def predict(self, D):
        return self.m.predict(D[PHYS].to_numpy())


FACTORY = {
    "power_law": PowerLaw, "quadratic": Quadratic, "langmuir_hinshelwood": LHHW,
    "boosted_trees": lambda: Trees("gbr"), "extra_trees": lambda: Trees("et"),
    "gaussian_process": lambda: GP(False), "power_law_plus_gp": lambda: GP(True),
    "ensemble": Ensemble, "tabpfn": TabPFN,
}


class WithChargeOffset:
    def __init__(self, name):
        self.name = name

    def fit(self, D, target="ln_rate_per_activity"):
        y = D[target].to_numpy()
        off = np.zeros(len(D))
        for _ in range(3):
            self.g = FACTORY[self.name]().fit(D, y - off)
            res = pd.Series(y - self.g.predict(D), index=D.index)
            self.offset = res.groupby(D.charge).mean().to_dict()
            off = D.charge.map(self.offset).to_numpy()
        return self

    def calibrate(self, charge, base_row, rate_col="rate_meoh_mol_h_kg"):
        self.offset[charge] = float(np.log(base_row[rate_col].iloc[0]) - self.g.predict(base_row)[0])

    def ln_f(self, D):
        return self.g.predict(D) + D.charge.map(self.offset).to_numpy()


def evaluate(name, U, L, T, train_extra=None):
    """Returns (errors by experiment, leave one experiment out), (errors by experiment, charge never seen)."""
    one = {}
    for e in U.eid.unique():
        te = U[(U.eid == e) & (U.ref_point == 0)]
        tr = U[U.eid != e]
        if len(te) == 0 or te.charge.iloc[0] not in set(tr.charge):
            continue
        if train_extra is not None:
            tr = pd.concat([tr, train_extra[train_extra.eid != e]], ignore_index=True)
        m = WithChargeOffset(name).fit(tr)
        one[e] = float(np.mean(np.log(te.rate_meoh_mol_h_kg) - m.ln_f(te) - np.log(te.activity)))
    first = T[T.order_in_experiment == 1].sort_values("t1").groupby("charge").eid.first().to_dict()
    two = {}
    for c in sorted(U.charge.unique()):
        tr, te = U[U.charge != c], U[(U.charge == c) & (U.ref_point == 0) & (U.eid != first[c])]
        if te.eid.nunique() < 3:
            continue
        if train_extra is not None:
            tr = pd.concat([tr, train_extra[train_extra.charge != c]], ignore_index=True)
        m = WithChargeOffset(name).fit(tr)
        m.calibrate(c, L[L.segment_id == T[(T.charge == c) & (T.is_base == 1)].segment_id.iloc[0]])
        err = np.log(te.rate_meoh_mol_h_kg) - m.ln_f(te) - np.log(te.activity)
        two.update(err.groupby(te.eid).mean().to_dict())
    return one, two


def summarise(name, one, two):
    row = dict(model=name)
    for tag, d in (("one_out", one), ("new_charge", two)):
        e = ss.pct(list(d.values()))
        row.update({"n_" + tag: len(e), "median_" + tag: np.median(e), "mean_" + tag: e.mean(),
                    "worst_" + tag: e.max(), "within10_" + tag: int((e <= 10).sum())})
    return row


def main(clean_dir, only=None):
    D = ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    L = D[D.activity.notna()]
    U = L[(L.settled == 1) & (L.feed_type == "co_and_co2")].reset_index(drop=True)
    unsettled = L[(L.settled == 0) & (L.feed_type == "co_and_co2")].reset_index(drop=True)
    cache = os.path.join(clean_dir, "phase1_cache")
    os.makedirs(cache, exist_ok=True)

    runs = [(n, None) for n in FACTORY] + [("power_law+unsettled_in_training", unsettled)]
    rows, errs = [], {}
    for name, extra in runs:
        base = name.split("+")[0]
        if only and name not in only:
            continue
        path = os.path.join(cache, name + ".json")
        if os.path.exists(path):
            one, two = json.load(open(path))
        else:
            try:
                one, two = evaluate(base, U, L, T, extra)
            except Exception as ex:                       # e.g. TabPFN weights not available here
                print("skipped %s: %s" % (name, str(ex).splitlines()[0][:110]))
                continue
            json.dump([one, two], open(path, "w"))
        errs[name] = (one, two)
        rows.append(summarise(name, one, two))
        print("done:", name, flush=True)

    # ---- data idea: a second reading of the activity from the water rate, fused with the methanol one ----
    S = pd.read_csv(os.path.join(clean_dir, "steady_segments.csv"))[["segment_id", "f_h2o_mol_h", "catalyst_mass_g_used"]]
    W = U.merge(S, on="segment_id")
    W["rate_h2o"] = 1000 * W.f_h2o_mol_h / W.catalyst_mass_g_used
    W = W[W.rate_h2o > 0].copy()
    W["ln_h2o_per_activity"] = np.log(W.rate_h2o / W.activity)
    if not only or "water" in only:
        one_w, one_f = {}, {}
        for e in U.eid.unique():
            te = W[(W.eid == e) & (W.ref_point == 0)]
            tr = W[W.eid != e]
            if len(te) == 0 or te.charge.iloc[0] not in set(tr.charge) or e not in errs.get("power_law", ({},))[0]:
                continue
            m = WithChargeOffset("quadratic").fit(tr, "ln_h2o_per_activity")
            one_w[e] = float(np.mean(np.log(te.rate_h2o) - m.ln_f(te) - np.log(te.activity)))
            one_f[e] = 0.5 * (one_w[e] + errs["power_law"][0][e])
        for nm, d in (("water rate alone", one_w), ("methanol and water readings averaged", one_f)):
            e = ss.pct(list(d.values()))
            same = ss.pct([errs["power_law"][0][k] for k in d])
            print("%s: n=%d median %.2f %% mean %.2f %% | power law on the same experiments: median %.2f %% mean %.2f %%"
                  % (nm, len(e), np.median(e), e.mean(), np.median(same), same.mean()))

    R = pd.DataFrame(rows)
    ref = R[R.model == "power_law"].iloc[0]
    R["passes_rule"] = ((R.mean_one_out <= 0.9 * ref.mean_one_out) & (R.mean_new_charge <= 0.9 * ref.mean_new_charge)
                        & (R.worst_one_out <= ref.worst_one_out + 5) & (R.worst_new_charge <= ref.worst_new_charge + 5))
    R.loc[R.model == "power_law", "passes_rule"] = False
    R.to_csv(os.path.join(clean_dir, "phase1_scores.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R.round(2).to_string(index=False))
    print("rule thresholds: mean one-out <= %.2f %% and mean new-charge <= %.2f %%"
          % (0.9 * ref.mean_one_out, 0.9 * ref.mean_new_charge))
    lh = WithChargeOffset("langmuir_hinshelwood").fit(U)
    print("Langmuir-Hinshelwood on all data: E1 %.0f, E3 %.0f kJ/mol; ln K_CO %.2f, ln K_CO2 %.2f, ln K_w %.2f"
          % (lh.g.theta[1], lh.g.theta[3], lh.g.theta[4], lh.g.theta[5], lh.g.theta[6]))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[2] == "--only" else None)
