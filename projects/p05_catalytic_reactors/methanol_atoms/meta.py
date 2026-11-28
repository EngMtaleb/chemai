"""Project 8, phase 13: a learner pre-trained on simulated reactors of other reactions.

    python meta.py OUT_DIR
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

R_GAS = 8.314e-3            # kJ/mol/K
T_REF, P_REF = 500.0, 40.0
FAMILIES = ["synthesis", "shift", "consecutive", "hydrogenation", "cracking"]
SCALES = np.exp(np.linspace(np.log(0.3), np.log(3.0), 15))       # calibration of the imperfect model (its "site quantity")


def arrh(ea, t):
    return np.exp(-ea / R_GAS * (1.0 / t - 1.0 / T_REF))


# ----------------------------------------------------------------------- five families of kinetics
# state: mole fractions-like flows n (per mole of feed); partial pressure p_i = n_i / sum(n) * P
def draw(family, rng):
    q = dict(family=family, da=np.exp(rng.uniform(np.log(0.1), np.log(2.0))), ea1=rng.uniform(60, 110), ea2=rng.uniform(80, 140),
             a=rng.uniform(0.5, 1.2), b=rng.uniform(0.3, 1.2), k_a=np.exp(rng.uniform(np.log(0.01), np.log(1.0))),
             k_c=np.exp(rng.uniform(np.log(0.01), np.log(3.0))), ratio=np.exp(rng.uniform(np.log(0.05), np.log(0.5))),
             inhibit=1.0, decay=rng.uniform(0.1, 1.0))
    if family == "synthesis":
        q.update(dh=rng.uniform(-110, -60), k0=10 ** rng.uniform(-3.5, -1.5))
    if family == "shift":
        q.update(dh=rng.uniform(-50, -20), k0=np.exp(rng.uniform(np.log(1.0), np.log(50.0))))
    return q


def imperfect(q, rng):
    m = dict(q)
    m["ea1"] += rng.normal(0, 8); m["ea2"] += rng.normal(0, 8)
    m["a"] += rng.normal(0, 0.15); m["b"] += rng.normal(0, 0.15)
    m["k_a"] *= np.exp(rng.normal(0, 0.7)); m["k_c"] *= np.exp(rng.normal(0, 0.7))
    m["ratio"] *= np.exp(rng.normal(0, 0.3)); m["decay"] *= np.exp(rng.normal(0, 0.3))
    if rng.uniform() < 0.3:
        m["inhibit"] = 0.0
    return m


def rates(q, p, t, tau):
    """p: partial pressures of [A, B, C, D]; returns d n / d tau for [A, B, C, D]."""
    A, B, C, D = np.maximum(p, 1e-12)
    f = q["family"]
    k1 = arrh(q["ea1"], t)
    if f == "synthesis":                                            # A + 2 B <=> C
        K = q["k0"] * arrh(q["dh"], t)
        r = k1 * A ** q["a"] * B ** q["b"] * (1 - C / (K * A * B * B)) / (1 + q["inhibit"] * (q["k_a"] * A + q["k_c"] * C)) ** 2
        return np.array([-r, -2 * r, r, 0.0])
    if f == "shift":                                                # A + B <=> C + D
        K = q["k0"] * arrh(q["dh"], t)
        r = k1 * A ** q["a"] * B ** q["b"] * (1 - C * D / (K * A * B)) / (1 + q["inhibit"] * (q["k_a"] * A + q["k_c"] * D))
        return np.array([-r, -r, r, r])
    if f == "consecutive":                                          # A -> C(target) -> D
        den = 1 + q["inhibit"] * q["k_a"] * A
        r1, r2 = k1 * A / den, q["ratio"] * arrh(q["ea2"], t) * C / den
        return np.array([-r1, 0.0, r1 - r2, r2])
    if f == "hydrogenation":                                        # A + B -> C(target); C + B -> D
        den = (1 + q["inhibit"] * (q["k_a"] * A + q["k_c"] * C) + 0.05 * B) ** 2
        r1, r2 = k1 * A * B / den, q["ratio"] * arrh(q["ea2"], t) * C * B / den
        return np.array([-r1, -r1 - r2, r1 - r2, r2])
    phi = np.exp(-q["decay"] * tau)                                 # cracking: A -> C(target) -> D, A -> D, decaying catalyst
    r1, r2, r3 = k1 * A * A * phi, q["ratio"] * arrh(q["ea2"], t) * C * phi, 0.2 * k1 * A * A * phi
    return np.array([-r1 - r3, 0.0, r1 - r2, r2 + r3])


def outlet(q, cond, scales=(1.0,)):
    """Outlet fraction of the target C for one condition, at each calibration scale."""
    t, p, tau, x = cond["t"], cond["p"], cond["tau"], cond["x"]
    n0 = np.array([x[0], x[1], 0.0, x[2]])
    inert = 1.0 - n0.sum()
    ref = np.array([0.15, 0.6, 0.0, 0.05]) * P_REF
    r_ref = abs(rates(dict(q, da=1.0), ref, T_REF, 0.0)[0]) + 1e-30
    k = q["da"] * 0.15 / r_ref                                      # the feed loses the fraction `da` per unit contact at the reference
    rhs = lambda s, n: k * rates(q, np.maximum(n, 0) / (np.maximum(n, 0).sum() + inert) * p, t, s / max(scales))
    ends = tau * np.asarray(scales)
    sol = solve_ivp(rhs, (0, ends.max()), n0, method="LSODA", t_eval=np.sort(ends), rtol=1e-6, atol=1e-10)
    if not sol.success:
        return np.full(len(ends), np.nan)
    y = sol.y[2] / (sol.y.sum(axis=0) + inert)
    return y[np.argsort(np.argsort(ends))]


def conditions(rng, n=40):
    out = []
    for _ in range(n):
        out.append(dict(t=T_REF + rng.uniform(-30, 30), p=rng.uniform(20, 60), tau=np.exp(rng.uniform(np.log(0.3), np.log(3.0))),
                        x=np.array([rng.uniform(0.05, 0.3), rng.uniform(0.3, 0.6), rng.uniform(0.0, 0.1)])))
    return out


def task(family, seed, n=40):
    """Features (standardised) and residual ln(truth) - ln(calibrated imperfect model) for one simulated reactor."""
    rng = np.random.default_rng(seed)
    q = draw(family, rng)
    m = imperfect(q, rng)
    C = conditions(rng, n)
    truth = np.array([outlet(q, c)[0] for c in C])
    model = np.array([outlet(m, c, SCALES) for c in C])              # [condition, scale]
    ok = np.isfinite(truth) & (truth > 1e-5) & np.isfinite(model).all(axis=1) & (model > 1e-7).all(axis=1)
    if ok.sum() < 30:
        return None
    r = np.log(truth[ok])[:, None] - np.log(model[ok])
    r = r[:, int(np.argmin((r ** 2).sum(axis=0)))]                  # the scale that leaves the least
    Z = np.array([[1000 / c["t"], np.log(c["p"]), np.log(c["tau"]), *c["x"]] for c, k in zip(C, ok) if k])
    return (Z - Z.mean(0)) / Z.std(0), r, family


def tasks(per_family=60, seed=0):
    out = []
    for f_i, f in enumerate(FAMILIES):
        k, s = 0, 0
        while k < per_family:
            t = task(f, seed + 10007 * f_i + s)
            s += 1
            if t is not None and np.std(t[1]) > 1e-3:
                out.append(t); k += 1
    return out


# ----------------------------------------------------------------------- a small Gaussian process with shared settings
# settings h = ln [l_T, l_p, l_flow, l_composition, amplitude^2, noise^2]
LO = np.log([0.3, 0.3, 0.3, 0.3, 1e-3, 1e-4])
HI = np.log([30.0, 30.0, 30.0, 30.0, 1e2, 1.0])


def lengths(h, d):
    return np.r_[np.exp(h[:3]), np.full(d - 3, np.exp(h[3]))]


def kern(A, B, h):
    ls = lengths(h, A.shape[1])
    d2 = (((A[:, None, :] - B[None, :, :]) / ls) ** 2).sum(axis=2)
    return np.exp(h[4]) * np.exp(-0.5 * d2)


def nll(h, Z, y):
    K = kern(Z, Z, h) + np.exp(h[5]) * np.eye(len(y))
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return 1e10
    a = np.linalg.solve(L.T, np.linalg.solve(L, y))
    return 0.5 * y @ a + np.log(np.diag(L)).sum() + 0.5 * len(y) * np.log(2 * np.pi)


def pretrain(T):
    f = lambda h: sum(nll(h, Z, y) for Z, y, _ in T) / len(T)
    best = None
    for h0 in (np.log([1.0, 1.0, 1.0, 1.0, 0.1, 0.01]), np.log([3.0, 3.0, 3.0, 3.0, 0.03, 0.003])):
        s = minimize(f, h0, method="L-BFGS-B", bounds=list(zip(LO, HI)))
        if best is None or s.fun < best.fun:
            best = s
    return best.x


def predict(Zs, ys, Zall, h):
    K = kern(Zs, Zs, h) + np.exp(h[5]) * np.eye(len(ys))
    return kern(Zall, Zs, h) @ np.linalg.solve(K, ys)


def adapt(Zs, ys, h0, width=1.0):
    f = lambda h: nll(h, Zs, ys) + 0.5 * np.sum(((h - h0) / width) ** 2)
    return minimize(f, h0, method="L-BFGS-B", bounds=list(zip(LO, HI))).x


def fit_alone(Zs, ys):
    """Settings from the shown runs only, own implementation (for the control from the other laboratory: all its runs)."""
    best = None
    for h0 in (np.log([1.0, 1.0, 1.0, 1.0, 0.1, 0.01]), np.log([5.0, 5.0, 5.0, 5.0, 0.05, 0.01])):
        s = minimize(lambda h: nll(h, Zs, ys), h0, method="L-BFGS-B", bounds=list(zip(LO, HI)))
        if best is None or s.fun < best.fun:
            best = s
    return best.x


# ----------------------------------------------------------------------- the test on the two laboratories
def laboratories(out_dir):
    import virtual as V
    Rb = V.load_runs()
    lb = V.refine(np.load(f"{out_dir}/phase7_cubes.npy"))
    keep = np.load(f"{out_dir}/phase7c_keep.npy") if os.path.exists(f"{out_dir}/phase7c_keep.npy") else None
    n = len(np.load(f"{out_dir}/phase7_members.npy"))
    C = np.array([np.load(f"{out_dir}/phase7c_cube_parts/{i:03d}.npy") for i in range(n)])
    ok = ~np.isnan(C).any(axis=(1, 2, 3))
    Rc = V.load_c()
    return {"b": (Rb, lb, list(range(2, lb.shape[0])), V.features(Rb)),
            "c": (Rc, V.refine(np.where(np.isnan(C), 1.0, C)), [i for i in range(2, n) if ok[i]], V.features_c(Rc))}


def residual_all(lab):
    """Residual of the virtual catalysts when every run of a laboratory is shown (for the control)."""
    import virtual as V
    R, lnc, virt, Z = lab
    c = V.learn(lnc, R, np.arange(len(R)), virt)[0]
    return Z, np.log(R.meoh_out.to_numpy()) - np.log(c)


def test(out_dir, h_meta, ks=(5, 10, 20, 50), reps=20, seed=0):
    import virtual as V
    L = laboratories(out_dir)
    other = {"b": fit_alone(*residual_all(L["c"])), "c": fit_alone(*residual_all(L["b"]))}
    rows = []
    for name, (R, lnc, virt, Z) in L.items():
        rng, y = np.random.default_rng(seed), np.log(R.meoh_out.to_numpy())
        for k in ks:
            for rep in range(reps):
                shown = rng.choice(len(R), k, replace=False)
                hidden = np.setdiff1d(np.arange(len(R)), shown)
                c = np.log(V.learn(lnc, R, shown, virt)[0])
                r = y[shown] - c[shown]
                P = {"atoms alone": c,
                     "fitted": c + V._gp(Z[shown], r, True).predict(Z),
                     "pre-trained": c + predict(Z[shown], r, Z, h_meta),
                     "pre-trained then adapted": c + predict(Z[shown], r, Z, adapt(Z[shown], r, h_meta)),
                     "settings of the other laboratory": c + predict(Z[shown], r, Z, other[name])}
                for learner, pred in P.items():
                    rows.append(dict(lab=name, k=k, rep=rep, learner=learner, all=float(np.mean(100 * np.abs(np.exp(pred[hidden] - y[hidden]) - 1)))))
    return pd.DataFrame(rows), other


def main(out_dir, per_family=60, reps=20, ks=(5, 10, 20, 50)):
    T = tasks(per_family)
    h = pretrain(T)
    left_out = {f: pretrain([t for t in T if t[2] != f]) for f in FAMILIES}
    raw, other = test(out_dir, h, ks, reps)
    raw.to_csv(f"{out_dir}/phase13_raw.csv", index=False)
    names = ["temperature", "pressure", "flow", "composition", "amplitude", "noise"]
    S = pd.DataFrame({"all five families": np.exp(h), **{"without " + f: np.exp(v) for f, v in left_out.items()},
                      "from the other laboratory (real)": np.exp(other["c"]), "from the third laboratory (real)": np.exp(other["b"])}, index=names)
    S.loc["amplitude"], S.loc["noise"] = np.sqrt(S.loc["amplitude"]), np.sqrt(S.loc["noise"])
    return dict(raw=raw, settings=S, table=raw.groupby(["lab", "learner", "k"])["all"].mean().unstack("k"), tasks=len(T))


if __name__ == "__main__":
    r = main(sys.argv[1])
    pd.set_option("display.width", 250)
    print(r["settings"].round(3).to_string()); print(r["table"].round(1).to_string())
