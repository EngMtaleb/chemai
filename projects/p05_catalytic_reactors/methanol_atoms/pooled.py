"""Project 8, phase 8: the atomic energies fitted on several laboratories at once, one left out.

    python pooled.py OUT_DIR HELD_OUT      (HELD_OUT: a = our reactor, b = other laboratory, c = third)
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import classic
import micro
import virtual as V

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = f"{HERE}/data/model_table.csv"
N_E = V.N_E
LOGIT = lambda phi: float(np.log((phi - 0.05) / (0.95 - phi)))       # inverse of virtual.phi_of
# lab parameters after the 45 energies: [zinc A | ln N B, zinc B mixed, zinc B no CO2 | ln N C, zinc C]
X0_LAB = np.array([0.0, np.log(2.0), LOGIT(0.50), LOGIT(0.90), np.log(2.0), LOGIT(0.10)])
STEP = np.r_[np.full(N_E, 0.5), 0.05, 0.02, 0.05, 0.05, 0.02, 0.05]   # forward-difference steps (kJ/mol, logit, ln)
SCALE = np.r_[np.full(N_E, V.PRIOR), 1.0, 0.5, 1.0, 1.0, 0.5, 1.0]
_D = {}


def data():
    if not _D:
        U = classic.load(TABLE)
        B, C = V.load_runs(), V.load_c()
        _D.update(U=U, test=(U.ref_point == 0).to_numpy(), B=B, C=C, ib=np.arange(0, len(B), 6), ic=np.arange(0, len(C), 2))
    return _D


def bed(r, par, phi, n_sites, m_cat, rtol=5e-4):
    return float(V.bed_curve(r.p, r.flow, r.t_c, r.h2, r.co, r.co2, par, phi, np.array([n_sites]), m_cat=m_cat, rtol=rtol)[0])


def lab_b(x, idx=None):
    """ln predicted outlet methanol for runs idx of the other laboratory."""
    d = data(); B = d["B"]; kw = V.split(x)
    n, phis = float(np.exp(x[N_E + 1])), {"mixed": float(V.phi_of(x[N_E + 2])), "no CO2": float(V.phi_of(x[N_E + 3]))}
    out = []
    for j in (d["ib"] if idx is None else idx):
        r = B.iloc[j]
        try:
            out.append(np.log(max(bed(r, micro.parameters(rwgs=r.share > 0.65, **kw), phis[r.zinc_class], n, 1.5e-3), 1e-9)))
        except Exception:                                          # noqa: BLE001
            out.append(np.nan)
    return np.array(out)


def lab_c(x, idx=None):
    d = data(); C = d["C"]; kw = V.split(x)
    n, phi = float(np.exp(x[N_E + 4])), float(V.phi_of(x[N_E + 5]))
    out = []
    for j in (d["ic"] if idx is None else idx):
        r = C.iloc[j]
        try:
            out.append(np.log(max(bed(r, micro.parameters(rwgs=r.share > 0.65, **kw), phi, n, r.m_cat), 1e-9)))
        except Exception:                                          # noqa: BLE001
            out.append(np.nan)
    return np.array(out)


def resid(x, labs):
    """Residual vector for the laboratories in `labs` (subset of 'abc') plus the priors."""
    d = data(); parts = []
    if "a" in labs:
        U, test = d["U"], d["test"]
        raw = micro.predict(U, phi=float(V.phi_of(x[N_E])), **V.split(x)).rate.to_numpy()
        ok = np.all(np.isfinite(raw)) and np.all(raw > 0)
        parts.append(((np.log(classic.calibrated(raw, U)) - np.log(U.rate_fresh.to_numpy()))[test] / V.NOISE_A) if ok else np.full(int(test.sum()), 30.0))
    if "b" in labs:
        r = (lab_b(x) - np.log(d["B"].meoh_out.to_numpy()[d["ib"]])) / V.NOISE_B
        parts.append(np.where(np.isfinite(r), np.clip(r, -30, 30), 30.0))
    if "c" in labs:
        r = (lab_c(x) - np.log(d["C"].meoh_out.to_numpy()[d["ic"]])) / V.NOISE_B
        parts.append(np.where(np.isfinite(r), np.clip(r, -30, 30), 30.0))
    parts.append(x[:N_E] / V.PRIOR)
    parts.append((x[N_E:] - X0_LAB) / np.array([2.0, 1.0, 2.0, 2.0, 1.0, 2.0]))
    return np.concatenate(parts)


def _col(args):
    x, j, labs = args
    xx = x.copy(); xx[j] += STEP[j]
    return resid(xx, labs)


def free_columns(labs):
    cols = list(range(N_E))
    if "a" in labs: cols += [N_E]
    if "b" in labs: cols += [N_E + 1, N_E + 2, N_E + 3]
    if "c" in labs: cols += [N_E + 4, N_E + 5]
    return cols


def jacobian(x, r0, labs, pool):
    cols = free_columns(labs)
    J = np.zeros((len(r0), len(x)))
    for j, rj in zip(cols, pool.map(_col, [(x, j, labs) for j in cols], chunksize=2)):
        J[:, j] = (rj - r0) / STEP[j]
    for j in set(range(len(x))) - set(cols):                       # parameters of the left-out laboratory: prior only
        J[len(r0) - len(X0_LAB) + (j - N_E), j] = 1.0 / np.array([2.0, 1.0, 2.0, 2.0, 1.0, 2.0])[j - N_E]
    return J


def fit(labs, out_dir, iters=8, workers=2, say=print):
    """Levenberg-Marquardt with a parallel Jacobian; the state is saved after every iteration."""
    store = f"{out_dir}/phase8_fit_{labs}.npz"
    if os.path.exists(store):
        z = np.load(store); x, lam, it, hist = z["x"], float(z["lam"]), int(z["it"]), list(z["hist"])
    else:
        x, lam, it, hist = np.r_[np.zeros(N_E), X0_LAB], 1.0, 0, []
    with ProcessPoolExecutor(workers) as pool:
        r = resid(x, labs)
        if not hist:
            hist.append(float(r @ r))
        J = None
        while it < iters:
            t0 = time.time()
            J = jacobian(x, r, labs, pool)
            Js = J * SCALE
            g, H = Js.T @ r, Js.T @ Js
            for _ in range(6):
                dx = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -g) * SCALE
                r_new = resid(x + dx, labs)
                if r_new @ r_new < r @ r:
                    x, r, lam = x + dx, r_new, max(lam / 3, 1e-3)
                    break
                lam *= 4
            it += 1
            hist.append(float(r @ r))
            np.savez(store, x=x, lam=lam, it=it, hist=np.array(hist), jac=J)
            say(f"fit on {labs}: iteration {it}, cost {hist[-1]:.1f} (start {hist[0]:.1f}), {time.time() - t0:.0f} s")
            if len(hist) > 2 and hist[-2] - hist[-1] < 0.005 * hist[-1]:
                break
        if not os.path.exists(f"{out_dir}/phase8_jac_{labs}.npy"):
            np.save(f"{out_dir}/phase8_jac_{labs}.npy", jacobian(x, r, labs, pool))
    return x, np.load(f"{out_dir}/phase8_jac_{labs}.npy")


def draws(x, J, n, seed=0):
    H = (J * SCALE).T @ (J * SCALE)
    cov = np.linalg.inv(H + 1e-9 * np.eye(len(x)))
    L = np.linalg.cholesky((cov + cov.T) / 2 + 1e-12 * np.eye(len(x)))
    return x + (np.random.default_rng(seed).normal(size=(n, len(x))) @ L.T) * SCALE


def few_shot(lnc, R, Z, virt, ks, reps=20, seed=0):
    """The frozen learner of phases 7b / 7c on the same draws of shown runs."""
    rng = np.random.default_rng(seed)
    y, rows = R.meoh_out.to_numpy(), []
    for k in ks:
        for rep in range(reps):
            shown = rng.choice(len(R), k, replace=False)
            hidden = np.setdiff1d(np.arange(len(R)), shown)
            for name, pred in V.learners_at(lnc, R, Z, shown, virt).items():
                rows.append(dict(k=k, rep=rep, learner=name, all=float(np.mean(100 * np.abs(pred[hidden] / y[hidden] - 1)))))
    return pd.DataFrame(rows)


def held_out_bed(lab, x, J, out_dir, n_draws=24, workers=2, reps=20, say=print):
    """Simulate the left-out fixed-bed laboratory for the pooled virtual catalysts and score the few-shot protocol."""
    f = f"{out_dir}/phase8_{lab}_raw.csv"
    if not os.path.exists(f):
        members = np.vstack([np.zeros(N_E), np.load(f"{out_dir}/phase7_map.npy")[:N_E], x[:N_E], draws(x, J, n_draws)[:, :N_E]])
        C, keep = V.cubes(members, list(V.PHI5), f"{out_dir}/phase8_{lab}_parts", workers=workers, lab=lab)
        assert keep[0] and keep[2], "the published set and the pooled best fit must integrate"
        virt = [i for i in range(2, len(keep)) if keep[i]]
        say(f"laboratory {lab}: {len(virt)} virtual catalysts kept")
        R = V.LABS[lab]()
        Z, ks = (V.features(R), (5, 10, 20, 50, 100, 200)) if lab == "b" else (V.features_c(R), (5, 10, 20, 50))
        few_shot(V.refine(np.where(np.isnan(C), 1.0, C)), R, Z, virt, ks, reps).to_csv(f, index=False)
    return pd.read_csv(f)


def our_reactor(x):
    """Our reactor from energies fitted elsewhere: published zinc share, one calibration number per charge."""
    U = data()["U"]
    row, fp, cal = micro.score(U, micro.predict(U, **V.split(x)).rate.to_numpy(), "energies from the two other laboratories")
    return row, fp


def main(out_dir, workers=2, iters=8, n_draws=24, reps=20, say=print):
    res = {}
    for held, labs in (("a", "bc"), ("c", "ab"), ("b", "ac")):
        x, J = fit(labs, out_dir, iters=iters, workers=workers, say=say)
        res["x_" + labs] = x
        if held == "a":
            res["our_reactor"] = our_reactor(x)
            say("our reactor from the two others:", res["our_reactor"][0])
        else:
            res["raw_" + held] = held_out_bed(held, x, J, out_dir, n_draws, workers, reps, say)
            say(f"laboratory {held} scored")
    json.dump({k: v.tolist() for k, v in res.items() if k.startswith("x_")}, open(f"{out_dir}/phase8_energies.json", "w"))
    return res


def summary(out_dir):
    """Tables of phase 8 from the files in out_dir (phases 7b and 7c give the reference with our reactor only)."""
    out = {}
    ref = {"b": pd.read_csv(f"{out_dir}/phase7b_raw.csv"), "c": pd.read_csv(f"{out_dir}/phase7c_raw.csv")}
    ref["b"] = ref["b"][ref["b"].choice == "random"]
    for lab in ("b", "c"):
        new = pd.read_csv(f"{out_dir}/phase8_{lab}_raw.csv")
        rows = []
        for name in ("virtual catalysts", "virtual catalysts + GP"):
            a = new[new.learner == name].groupby("k")["all"].mean()
            b = ref[lab][ref[lab].learner == name].groupby("k")["all"].mean()
            ks = [k for k in a.index if k in b.index]
            rows.append(pd.Series(b.loc[ks].to_numpy(), index=ks, name=(name, "our reactor only")))
            rows.append(pd.Series(a.loc[ks].to_numpy(), index=ks, name=(name, "two laboratories")))
        for name in ("GP alone", "published energies"):
            a = new[new.learner == name].groupby("k")["all"].mean()
            rows.append(pd.Series(a.to_numpy(), index=a.index, name=(name, "")))
        out[lab] = pd.DataFrame(rows)
    E = json.load(open(f"{out_dir}/phase8_energies.json"))
    names = V.ADS + [f"R{s_[0]}" for s_ in micro.STEPS]
    T = pd.DataFrame({k[2:]: np.array(v)[:N_E] / V.EV for k, v in E.items()}, index=names)
    out["energies"] = T.loc[T.abs().max(axis=1).sort_values(ascending=False).index[:10]]
    out["agreement"] = T.corr()
    U = data()["U"]
    test = (U.ref_point == 0).to_numpy()
    row, fp, cal = micro.score(U, micro.predict(U, **V.split(np.array(E["x_bc"]))).rate.to_numpy(), "energies from the two other laboratories")
    e = 100 * np.abs(cal / U.rate_fresh.to_numpy() - 1)
    out["our_reactor"], out["fingerprint"] = row, fp
    out["by_charge"] = {int(c): (float(np.median(e[test & (U.charge == c).to_numpy()])), int((test & (U.charge == c).to_numpy()).sum()))
                        for c in sorted(U.charge.unique())}
    return out


if __name__ == "__main__":
    main(sys.argv[1])
    print("DONE", flush=True)
