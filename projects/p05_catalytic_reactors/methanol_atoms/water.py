"""Project 8, phase 10: water blocking of the Cu/Zn sites, and a zinc level per catalyst.

    python water.py OUT_DIR
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import classic
import micro
import pooled as P
import virtual as V
import zinc as Z

N_E = V.N_E
NZ = N_E + 6                                                        # layout of zinc.py, then [w0, w1]
W0 = np.array([-4.0, 0.0])
X0 = np.r_[Z.X0, W0]
PRIOR_SD = np.r_[Z.PRIOR_SD, 3.0, 3.0]
STEP = np.r_[Z.STEP, 0.1, 0.1]
SCALE = np.r_[Z.SCALE, 1.0, 1.0]
LEVELS = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
LEVEL_SD = 1.5


def shares(x, h2, co, co2, h2o, t, level=0.0):
    """(Cu share, free Cu/Zn share): zinc from the gas, then water holding part of the Cu/Zn sites."""
    a = x[N_E:N_E + 4].copy()
    a[0] += level
    phi = Z.zinc_share(a, h2, co, co2, h2o, t)
    k = np.exp(np.clip(x[NZ] + x[NZ + 1] * (1000.0 / t - 2.0) / 0.1, -50, 20))
    return 1.0 - phi, phi / (1.0 + k * h2o / np.sqrt(h2))


def local(x, level=0.0):
    def fn(y, t):
        a, b = shares(x, max(y[0], 1e-9), max(y[1], 0.0), max(y[2], 0.0), max(y[4], 0.0), t, level)
        return float(a), float(b)
    return fn


def our_rates(x, U):
    a, b = shares(x, U.p_h2_bar.to_numpy(), U.p_co_bar.to_numpy(), U.p_co2_bar.to_numpy(), U.p_h2o_bar.to_numpy(), U.t_k.to_numpy())
    return micro.predict(U, phi=np.column_stack([a, b]), **V.split(x)).rate.to_numpy()


def beds(x, lab, idx, n_grid=None, level=0.0):
    R = P.data()["B" if lab == "b" else "C"]
    kw, fn = V.split(x), local(x, level)
    grid = np.array([float(np.exp(x[N_E + (4 if lab == "b" else 5)]))]) if n_grid is None else n_grid
    out = np.full((len(grid), len(idx)), np.nan)
    for c, j in enumerate(idx):
        r = R.iloc[j]
        try:
            o = V.bed_curve(r.p, r.flow, r.t_c, r.h2, r.co, r.co2, micro.parameters(rwgs=r.share > 0.65, **kw), fn, grid,
                            m_cat=(r.m_cat if lab == "c" else 1.5e-3), rtol=5e-4 if n_grid is None else 2e-3)
            out[:, c] = np.log(np.maximum(o, 1e-9))
        except Exception:                                          # noqa: BLE001
            if n_grid is not None:
                return np.full_like(out, np.nan)
    return out


def resid(x, labs):
    d, parts = P.data(), []
    if "a" in labs:
        U, test = d["U"], d["test"]
        raw = our_rates(x, U)
        ok = np.all(np.isfinite(raw)) and np.all(raw > 0)
        parts.append(((np.log(classic.calibrated(raw, U)) - np.log(U.rate_fresh.to_numpy()))[test] / V.NOISE_A) if ok else np.full(int(test.sum()), 30.0))
    for lab in ("b", "c"):
        if lab in labs or (lab == "b" and "m" in labs):
            idx = Z.subset(lab, "m" in labs)
            r = (beds(x, lab, idx)[0] - np.log(d["B" if lab == "b" else "C"].meoh_out.to_numpy()[idx])) / V.NOISE_B
            parts.append(np.where(np.isfinite(r), np.clip(r, -30, 30), 30.0))
    parts.append(x[:N_E] / V.PRIOR)
    parts.append((x[N_E:] - X0) / PRIOR_SD)
    return np.concatenate(parts)


def _col(args):
    x, j, labs = args
    xx = x.copy(); xx[j] += STEP[j]
    return resid(xx, labs)


def columns(labs, water):
    cols = Z.columns(labs)
    return cols + [NZ, NZ + 1] if water else cols


def jacobian(x, r0, labs, water, pool):
    cols = columns(labs, water)
    J = np.zeros((len(r0), len(x)))
    for j, rj in zip(cols, pool.map(_col, [(x, j, labs) for j in cols], chunksize=2)):
        J[:, j] = (rj - r0) / STEP[j]
    for j in set(range(len(x))) - set(cols):
        J[len(r0) - len(X0) + (j - N_E), j] = 1.0 / PRIOR_SD[j - N_E]
    return J


def fit(labs, water, out_dir, iters=6, workers=2, say=print):
    """Restart from the phase-9 solution. water=False: no water term (its weight is held at exp(-20))."""
    tag = f"{labs}_{'s2' if water else 's1c'}"
    store = f"{out_dir}/phase10_fit_{tag}.npz"
    if os.path.exists(store):
        z = np.load(store); x, lam, it, hist = z["x"], float(z["lam"]), int(z["it"]), list(z["hist"])
    else:
        x9 = np.load(f"{out_dir}/phase9_fit_{labs}.npz")["x"]
        x, lam, it, hist = np.r_[x9, (W0 if water else [-20.0, 0.0])], 1.0, 0, []
    if not water:
        X0[6:] = [-20.0, 0.0]                                       # no prior pull on a term that is switched off
    else:
        X0[6:] = W0
    with ProcessPoolExecutor(workers) as pool:
        r = resid(x, labs)
        if not hist:
            hist.append(float(r @ r))
        while it < iters:
            t0 = time.time()
            J = jacobian(x, r, labs, water, pool)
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
            np.savez(store, x=x, lam=lam, it=it, hist=np.array(hist))
            say(f"fit {tag}: iteration {it}, cost {hist[-1]:.1f} (start {hist[0]:.1f}), {time.time() - t0:.0f} s")
        if not os.path.exists(f"{out_dir}/phase10_jac_{tag}.npy"):
            np.save(f"{out_dir}/phase10_jac_{tag}.npy", jacobian(x, r, labs, water, pool))
    return x, np.load(f"{out_dir}/phase10_jac_{tag}.npy"), hist


def draws(x, J, n, seed=0):
    H = (J * SCALE).T @ (J * SCALE)
    cov = np.linalg.inv(H + 1e-9 * np.eye(len(x)))
    L = np.linalg.cholesky((cov + cov.T) / 2 + 1e-12 * np.eye(len(x)))
    return x + (np.random.default_rng(seed).normal(size=(n, len(x))) @ L.T) * SCALE


def _member(args):
    i, x, lab, parts, water = args
    f = f"{parts}/{i:03d}.npy"
    if not os.path.exists(f):
        X0[6:] = W0 if water else [-20.0, 0.0]
        n = len(P.data()["B" if lab == "b" else "C"])
        out = np.array([beds(x, lab, np.arange(n), V.N_GRID, lv) for lv in LEVELS])       # [level, n, run]
        np.save(f + ".tmp.npy", out)
        os.replace(f + ".tmp.npy", f)
    return i


def learn2(L, y, shown, free_level, valid=None, noise=V.NOISE_B):
    """Posterior over (virtual catalyst, zinc level, site quantity); median prediction for all runs.
    L: [member, level, n, run]. free_level=False keeps the shared level (offset 0)."""
    valid = np.ones(L.shape[:2], bool) if valid is None else valid
    if not free_level:
        j0 = [int(np.argmin(np.abs(LEVELS)))]
        L, valid, prior = L[:, j0], valid[:, j0], np.zeros(1)
    else:
        prior = -0.5 * (LEVELS / LEVEL_SD) ** 2
    ll = prior[None, :, None] - 0.5 * (((L[..., shown] - y[shown]) / noise) ** 2).sum(axis=3)
    ll = np.where(valid[:, :, None], ll, -np.inf)
    w = np.exp(ll - ll.max()).ravel()
    w /= w.sum()
    out = np.empty(L.shape[3])
    for i in range(L.shape[3]):
        v = L[..., i].ravel()
        o = np.argsort(v)
        out[i] = v[o][np.searchsorted(np.cumsum(w[o]), 0.5)]
    return np.exp(out)


def held_out(lab, labs, water, x, J, out_dir, n_draws=12, workers=2, reps=20, say=print):
    tag = f"{lab}_{'s2' if water else 's1c'}"
    f = f"{out_dir}/phase10_{tag}_raw.csv"
    if not os.path.exists(f):
        parts = f"{out_dir}/phase10_{tag}_parts"
        os.makedirs(parts, exist_ok=True)
        members = np.vstack([x, draws(x, J, n_draws)])
        with ProcessPoolExecutor(workers) as ex:
            list(ex.map(_member, [(i, m, lab, parts, water) for i, m in enumerate(members)]))
        C = np.array([np.load(f"{parts}/{i:03d}.npy") for i in range(len(members))])     # [m, level, n, run]
        ok = ~np.isnan(C).any(axis=(2, 3))                          # [m, level]
        assert ok[0, int(np.argmin(np.abs(LEVELS)))], "the best fit must integrate at the shared level"
        keep = ok.all(axis=1)
        keep[0] = True                                             # the best fit stays; its failed levels get no weight
        say(f"laboratory {lab}, {'with' if water else 'without'} the water term: {int(keep.sum())} virtual catalysts kept of {len(keep)}")
        C, ok = np.where(np.isnan(C[keep]), 0.0, C[keep]), ok[keep]
        xi, xg = np.log(V.N_FINE), np.log(V.N_GRID)
        jj = np.clip(np.searchsorted(xg, xi) - 1, 0, len(xg) - 2)
        w = (xi - xg[jj]) / (xg[jj + 1] - xg[jj])
        L = C[:, :, jj, :] * (1 - w)[None, None, :, None] + C[:, :, jj + 1, :] * w[None, None, :, None]
        R = V.LABS[lab]()
        Zf, ks = (V.features(R), (5, 10, 20, 50, 100, 200)) if lab == "b" else (V.features_c(R), (5, 10, 20, 50))
        y, sec, rng, rows = np.log(R.meoh_out.to_numpy()), R.sector.to_numpy(), np.random.default_rng(0), []
        for k in ks:
            for rep in range(reps):
                shown = rng.choice(len(R), k, replace=False)        # the same draws as phases 7b to 9
                hidden = np.setdiff1d(np.arange(len(R)), shown)
                for free in (False, True):
                    c = learn2(L, y, shown, free, ok)
                    g = c * np.exp(V._gp(Zf[shown], y[shown] - np.log(c[shown]), True).predict(Zf))
                    for name, pred in (("atoms", c), ("atoms + GP", g)):
                        e = 100 * np.abs(pred / np.exp(y) - 1)
                        h0 = hidden[sec[hidden] == "no CO2"]
                        rows.append(dict(k=k, rep=rep, learner=name, level="per catalyst" if free else "shared", all=float(e[hidden].mean()),
                                         no_co2=float(e[h0].mean()) if len(h0) else np.nan))
        pd.DataFrame(rows).to_csv(f, index=False)
    return pd.read_csv(f)


def single_carbon(x):
    U, S = P.data()["U"], V.single_carbon(P.TABLE)
    pred = our_rates(x, S) * V._scale(our_rates(x, U), U, 5)
    return (100 * (pred / S.rate_fresh - 1)).to_numpy()


def unseen_feed(x):
    B = P.data()["B"]
    idx = np.where((B.zinc_class == "no CO2").to_numpy())[0]
    return float(np.nanmean(100 * np.abs(np.exp(beds(x, "b", idx)[0]) / B.meoh_out.to_numpy()[idx] - 1)))


def main(out_dir, workers=2, iters=6, n_draws=12, reps=20, say=print):
    for labs, held in (("ac", "b"), ("ab", "c"), ("amc", None)):
        for water in (False, True):
            x, J, hist = fit(labs, water, out_dir, iters, workers, say)
            if held:
                held_out(held, labs, water, x, J, out_dir, n_draws, workers, reps, say)
    return summary(out_dir)


def summary(out_dir):
    out, fits = {}, {}
    for labs in ("ac", "ab", "amc"):
        for tag in ("s1c", "s2"):
            fits[(labs, tag)] = np.load(f"{out_dir}/phase10_fit_{labs}_{tag}.npz")
    out["fits"] = pd.DataFrame({k: dict(cost=float(z["hist"][-1]), start=float(z["hist"][0]), a1=z["x"][N_E + 1], a2=z["x"][N_E + 2],
                                        w0=z["x"][NZ], w1=z["x"][NZ + 1]) for k, z in fits.items()}).T
    X0[6:] = W0
    out["single_carbon"] = pd.DataFrame({k: single_carbon(z["x"]) for k, z in fits.items()}, index=V.single_carbon(P.TABLE).feed_type.to_numpy())
    out["unseen_feed"] = {k[1]: unseen_feed(z["x"]) for k, z in fits.items() if k[0] == "amc"}
    for lab in ("b", "c"):
        T = pd.concat([pd.read_csv(f"{out_dir}/phase10_{lab}_{tag}_raw.csv").assign(variant=tag) for tag in ("s1c", "s2")])
        out[lab] = T.groupby(["learner", "variant", "level", "k"])["all"].mean().unstack("k")
        if lab == "b":
            out["no_co2"] = T.groupby(["learner", "variant", "level", "k"])["no_co2"].mean().unstack("k")
    out["sensor"] = sensor_outside(out_dir)
    return out


def sensor_outside(out_dir):
    """The activity sensor of project 5 on its single-carbon periods: activity read as measured rate / predicted
    fresh rate, with the fitted power law (the sensor that fails there) and with the zinc-function model."""
    D = pd.read_csv(P.TABLE)
    S = D[(D.feed_type != "co_and_co2") & D.activity.notna()].reset_index(drop=True).copy()
    S["rate_fresh"] = S.rate_meoh_mol_h_kg / S.activity
    for c in ("co", "co2", "h2"):
        S["ln_p_" + c] = np.log(S[f"p_{c}_bar"].clip(lower=1e-6))
    S["ln_eq"] = np.log((1 - S.eq_co).clip(lower=0.05))
    U = P.data()["U"]
    ch = sorted(U.charge.unique())
    X = np.column_stack([U.inv_t, U.ln_p_co, U.ln_p_co2, U.ln_p_h2] + [(U.charge == c).astype(float) for c in ch])
    b = np.linalg.lstsq(X, np.log(U.rate_fresh.to_numpy()) - U.ln_eq.to_numpy(), rcond=None)[0]
    Xs = np.column_stack([S.inv_t, S.ln_p_co, S.ln_p_co2, S.ln_p_h2] + [(S.charge == c).astype(float) for c in ch])
    err = lambda pred: 100 * np.abs(S.rate_fresh.to_numpy() / pred - 1)
    T = pd.DataFrame(dict(feed=S.feed_type, settled=S.settled, charge=S.charge))
    T["power law"] = err(np.exp(Xs @ b + S.ln_eq.to_numpy()))
    for labs in ("ac", "ab", "amc"):
        x = np.load(f"{out_dir}/phase10_fit_{labs}_s1c.npz")["x"]
        ru = our_rates(x, U)
        T[f"zinc function, fit {labs}"] = err(our_rates(x, S) * np.array([V._scale(ru, U, int(c)) for c in S.charge]))
    return T


if __name__ == "__main__":
    main(sys.argv[1])
    print("DONE", flush=True)
