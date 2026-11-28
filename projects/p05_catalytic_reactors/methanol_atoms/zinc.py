"""Project 8, phase 9: zinc coverage as one function of the local gas, shared by all laboratories.

    python zinc.py OUT_DIR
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
import pooled as P
import virtual as V

N_E = V.N_E
EPS = 1e-3                                                          # bar, floor under each pressure
# parameters after the 45 energies: [a0, a1, a2, a3 | ln N other lab | ln N third lab]
X0 = np.array([0.0, 0.0, 0.0, 0.0, np.log(2.0), np.log(2.0)])
PRIOR_SD = np.array([3.0, 3.0, 3.0, 3.0, 1.0, 1.0])
STEP = np.r_[np.full(N_E, 0.5), 0.05, 0.05, 0.05, 0.05, 0.02, 0.02]
SCALE = np.r_[np.full(N_E, V.PRIOR), 1.0, 1.0, 1.0, 1.0, 0.5, 0.5]


def inputs(h2, co, co2, h2o, t):
    return (np.log((co + EPS) / (co2 + EPS)) / 3.0, (np.log(h2 / (h2o + EPS)) - 5.0) / 3.0, (1000.0 / t - 2.0) / 0.1)


def zinc_share(a, h2, co, co2, h2o, t):
    x1, x2, x3 = inputs(h2, co, co2, h2o, t)
    return 0.05 + 0.90 / (1.0 + np.exp(-(a[0] + a[1] * x1 + a[2] * x2 + a[3] * x3)))


def local(a):
    """Zinc share from the local gas y = [h2, co, co2, meoh, h2o] (bar) and T (K), for the bed integration."""
    return lambda y, t: float(zinc_share(a, max(y[0], 1e-9), max(y[1], 0.0), max(y[2], 0.0), max(y[4], 0.0), t))


def our_rates(x, U):
    phi = zinc_share(x[N_E:N_E + 4], U.p_h2_bar.to_numpy(), U.p_co_bar.to_numpy(), U.p_co2_bar.to_numpy(), U.p_h2o_bar.to_numpy(),
                     U.t_k.to_numpy())
    return micro.predict(U, phi=phi, **V.split(x)).rate.to_numpy()


def beds(x, lab, idx, n_grid=None):
    """ln outlet methanol of runs idx; one site quantity (from x) or a grid."""
    R = P.data()["B" if lab == "b" else "C"]
    kw, fn = V.split(x), local(x[N_E:N_E + 4])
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
                return np.full_like(out, np.nan)                   # a virtual catalyst is given up as a whole
    return out


def subset(lab, mixed_only=False):
    d = P.data()
    if lab == "c":
        return d["ic"]
    return np.array([j for j in d["ib"] if not mixed_only or d["B"].zinc_class.iloc[j] == "mixed"])


def resid(x, labs):
    """labs: letters of 'abc'; 'm' in place of 'b' means the mixed feeds of the other laboratory only."""
    d, parts = P.data(), []
    if "a" in labs:
        U, test = d["U"], d["test"]
        raw = our_rates(x, U)
        ok = np.all(np.isfinite(raw)) and np.all(raw > 0)
        parts.append(((np.log(classic.calibrated(raw, U)) - np.log(U.rate_fresh.to_numpy()))[test] / V.NOISE_A) if ok else np.full(int(test.sum()), 30.0))
    for lab in ("b", "c"):
        if lab in labs or (lab == "b" and "m" in labs):
            idx = subset(lab, "m" in labs)
            r = (beds(x, lab, idx)[0] - np.log(d["B" if lab == "b" else "C"].meoh_out.to_numpy()[idx])) / V.NOISE_B
            parts.append(np.where(np.isfinite(r), np.clip(r, -30, 30), 30.0))
    parts.append(x[:N_E] / V.PRIOR)
    parts.append((x[N_E:] - X0) / PRIOR_SD)
    return np.concatenate(parts)


def _col(args):
    x, j, labs = args
    xx = x.copy(); xx[j] += STEP[j]
    return resid(xx, labs)


def columns(labs):
    cols = list(range(N_E + 4))
    if "b" in labs or "m" in labs: cols.append(N_E + 4)
    if "c" in labs: cols.append(N_E + 5)
    return cols


def jacobian(x, r0, labs, pool):
    cols = columns(labs)
    J = np.zeros((len(r0), len(x)))
    for j, rj in zip(cols, pool.map(_col, [(x, j, labs) for j in cols], chunksize=2)):
        J[:, j] = (rj - r0) / STEP[j]
    for j in set(range(len(x))) - set(cols):
        J[len(r0) - len(X0) + (j - N_E), j] = 1.0 / PRIOR_SD[j - N_E]
    return J


def fit(labs, out_dir, iters=10, workers=2, say=print):
    store = f"{out_dir}/phase9_fit_{labs}.npz"
    if os.path.exists(store):
        z = np.load(store); x, lam, it, hist = z["x"], float(z["lam"]), int(z["it"]), list(z["hist"])
    else:
        x, lam, it, hist = np.r_[np.zeros(N_E), X0], 1.0, 0, []
    with ProcessPoolExecutor(workers) as pool:
        r = resid(x, labs)
        if not hist:
            hist.append(float(r @ r))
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
            np.savez(store, x=x, lam=lam, it=it, hist=np.array(hist))
            say(f"fit on {labs}: iteration {it}, cost {hist[-1]:.1f} (start {hist[0]:.1f}), {time.time() - t0:.0f} s")
            if len(hist) > 2 and hist[-2] - hist[-1] < 0.005 * hist[-1]:
                break
        if not os.path.exists(f"{out_dir}/phase9_jac_{labs}.npy"):
            np.save(f"{out_dir}/phase9_jac_{labs}.npy", jacobian(x, r, labs, pool))
    return x, np.load(f"{out_dir}/phase9_jac_{labs}.npy")


def draws(x, J, n, seed=0):
    H = (J * SCALE).T @ (J * SCALE)
    cov = np.linalg.inv(H + 1e-9 * np.eye(len(x)))
    L = np.linalg.cholesky((cov + cov.T) / 2 + 1e-12 * np.eye(len(x)))
    return x + (np.random.default_rng(seed).normal(size=(n, len(x))) @ L.T) * SCALE


# ----------------------------------------------------------------------- the left-out laboratory
def _member(args):
    i, x, lab, parts = args
    f = f"{parts}/{i:03d}.npy"
    if not os.path.exists(f):
        R = P.data()["B" if lab == "b" else "C"]
        np.save(f + ".tmp.npy", beds(x, lab, np.arange(len(R)), V.N_GRID))
        os.replace(f + ".tmp.npy", f)
    return i


def learn1(L, y, shown, noise=V.NOISE_B):
    """Posterior over (virtual catalyst, site quantity) from the shown runs; median prediction for all runs."""
    ll = -0.5 * (((L[:, :, shown] - y[shown]) / noise) ** 2).sum(axis=2)
    w = np.exp(ll - ll.max()).ravel()
    w /= w.sum()
    out = np.empty(L.shape[2])
    for i in range(L.shape[2]):
        v = L[:, :, i].ravel()
        o = np.argsort(v)
        out[i] = v[o][np.searchsorted(np.cumsum(w[o]), 0.5)]
    return np.exp(out)


def held_out(lab, x, J, out_dir, n_draws=24, workers=2, reps=20, say=print):
    f = f"{out_dir}/phase9_{lab}_raw.csv"
    if not os.path.exists(f):
        parts = f"{out_dir}/phase9_{lab}_parts"
        os.makedirs(parts, exist_ok=True)
        members = np.vstack([x, draws(x, J, n_draws)])
        with ProcessPoolExecutor(workers) as ex:
            list(ex.map(_member, [(i, m, lab, parts) for i, m in enumerate(members)]))
        C = np.array([np.load(f"{parts}/{i:03d}.npy") for i in range(len(members))])
        keep = ~np.isnan(C).any(axis=(1, 2))
        assert keep[0], "the best fit must integrate"
        say(f"laboratory {lab}: {int(keep.sum())} virtual catalysts kept of {len(keep)}")
        C = C[keep]
        xi, xg = np.log(V.N_FINE), np.log(V.N_GRID)                # refine the site-quantity grid, linear in ln
        jj = np.clip(np.searchsorted(xg, xi) - 1, 0, len(xg) - 2)
        w = (xi - xg[jj]) / (xg[jj + 1] - xg[jj])
        L = C[:, jj, :] * (1 - w)[None, :, None] + C[:, jj + 1, :] * w[None, :, None]
        R = V.LABS[lab]()
        Z, ks = (V.features(R), (5, 10, 20, 50, 100, 200)) if lab == "b" else (V.features_c(R), (5, 10, 20, 50))
        y, rng, rows = np.log(R.meoh_out.to_numpy()), np.random.default_rng(0), []
        for k in ks:
            for rep in range(reps):
                shown = rng.choice(len(R), k, replace=False)        # the same draws as phases 7b, 7c and 8
                hidden = np.setdiff1d(np.arange(len(R)), shown)
                c = learn1(L, y, shown)
                g = c * np.exp(V._gp(Z[shown], y[shown] - np.log(c[shown]), True).predict(Z))
                for name, pred in (("virtual catalysts", c), ("virtual catalysts + GP", g)):
                    rows.append(dict(k=k, rep=rep, learner=name, all=float(np.mean(100 * np.abs(pred[hidden] / np.exp(y[hidden]) - 1)))))
        pd.DataFrame(rows).to_csv(f, index=False)
    return pd.read_csv(f)


def unseen_feed(x):
    """Z2: the runs without CO2 of the other laboratory, from a fit that saw no such gas."""
    B = P.data()["B"]
    idx = np.where((B.zinc_class == "no CO2").to_numpy())[0]
    pred = np.exp(beds(x, "b", idx)[0])
    e = 100 * (pred / B.meoh_out.to_numpy()[idx] - 1)
    return dict(runs=int(len(idx)), mean_abs=float(np.nanmean(np.abs(e))), median_abs=float(np.nanmedian(np.abs(e))),
                signed=float(np.nanmean(e)), failed=int(np.isnan(e).sum()))


def single_carbon(x):
    """Z3: the four single-carbon periods of our reactor, scaled by the reference point of their charge only."""
    U, S = P.data()["U"], V.single_carbon(P.TABLE)
    pred = our_rates(x, S) * V._scale(our_rates(x, U), U, 5)
    phi = zinc_share(x[N_E:N_E + 4], S.p_h2_bar.to_numpy(), S.p_co_bar.to_numpy(), S.p_co2_bar.to_numpy(), S.p_h2o_bar.to_numpy(), S.t_k.to_numpy())
    return pd.DataFrame(dict(feed=S.feed_type, measured=S.rate_fresh, predicted=pred, error=100 * (pred / S.rate_fresh - 1), zinc=phi))


def our_reactor(x):
    U = P.data()["U"]
    row, fp, cal = micro.score(U, our_rates(x, U), "zinc function, energies from the two other laboratories")
    return row, fp


def main(out_dir, workers=2, iters=10, n_draws=24, reps=20, say=print):
    res = {}
    x, J = fit("amc", out_dir, iters, workers, say)
    res["unseen_feed"], res["single_carbon"] = unseen_feed(x), single_carbon(x)
    say("unseen feed:", res["unseen_feed"])
    say(res["single_carbon"].round(2).to_string(index=False))
    for held, labs in (("c", "ab"), ("b", "ac"), ("a", "bc")):
        xh, Jh = fit(labs, out_dir, iters, workers, say)
        if held == "a":
            res["our_reactor"] = our_reactor(xh)
            say("our reactor from the two others:", res["our_reactor"][0])
        else:
            res["raw_" + held] = held_out(held, xh, Jh, out_dir, n_draws, workers, reps, say)
            say(f"laboratory {held} scored")
    return res


CASES = {"mixed feed, inlet": (18, 5, 0.5, 0.0, 503), "mixed feed, outlet": (17, 4.5, 0.5, 0.1, 503),
         "no CO2, inlet": (22, 6, 0.0, 0.0, 503), "CO2 only, inlet": (36, 0.0025, 11, 0.0, 503), "CO2 only, outlet": (33, 0.6, 9.5, 1.6, 503)}


def summary(out_dir):
    """Tables of phase 9 from the files in out_dir; phase 8 gives the reference with zinc constants."""
    out = {}
    for lab in ("b", "c"):
        new, old = pd.read_csv(f"{out_dir}/phase9_{lab}_raw.csv"), pd.read_csv(f"{out_dir}/phase8_{lab}_raw.csv")
        rows = {}
        for name in ("virtual catalysts", "virtual catalysts + GP"):
            a_, b_ = new[new.learner == name].groupby("k")["all"].mean(), old[old.learner == name].groupby("k")["all"].mean()
            ks = [k for k in a_.index if k in b_.index]
            rows[(name, "zinc constants (phase 8)")] = b_.loc[ks]
            rows[(name, "zinc function (phase 9)")] = a_.loc[ks]
        out[lab] = pd.DataFrame(rows).T
    fits = {l: np.load(f"{out_dir}/phase9_fit_{l}.npz") for l in ("amc", "ab", "ac", "bc")}
    out["unseen_feed"] = unseen_feed(fits["amc"]["x"])
    out["single_carbon"] = single_carbon(fits["amc"]["x"])
    out["single_carbon_all_fits"] = pd.DataFrame({l: single_carbon(z["x"]).error.to_numpy() for l, z in fits.items()},
                                                 index=single_carbon(fits["amc"]["x"]).feed.to_numpy())
    out["function"] = pd.DataFrame({l: z["x"][N_E:N_E + 4] for l, z in fits.items()}, index=["a0", "a1 (CO/CO2)", "a2 (H2/H2O)", "a3 (1/T)"])
    out["zinc_share"] = pd.DataFrame({l: {k: float(zinc_share(z["x"][N_E:N_E + 4], *v)) for k, v in CASES.items()} for l, z in fits.items()})
    cost = {l: float(z["hist"][-1]) for l, z in fits.items()}
    for l in ("ab", "ac", "bc"):
        f = f"{out_dir}/phase8_fit_{l}.npz"
        if os.path.exists(f):
            cost[l] = (float(np.load(f)["hist"][-1]), cost[l])
    out["cost"] = cost
    out["our_reactor"], out["fingerprint"] = our_reactor(fits["bc"]["x"])
    return out


if __name__ == "__main__":
    main(sys.argv[1])
    print("DONE", flush=True)
