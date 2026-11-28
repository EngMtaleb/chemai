"""Phase 5a: the method repaired before the blind test (learnt old model, expectations that can widen). Rules: PROGRAM.md, section 9."""
import os, sys, time, warnings
import numpy as np, pandas as pd
import fccsim as S, world as W, phase3 as P3

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
KS = (3, 5, 10, 20, 40)
GRID_LEVEL, GRID_SLOPE = (1.0, 2.0, 4.0), (1.0, 2.0, 4.0, 8.0)
PREFER = 0.7                                                         # sd of the log scale factor in its mild preference for 1
NF = 21                                                              # features of the quadratic basis
IS_LEVEL = np.tile(np.r_[True, np.zeros(NF - 1, bool)], 6)


def pretrain(out_dir, slopes=1.0, n=1500, seed0=100_000, points=200):
    path = os.path.join(out_dir, f"phase5_prior_s{slopes:g}_{n}.npz")
    if os.path.exists(path):
        z = np.load(path); return dict(mu=z["mu"], Sigma=z["Sigma"], tau=z["tau"], kind="quad")
    rng = np.random.default_rng(seed0 - 1)
    C = W.draw_conditions(rng, points); F, Y0 = P3.basis(W.scale(C)), W.settled(C)[0]
    pinv = np.linalg.pinv(F); Wc, left = [], []
    for i in range(n):
        R = W.settled(C, W.draw_catalyst(np.random.default_rng(seed0 + i), slopes=slopes))[0] - Y0
        w = pinv @ R; Wc.append(w.T.ravel()); left.append(R - F @ w)
    Wc = np.array(Wc)
    out = dict(mu=Wc.mean(0), Sigma=np.cov(Wc.T) + 1e-10 * np.eye(Wc.shape[1]), tau=np.sqrt((np.array(left) ** 2).mean((0, 1))))
    np.savez(path, **out); out["kind"] = "quad"
    return out


class OldModel:
    """The old catalyst as the unit's own data describe it: quadratic ridge per yield on noisy runs."""

    def __init__(self, C, Y, alphas=np.logspace(-4, 1, 11)):
        F = P3.basis(W.scale(C))[:, 1:]
        self.fm, self.ym = F.mean(0), Y.mean(0)
        Fc, Yc = F - self.fm, Y - self.ym
        n = len(C); best = (np.inf, None)
        for a in alphas:                                             # one strength for all yields, by leave-one-out
            G = np.linalg.solve(Fc.T @ Fc + a * np.eye(Fc.shape[1]), Fc.T)
            h = np.einsum("ij,ji->i", Fc, G) + 1.0 / n
            e = (((Yc - Fc @ (G @ Yc)) / (1 - h)[:, None]) ** 2).mean()
            if e < best[0]: best = (e, a)
        self.G = np.linalg.solve(Fc.T @ Fc + best[1] * np.eye(Fc.shape[1]), Fc.T)
        self.B = self.G @ Yc
        self.s2 = ((Yc - Fc @ self.B) ** 2).sum(0) / max(1, n - Fc.shape[1] - 1)
        self.n = n

    def __call__(self, C, with_var=False):
        f = P3.basis(W.scale(C))[:, 1:] - self.fm
        m = self.ym + f @ self.B
        if not with_var: return m
        lev = 1.0 / self.n + ((f @ self.G) ** 2).sum(1)
        return m, lev[:, None] * self.s2[None, :]


def update(prior, Cs, Rs, sd, old_var, scales=(1.0, 1.0)):
    """Gaussian update of the prior (its spread multiplied by the two scale factors) with residuals Rs of the shown runs.
    Returns mean, covariance and the log-likelihood of the shown runs."""
    A = P3._design(prior, Cs)
    d = np.where(IS_LEVEL, scales[0], scales[1])
    Sg = prior["Sigma"] * np.outer(d, d)
    N = (sd ** 2 + prior["tau"] ** 2 + old_var).T.ravel()
    M = A @ Sg @ A.T + np.diag(N)
    r = Rs.T.ravel() - A @ prior["mu"]
    L = np.linalg.cholesky(M); z = np.linalg.solve(L, r)
    ll = -0.5 * z @ z - np.log(np.diag(L)).sum()
    G = Sg @ A.T @ np.linalg.inv(M)
    return prior["mu"] + G @ r, Sg - G @ A @ Sg, ll


def fit(prior, Cs, Rs, sd, old_var, variant="two"):
    if variant == "fixed": return update(prior, Cs, Rs, sd, old_var)[:2] + ((1.0, 1.0),)
    grid = [(a, b) for a in GRID_LEVEL for b in GRID_SLOPE] if variant == "two" else [(a, a) for a in GRID_SLOPE]
    best = None
    for sc in grid:
        m, c, ll = update(prior, Cs, Rs, sd, old_var, sc)
        score = ll - 0.5 * (np.log(sc[0]) / PREFER) ** 2 - (0.5 * (np.log(sc[1]) / PREFER) ** 2 if variant == "two" else 0.0)
        if best is None or score > best[0]: best = (score, m, c, sc)
    return best[1], best[2], best[3]


def one_catalyst(args):
    seed, priors, ks, reps, protocol, slopes, pool, variants, n_old = args
    rng = np.random.default_rng(seed)
    cat = W.draw_catalyst(rng, slopes=slopes)
    C = W.draw_conditions(rng, pool)
    Yt = W.settled(C, cat)[0]; Yo = Yt + rng.normal(size=Yt.shape) * W.noise_sd(Yt)
    C0 = W.draw_conditions(rng, n_old); y0 = W.settled(C0)[0]
    old = OldModel(C0, y0 + rng.normal(size=y0.shape) * W.noise_sd(y0))
    X = W.scale(C); rows = []
    rows.append(dict(seed=seed, k=0, rep=0, method="learnt old model against the true old catalyst", error=np.abs(old(C) - W.settled(C)[0]).mean()))
    for k in ks:
        for rep in range(reps):
            sh = rng.choice(pool, k, replace=False)
            if protocol == "random": Cs, Ys, hi = C[sh], Yo[sh], np.setdiff1d(np.arange(pool), sh)
            else:
                Cs = P3.inner_runs(rng, k); yt = W.settled(Cs, cat)[0]
                Ys, hi = yt + rng.normal(size=yt.shape) * W.noise_sd(yt), np.arange(pool)
            o_s, v_s = old(Cs, True); o_h, v_h = old(C[hi], True)
            Rs, sd = Ys - o_s, W.noise_sd(o_s)
            from phase2 import linear
            Pm = {"simple rule: learnt old model + shift": (o_h + Rs.mean(0), None), "learnt old model + linear correction": (o_h + linear(W.scale(Cs), Rs, X[hi]), None)}
            for pname, prior in priors.items():
                for v in variants if pname == "x1" else ("fixed",):
                    m, cov, sc = fit(prior, Cs, Rs, sd, v_s, v)
                    A = P3._design(prior, C[hi]); n = len(hi)
                    p = o_h + (A @ m).reshape(6, n).T
                    var = np.einsum("ij,jk,ik->i", A, cov, A).reshape(6, n).T + prior["tau"] ** 2 + v_h
                    name = {"fixed": "P v1: fixed expectations", "one": "P: one scale", "two": "P v2: expectations can widen"}[v] if pname == "x1" else "reference: pre-trained in the matching world"
                    Pm[name] = (p, np.sqrt(var), sc)
            for name, t in Pm.items():
                e = np.abs(t[0] - Yt[hi])
                row = dict(seed=seed, k=k, rep=rep, method=name, error=e.mean(), gasoline=e[:, 2].mean())
                if t[1] is not None:
                    row.update(cover90=float((e <= 1.645 * t[1]).mean()), range90=float((1.645 * t[1]).mean()), scale_level=t[2][0], scale_slope=t[2][1])
                rows.append(row)
    return rows


def evaluate(out_dir, tag, priors, seed0, catalysts, protocol="random", slopes=1.0, ks=KS, reps=2, pool=60, variants=("fixed", "two"), workers=2, n_old=60):
    path = os.path.join(out_dir, f"phase5_{tag}.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    have = set(done.seed) if len(done) else set()
    todo = [(seed0 + i, priors, ks, reps, protocol, slopes, pool, variants, n_old) for i in range(catalysts) if seed0 + i not in have]
    if todo:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as p:
            for rows in p.imap_unordered(one_catalyst, todo):
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); done.to_csv(path, index=False)
    return done[done.seed.isin(range(seed0, seed0 + catalysts))]


def slope_spread(slopes, n=400, seed0=200_000):
    """Spread between catalysts of the change in gasoline's response to 20 degC (36 degF, 968-1004 degF around base), wt%."""
    a, b = W.BASE.copy(), W.BASE.copy(); a[0], b[0] = 952.0, 988.0
    Cc = np.array([a, b]); y0 = W.settled(Cc)[0]; d0 = y0[1] - y0[0]
    d = np.array([(lambda y: y[1] - y[0])(W.settled(Cc, W.draw_catalyst(np.random.default_rng(seed0 + i), slopes=slopes))[0]) - d0 for i in range(n)])
    return dict(zip(W.YIELDS, d.std(0)))


def table(D):
    T = D[D.k > 0].groupby(["method", "k", "seed"]).error.mean().groupby(["method", "k"]).mean().unstack("k")
    return T


def verdicts(D, ours="P v2: expectations can widen"):
    per = D[D.k > 0].groupby(["method", "k", "seed"]).error.mean().unstack("method")
    out = {}
    for ref in ("simple rule: learnt old model + shift", "learnt old model + linear correction"):
        d = per[ref] - per[ours]
        out[ref] = pd.DataFrame(dict(gain=100 * d.groupby("k").mean() / per[ref].groupby("k").mean(), se=100 * d.groupby("k").sem() / per[ref].groupby("k").mean()))
    cov = D[D.method == ours].groupby("k")[["cover90", "range90", "scale_level", "scale_slope"]].mean()
    return out, cov


WORLDS = (1.0, 3.0, 6.0)


def main(out_dir=os.path.join(HERE, "out"), test=False):
    os.makedirs(out_dir, exist_ok=True)
    n, npre = (4, 200) if test else (120, 1500)
    kw = dict(ks=(3, 10), reps=1) if test else {}
    res = dict(spread={s: slope_spread(s, n=50 if test else 400) for s in WORLDS}, tests={}, more_old={})
    pr1 = pretrain(out_dir, 1.0, n=npre)
    res["dev"] = {s: evaluate(out_dir, f"dev_s{s:g}", {"x1": pr1}, 8000, 4 if test else 60, slopes=s, variants=("fixed", "one", "two"), **kw) for s in ((1.0,) if test else (1.0, 6.0))}
    for s in ((1.0, 6.0) if test else WORLDS):
        pri = {"x1": pr1} if s == 1.0 else {"x1": pr1, "matched": pretrain(out_dir, s, n=npre)}
        for prot in ("random", "inner"):
            res["tests"][(s, prot)] = evaluate(out_dir, f"test_s{s:g}_{prot}", pri, 9000, n, protocol=prot, slopes=s, **kw)
        if s in (1.0, 6.0):
            res["more_old"][s] = evaluate(out_dir, f"test_s{s:g}_random_old200", {"x1": pr1}, 9000, n, slopes=s, n_old=200, **kw)
    res["figure"] = os.path.join(out_dir, "fig5_repaired_method.png")
    figure(res, res["figure"])
    return res


def figure(res, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    worlds = [s for s in (1.0, 6.0) if (s, "random") in res["tests"]]
    fig, ax = plt.subplots(1, len(worlds), figsize=(6.5 * len(worlds), 4.8), squeeze=False)
    col = {"simple rule: learnt old model + shift": ("#2a78d6", "simple rule: learnt old model + shift"), "learnt old model + linear correction": ("#1baf7a", "learnt old model + linear correction"),
           "P v2: expectations can widen": ("#eb6834", "ours (v2)"), "reference: pre-trained in the matching world": ("#eda100", "ours if pre-trained in the matching world")}
    for a, s in zip(ax[0], worlds):
        T = table(res["tests"][(s, "random")]); ks = list(T.columns)
        for m, (c, lab) in col.items():
            if m in T.index: a.plot(ks, T.loc[m], "-o", color=c, lw=2, ms=5, label=lab)
        a.set_xscale("log"); a.set_xticks(ks); a.set_xticklabels([str(k) for k in ks]); a.minorticks_off(); a.set_ylim(0, 0.32)
        a.set_xlabel("test runs shown of the new catalyst", fontsize=9); a.set_ylabel("mean error of the hidden runs, wt%", fontsize=9)
        a.set_title("Old model learnt from 60 runs; catalysts differ in their response to temperature " + ("as in phase 3" if s == 1.0 else f"{s:g} times more"), fontsize=9.5, loc="left")
        a.legend(fontsize=8, frameon=False, loc="lower left"); a.grid(alpha=0.25); a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=8, colors="#52514e")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
