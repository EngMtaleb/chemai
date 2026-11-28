"""Phase 3: our method on the simulator, task B. Rules: PROGRAM.md, section 7."""
import os, sys, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import fccsim as S, world as W, phase2 as P2

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
KS = (3, 5, 10, 20, 40)
INNER = (0.3, 0.7)                                                   # central 40 % of every variable (scaled window)


# ------------------------------------------------------------------------------------------- P: the pre-trained learner
def basis(X, kind="quad"):
    """Features of the scaled conditions (centred at the middle of the window)."""
    Z = np.atleast_2d(X) - 0.5
    cols = [np.ones(len(Z))] + [Z[:, i] for i in range(Z.shape[1])]
    if kind == "quad":
        cols += [Z[:, i] * Z[:, j] for i in range(Z.shape[1]) for j in range(i, Z.shape[1])]
    return np.column_stack(cols)


def pretrain(out_dir, n=1500, seed0=100_000, points=200, kind="quad", mismatch=1.0):
    """What simulated catalysts teach in advance: mean and joint spread of the numbers that describe how a catalyst differs
    from the old one (level and slopes of the six yields), and how much of the difference those numbers leave out."""
    path = os.path.join(out_dir, f"phase3_prior_{kind}_{n}.npz")
    if os.path.exists(path):
        z = np.load(path); return dict(mu=z["mu"], Sigma=z["Sigma"], tau=z["tau"], kind=kind)
    rng = np.random.default_rng(seed0 - 1)
    C = W.draw_conditions(rng, points)
    F, Y0 = basis(W.scale(C), kind), W.settled(C)[0]
    pinv = np.linalg.pinv(F)
    Wc, left = [], []
    for i in range(n):
        R = W.settled(C, W.draw_catalyst(np.random.default_rng(seed0 + i), mismatch))[0] - Y0
        w = pinv @ R                                                 # (features, 6)
        Wc.append(w.T.ravel()); left.append(R - F @ w)               # stacked yield by yield
    Wc = np.array(Wc)
    mu, Sigma = Wc.mean(0), np.cov(Wc.T) + 1e-10 * np.eye(Wc.shape[1])
    tau = np.sqrt((np.array(left) ** 2).mean((0, 1)))                # per yield: what the basis cannot follow, wt%
    np.savez(path, mu=mu, Sigma=Sigma, tau=tau)
    return dict(mu=mu, Sigma=Sigma, tau=tau, kind=kind)


def _design(prior, Cs):
    F = basis(W.scale(Cs), prior["kind"])
    return np.kron(np.eye(6), F)                                     # rows: yield by yield, runs inside


def posterior(prior, Cs, Ys=None):
    """Closed-form update of the prior with the shown runs. Returns the mean (None if Ys is None) and covariance of the numbers."""
    A = _design(prior, Cs)
    sd = W.noise_sd(W.settled(Cs)[0])
    N = (sd ** 2 + prior["tau"] ** 2).T.ravel()
    S_ = prior["Sigma"]
    G = S_ @ A.T @ np.linalg.inv(A @ S_ @ A.T + np.diag(N))
    cov = S_ - G @ A @ S_
    if Ys is None: return None, cov
    r = (Ys - W.settled(Cs)[0]).T.ravel()
    return prior["mu"] + G @ (r - A @ prior["mu"]), cov


def predict(prior, mean, cov, Ch):
    """Yields and their standard deviation (of the true yield, not of a noisy run) at the conditions Ch."""
    A = _design(prior, Ch)
    n = len(Ch)
    m = W.settled(Ch)[0] + (A @ mean).reshape(6, n).T
    v = np.einsum("ij,jk,ik->i", A, cov, A).reshape(6, n).T + prior["tau"] ** 2
    return m, np.sqrt(v)


def plan_runs(prior, C_pool, k):
    """Which k runs of the pool to make: one after another, the run that most reduces the average range over the pool.
    The choice does not depend on measured values, so it is a test plan fixed in advance."""
    A_all = _design(prior, C_pool)
    chosen, cov = [], prior["Sigma"].copy()
    sd = W.noise_sd(W.settled(C_pool)[0])
    for _ in range(k):
        best, best_v = None, np.inf
        for i in range(len(C_pool)):
            if i in chosen: continue
            A = _design(prior, C_pool[i:i + 1])
            N = np.diag((sd[i] ** 2 + prior["tau"] ** 2))
            c2 = cov - cov @ A.T @ np.linalg.inv(A @ cov @ A.T + N) @ A @ cov
            v = np.einsum("ij,jk,ik->", A_all, c2, A_all)
            if v < best_v: best, best_v, best_c = i, v, c2
        chosen.append(best); cov = best_c
    return np.array(chosen)


# ------------------------------------------------------------------------------------------- K: kinetic model, all constants tied by a prior
PRIOR_SD = np.r_[[W.SD["activity"], W.SD["coke"], W.SD["gas"], W.SD["decay"], W.SD["gamma"]], np.full(50, W.SD["reaction"]), np.full(50, W.SD["energy"])]


def _cat(theta):
    return S.Catalyst(activity=np.exp(theta[0]), coke=np.exp(theta[1]), gas=np.exp(theta[2]), decay_beta=470.259556216469 * np.exp(theta[3]),
                      decay_gamma=0.652185139926354 + theta[4], k_scale=np.exp(theta[5:55]), e_shift=theta[55:105])


def kinetic(Cs, Ys, Ch):
    w = 1.0 / W.noise_sd(W.settled(Cs)[0])
    f = lambda z: np.r_[((W.settled(Cs, _cat(z * PRIOR_SD))[0] - Ys) * w).ravel(), z]
    z = least_squares(f, np.zeros(105), diff_step=1e-3, max_nfev=25).x
    return W.settled(Ch, _cat(z * PRIOR_SD))[0]


# ------------------------------------------------------------------------------------------- evaluation
def inner_runs(rng, k):
    lo = np.array([v[0] for v in W.WINDOW.values()]); hi = np.array([v[1] for v in W.WINDOW.values()])
    return lo + (hi - lo) * (INNER[0] + (INNER[1] - INNER[0]) * rng.random((k, 5)))


def one_catalyst(args):
    seed, prior, ks, reps, methods, protocol, world, pool = args
    rng = np.random.default_rng(seed)
    cat = W.draw_catalyst(rng, **world)
    C = W.draw_conditions(rng, pool)
    Yt = W.settled(C, cat)[0]
    Yo = Yt + rng.normal(size=Yt.shape) * W.noise_sd(Yt)
    Y0, X = W.settled(C)[0], W.scale(C)
    rows = []
    for k in ks:
        for rep in range(reps):
            sh = rng.choice(pool, k, replace=False)                  # same draws as phase 2 for the random protocol
            if protocol == "random":
                Cs, Ys, hi = C[sh], Yo[sh], np.setdiff1d(np.arange(pool), sh)
            elif protocol == "inner":
                Cs = inner_runs(rng, k); yt = W.settled(Cs, cat)[0]
                Ys, hi = yt + rng.normal(size=yt.shape) * W.noise_sd(yt), np.arange(pool)
            else:                                                    # "planned": the method's own test plan, from the same pool
                if rep: continue
                sh = plan_runs(prior, C, k)
                Cs, Ys, hi = C[sh], Yo[sh], np.setdiff1d(np.arange(pool), sh)
            Y0s, Xs = W.settled(Cs)[0], W.scale(Cs)
            Pm = {}
            if "simple" in methods: Pm["simple rule: old model + shift"] = Y0[hi] + (Ys - Y0s).mean(0)
            if "linear" in methods: Pm["linear on conditions"] = P2.linear(Xs, Ys, X[hi])
            if "old+linear" in methods: Pm["old model + linear correction"] = Y0[hi] + P2.linear(Xs, Ys - Y0s, X[hi])
            sdP = None
            if "P" in methods or "E" in methods:
                m, cov = posterior(prior, Cs, Ys)
                pP, sdP = predict(prior, m, cov, C[hi])
                if "P" in methods: Pm["P: pre-trained learner"] = pP
            if "K" in methods or "E" in methods:
                pK = kinetic(Cs, Ys, C[hi])
                if "K" in methods: Pm["K: kinetic model, tied constants"] = pK
            if "E" in methods: Pm["E: average of P and K"] = 0.5 * (pP + pK)
            for name, p in Pm.items():
                e = np.abs(p - Yt[hi]).mean(0)
                row = dict(seed=seed, k=k, rep=rep, method=name, error=e.mean(), **dict(zip(W.YIELDS, e)))
                if name.startswith("P") and sdP is not None:
                    row["cover90"] = float((np.abs(p - Yt[hi]) <= 1.645 * sdP).mean())
                    row["range90"] = float((1.645 * sdP).mean())
                rows.append(row)
    return rows


def evaluate(out_dir, tag, prior, seed0, catalysts, methods, protocol="random", ks=KS, reps=2, world=None, pool=60, workers=2, budget=1e9):
    """Resumable per catalyst."""
    path = os.path.join(out_dir, f"phase3_{tag}.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    have = set(done.seed) if len(done) else set()
    todo = [(seed0 + i, prior, ks, reps, methods, protocol, world or {}, pool) for i in range(catalysts) if seed0 + i not in have]
    t0 = time.time()
    if todo:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as p:
            for rows in p.imap_unordered(one_catalyst, todo):
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); done.to_csv(path, index=False)
                if time.time() - t0 > budget: p.terminate(); break
    return done[done.seed.isin(range(seed0, seed0 + catalysts))]


def table(D, ref="simple rule: old model + shift"):
    per = D.groupby(["method", "k", "seed"]).error.mean().reset_index()
    T = per.groupby(["method", "k"]).error.mean().unstack("k")
    SE = per.groupby(["method", "k"]).error.sem().unstack("k")
    return T, SE, (100 * (1 - T / T.loc[ref]) if ref in T.index else None)


def paired_gain(D, method, ref="simple rule: old model + shift"):
    """Gain of `method` on `ref` per k: mean, and its standard error over catalysts (paired)."""
    per = D.groupby(["method", "k", "seed"]).error.mean().unstack("method")
    d = (per[ref] - per[method])
    g = 100 * d.groupby("k").mean() / per[ref].groupby("k").mean()
    se = 100 * d.groupby("k").sem() / per[ref].groupby("k").mean()
    wins = 100 * (d > 0).groupby("k").mean()
    return pd.DataFrame(dict(gain=g, se=se, catalysts_better=wins))


# ------------------------------------------------------------------------------------------- summaries, ready-made model, figure, main
def planned_table(out_dir):
    Pl = pd.read_csv(os.path.join(out_dir, "phase3_test_planned.csv")); R = pd.read_csv(os.path.join(out_dir, "phase3_test_random.csv"))
    R = R[R.seed.isin(Pl.seed)]
    ks = sorted(Pl.k.unique())
    a = R[R.method.str.startswith("P")].groupby(["k", "seed"]).error.mean().unstack("k")[ks]
    b = Pl[Pl.method.str.startswith("P")].groupby(["k", "seed"]).error.mean().unstack("k")[ks]
    d = a - b
    return pd.DataFrame({"random runs": a.mean(), "planned runs": b.mean(), "gain %": 100 * d.mean() / a.mean(), "se %": 100 * d.sem() / a.mean(),
                         "catalysts better %": 100 * (d > 0).mean()}).T


def ready_residual(out_dir, factory=P2.tabpfn_factory, catalysts=30, ks=(5, 10), seed0=5000, pool=60, name="TabPFN on the difference from the old model"):
    """A ready-made tabular model on the difference from the old model, same test catalysts and shown runs (first repetition)."""
    path = os.path.join(out_dir, "phase3_ready.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    for i in range(catalysts):
        seed = seed0 + i
        if len(done) and seed in set(done.seed): continue
        rng = np.random.default_rng(seed)
        cat = W.draw_catalyst(rng); C = W.draw_conditions(rng, pool)
        Yt = W.settled(C, cat)[0]; Yo = Yt + rng.normal(size=Yt.shape) * W.noise_sd(Yt); Y0, X = W.settled(C)[0], W.scale(C)
        rows = []
        for k in KS:
            for rep in range(2):
                sh = rng.choice(pool, k, replace=False); hi = np.setdiff1d(np.arange(pool), sh)
                if rep or k not in ks: continue
                p = Y0[hi] + np.column_stack([factory().fit(X[sh], Yo[sh, j] - Y0[sh, j]).predict(X[hi]) for j in range(6)])
                rows.append(dict(seed=seed, k=k, rep=0, method=name, error=np.abs(p - Yt[hi]).mean()))
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); done.to_csv(path, index=False)
    R = pd.read_csv(os.path.join(out_dir, "phase3_test_random.csv"))
    R = R[(R.rep == 0) & R.seed.isin(done.seed) & R.k.isin(ks)]
    return pd.concat([R[["seed", "k", "method", "error"]], done[["seed", "k", "method", "error"]]]).groupby(["method", "k"]).error.mean().unstack("k")


def example(prior, seed=5003, k=5, pool=60):
    """One test catalyst: true and predicted gasoline and coke with the 90 % range, for the figure."""
    rng = np.random.default_rng(seed)
    cat = W.draw_catalyst(rng); C = W.draw_conditions(rng, pool)
    Yt = W.settled(C, cat)[0]; Yo = Yt + rng.normal(size=Yt.shape) * W.noise_sd(Yt); Y0 = W.settled(C)[0]
    sh = rng.choice(pool, k, replace=False); hi = np.setdiff1d(np.arange(pool), sh)
    m, cov = posterior(prior, C[sh], Yo[sh]); p, sd = predict(prior, m, cov, C[hi])
    return dict(true=Yt[hi], ours=p, sd=sd, simple=Y0[hi] + (Yo[sh] - Y0[sh]).mean(0))


def figure(T_random, T_inner, ex, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    a = ax[0]; ks = list(T_random.columns)
    a.plot(ks, T_random.loc["simple rule: old model + shift"], "-o", color="#2a78d6", lw=2, ms=5, label="simple rule: old model + shift")
    a.plot(ks, T_random.loc["P: pre-trained learner"], "-o", color="#eb6834", lw=2, ms=5, label="ours: pre-trained learner")
    if T_inner is not None:
        a.plot(list(T_inner.columns), T_inner.loc["P: pre-trained learner"], "--o", color="#eb6834", lw=1.4, ms=4, mfc="white", label="ours, runs only from the middle of the window")
    a.axhline(0.295, color="#52514e", lw=1, ls="--"); a.text(ks[-1], 0.302, "error of one test run", ha="right", fontsize=8, color="#52514e")
    a.set_xscale("log"); a.set_xticks(ks); a.set_xticklabels([str(k) for k in ks]); a.minorticks_off(); a.set_ylim(0, 0.33)
    a.set_xlabel("test runs shown of the new catalyst", fontsize=9); a.set_ylabel("mean error of the hidden runs, wt%", fontsize=9)
    a.set_title("A new catalyst from a few test runs (fresh simulated catalysts)", fontsize=10, loc="left"); a.legend(fontsize=8, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.88))
    b = ax[1]; j = 2
    o = np.argsort(ex["true"][:, j]); x = np.arange(len(o))
    b.errorbar(x, ex["ours"][o, j], yerr=1.645 * ex["sd"][o, j], fmt="o", color="#eb6834", ms=3.5, lw=1, capsize=0, label="ours with its 90 % range")
    b.plot(x, ex["simple"][o, j], "s", color="#2a78d6", ms=3.5, label="simple rule")
    b.plot(x, ex["true"][o, j], "-", color="#0b0b0b", lw=1.6, label="true gasoline yield")
    b.set_xlabel("hidden runs of one new catalyst, sorted by true yield", fontsize=9); b.set_ylabel("gasoline, wt% of feed", fontsize=9)
    b.set_title("One catalyst after 5 test runs: prediction and range", fontsize=10, loc="left"); b.legend(fontsize=8, frameon=False, loc="upper left")
    for a in ax:
        a.grid(alpha=0.25); a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=8, colors="#52514e")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(out_dir=os.path.join(HERE, "out"), test=False):
    os.makedirs(out_dir, exist_ok=True)
    n = 4 if test else 120
    pr = pretrain(out_dir, n=200 if test else 1500)
    ev = np.linalg.eigvalsh(pr["Sigma"])[::-1]
    res = dict(directions=(np.cumsum(ev) / ev.sum())[:6], left_out=pr["tau"])
    kw = dict(ks=(3, 10), reps=1) if test else {}
    res["dev"] = evaluate(out_dir, "dev_quad", pr, 3000, 4 if test else 60, ("simple", "old+linear", "P", "K", "E"), **kw)
    R = evaluate(out_dir, "test_random", pr, 5000, n, ("simple", "linear", "old+linear", "P", "K", "E"), **kw)
    I = evaluate(out_dir, "test_inner", pr, 5000, n, ("simple", "linear", "P", "K"), protocol="inner", **kw)
    evaluate(out_dir, "test_planned", pr, 5000, n, ("simple", "P"), protocol="planned", ks=(3,) if test else (3, 5, 10, 20))
    res["random"], res["inner"] = R, I
    res["planned"] = planned_table(out_dir)
    res["worlds"] = {} if test else {tag: evaluate(out_dir, "test_world_" + tag, pr, 6000, 60, ("simple", "P", "K"), ks=(5, 10, 40), world=w)
                                     for tag, w in (("half", dict(mismatch=0.5)), ("double", dict(mismatch=2.0)), ("wide", dict(widen=2.0)))}
    res["figure"] = os.path.join(out_dir, "fig3_our_method.png")
    figure(table(R)[0], table(I)[0], example(pr, k=3 if test else 5), res["figure"])
    return res
