"""Phase 2: baselines on the simulator. Task B (a new catalyst from a few test runs) and task A (coke on
regenerated catalyst between laboratory samples). Rules: PROGRAM.md, section 6."""
import os, sys, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import fccsim as S, world as W

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
KS = (3, 5, 10, 20, 40)
METHODS_B = ["old catalyst model", "mean of shown runs", "simple rule: old model + shift", "linear on conditions", "Gaussian process on conditions",
             "kinetic model, 4 knobs calibrated"]


# ------------------------------------------------------------------------------------------- task B
def linear(Xs, Ys, Xh):
    from sklearn.linear_model import RidgeCV
    m = RidgeCV(alphas=np.logspace(-3, 2, 11), alpha_per_target=True).fit(Xs, Ys)
    return m.predict(Xh)


def gp(Xs, Ys, Xh):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    out = np.zeros((len(Xh), Ys.shape[1]))
    for j in range(Ys.shape[1]):
        kern = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(np.ones(Xs.shape[1]), (0.1, 30.0)) + WhiteKernel(0.1, (1e-4, 1e1))
        out[:, j] = GaussianProcessRegressor(kern, normalize_y=True, n_restarts_optimizer=0).fit(Xs, Ys[:, j]).predict(Xh)
    return out


def calibrate(Cs, Ys, prior_sd=0.5):
    """Four knobs of the kinetic model fitted to the shown runs (weighted by the test-run noise, weak prior at the old catalyst)."""
    w = 1.0 / W.noise_sd(W.settled(Cs)[0])
    f = lambda th: np.r_[((W.settled(Cs, W.knobs(th))[0] - Ys) * w).ravel(), th / prior_sd]
    return least_squares(f, np.zeros(4), diff_step=1e-3, x_scale=0.2, max_nfev=60).x


def one_catalyst(args):
    seed, mismatch, ks, reps, pool = args
    rng = np.random.default_rng(seed)
    cat = W.draw_catalyst(rng, mismatch)
    C = W.draw_conditions(rng, pool)
    Yt = W.settled(C, cat)[0]
    Yo = Yt + rng.normal(size=Yt.shape) * W.noise_sd(Yt)
    Y0, X = W.settled(C)[0], W.scale(C)
    rows = []
    for k in ks:
        for rep in range(reps):
            sh = rng.choice(pool, k, replace=False); hi = np.setdiff1d(np.arange(pool), sh)
            P = {"old catalyst model": Y0[hi], "mean of shown runs": np.tile(Yo[sh].mean(0), (len(hi), 1)),
                 "simple rule: old model + shift": Y0[hi] + (Yo[sh] - Y0[sh]).mean(0), "linear on conditions": linear(X[sh], Yo[sh], X[hi]),
                 "Gaussian process on conditions": gp(X[sh], Yo[sh], X[hi]),
                 "kinetic model, 4 knobs calibrated": W.settled(C[hi], W.knobs(calibrate(C[sh], Yo[sh])))[0]}
            for m, p in P.items():
                e = np.abs(p - Yt[hi]).mean(0)
                rows.append(dict(seed=seed, mismatch=mismatch, k=k, rep=rep, method=m, error=e.mean(), **dict(zip(W.YIELDS, e))))
    rows.append(dict(seed=seed, mismatch=mismatch, k=0, rep=0, method="one test run (noise)", error=np.abs(Yo - Yt).mean(),
                     **dict(zip(W.YIELDS, np.abs(Yo - Yt).mean(0)))))
    return rows


def task_b(out_dir, catalysts=120, mismatch=1.0, ks=KS, reps=2, pool=60, seed0=1000, workers=2, budget=1e9):
    """Resumable: finished catalysts are kept in a CSV."""
    path = os.path.join(out_dir, f"phase2_b_m{mismatch:g}.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    have = set(done.seed) if len(done) else set()
    todo = [(seed0 + i, mismatch, ks, reps, pool) for i in range(catalysts) if seed0 + i not in have]
    t0 = time.time()
    if todo:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as p:
            for rows in p.imap_unordered(one_catalyst, todo):
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                done.to_csv(path, index=False)
                if time.time() - t0 > budget: p.terminate(); break
    return done[done.seed.isin([seed0 + i for i in range(catalysts)])]


def table_b(D):
    """Mean error (wt%) per method and number of shown runs, its standard error over catalysts, and the gain on the simple rule."""
    per = D[D.k > 0].groupby(["method", "k", "seed"]).error.mean().reset_index()
    T = per.groupby(["method", "k"]).error.mean().unstack("k")
    SE = per.groupby(["method", "k"]).error.sem().unstack("k")
    order = [m for m in METHODS_B + ["TabPFN on conditions"] if m in T.index]
    T, SE = T.loc[order], SE.loc[order]
    gain = 100 * (1 - T / T.loc["simple rule: old model + shift"])
    return T, SE, gain




# ------------------------------------------------------------------------------------------- task A
import history as Hy

HISTORIES = (1, 2, 3, 4, 5)


def _ridge():
    from sklearn.linear_model import RidgeCV
    return RidgeCV(alphas=np.logspace(-3, 3, 13))


def _gp():
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel, DotProduct
    k = ConstantKernel(0.1, (1e-4, 1e2)) * DotProduct(1.0, (1e-2, 1e2)) + ConstantKernel(0.1, (1e-4, 1e2)) * RBF(5.0, (0.5, 100.0)) + WhiteKernel(0.01, (1e-5, 1.0))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=1, random_state=0)


def _boost():
    from sklearn.ensemble import GradientBoostingRegressor
    return GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)


SENSORS = {"linear": _ridge, "Gaussian process": _gp, "gradient boosting": _boost}


def sensor(H, d_c, seed, train_days=30, extra=None, redraw=0, only=None):
    """Errors (wt% coke on regenerated catalyst) on every 5-minute point of the test days."""
    M, lab = Hy.measured(H, seed, redraw)
    X = M[Hy.SIGNALS].rolling(6, min_periods=1).mean().to_numpy()                # trailing 30-minute mean of the measured signals
    day, truth = H.day.to_numpy(), H.coke_regen.to_numpy()
    tr = day < train_days
    X = (X - X[tr].mean(0)) / X[tr].std(0)
    lt = lab[lab.day < train_days]
    te = np.flatnonzero(~tr)
    last = np.searchsorted(lab.day.to_numpy(), day[te], side="right") - 1       # the latest laboratory sample at each test time
    lab_row, lab_val = lab.row.to_numpy()[last], lab.value.to_numpy()[last]
    change = (day[te] >= d_c) & (day[te] < d_c + 4.0)
    P = {"simple rule: hold the last laboratory value": lab_val}
    makers = dict(SENSORS); makers.update(extra or {})
    if only is not None: makers = {k: v for k, v in makers.items() if k in only}
    for name, make in makers.items():
        m = make().fit(X[lt.row.to_numpy()], np.log(lt.value.to_numpy()))
        f_te, f_lab = m.predict(X[te]), m.predict(X[lab_row])
        if name == "linear": P["linear, fixed"] = np.exp(f_te)
        P[f"{name} + bias update"] = np.exp(f_te + np.log(lab_val) - f_lab)
    rows = [dict(history=seed, method=k, error=np.abs(p - truth[te]).mean(), error_change=np.abs(p - truth[te])[change].mean(),
                 error_other=np.abs(p - truth[te])[~change].mean()) for k, p in P.items()]
    return pd.DataFrame(rows), dict(day=day[te], truth=truth[te], lab_day=lab.day.to_numpy(), lab=lab.value.to_numpy(), d_c=d_c, **{k: v for k, v in P.items()})


def _history(args):
    seed, out_dir, days = args
    complete = False
    while not complete:
        _, _, complete = Hy.run(seed, out_dir, days=days)
    return seed


def task_a(out_dir, histories=HISTORIES, days=45, train_days=30, extra=None, workers=2):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(workers) as p:                 # the simulations, two at a time; each is resumable
        list(p.imap_unordered(_history, [(h, out_dir, days) for h in histories]))
    parts, traces = [], {}
    for seed in histories:
        complete = False
        while not complete:
            H, d_c, complete = Hy.run(seed, out_dir, days=days)
        T, tr = sensor(H, d_c, seed, train_days, extra)
        T["spread"] = H.coke_regen[H.day >= train_days].std(); T["mean_level"] = H.coke_regen[H.day >= train_days].mean()
        parts.append(T); traces[seed] = tr
    D = pd.concat(parts, ignore_index=True)
    D.to_csv(os.path.join(out_dir, "phase2_a.csv"), index=False)
    return D, traces


def redraws_a(out_dir, n=10, histories=HISTORIES, days=45, train_days=30):
    """The same histories with the measurement noise and the laboratory errors drawn again n times (is the verdict stable?)."""
    rows = []
    for seed in histories:
        H, d_c, _ = Hy.run(seed, out_dir, days=days)
        for r in range(1, n + 1):
            T, _ = sensor(H, d_c, seed, train_days, redraw=r, only=("linear", "Gaussian process"))
            T["redraw"] = r; rows.append(T)
    D = pd.concat(rows, ignore_index=True)
    D.to_csv(os.path.join(out_dir, "phase2_a_redraws.csv"), index=False)
    W_ = D.pivot_table(index=["redraw", "history"], columns="method", values="error")
    hold = W_["simple rule: hold the last laboratory value"]
    out = {}
    for m in W_.columns:
        if m.startswith("simple"): continue
        better = (W_[m] <= 0.7 * hold).groupby("redraw").sum()
        gain = 100 * (1 - W_[m].groupby("redraw").mean() / hold.groupby("redraw").mean())
        out[m] = dict(mean_gain=gain.mean(), min_gain=gain.min(), max_gain=gain.max(), redraws_with_4_of_5=int((better >= 4).sum()), redraws=n)
    return pd.DataFrame(out).T


def table_a(D):
    T = D.pivot(index="method", columns="history", values="error")
    base = T.loc["simple rule: hold the last laboratory value"]
    out = T.copy(); out["mean"] = T.mean(1)
    out["histories 30 % better"] = ((T <= 0.7 * base).sum(1)).astype(int)
    C = D.pivot(index="method", columns="history", values="error_change")
    out["change-over days, mean"] = C.mean(1)
    out["not worse in change-over"] = ((C <= C.loc["simple rule: hold the last laboratory value"]).sum(1)).astype(int)
    return out.sort_values("mean")


# ------------------------------------------------------------------------------------------- ready-made model (user's machine)
def tabpfn_factory():
    from tabpfn import TabPFNRegressor
    return TabPFNRegressor(device="auto", random_state=0)


def task_b_ready(out_dir, factory=tabpfn_factory, catalysts=30, ks=(5, 10, 20, 40), mismatch=1.0, pool=60, seed0=1000, name="TabPFN on conditions"):
    """A ready-made tabular model on the same catalysts and the same shown runs as task_b (first repetition). Resumable per catalyst."""
    path = os.path.join(out_dir, "phase2_b_ready.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    for i in range(catalysts):
        seed = seed0 + i
        if len(done) and seed in set(done.seed): continue
        rng = np.random.default_rng(seed)
        cat = W.draw_catalyst(rng, mismatch); C = W.draw_conditions(rng, pool)
        Yt = W.settled(C, cat)[0]; Yo = Yt + rng.normal(size=Yt.shape) * W.noise_sd(Yt); X = W.scale(C)
        rows = []
        for k in KS:
            for rep in range(2):                                     # the same draws as in one_catalyst
                sh = rng.choice(pool, k, replace=False); hi = np.setdiff1d(np.arange(pool), sh)
                if rep or k not in ks: continue
                p = np.column_stack([factory().fit(X[sh], Yo[sh, j]).predict(X[hi]) for j in range(6)])
                rows.append(dict(seed=seed, mismatch=mismatch, k=k, rep=0, method=name, error=np.abs(p - Yt[hi]).mean()))
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); done.to_csv(path, index=False)
    B = pd.read_csv(os.path.join(out_dir, f"phase2_b_m{mismatch:g}.csv"))
    B = B[(B.rep == 0) & B.seed.isin(done.seed) & B.k.isin(ks)]
    return pd.concat([B[["seed", "k", "method", "error"]], done[["seed", "k", "method", "error"]]]).groupby(["method", "k"]).error.mean().unstack("k")


def task_a_ready(out_dir, factory=tabpfn_factory, name="TabPFN", **kw):
    D, _ = task_a(out_dir, extra={name: factory}, **kw)
    return table_a(D)


# ------------------------------------------------------------------------------------------- figure and main
def figure(TB, trace, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"simple rule: old model + shift": "#2a78d6", "linear on conditions": "#eb6834", "Gaussian process on conditions": "#1baf7a",
           "kinetic model, 4 knobs calibrated": "#eda100", "mean of shown runs": "#e87ba4"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1, 1.35]))
    a = ax[0]
    for m, c in col.items():
        if m in TB.index: a.plot(TB.columns, TB.loc[m], "-o", color=c, lw=2, ms=5, label=m)
    a.axhline(0.295, color="#52514e", lw=1, ls="--"); a.text(40, 0.31, "error of one test run", ha="right", fontsize=8, color="#52514e")
    a.set_xscale("log"); a.set_xticks(list(TB.columns)); a.set_xticklabels([str(k) for k in TB.columns]); a.minorticks_off()
    a.set_xlabel("test runs shown of the new catalyst", fontsize=9); a.set_ylabel("mean error of the hidden runs, wt%", fontsize=9)
    a.set_title("Task B: a new catalyst from a few test runs (120 simulated catalysts)", fontsize=10, loc="left")
    a.set_ylim(0, 0.95); a.legend(fontsize=8, frameon=False, loc="upper right")
    b = ax[1]
    b.plot(trace["day"], trace["truth"], color="#0b0b0b", lw=1.6, label="true value")
    b.step(trace["day"], trace["simple rule: hold the last laboratory value"], where="post", color="#2a78d6", lw=1.4, label="simple rule: hold the last laboratory value")
    b.plot(trace["day"], trace["Gaussian process + bias update"], color="#eb6834", lw=1.0, label="sensor: Gaussian process + bias update")
    keep = trace["lab_day"] >= trace["day"][0] - 1
    b.plot(trace["lab_day"][keep], trace["lab"][keep], "o", color="#2a78d6", ms=5, mec="white", label="daily laboratory sample")
    b.axvline(trace["d_c"], color="#52514e", lw=1, ls=":"); b.text(trace["d_c"] + 0.1, b.get_ylim()[1], " new catalyst starts", va="top", fontsize=8, color="#52514e")
    b.set_xlabel("day", fontsize=9); b.set_ylabel("coke on regenerated catalyst, wt%", fontsize=9)
    b.set_title("Task A: coke on regenerated catalyst between laboratory samples (one history)", fontsize=10, loc="left")
    b.legend(fontsize=8, frameon=False, loc="upper left")
    for a in ax:
        a.grid(alpha=0.25); a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=8, colors="#52514e")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(out_dir=os.path.join(HERE, "out"), test=False):
    os.makedirs(out_dir, exist_ok=True)
    kw = dict(catalysts=6, ks=(3, 10), reps=1) if test else {}
    res = {"check": pd.DataFrame(W.check_direct(n=3 if test else 20))}
    res["b"] = {m: table_b(task_b(out_dir, mismatch=m, **({**kw} if test else {"catalysts": 120 if m == 1.0 else 60}))) for m in ((1.0,) if test else (1.0, 0.5, 2.0))}
    D1 = pd.read_csv(os.path.join(out_dir, "phase2_b_m1.csv"))
    res["noise"] = float(D1[D1.k == 0].error.mean())
    D, traces = task_a(out_dir, histories=(1,) if test else HISTORIES, days=8 if test else 45, train_days=5 if test else 30)
    res["a"], res["a_levels"] = table_a(D), D.groupby("history")[["spread", "mean_level"]].first()
    if not test:
        res["a_redraws"] = redraws_a(out_dir)
    res["figure"] = os.path.join(out_dir, "fig2_baselines.png")
    figure(res["b"][1.0][0], traces[3 if 3 in traces else list(traces)[0]], res["figure"])
    return res
