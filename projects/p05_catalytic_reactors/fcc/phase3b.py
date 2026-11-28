"""Phase 3b: the coke sensor - physics as features, retraining, pre-training on simulated units. Rules: PROGRAM.md, section 12."""
import os, sys, time, warnings, pickle
import numpy as np, pandas as pd
import history as Hy

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
PRE_UNITS = tuple(range(101, 109))
DEV, TEST = (1, 2, 3, 4, 5), (21, 22, 23, 24, 25)
HOLD = "simple rule: hold the last laboratory value"
FROZEN = "1+2: physics features, Gaussian process, retrained"
CFG = dict(days=45, train_days=30, pre_days=20, pre_window=(5.0, 12.0))


def physical(M):
    """Five physically shaped quantities from the measured signals (already averaged over 30 minutes)."""
    dT = np.maximum(M["Tcyc"] - M["Treg"], 0.3)
    o2 = np.maximum(M["O2_pct"] / 100.0, 0.0) + dT / 32700.0        # oxygen leaving the bed: what reaches the stack + what burnt CO above the bed
    return np.c_[np.log(np.log(0.21 / o2)), np.log(np.maximum(M["CO_ppm"], 1.0)), 1000.0 / (M["Treg"] + 459.6), np.log(M["Fair_lb"]), np.log(M["F3"])]


def smooth(M):
    return M[Hy.SIGNALS].rolling(6, min_periods=1).mean()


def pretrain(out_dir, units=PRE_UNITS, redraws=2):
    """The map from the five quantities to ln(coke), learnt on other simulated units where the truth is known every 5 minutes."""
    path = os.path.join(out_dir, "phase3b_pretrained.pkl")
    if os.path.exists(path): return pickle.load(open(path, "rb"))
    from sklearn.ensemble import HistGradientBoostingRegressor
    X, y = [], []
    for u in units:
        complete = False
        while not complete:
            H, _, complete = Hy.run(u, out_dir, days=CFG["pre_days"], unit=True, change_window=CFG["pre_window"], more_coke=(0.06, 0.25))
        for r in range(redraws):
            M, _ = Hy.measured(H, u, r)
            X.append(physical(smooth(M))); y.append(np.log(H.coke_regen.to_numpy()))
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(np.vstack(X), np.concatenate(y))
    pickle.dump(m, open(path, "wb"))
    return m


def _ridge(X, y):
    from sklearn.linear_model import RidgeCV
    return RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X, y)


def _gp(X, y, dims):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel, DotProduct
    k = ConstantKernel(0.1, (1e-4, 1e2)) * DotProduct(1.0, (1e-2, 1e2)) + ConstantKernel(0.1, (1e-4, 1e2)) * RBF(3.0, (0.5, 100.0)) + WhiteKernel(0.01, (1e-5, 1.0))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=0, random_state=0).fit(X, y)


def evaluate(H, d_c, seed, redraw, pre, train_days=None, which=None):
    """All candidates on one history and one draw of the noise. Returns one row per candidate."""
    train_days = CFG["train_days"] if train_days is None else train_days
    M, lab = Hy.measured(H, seed, redraw)
    Ms = smooth(M)
    day, truth = H.day.to_numpy(), H.coke_regen.to_numpy()
    tr = day < train_days
    raw = Ms.to_numpy(); raw = (raw - raw[tr].mean(0)) / raw[tr].std(0)
    G = physical(Ms); Gs = (G - G[tr].mean(0)) / G[tr].std(0)
    te = np.flatnonzero(~tr)
    lab_day, lab_row, lab_ln = lab.day.to_numpy(), lab.row.to_numpy(), np.log(lab.value.to_numpy())
    last = np.searchsorted(lab_day, day[te], side="right") - 1
    n0 = int((lab_day < train_days).sum())
    f0 = pre.predict(G) if pre is not None else None
    P = {HOLD: lab_ln[last]}

    def fixed(fit, X):
        m = fit(X[lab_row[:n0]], lab_ln[:n0]); f = m.predict(X)
        return f[te] + lab_ln[last] - f[lab_row[last]]

    def retrained(fit, X, base=None, bias=True):
        out = np.zeros(len(te))
        for j in np.unique(last):                                    # the model that exists after laboratory sample j
            rows = te[last == j]
            yj = lab_ln[:j + 1] - (base[lab_row[:j + 1]] if base is not None else 0.0)
            m = fit(X[lab_row[:j + 1]], yj); f = m.predict(X)
            p = f[rows] + (base[rows] if base is not None else 0.0)
            if bias: p = p + lab_ln[j] - f[lab_row[j]] - (base[lab_row[j]] if base is not None else 0.0)
            out[last == j] = p
        return out

    want = lambda n: which is None or n in which
    if want("phase 2 sensor: Gaussian process on 23 signals + bias update"): P["phase 2 sensor: Gaussian process on 23 signals + bias update"] = fixed(lambda X, y: _gp(X, y, 23), raw)
    if want("1: physics features, linear + bias update"): P["1: physics features, linear + bias update"] = fixed(_ridge, Gs)
    if want("1+2: physics features, linear, retrained"): P["1+2: physics features, linear, retrained"] = retrained(_ridge, Gs)
    if want("1+2: physics features, Gaussian process, retrained"): P["1+2: physics features, Gaussian process, retrained"] = retrained(lambda X, y: _gp(X, y, 5), Gs)
    if want("2: 23 signals, Gaussian process, retrained"): P["2: 23 signals, Gaussian process, retrained"] = retrained(lambda X, y: _gp(X, y, 23), raw)
    if pre is not None:
        if want("3: pre-trained, no laboratory sample used"): P["3: pre-trained, no laboratory sample used"] = f0[te]
        if want("3: pre-trained + bias update"): P["3: pre-trained + bias update"] = f0[te] + lab_ln[last] - f0[lab_row[last]]
        if want("3: pre-trained + bias averaged over 3 samples"):
            res = lab_ln - f0[lab_row]
            b = np.array([np.average(res[max(0, j - 2):j + 1][::-1], weights=[0.5, 0.3, 0.2][:min(3, j + 1)]) for j in range(len(res))])
            P["3: pre-trained + bias averaged over 3 samples"] = f0[te] + b[last]
        if want("1+2+3: pre-trained + correction learnt from the samples, retrained"):
            P["1+2+3: pre-trained + correction learnt from the samples, retrained"] = retrained(_ridge, Gs, base=f0)
    change = (day[te] >= d_c) & (day[te] < d_c + 4.0)
    rows = []
    for name, p in P.items():
        e = np.abs(np.exp(p) - truth[te])
        rows.append(dict(history=seed, redraw=redraw, method=name, error=e.mean(), error_change=e[change].mean() if change.any() else np.nan))
    return rows, dict(day=day[te], truth=truth[te], lab_day=lab_day, lab=np.exp(lab_ln), d_c=d_c, **{k: np.exp(v) for k, v in P.items()})


def _job(args):
    seed, redraw, out_dir, unit, which = args
    H, d_c, _ = Hy.run(seed, out_dir, days=CFG["days"], unit=unit, budget=0)
    pre = pickle.load(open(os.path.join(out_dir, "phase3b_pretrained.pkl"), "rb"))
    return evaluate(H, d_c, seed, redraw, pre, which=which)[0]


def run_set(out_dir, tag, histories, unit, redraws=10, which=None, workers=2, budget=1e9):
    path = os.path.join(out_dir, f"phase3b_{tag}.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    have = set(zip(done.history, done.redraw)) if len(done) else set()
    todo = [(h, r, out_dir, unit, which) for h in histories for r in range(1, redraws + 1) if (h, r) not in have]
    if not todo: return done
    for h in histories:                                              # make sure the simulations exist
        complete = False
        while not complete:
            _, _, complete = Hy.run(h, out_dir, days=CFG["days"], unit=unit)
    pretrain(out_dir)
    t0 = time.time()
    for job in todo:                                                 # one after another: the boosted model does not survive a fork
        done = pd.concat([done, pd.DataFrame(_job(job))], ignore_index=True); done.to_csv(path, index=False)
        if time.time() - t0 > budget: break
    return done


def summary(D):
    """Per method: mean error, mean gain on the simple rule and its range over the redraws, and the two conditions."""
    Wd = D.pivot_table(index=["redraw", "history"], columns="method", values="error")
    Wc = D.pivot_table(index=["redraw", "history"], columns="method", values="error_change", dropna=False).reindex(columns=Wd.columns)   # all empty when a short history has no change-over
    rows = {}
    for m in Wd.columns:
        gain = 100 * (1 - Wd[m].groupby("redraw").mean() / Wd[HOLD].groupby("redraw").mean())
        better = (Wd[m] <= 0.7 * Wd[HOLD]).groupby("redraw").sum()
        ch = Wc[m].groupby("redraw").mean() <= Wc[HOLD].groupby("redraw").mean()
        rows[m] = {"mean error": Wd[m].mean(), "gain %": gain.mean(), "lowest": gain.min(), "highest": gain.max(), "S1: redraws with 4 of 5": int((better >= 4).sum()),
                   "S2: redraws not worse in change-over": int(ch.sum()), "change-over error": Wc[m].mean(), "redraws": int(gain.size)}
    return pd.DataFrame(rows).T.sort_values("mean error")


def _sim(args):
    seed, out_dir, days, unit, kw = args
    complete = False
    while not complete:
        _, _, complete = Hy.run(seed, out_dir, days=days, unit=unit, **kw)
    return seed


def simulate_all(out_dir, pre=PRE_UNITS, dev=DEV, test=TEST, workers=2):
    """All simulations, two at a time, before any model is fitted (each is resumable)."""
    import multiprocessing as mp
    jobs = [(u, out_dir, CFG["pre_days"], True, dict(change_window=CFG["pre_window"], more_coke=(0.06, 0.25))) for u in pre]
    jobs += [(h, out_dir, CFG["days"], False, {}) for h in dev] + [(h, out_dir, CFG["days"], True, {}) for h in test]
    with mp.get_context("fork").Pool(workers) as p:
        return list(p.imap_unordered(_sim, jobs))


def figure(D, trace, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
    b = ax[0]
    b.plot(trace["day"], trace["truth"], color="#0b0b0b", lw=1.6, label="true value")
    b.step(trace["day"], trace[HOLD], where="post", color="#2a78d6", lw=1.4, label="simple rule: hold the last laboratory value")
    b.plot(trace["day"], trace[FROZEN], color="#eb6834", lw=1.0, label="our sensor")
    keep = trace["lab_day"] >= trace["day"][0] - 1
    b.plot(trace["lab_day"][keep], trace["lab"][keep], "o", color="#2a78d6", ms=5, mec="white", label="daily laboratory sample")
    if trace["day"][0] <= trace["d_c"] <= trace["day"][-1]:
        b.axvline(trace["d_c"], color="#52514e", lw=1, ls=":"); b.text(trace["d_c"] + 0.1, b.get_ylim()[0], " new catalyst starts", va="bottom", fontsize=8, color="#52514e")
    b.set_xlabel("day", fontsize=9); b.set_ylabel("coke on regenerated catalyst, wt%", fontsize=9)
    b.set_title("One fresh history: the sensor between laboratory samples", fontsize=10, loc="left"); b.legend(fontsize=8, frameon=False, loc="upper center")
    a = ax[1]; S = summary(D)
    show = [("phase 2 sensor: Gaussian process on 23 signals + bias update", "phase 2 sensor"), ("1: physics features, linear + bias update", "physics features"),
            ("2: 23 signals, Gaussian process, retrained", "retraining"), (FROZEN, "physics + retraining\n(our sensor)"), ("3: pre-trained + bias update", "pre-trained on\nother units")]
    show = [(m, l) for m, l in show if m in S.index]
    x = np.arange(len(show)); g = [S.loc[m, "gain %"] for m, _ in show]
    a.bar(x, g, 0.6, color=["#2a78d6" if m != FROZEN else "#eb6834" for m, _ in show],
          yerr=[[S.loc[m, "gain %"] - S.loc[m, "lowest"] for m, _ in show], [S.loc[m, "highest"] - S.loc[m, "gain %"] for m, _ in show]], error_kw=dict(lw=1, ecolor="#52514e"))
    a.axhline(0, color="#52514e", lw=0.8); a.axhline(30, color="#52514e", lw=1, ls="--"); a.text(len(show) - 0.6, 31, "target", ha="right", fontsize=8, color="#52514e")
    a.set_xticks(x); a.set_xticklabels([l for _, l in show], fontsize=8)
    a.set_ylabel("error below the simple rule, %  (bar: lowest and highest redraw)", fontsize=9); a.set_title("Five fresh histories, ten redraws of the noise", fontsize=10, loc="left")
    for a in ax:
        a.grid(alpha=0.25); a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=8, colors="#52514e")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(out_dir=os.path.join(HERE, "out"), test=False):
    os.makedirs(out_dir, exist_ok=True)
    pre, dev, tst, redraws = PRE_UNITS, DEV, TEST, 10
    if test:
        CFG.update(days=8, train_days=5, pre_days=3, pre_window=(1.0, 2.0)); pre, dev, tst, redraws = (101, 102), (1,), (21,), 2
    simulate_all(out_dir, pre, dev, tst)
    pretrain(out_dir, pre)
    res = dict(dev=run_set(out_dir, "dev", dev, False, redraws), test=run_set(out_dir, "test", tst, True, redraws))
    H, d_c, _ = Hy.run(tst[-1] if test else 22, out_dir, days=CFG["days"], unit=True, budget=0)
    trace = evaluate(H, d_c, tst[-1] if test else 22, 1, pickle.load(open(os.path.join(out_dir, "phase3b_pretrained.pkl"), "rb")), which=(FROZEN,))[1]
    res["figure"] = os.path.join(out_dir, "fig7_coke_sensor.png")
    figure(res["test"], trace, res["figure"])
    return res
