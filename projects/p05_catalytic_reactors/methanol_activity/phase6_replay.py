#!/usr/bin/env python3
"""Phase 6: replay - would the model have learned faster if it had chosen the order of the experiments?

Usage:
    python phase6_replay.py CLEAN_DIR [fold,fold,...]      run the replay (cached per fold and strategy)
    python phase6_replay.py CLEAN_DIR --summary FIGURE_DIR  table and figure from the cache

Protocol and rule: PROGRAM.md, "Phase 6". Cache in CLEAN_DIR/phase6_cache. Writes phase6_curves.csv, phase6_scores.csv.
"""
import importlib.util
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("phase4g_water", os.path.join(HERE, "phase4g_water.py"))
g4 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = g4      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(g4)
eb, p2, p4, ss = g4.eb, g4.p2, g4.p4, g4.ss
SP = ["meoh", "co", "co2", "h2o"]
CHARGES = (5, 6)
N_INIT, BATCH = 4, 3
RUNS = [("calendar", 0), ("random", 1), ("random", 2), ("random", 3), ("space_filling", 0), ("d_optimal", 0), ("oracle", 0)]


def features(bl):
    """Planned operating conditions of one experiment: mean and spread of T, P, flow and feed fractions."""
    rows = []
    for b in bl:
        i = b["idx"]
        tot = b["nco"][i] + b["nco2"][i] + b["nh2"][i] + b["nn2"][i]
        rows.append(np.column_stack([b["temp"][i], b["p"][i], tot, b["nco"][i] / tot, b["nco2"][i] / tot, b["nh2"][i] / tot]))
    x = np.vstack(rows)
    return np.concatenate([x.mean(axis=0), x.std(axis=0)])


def fit(by, use, U):
    tr = [b for e in use for b in by[e]]
    m, fac, _ = eb.fit(tr, U[U.eid.isin(use)].reset_index(drop=True))
    fac = dict(fac); fac.update({("meoh", None): 0.0, ("h2o", None): 0.0})
    return m, fac


def simulate(bl, m):
    return g4.run(bl, m["kin"], m["off"], m["th"], m["kappa"], m["gamma"], m["veff"])


def errors(bl, m, fac):
    P = p4.collect(bl, simulate(bl, m), fac, 0, "x")
    out = {}
    for sp in SP:
        q = P[P["ok_" + sp]]
        out[sp] = float((100 * (q["sim_" + sp] / q["meas_" + sp] - 1).abs()).mean()) if len(q) else np.nan
    out["total"] = float(np.nanmean([out[sp] for sp in SP]))
    return out


def information(bl, m):
    """Information matrix of one experiment about the eleven shared parameters, from simulated outputs only."""
    theta = np.concatenate([m["kin"], m["th"], [m["gamma"], m["veff"]]])

    def logs(th):
        mm = dict(m, kin=th[:5], th=th[5:9], gamma=float(th[9]), veff=float(th[10]))
        s = simulate(bl, mm)
        return np.concatenate([np.log(np.maximum(x[sp][1:], 1e-6)) for x in s for sp in SP])
    base = logs(theta)
    J = np.empty((len(base), len(theta)))
    for j in range(len(theta)):
        h = 1e-3 * max(abs(theta[j]), 0.1)
        t2 = theta.copy(); t2[j] += h
        J[:, j] = (logs(t2) - base) / h
    J = np.clip(np.nan_to_num(J), -1e3, 1e3)
    return J.T @ J / len(base)


def choose(strategy, seed, train, pool, by, m, fac, feats, start, rng):
    k = min(BATCH, len(pool))
    if strategy == "calendar":
        return sorted(pool, key=lambda e: start[e])[:k]
    if strategy == "random":
        return list(rng.choice(sorted(pool), k, replace=False))
    if strategy == "oracle":
        return sorted(pool, key=lambda e: -errors(by[e], m, fac)["total"])[:k]
    picked, tr, po = [], list(train), list(pool)
    if strategy == "space_filling":
        for _ in range(k):
            d = {e: min(np.linalg.norm(feats[e] - feats[t]) for t in tr) for e in po}
            e = max(sorted(po), key=lambda x: d[x])
            picked.append(e); tr.append(e); po.remove(e)
        return picked
    if strategy == "d_optimal":
        M = {e: information(by[e], m) for e in tr + po}
        s = 1.0 / np.sqrt(np.maximum(np.diag(sum(M.values())), 1e-12))
        M = {e: v * np.outer(s, s) for e, v in M.items()}
        cur = 1e-6 * np.eye(len(s)) + sum(M[e] for e in tr)
        for _ in range(k):
            e = max(sorted(po), key=lambda x: np.linalg.slogdet(cur + M[x])[1])
            picked.append(e); cur = cur + M[e]; po.remove(e)
        return picked
    raise ValueError(strategy)


def setup(clean_dir):
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    T = T[~T.eid.isin(eb.TEST) & T.charge.isin(CHARGES)]
    blocks, _ = p2.build_blocks(clean_dir, timeline=T)
    blocks = eb.add_fractions(p4.add_species(blocks, clean_dir), clean_dir)
    by = {}
    for b in blocks:
        by.setdefault(b["eid"], []).append(b)
    E = pd.read_csv(os.path.join(clean_dir, "experiments.csv"), parse_dates=["t_start"]).set_index("eid")
    D = ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    U = D[D.activity.notna() & (D.settled == 1) & (D.feed_type == "co_and_co2")].reset_index(drop=True)
    return by, p2.folds_of(T), E.t_start.to_dict(), E.charge.to_dict(), U


def run(clean_dir, folds):
    by, fold, start, charge, U = setup(clean_dir)
    F = np.array([features(by[e]) for e in sorted(by)])
    F = (F - F.mean(axis=0)) / np.where(F.std(axis=0) > 0, F.std(axis=0), 1.0)
    feats = dict(zip(sorted(by), F))
    cache = os.path.join(clean_dir, "phase6_cache")
    os.makedirs(cache, exist_ok=True)
    for k in folds:
        test = [b for e in by if fold[e] == k for b in by[e]]
        rest = sorted([e for e in by if fold[e] != k], key=lambda e: start[e])
        init = [e for c in CHARGES for e in [x for x in rest if charge[x] == c][:N_INIT]]
        for strategy, seed in RUNS:
            path = os.path.join(cache, "fold%d_%s_%d.json" % (k, strategy, seed))
            if os.path.exists(path):
                continue
            rng = np.random.default_rng(1000 * k + seed)
            train, pool, rows = list(init), [e for e in rest if e not in init], []
            while True:
                m, fac = fit(by, train, U)
                rows.append(dict(fold=k, strategy=strategy, seed=seed, n=len(train), **errors(test, m, fac), added=train[-BATCH:] if rows else []))
                if not pool:
                    break
                new = choose(strategy, seed, train, pool, by, m, fac, feats, start, rng)
                train += new
                pool = [e for e in pool if e not in new]
            json.dump(rows, open(path, "w"))
            print("fold %d %s %d: %.2f -> %.2f" % (k, strategy, seed, rows[0]["total"], rows[-1]["total"]), flush=True)


def summary(clean_dir, figure_dir):
    cache = os.path.join(clean_dir, "phase6_cache")
    R = pd.DataFrame([r for f in sorted(os.listdir(cache)) for r in json.load(open(os.path.join(cache, f)))])
    R["step"] = R.groupby(["fold", "strategy", "seed"]).cumcount()
    R.drop(columns="added").to_csv(os.path.join(clean_dir, "phase6_curves.csv"), index=False)
    C = R.groupby(["strategy", "seed", "step"]).agg(n=("n", "mean"), total=("total", "mean"), meoh=("meoh", "mean"), h2o=("h2o", "mean")).reset_index()
    final = C[C.step == C.step.max()].total.mean()
    rows = []
    for (s, seed), g in C.groupby(["strategy", "seed"]):
        within = g[g.total <= 1.1 * final]
        rows.append(dict(strategy=s, seed=seed, start=g.total.iloc[0], mean_over_curve=g.total.mean(), end=g.total.iloc[-1],
                         experiments_to_within_10pct=float(within.n.iloc[0]) if len(within) else np.nan,
                         worst_point=g.total.max()))
    S = pd.DataFrame(rows).sort_values("mean_over_curve")
    S.to_csv(os.path.join(clean_dir, "phase6_scores.csv"), index=False)
    pd.set_option("display.width", 200)
    print("folds: %d | experiments in a training set: %d to %d | error with the whole pool: %.2f" % (R.fold.nunique(), R.n.min(), R.n.max(), final))
    print(S.round(2).to_string(index=False))
    piv = C.assign(name=lambda d: np.where(d.strategy == "random", "random " + d.seed.astype(str), d.strategy)).pivot(index="step", columns="name", values="total")
    piv.insert(0, "experiments", C[C.strategy == "calendar"].set_index("step").n)
    print(piv.round(2).to_string())
    d, cal, sf = (S[S.strategy == x].mean_over_curve.iloc[0] for x in ("d_optimal", "calendar", "space_filling"))
    rnd = S[S.strategy == "random"].mean_over_curve
    print("\nrule: d_optimal %.2f | calendar %.2f | random %s | space_filling %.2f" % (d, cal, rnd.round(2).tolist(), sf))
    print("d_optimal beats calendar: %s, every random order: %s, space_filling: %s" % (d < cal, bool((d < rnd).all()), d < sf))
    if figure_dir:
        spec2 = importlib.util.spec_from_file_location("make_figures", os.path.join(HERE, "make_figures.py"))
        mf = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(mf)
        fig, ax = mf.plt.subplots(figsize=(8.6, 4.4))
        x = piv.experiments.to_numpy()
        rc = [c for c in piv.columns if c.startswith("random")]
        ax.fill_between(x, piv[rc].min(axis=1), piv[rc].max(axis=1), color=mf.GRID, label="Three random orders (range)")
        for name, color, style, label in (("calendar", mf.NEUTRAL, "-", "Order really run"), ("space_filling", mf.AQUA, "-", "Spread out, no model"),
                                          ("d_optimal", mf.BLUE, "-", "Chosen by the model"), ("oracle", mf.ORANGE, "--", "Oracle (sees the answer)")):
            ax.plot(x, piv[name], style, color=color, lw=2, marker="o", ms=4, label=label)
        ax.set_xlabel("Experiments in the training set")
        ax.set_ylabel("Error on held-out experiments, four species (%)")
        ax.set_title("Replay: test error as experiments are added in different orders", fontsize=10.5)
        ax.legend(loc="upper right")
        fig.tight_layout()
        mf.save(fig, figure_dir, "fig8_replay.png")
        print("written fig8_replay.png")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[2] == "--summary":
        summary(sys.argv[1], sys.argv[3] if len(sys.argv) > 3 else None)
    elif len(sys.argv) in (2, 3):
        run(sys.argv[1], [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) == 3 else list(range(p2.N_FOLDS)))
    else:
        sys.exit(__doc__)
