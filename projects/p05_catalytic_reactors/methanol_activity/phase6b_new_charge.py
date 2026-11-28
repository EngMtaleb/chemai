#!/usr/bin/env python3
"""Phase 6b: on a new catalyst charge, how fast does the system recover when given experiments of that charge,
chosen in different orders?

Usage:
    python phase6b_new_charge.py CLEAN_DIR

Protocol and rule: PROGRAM.md, "Phase 6b". Cache in CLEAN_DIR/phase6b_cache. Writes phase6b_curves.csv, phase6b_scores.csv.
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
spec = importlib.util.spec_from_file_location("phase6_replay", os.path.join(HERE, "phase6_replay.py"))
r6 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = r6      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(r6)
BATCH, N_MAX, N_FOLDS = 2, 10, 3
RUNS = [("calendar", 0), ("random", 1), ("random", 2), ("random", 3), ("space_filling", 0)]


def choose(strategy, train, pool, feats, start, rng):
    k = min(BATCH, len(pool))
    if strategy == "calendar":
        return sorted(pool, key=lambda e: start[e])[:k]
    if strategy == "random":
        return list(rng.choice(sorted(pool), k, replace=False))
    picked, tr, po = [], list(train), list(pool)
    for _ in range(k):
        d = {e: min(np.linalg.norm(feats[e] - feats[t]) for t in tr) for e in po}
        e = max(sorted(po), key=lambda x: d[x])
        picked.append(e); tr.append(e); po.remove(e)
    return picked


def main(clean_dir):
    by, _, start, charge, U = r6.setup(clean_dir)
    F = np.array([r6.features(by[e]) for e in sorted(by)])
    F = (F - F.mean(axis=0)) / np.where(F.std(axis=0) > 0, F.std(axis=0), 1.0)
    feats = dict(zip(sorted(by), F))
    cache = os.path.join(clean_dir, "phase6b_cache")
    os.makedirs(cache, exist_ok=True)
    rows = []
    for c in r6.CHARGES:
        new = sorted([e for e in by if charge[e] == c], key=lambda e: start[e])
        old = [e for e in by if charge[e] != c]
        for k in range(N_FOLDS):
            test_e = [e for i, e in enumerate(new) if i % N_FOLDS == k]
            test = [b for e in test_e for b in by[e]]
            pool0 = [e for e in new if e not in test_e]
            for strategy, seed in RUNS:
                path = os.path.join(cache, "charge%d_fold%d_%s_%d.json" % (c, k, strategy, seed))
                if not os.path.exists(path):
                    rng = np.random.default_rng(100 * c + 10 * k + seed)
                    train, pool, added, out = list(old), list(pool0), [], []
                    while True:
                        m, fac = r6.fit(by, train, U)
                        out.append(dict(charge=c, fold=k, strategy=strategy, seed=seed, n_new=len(added), pool=len(pool0), **r6.errors(test, m, fac),
                                        added=list(added[-BATCH:])))
                        if not pool or len(added) >= N_MAX:
                            break
                        pick = choose(strategy, train, pool, feats, start, rng)
                        train += pick; added += pick
                        pool = [e for e in pool if e not in pick]
                    # the reference: the whole pool of the new charge
                    m, fac = r6.fit(by, old + pool0, U)
                    out.append(dict(charge=c, fold=k, strategy=strategy, seed=seed, n_new=-1, pool=len(pool0), **r6.errors(test, m, fac), added=[]))
                    json.dump(out, open(path, "w"))
                    print("charge %d fold %d %s %d: %.2f -> %.2f (whole pool %.2f)" % (c, k, strategy, seed, out[0]["total"], out[-2]["total"], out[-1]["total"]), flush=True)
                rows += json.load(open(path))
    R = pd.DataFrame(rows)
    R.drop(columns="added").to_csv(os.path.join(clean_dir, "phase6b_curves.csv"), index=False)
    R["name"] = np.where(R.strategy == "random", "random " + R.seed.astype(str), R.strategy)
    pd.set_option("display.width", 200)
    S = []
    for c in r6.CHARGES:
        g = R[R.charge == c]
        full = g[g.n_new == -1].total.mean()
        curve = g[g.n_new >= 0].groupby(["name", "n_new"]).total.mean().unstack(0)
        curve = curve[curve.index <= min(N_MAX, int(g.pool.min()) // BATCH * BATCH)]
        print("\nnew charge %d: %d experiments, pool of %d to %d, error with its whole pool %.2f" % (c, sum(1 for e in by if charge[e] == c), g.pool.min(), g.pool.max(), full))
        print(curve.round(2).to_string())
        for name in curve.columns:
            within = curve[name][curve[name] <= 1.1 * full]
            S.append(dict(charge=c, order=name, no_experiment=curve[name].iloc[0], mean_over_curve=curve[name].iloc[1:].mean(), at_end=curve[name].iloc[-1],
                          experiments_to_within_10pct=float(within.index[0]) if len(within) else np.nan, whole_pool=full))
    S = pd.DataFrame(S)
    S.to_csv(os.path.join(clean_dir, "phase6b_scores.csv"), index=False)
    print("\n" + S.round(2).to_string(index=False))
    ok = []
    for c in r6.CHARGES:
        s = S[S.charge == c].set_index("order").mean_over_curve
        others = s.drop("space_filling")
        ok.append(bool((s["space_filling"] < others - 0.1).all()))
        print("charge %d: space_filling %.2f | calendar %.2f | random %s -> lower than all by more than 0.1: %s"
              % (c, s["space_filling"], s["calendar"], s[[i for i in s.index if i.startswith("random")]].round(2).tolist(), ok[-1]))
    print("RULE (both charges): %s" % all(ok))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
