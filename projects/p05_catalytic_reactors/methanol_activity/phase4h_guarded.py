#!/usr/bin/env python3
"""Phase 4h (exploratory): boosting on the water error, applied only inside a guard.

Usage:
    python phase4h_guarded.py CLEAN_DIR

Protocol and rule: PROGRAM.md, "Phase 4h". Cached per fold in CLEAN_DIR/phase4h_cache.
Writes phase4h_scores.csv and phase4h_samples.pkl.
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("phase4g_water", os.path.join(HERE, "phase4g_water.py"))
g4 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = g4      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(g4)
eb, p2, p4, ss = g4.eb, g4.p2, g4.p4, g4.ss
OPER = [0, 1, 2, 3, 4, 5]        # temperature, pressure, flow, x_CO, x_CO2, x_H2 in g4.features
ACTIVITY = 6


def boosting(X, y, w):
    return GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, min_samples_leaf=20,
                                     random_state=0).fit(X, y, sample_weight=w)


def distance_guard(Xtr, eid_tr):
    """Scaled operating variables, nearest-neighbour index, and the threshold from distances between training experiments."""
    sd = Xtr[:, OPER].std(axis=0)
    sd[sd == 0] = 1.0
    Z = Xtr[:, OPER] / sd
    d, w = [], []
    for e in np.unique(eid_tr):
        m = eid_tr == e
        dist = NearestNeighbors(n_neighbors=1).fit(Z[~m]).kneighbors(Z[m])[0][:, 0]
        d.append(dist)
        w.append(np.full(m.sum(), 1.0 / m.sum()))
    thr = g4_quantile(np.concatenate(d), np.concatenate(w), 0.95)
    return sd, NearestNeighbors(n_neighbors=1).fit(Z), thr


def g4_quantile(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / np.sum(w)
    return float(x[o][np.searchsorted(c, q)])


def main(clean_dir):
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    T = T[~T.eid.isin(eb.TEST)]
    E = pd.read_csv(os.path.join(clean_dir, "experiments.csv"), parse_dates=["t_start", "t_end"]).set_index("eid")
    start, end, charge_of = E.t_start.to_dict(), E.t_end.to_dict(), E.charge.to_dict()
    blocks, _ = p2.build_blocks(clean_dir, timeline=T)
    blocks = eb.add_fractions(p4.add_species(blocks, clean_dir), clean_dir)
    fold = p2.folds_of(T)
    D = ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    U = D[D.activity.notna() & (D.settled == 1) & (D.feed_type == "co_and_co2") & D.eid.isin(fold)].reset_index(drop=True)
    cache = os.path.join(clean_dir, "phase4h_cache")
    os.makedirs(cache, exist_ok=True)
    parts = []
    for k in range(p2.N_FOLDS):
        path = os.path.join(cache, "fold%d.pkl" % k)
        if os.path.exists(path):
            P = pd.read_pickle(path)
        else:
            tr = [b for b in blocks if fold[b["eid"]] != k]
            te = [b for b in blocks if fold[b["eid"]] == k]
            m, fac, _ = eb.fit(tr, U[U.eid.map(fold) != k])
            fac = dict(fac); fac.update({("meoh", None): 0.0, ("h2o", None): 0.0})
            base = (m["kin"], m["off"], m["th"], m["kappa"], m["gamma"], m["veff"])
            s_tr, s_te = g4.run(tr, *base), g4.run(te, *base)
            ok = [b["ok"]["h2o"] for b in tr]
            Xtr = np.vstack([g4.features(b, s)[o] for b, s, o in zip(tr, s_tr, ok)])
            ytr = np.concatenate([np.log(b["meas"]["h2o"][o] / np.maximum(s["h2o"][o], 1e-9)) for b, s, o in zip(tr, s_tr, ok)])
            eid_tr = np.concatenate([[b["eid"]] * int(o.sum()) for b, o in zip(tr, ok)])
            wtr = (1.0 / pd.Series(eid_tr).map(pd.Series(eid_tr).value_counts())).to_numpy()
            lo, hi = Xtr.min(axis=0), Xtr.max(axis=0)
            clip = (np.quantile(ytr, 0.01), np.quantile(ytr, 0.99))
            Xte = np.vstack([g4.features(b, s) for b, s in zip(te, s_te)])
            Xc = np.clip(Xte, lo, hi)
            keep = [c for c in range(Xtr.shape[1]) if c != ACTIVITY]
            c_full = np.clip(boosting(Xtr, ytr, wtr).predict(Xc), *clip)
            c_noact = np.clip(boosting(Xtr[:, keep], ytr, wtr).predict(Xc[:, keep]), *clip)
            span = hi[OPER] - lo[OPER]
            in_range = ((Xte[:, OPER] >= lo[OPER] - 0.02 * span) & (Xte[:, OPER] <= hi[OPER] + 0.02 * span)).all(axis=1)
            sd, nn, thr = distance_guard(Xtr, eid_tr)
            dist = nn.kneighbors(Xte[:, OPER] / sd)[0][:, 0]
            in_dist = dist <= thr
            offs = g4.experiment_offsets(tr, s_tr, "h2o")
            past = {e: g4.local_factor(e, charge_of, start, end, offs, True) for e in sorted({b["eid"] for b in te})}
            eid_te = np.concatenate([[b["eid"]] * len(b["t"]) for b in te])
            loc = np.array([past[e] if past[e] is not None else 0.0 for e in eid_te])
            out = []
            for name, corr in (("baseline", 0.0), ("residual_ml", c_full), ("local_factor_past", loc),
                               ("ml_guard_range", np.where(in_range, c_full, 0.0)), ("ml_guard_distance", np.where(in_dist, c_full, 0.0)),
                               ("ml_guard_distance_else_local", np.where(in_dist, c_full, loc)), ("ml_no_activity", c_noact),
                               ("ml_no_activity_guard_distance", np.where(in_dist, c_noact, 0.0))):
                Q = p4.collect(te, s_te, fac, k, name)
                assert len(Q) == len(Xte)
                Q["sim_h2o"] = Q["sim_h2o"] * np.exp(corr)
                Q["in_range"], Q["in_distance"], Q["distance_over_threshold"] = in_range, in_dist, dist / thr
                out.append(Q)
            P = pd.concat(out, ignore_index=True)
            P.to_pickle(path)
        parts.append(P)
        print("fold %d done" % k, flush=True)
    P = pd.concat(parts, ignore_index=True)
    P.to_pickle(os.path.join(clean_dir, "phase4h_samples.pkl"))
    R = g4.score(P).set_index("variant")
    b, simple = R.loc["baseline"], R.loc["local_factor_past"]
    R["water_change_pct"] = 100 * (R.h2o / b.h2o - 1)
    R["passes"] = (R.h2o <= 0.9 * b.h2o) & (R.h2o < simple.h2o) & (R.h2o_within_15 >= b.h2o_within_15)
    R.loc[["baseline", "residual_ml", "local_factor_past", "ml_no_activity"], "passes"] = False
    R.to_csv(os.path.join(clean_dir, "phase4h_scores.csv"))
    pd.set_option("display.width", 250)
    print("development experiments: %d, water samples: %d" % (P.eid.nunique(), int(P[P.variant == "baseline"].ok_h2o.sum())))
    print(R[["h2o", "water_change_pct", "h2o_median", "h2o_per_experiment", "h2o_within_15", "h2o_without_026", "passes"]].round(2).to_string())
    B = P[(P.variant == "baseline") & P.ok_h2o]
    for g, label in (("in_range", "range guard"), ("in_distance", "distance guard")):
        o = B[~B[g]]
        print("%s: %d samples outside (%.1f %%) in %d experiments: %s" % (label, len(o), 100 * len(o) / len(B), o.eid.nunique(),
              o.groupby("eid").size().sort_values(ascending=False).head(8).to_dict()))
    q = P[P.ok_h2o & (P.eid == "MeOH_026")]
    print("MeOH_026 water MAPE per variant:", (100 * (q.sim_h2o / q.meas_h2o - 1).abs()).groupby(q.variant, sort=False).mean().round(1).to_dict())
    print("rule: water <= %.2f and < %.2f, experiments within 15 %% >= %d" % (0.9 * b.h2o, simple.h2o, b.h2o_within_15))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
