#!/usr/bin/env python3
"""Phase 4i: the guarded boosting correction of phase 4h, frozen, applied to each of the four species.

Usage:
    python phase4i_species.py CLEAN_DIR

Protocol and rule: PROGRAM.md, "Phase 4i". Cached per fold in CLEAN_DIR/phase4i_cache.
Writes phase4i_scores.csv and phase4i_samples.pkl.
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("phase4h_guarded", os.path.join(HERE, "phase4h_guarded.py"))
h4 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = h4      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(h4)
g4, eb, p2, p4, ss = h4.g4, h4.eb, h4.p2, h4.p4, h4.ss
SP = ["meoh", "co", "co2", "h2o"]
NAME = dict(meoh="CH3OH", co="CO", co2="CO2", h2o="H2O")
WITHIN = dict(meoh=10, co=10, co2=10, h2o=15)
VARIANTS = ["baseline", "simple_rule", "ml_no_guard", "ml_guard", "ml_guard_else_simple", "ml_guard_no_activity"]
# the last one is a diagnostic added after the first run (no rule): the same correction without the activity as input


def score(P):
    rows = []
    for v in VARIANTS:
        g = P[P.variant == v]
        for sp in SP:
            q = g[g["ok_" + sp]]
            ape = 100 * (q["sim_" + sp] / q["meas_" + sp] - 1).abs()
            by = ape.groupby(q.eid).mean()
            rows.append(dict(species=NAME[sp], variant=v, mape=float(ape.mean()), median=float(ape.median()),
                             per_experiment=float(by.mean()), within=int((by <= WITHIN[sp]).sum()), experiments=int(len(by)),
                             without_026=float(ape[q.eid != "MeOH_026"].mean()), outside_guard_pct=float(100 * (~q["in_" + sp]).mean())))
    return pd.DataFrame(rows)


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
    cache = os.path.join(clean_dir, "phase4i_cache")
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
            Ftr = np.vstack([g4.features(b, s) for b, s in zip(tr, s_tr)])
            Fte = np.vstack([g4.features(b, s) for b, s in zip(te, s_te)])
            Ctr, Cte = p4.collect(tr, s_tr, fac, k, "train"), p4.collect(te, s_te, fac, k, "baseline")
            assert len(Ctr) == len(Ftr) and len(Cte) == len(Fte)
            tests = sorted({b["eid"] for b in te})
            per = {}
            for sp in ("h2o", "co", "co2"):
                offs = g4.experiment_offsets(tr, s_tr, sp)
                d = {e: g4.local_factor(e, charge_of, start, end, offs, True) for e in tests}
                per[sp] = {e: v for e, v in d.items() if v is not None}
            Csimple = g4.collect(te, s_te, fac, k, "simple_rule", per)
            out = {v: Cte.copy() for v in VARIANTS}
            out["simple_rule"] = Csimple.copy()
            for v in VARIANTS:
                out[v]["variant"] = v
            for sp in SP:
                ok = Ctr["ok_" + sp].to_numpy()
                Xtr = Ftr[ok]
                ytr = np.log(Ctr["meas_" + sp].to_numpy()[ok] / np.maximum(Ctr["sim_" + sp].to_numpy()[ok], 1e-9))
                eid_tr = Ctr.eid.to_numpy()[ok]
                wtr = (1.0 / pd.Series(eid_tr).map(pd.Series(eid_tr).value_counts())).to_numpy()
                lo, hi = Xtr.min(axis=0), Xtr.max(axis=0)
                corr = np.clip(h4.boosting(Xtr, ytr, wtr).predict(np.clip(Fte, lo, hi)), np.quantile(ytr, 0.01), np.quantile(ytr, 0.99))
                keep = [c for c in range(Xtr.shape[1]) if c != h4.ACTIVITY]
                corr2 = np.clip(h4.boosting(Xtr[:, keep], ytr, wtr).predict(np.clip(Fte, lo, hi)[:, keep]), np.quantile(ytr, 0.01), np.quantile(ytr, 0.99))
                sd, nn, thr = h4.distance_guard(Xtr, eid_tr)
                inside = nn.kneighbors(Fte[:, h4.OPER] / sd)[0][:, 0] <= thr
                b0, s0 = Cte["sim_" + sp].to_numpy(), Csimple["sim_" + sp].to_numpy()
                out["ml_no_guard"]["sim_" + sp] = b0 * np.exp(corr)
                out["ml_guard"]["sim_" + sp] = np.where(inside, b0 * np.exp(corr), b0)
                out["ml_guard_else_simple"]["sim_" + sp] = np.where(inside, b0 * np.exp(corr), s0)
                out["ml_guard_no_activity"]["sim_" + sp] = np.where(inside, b0 * np.exp(corr2), b0)
                for v in VARIANTS:
                    out[v]["in_" + sp] = inside
            P = pd.concat([out[v] for v in VARIANTS], ignore_index=True)
            P.to_pickle(path)
        parts.append(P)
        print("fold %d done" % k, flush=True)
    P = pd.concat(parts, ignore_index=True)
    P.to_pickle(os.path.join(clean_dir, "phase4i_samples.pkl"))
    R = score(P)
    base = R[R.variant == "baseline"].set_index("species")
    simple = R[R.variant == "simple_rule"].set_index("species")
    R["change_pct"] = 100 * (R.mape / R.species.map(base.mape) - 1)
    R["passes"] = (R.variant.isin(["ml_guard", "ml_guard_else_simple"]) & (R.mape <= 0.9 * R.species.map(base.mape))
                   & (R.mape < R.species.map(simple.mape)) & (R.within >= R.species.map(base.within)))
    R.loc[(R.species == "CH3OH") & R.variant.isin(["ml_guard", "ml_guard_else_simple"]), "passes"] = (
        (R.mape <= 0.9 * R.species.map(base.mape)) & (R.within >= R.species.map(base.within)))
    R.to_csv(os.path.join(clean_dir, "phase4i_scores.csv"), index=False)
    pd.set_option("display.width", 250)
    print("development experiments: %d" % P.eid.nunique())
    for sp in SP:
        print("\n" + NAME[sp])
        print(R[R.species == NAME[sp]].drop(columns="species").set_index("variant").round(2).to_string())
    t = R.pivot(index="variant", columns="species", values="mape").reindex(VARIANTS)[[NAME[s] for s in SP]]
    t["total"] = t.mean(axis=1)
    print("\nfour-species table"); print(t.round(2).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
