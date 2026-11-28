#!/usr/bin/env python3
"""Phase 4j: TabPFN in place of gradient boosting as the guarded corrector of phase 4i.

Usage:
    python phase4j_tabpfn.py CLEAN_DIR [--no-tabpfn]

Needs the gated TabPFN weights (Hugging Face login). Protocol and rule: PROGRAM.md, "Phase 4j".
Cached per fold, species and model in CLEAN_DIR/phase4j_cache, so an interrupted run continues.
Writes phase4j_scores.csv.
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("phase4i_species", os.path.join(HERE, "phase4i_species.py"))
i4 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = i4      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(i4)
h4, g4, eb, p2, p4, ss = i4.h4, i4.g4, i4.eb, i4.p2, i4.p4, i4.ss
SP, NAME, WITHIN = i4.SP, i4.NAME, i4.WITHIN
CAP = 300


def capped(eid, cap=CAP, seed=0):
    """Row positions of at most `cap` rows per experiment."""
    rng = np.random.default_rng(seed)
    keep = []
    for e in np.unique(eid):
        i = np.flatnonzero(eid == e)
        keep.append(i if len(i) <= cap else np.sort(rng.choice(i, cap, replace=False)))
    return np.concatenate(keep)


def tabpfn_predict(Xtr, ytr, Xte):
    from tabpfn import TabPFNRegressor
    m = TabPFNRegressor(device="auto", random_state=0).fit(Xtr, ytr)
    return np.concatenate([m.predict(Xte[i:i + 2000]) for i in range(0, len(Xte), 2000)])


def main(clean_dir, use_tabpfn=True):
    models = ["boosting", "boosting_capped"] + (["tabpfn"] if use_tabpfn else [])
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    T = T[~T.eid.isin(eb.TEST)]
    blocks, _ = p2.build_blocks(clean_dir, timeline=T)
    blocks = eb.add_fractions(p4.add_species(blocks, clean_dir), clean_dir)
    fold = p2.folds_of(T)
    D = ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    U = D[D.activity.notna() & (D.settled == 1) & (D.feed_type == "co_and_co2") & D.eid.isin(fold)].reset_index(drop=True)
    cache = os.path.join(clean_dir, "phase4j_cache")
    os.makedirs(cache, exist_ok=True)
    parts = []
    for k in range(p2.N_FOLDS):
        base_path = os.path.join(cache, "fold%d_base.pkl" % k)
        if os.path.exists(base_path):
            Ftr, Fte, Ctr, Cte = pd.read_pickle(base_path)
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
            pd.to_pickle((Ftr, Fte, Ctr, Cte), base_path)
        out = {"baseline": Cte.copy()}
        for name in models:
            out[name + "_guard"] = Cte.copy()
        for sp in SP:
            ok = Ctr["ok_" + sp].to_numpy()
            Xtr = Ftr[ok]
            ytr = np.log(Ctr["meas_" + sp].to_numpy()[ok] / np.maximum(Ctr["sim_" + sp].to_numpy()[ok], 1e-9))
            eid_tr = Ctr.eid.to_numpy()[ok]
            wtr = (1.0 / pd.Series(eid_tr).map(pd.Series(eid_tr).value_counts())).to_numpy()
            lo, hi = Xtr.min(axis=0), Xtr.max(axis=0)
            clip = (np.quantile(ytr, 0.01), np.quantile(ytr, 0.99))
            Xc = np.clip(Fte, lo, hi)
            sd, nn, thr = h4.distance_guard(Xtr, eid_tr)
            inside = nn.kneighbors(Fte[:, h4.OPER] / sd)[0][:, 0] <= thr
            j = capped(eid_tr)
            for name in models:
                path = os.path.join(cache, "fold%d_%s_%s.npy" % (k, sp, name))
                if os.path.exists(path):
                    corr = np.load(path)
                else:
                    if name == "boosting":
                        corr = h4.boosting(Xtr, ytr, wtr).predict(Xc)
                    elif name == "boosting_capped":
                        corr = h4.boosting(Xtr[j], ytr[j], np.ones(len(j))).predict(Xc)
                    else:
                        corr = tabpfn_predict(Xtr[j], ytr[j], Xc)
                    corr = np.clip(corr, *clip)
                    np.save(path, corr)
                out[name + "_guard"]["sim_" + sp] = np.where(inside, Cte["sim_" + sp].to_numpy() * np.exp(corr), Cte["sim_" + sp].to_numpy())
            print("fold %d %s done" % (k, NAME[sp]), flush=True)
        for v, d in out.items():
            d["variant"] = v
            parts.append(d)
    P = pd.concat(parts, ignore_index=True)
    rows = []
    for v in ["baseline"] + [n + "_guard" for n in models]:
        g = P[P.variant == v]
        for sp in SP:
            q = g[g["ok_" + sp]]
            ape = 100 * (q["sim_" + sp] / q["meas_" + sp] - 1).abs()
            by = ape.groupby(q.eid).mean()
            rows.append(dict(species=NAME[sp], variant=v, mape=float(ape.mean()), median=float(ape.median()),
                             per_experiment=float(by.mean()), within=int((by <= WITHIN[sp]).sum()), experiments=int(len(by))))
    R = pd.DataFrame(rows)
    if use_tabpfn:
        ref = R[R.variant == "boosting_guard"].set_index("species")
        b0 = R[R.variant == "baseline"].set_index("species")
        t = R.variant == "tabpfn_guard"
        R["vs_boosting_pct"] = 100 * (R.mape / R.species.map(ref.mape) - 1)
        R["passes"] = t & (R.mape <= 0.9 * R.species.map(ref.mape)) & (R.within >= R.species.map(ref.within))
        m = t & (R.species == "CH3OH")
        R.loc[m, "passes"] = (R.mape <= 0.9 * R.species.map(b0.mape)) & (R.within >= R.species.map(b0.within))
        import tabpfn
        print("tabpfn package version:", getattr(tabpfn, "__version__", "?"))
    R.to_csv(os.path.join(clean_dir, "phase4j_scores.csv"), index=False)
    pd.set_option("display.width", 250)
    for sp in SP:
        print("\n" + NAME[sp])
        print(R[R.species == NAME[sp]].drop(columns="species").set_index("variant").round(2).to_string())
    t = R.pivot(index="variant", columns="species", values="mape")[[NAME[s] for s in SP]]
    t["total"] = t.mean(axis=1)
    print("\nfour-species table"); print(t.round(2).to_string())


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(sys.argv[1], use_tabpfn=not (len(sys.argv) == 3 and sys.argv[2] == "--no-tabpfn"))
