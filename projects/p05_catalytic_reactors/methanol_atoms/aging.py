"""Project 8, phase 6: does ageing remove sites, or change their kind?

G1  repeated operating conditions at different ages, no model.
G2  the frozen model of phase 5 with the share of Cu/Zn sites drifting with age.

    python aging.py MODEL_TABLE_CSV OUT_DIR
"""
import json
import sys

import numpy as np
import pandas as pd

import classic
import micro

THETA = dict(species={"HCOO_b": 1.88, "HCOO_a": -8.83}, shift={11: 0.66, 15: -0.20, 17: -11.31})     # phase 5, frozen
GRID = np.round(np.arange(-0.6, 0.601, 0.1), 2)


def groups(U):
    """Evaluation periods that repeat one operating condition at different ages."""
    T = U[U.ref_point == 0].copy()
    share = T.x_co2 / (T.x_co + T.x_co2)
    T["group"] = (T.charge.astype(int).astype(str) + "|" + (T.t_reactor_c / 3).round().astype(int).astype(str) + "|"
                  + (T.p_bar / 5).round().astype(int).astype(str) + "|" + (share / 0.05).round().astype(int).astype(str) + "|"
                  + (T.p_h2_bar / 2).round().astype(int).astype(str))
    ok = T.groupby("group").activity.agg(lambda a: len(a) >= 4 and a.max() - a.min() >= 0.15)
    return T[T.group.map(ok)]


def slope(G):
    y = np.log(G.rate_fresh) - G.groupby("group").rate_fresh.transform(lambda r: np.log(r).mean())
    x = G.activity - G.groupby("group").activity.transform("mean")
    return float((x * y).sum() / (x * x).sum())


def g1(U, n_boot=4000, seed=0):
    G = groups(U)
    rng = np.random.default_rng(seed)
    eids = G.eid.unique()
    boot = []
    for _ in range(n_boot):
        take = pd.concat([G[G.eid == e] for e in rng.choice(eids, len(eids))])
        x = take.activity - take.groupby("group").activity.transform("mean")
        if (x * x).sum() > 1e-6:
            boot.append(slope(take))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    rows = []
    for name, g in G.groupby("group"):
        g = g.assign(group=name)
        rows.append(dict(charge=int(g.charge.iloc[0]), periods=len(g), experiments=g.eid.nunique(), activity_min=g.activity.min(),
                         activity_max=g.activity.max(), t_c=g.t_reactor_c.mean(), p_bar=g.p_bar.mean(), p_co=g.p_co_bar.mean(),
                         p_co2=g.p_co2_bar.mean(), slope=slope(g)))
    per = pd.DataFrame(rows)
    return dict(periods=len(G), groups=int(G.group.nunique()), experiments=int(len(eids)), slope=slope(G), interval=[float(lo), float(hi)],
                excludes_zero=bool(lo > 0 or hi < 0)), per, G


def model_at_age(U, k):
    """Rate relative to the reference condition of the same charge at the same age, share of Cu/Zn sites = 0.5 + k (1 - activity)."""
    phi = np.clip(0.5 + k * (1 - U.activity.to_numpy()), 0.05, 0.95)
    raw = micro.predict(U, phi=phi, **THETA).rate.to_numpy()
    R = U.copy()
    cols = ["t_reactor_c", "t_k", "inv_t", "p_bar", "p_co_bar", "p_co2_bar", "p_h2_bar", "p_h2o_bar", "p_meoh_bar", "x_co", "x_co2"]
    for c in U.charge.unique():
        ref = U[(U.charge == c) & (U.ref_point == 1)][cols].mean()
        for col in cols:
            R.loc[U.charge == c, col] = ref[col]
    at_ref = micro.predict(R, phi=phi, **THETA).rate.to_numpy()
    return classic.calibrated(raw / at_ref, U)


def g2(U, n_boot=4000, seed=0):
    test, truth = (U.ref_point == 0).to_numpy(), U.rate_fresh.to_numpy()
    cal = {float(k): model_at_age(U, float(k)) for k in GRID}
    err = {k: 100 * np.abs(c / truth - 1) for k, c in cal.items()}
    out, chosen = np.full(len(U), np.nan), []
    for e in U[test].eid.unique():
        hold = test & (U.eid == e).to_numpy()
        best = min(cal, key=lambda k: np.mean(np.log(cal[k][test & ~hold] / truth[test & ~hold]) ** 2))
        chosen.append(best)
        out[hold] = cal[best][hold]
    e_drift, e_fixed = 100 * np.abs(out / truth - 1), err[0.0]
    T = pd.DataFrame(dict(eid=U.eid[test], d=(e_drift - e_fixed)[test]))
    g = [x.d.to_numpy() for _, x in T.groupby("eid")]
    rng = np.random.default_rng(seed)
    boot = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(k_all_periods=float(min(cal, key=lambda k: np.mean(np.log(cal[k][test] / truth[test]) ** 2))),
                k_min=float(min(chosen)), k_max=float(max(chosen)),
                fixed=dict(median=float(np.median(e_fixed[test])), mean=float(e_fixed[test].mean())),
                drift=dict(median=float(np.median(e_drift[test])), mean=float(e_drift[test].mean())),
                difference=float(T.d.mean()), interval=[float(lo), float(hi)], improves=bool(hi < 0),
                by_k={str(k): float(np.median(v[test])) for k, v in err.items()})


def main(path, out_dir=None):
    U = classic.load(path)
    a, per, G = g1(U)
    b = g2(U)
    if a["excludes_zero"] and b["improves"]:
        verdict = "the kind of site changes with age"
    elif a["excludes_zero"]:
        verdict = "the response changes with age, but the zinc picture does not describe it"
    else:
        verdict = "no change of kind detectable"
    res = dict(G1=a, G2=b, verdict=verdict)
    if out_dir:
        json.dump(res, open(f"{out_dir}/phase6_aging.json", "w"), indent=1)
        per.to_csv(f"{out_dir}/phase6_groups.csv", index=False)
        G[["eid", "charge", "group", "activity", "rate_fresh", "t_reactor_c", "p_bar", "p_co_bar", "p_co2_bar", "p_h2_bar"]].to_csv(f"{out_dir}/phase6_repeated_periods.csv", index=False)
    return res, per


if __name__ == "__main__":
    res, per = main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    pd.set_option("display.width", 220)
    print(per.round(3).to_string(index=False))
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ G3: does a correction learned on the repeats transfer?
def age_terms(U):
    """x_T and x_C of every period against the reference point of its charge."""
    xt, xc = np.zeros(len(U)), np.zeros(len(U))
    for c in U.charge.unique():
        m = (U.charge == c).to_numpy()
        ref = U[m & (U.ref_point == 1).to_numpy()]
        xt[m] = (1000 / ref.t_k).mean() - 1000 / U.t_k[m]
        xc[m] = np.log(U.p_co2_bar[m] / U.p_co_bar[m]) - np.log(ref.p_co2_bar / ref.p_co_bar).mean()
    return xt, xc


def g3(U, n_boot=4000, seed=0):
    import hybrid
    G = groups(U)
    xt, xc = age_terms(U)
    A, b = [], []
    for _, g in G.groupby("group"):
        g = g.assign(group="g")
        A.append([xt[g.index].mean(), xc[g.index].mean()])
        b.append(-slope(g))                                   # slope against (1 - activity)
    gam = np.linalg.solve(np.array(A), np.array(b))
    factor = np.exp((1 - U.activity.to_numpy()) * (gam[0] * xt + gam[1] * xc))
    test, truth = (U.ref_point == 0).to_numpy(), U.rate_fresh.to_numpy()
    other = test & ~U.index.isin(G.index)
    _, _, d1 = classic.main(sys.argv[1] if len(sys.argv) > 1 else "data/model_table.csv", None, quiet=True)
    base = dict(frozen=classic.calibrated(micro.predict(U, **THETA).rate.to_numpy(), U), graaf=d1["Graaf 1988"].to_numpy())
    out = dict(gamma_T=float(gam[0]), gamma_C=float(gam[1]), groups=np.round(A, 3).tolist(), slopes=np.round(b, 3).tolist(),
               other_periods=int(other.sum()), other_experiments=int(U[other].eid.nunique()),
               extra_activation_energy_kJ_per_unit_activity_lost=float(gam[0] * 8.31446))
    rng = np.random.default_rng(seed)
    for name, p in base.items():
        e0, e1 = 100 * np.abs(p / truth - 1), 100 * np.abs(p * factor / truth - 1)
        T = pd.DataFrame(dict(eid=U.eid[other], d=(e1 - e0)[other]))
        gs = [x.d.to_numpy() for _, x in T.groupby("eid")]
        boot = [np.concatenate([gs[i] for i in rng.integers(0, len(gs), len(gs))]).mean() for _ in range(n_boot)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        by = {int(c): [float(e0[other & (U.charge == c).to_numpy()].mean()), float(e1[other & (U.charge == c).to_numpy()].mean()), int((other & (U.charge == c).to_numpy()).sum())]
              for c in sorted(U.charge.unique()) if (other & (U.charge == c).to_numpy()).sum()}
        out[name] = dict(before=dict(mean=float(e0[other].mean()), median=float(np.median(e0[other]))),
                         after=dict(mean=float(e1[other].mean()), median=float(np.median(e1[other]))),
                         difference=float(T.d.mean()), interval=[float(lo), float(hi)], improves=bool(hi < 0), by_charge=by)
    out["G3"] = out["frozen"]["improves"]
    return out
