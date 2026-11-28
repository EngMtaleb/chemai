"""Phase 4: the real pilot data. Rules: PROGRAM.md, section 8."""
import os, sys, warnings
import numpy as np, pandas as pd
import fccsim as S, world as W

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUTPUTS = ["gas", "lpg", "gasoline", "diesel", "coke", "n_paraffins", "iso_paraffins", "olefins", "naphthenes", "aromatics"]
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


# ------------------------------------------------------------------------------------------- data preparation (run once, from the repository)
def bulk(products, prop):
    """The ten bulk outputs from the 129 product molecules, as in Bulk_prop.py of the source repository."""
    BP, PIONA, mw = prop[0], prop[1], prop[2]
    f = products * mw; f = f / f.sum(1, keepdims=True)
    gas, lpg, gasol, dies = (BP > 0) & (BP < 220), (BP > 220) & (BP < 280), (BP > 280) & (BP < 473.15), (BP > 473.15) & (BP < 623.15)
    frac = np.c_[f[:, gas].sum(1), f[:, lpg].sum(1), f[:, gasol].sum(1), f[:, dies].sum(1)]
    frac = 100 * np.c_[frac, 1 - frac.sum(1)]
    pi = np.column_stack([f[:, gasol & (PIONA == j)].sum(1) for j in (1, 2, 3, 4, 5)])
    return np.c_[frac, 100 * pi / pi.sum(1, keepdims=True)]


def prepare(repo):
    lab, pil = os.path.join(repo, "lab scale model"), os.path.join(repo, "pilot scale model v2")
    X = pd.read_csv(os.path.join(pil, "input_test_pilot.csv"), header=None); Y = pd.read_csv(os.path.join(pil, "targets_test_pilot.csv"), header=None)
    P = pd.DataFrame(np.c_[X.iloc[:, :4], Y], columns=["c1", "c2", "c3", "c4"] + OUTPUTS); P.to_csv(os.path.join(DATA, "pilot15_real.csv"), index=False)
    parts = []
    for tag, fx, fy in (("generated_982", "FeedMoleculeContent_pilot_prop.csv", "ProductBulkProperty_pilot_prop.csv"), ("train_48", "input_train_pilot.csv", "targets_train_pilot.csv"),
                        ("validation_12", "input_validation_pilot.csv", "targets_validation_pilot.csv")):
        gx = pd.read_csv(os.path.join(pil, fx), header=None); gy = pd.read_csv(os.path.join(pil, fy), header=None)
        g = pd.DataFrame(np.c_[gx.iloc[:, :4], gy], columns=["c1", "c2", "c3", "c4"] + OUTPUTS); g.insert(0, "set", tag); parts.append(g)
    pd.concat(parts).round(4).to_csv(os.path.join(DATA, "pilot_generated.csv"), index=False)
    prop = pd.read_csv(os.path.join(pil, "mol_property.csv"), header=None).to_numpy(float)
    LX = pd.read_csv(os.path.join(lab, "FeedMoleculeContent_lab.csv"), header=None).to_numpy(float)
    LY = pd.read_csv(os.path.join(lab, "ProductMoleculeContent_lab.csv"), header=None).to_numpy(float)
    F = LX[:, 4:] - LX[:, 4:].mean(0)
    U, s, Vt = np.linalg.svd(F, full_matrices=False)
    L = pd.DataFrame(np.c_[LX[:, 1:4], U[:, :20] * s[:20], bulk(LY, prop), bulk(LX[:, 4:], prop)],
                     columns=["c2", "c3", "c4"] + [f"feed{i}" for i in range(20)] + OUTPUTS + ["feed_" + o for o in OUTPUTS])
    L.round(5).to_csv(os.path.join(DATA, "lab_simulated_bulk.csv"), index=False)
    return P.shape, L.shape


# ------------------------------------------------------------------------------------------- part A
def load_pilot():
    P = pd.read_csv(os.path.join(DATA, "pilot15_real.csv"))
    X = P[["c1", "c2", "c4"]].to_numpy(float)
    return (X - X.mean(0)) / X.std(0), P[OUTPUTS].to_numpy(float), P


def sim_directions(r=2):
    """The r combinations of the ten outputs that the conditions move most in the laboratory simulation (feed held fixed)."""
    L = pd.read_csv(os.path.join(DATA, "lab_simulated_bulk.csv"))
    C = L[["c2", "c3", "c4"]].to_numpy(); C = (C - C.mean(0)) / C.std(0)
    A = np.c_[np.ones(len(L)), C, L[[f"feed{i}" for i in range(20)]].to_numpy()]
    B = np.linalg.lstsq(A, L[OUTPUTS].to_numpy(), rcond=None)[0][1:4]          # (3 conditions, 10 outputs), per standard deviation
    U, s, Vt = np.linalg.svd(B, full_matrices=False)
    return Vt[:r].T, s, B


def _ridge_loo(X, Y, alphas=ALPHAS):
    """Ridge on centred data with the strength chosen by leave-one-out inside the shown runs (one strength for all columns)."""
    xm, ym = X.mean(0), Y.mean(0); Xc, Yc = X - xm, Y - ym
    best, best_e = None, np.inf
    for a in alphas:
        Hm = Xc @ np.linalg.solve(Xc.T @ Xc + a * np.eye(X.shape[1]), Xc.T) + 1.0 / len(X)
        e = (((Yc - (Hm - 1.0 / len(X)) @ Yc) / (1 - np.diag(Hm))[:, None]) ** 2).mean()
        if e < best_e: best, best_e = a, e
    B = np.linalg.solve(Xc.T @ Xc + best * np.eye(X.shape[1]), Xc.T @ Yc)
    return lambda Xn: ym + (Xn - xm) @ B


def m_mean(Xs, Ys, Xh): return np.tile(Ys.mean(0), (len(Xh), 1))
def m_linear(Xs, Ys, Xh): return _ridge_loo(Xs, Ys)(Xh)


def m_gp(Xs, Ys, Xh, length=2.0, noise=0.5):
    k = lambda A, B: np.exp(-0.5 * ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1) / length ** 2)
    ym = Ys.mean(0)
    return ym + k(Xh, Xs) @ np.linalg.solve(k(Xs, Xs) * (1 - noise) + noise * np.eye(len(Xs)), Ys - ym) * (1 - noise)


def make_directions(D):
    def f(Xs, Ys, Xh):
        ym = Ys.mean(0)
        return ym + (_ridge_loo(Xs, (Ys - ym) @ D)(Xh)) @ D.T
    return f


def m_own(Xs, Ys, Xh, r=2):
    ym = Ys.mean(0)
    D = np.linalg.svd(Ys - ym, full_matrices=False)[2][:r].T
    return ym + (_ridge_loo(Xs, (Ys - ym) @ D)(Xh)) @ D.T


def methods():
    return {"M: simple rule, mean of shown runs": m_mean, "L: linear ridge": m_linear, "G: Gaussian process, preset smoothness": m_gp,
            "S: directions from simulation (ours)": make_directions(sim_directions()[0]), "R: directions from the shown runs": m_own}


def show_k(ks=(5, 8, 11), splits=300, seed=0):
    X, Y, _ = load_pilot()
    M = methods(); rng = np.random.default_rng(seed); rows = []
    for k in ks:
        for s in range(splits):
            sh = rng.choice(len(X), k, replace=False); hi = np.setdiff1d(np.arange(len(X)), sh)
            for name, f in M.items():
                e = np.abs(f(X[sh], Y[sh], X[hi]) - Y[hi])
                rows.append(dict(k=k, split=s, method=name, error=e.mean(), **dict(zip(OUTPUTS, e.mean(0)))))
    for i in range(len(X)):
        sh = np.setdiff1d(np.arange(len(X)), [i])
        for name, f in M.items():
            e = np.abs(f(X[sh], Y[sh], X[[i]]) - Y[[i]])
            rows.append(dict(k=14, split=i, method=name, error=e.mean(), **dict(zip(OUTPUTS, e.mean(0)))))
    return pd.DataFrame(rows)


def table_a(D, ref="M: simple rule, mean of shown runs"):
    T = D.groupby(["method", "k"]).error.mean().unstack("k")
    Wd = D.pivot_table(index=["k", "split"], columns="method", values="error")
    rows = {}
    for m in T.index:
        d = Wd[ref] - Wd[m]
        rows[m] = {f"gain % at {k}": 100 * d.loc[k].mean() / Wd[ref].loc[k].mean() for k in T.columns}
        rows[m].update({f"gain/se at {k}": (d.loc[k].mean() / d.loc[k].sem()) if d.loc[k].std() > 0 else 0.0 for k in T.columns})
    return T, pd.DataFrame(rows).T


def noise_floor():
    _, Y, P = load_pilot()
    pairs = [(0, 9), (5, 10)]
    d = np.array([np.abs(Y[a] - Y[b]) for a, b in pairs])
    return dict(pairs=[(P.iloc[a][["c1", "c2", "c4"]].tolist(), P.iloc[b][["c1", "c2", "c4"]].tolist()) for a, b in pairs],
                mean_abs_difference=d.mean(1), single_run_error=float(d.mean() / np.sqrt(2)), by_output=dict(zip(OUTPUTS, (d.mean(0) / np.sqrt(2)).round(2))))


def lookup():
    """A2: for each real point, the nearest generated row (conditions scaled by the range of the real points)."""
    _, Y, P = load_pilot()
    G = pd.read_csv(os.path.join(DATA, "pilot_generated.csv"))
    X = P[["c1", "c2", "c4"]].to_numpy(float); rg = X.max(0) - X.min(0)
    out = {}
    for tag, g in list(G.groupby("set")) + [("all generated rows", G)]:
        gx, gy = g[["c1", "c2", "c4"]].to_numpy(float), g[OUTPUTS].to_numpy(float)
        d = np.sqrt((((X[:, None, :] - gx[None, :, :]) / rg) ** 2).sum(-1))
        j = d.argmin(1)
        out[tag] = dict(rows=len(g), error=float(np.abs(gy[j] - Y).mean()), median_distance_pct_of_range=float(100 * np.median(d.min(1))),
                        points_within_1pct=int((d.min(1) < 0.01).sum()))
    return pd.DataFrame(out).T


# ------------------------------------------------------------------------------------------- part B
TU = ["gas", "gasoline", "lco", "residue", "coke"]


def load_tuwien():
    """Individual measurements of the TU Wien file: condition name, bio-oil, share, temperature, five yields (wt%)."""
    import openpyxl, re
    wb = openpyxl.load_workbook(os.path.join(DATA, "pilot_vgo_cofeed_tuwien.xlsx"), data_only=True)
    rows, seen = [], set()
    for sh in ("SDPO", "SPO"):
        R = list(wb[sh].iter_rows(values_only=True))
        start = [i for i, r in enumerate(R) if r[1] == "measurements of experiments"][0]
        block550 = True
        for r in R[start + 1:]:
            if r[1] is None or not isinstance(r[2], (int, float)): break
            v = tuple(round(float(x), 3) for x in r[2:7]); name = re.sub(r"_\d+$", "", str(r[1]))
            share = 10 if "10" in name.replace("2.0", "") else 5 if "5" in name.replace("2.0", "").replace("550", "").replace("530", "") else 0
            gas = v[0]
            if share == 0: temp = 550 if gas > 42 else 530                       # the SPO sheet repeats the base rows without the suffix
            else: temp = 530 if "530" in name else 550
            if v in seen: continue
            seen.add(v)
            rows.append(dict(oil="VGO" if share == 0 else sh, share=share, temp=temp, **dict(zip(TU, v))))
    return pd.DataFrame(rows)


def sim_temperature(cat_oil=None):
    """Yields of the published model at 986 and 1022 degF, mapped to the five TU Wien yields. cat_oil=None: unit heat balance."""
    out = []
    for Tr in (986.0, 1022.0):
        c = W.BASE.copy(); c[0] = Tr
        if cat_oil is not None:                                       # regenerator temperature that gives this catalyst-to-oil ratio
            g = 1.0
            heat = 172.7 + 3.0 * (Tr - 999.0) + 0.81 * (Tr - 999.0) + 309.0 - 0.82 * (c[1] - 700.0)
            c[2] = Tr + heat / (0.31 * cat_oil)
        Y, co = W.settled(c)
        y = Y[0]; out.append(np.r_[y[0] + y[1], y[2], y[3], y[4], y[5], co[0]])
    return np.array(out)


def part_b():
    T = load_tuwien()
    g = T.groupby(["oil", "share", "temp"])[TU]
    mean, sem, n = g.mean(), g.sem(), g.size()
    base = mean.loc["VGO", 0]
    d_meas = base.loc[550] - base.loc[530]
    d_se = np.sqrt(sem.loc[("VGO", 0, 550)] ** 2 + sem.loc[("VGO", 0, 530)] ** 2)
    hb, fx = sim_temperature(), sim_temperature(cat_oil=5.008)
    B1 = pd.DataFrame({"measured change": d_meas, "its standard error": d_se, "simulator, fixed catalyst-to-oil": fx[1, :5] - fx[0, :5],
                       "simulator, heat balance": hb[1, :5] - hb[0, :5]})
    B1["measured level 530"] = base.loc[530]; B1["simulator level 986 F"] = fx[0, :5]
    rows = []
    for oil in ("SDPO", "SPO"):
        for share in (5, 10):
            for target, other in ((550, 530), (530, 550)):
                pred = base.loc[target] + (mean.loc[(oil, share, other)] - base.loc[other])
                noise = np.sqrt(sem.loc[("VGO", 0, target)] ** 2 + sem.loc[("VGO", 0, other)] ** 2 + sem.loc[(oil, share, other)] ** 2 + sem.loc[(oil, share, target)] ** 2)
                e = (pred - mean.loc[(oil, share, target)])
                rows.append(dict(oil=oil, share=share, target=target, **{k: e[k] for k in TU}, error=np.abs(e).mean(), expected_from_noise=(0.798 * noise).mean(),
                                 no_shift=np.abs(base.loc[target] - mean.loc[(oil, share, target)]).mean()))
    return dict(measurements=len(T), conditions=len(n), B1=B1, B2=pd.DataFrame(rows))


def figure(D, B1, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"M: simple rule, mean of shown runs": "#2a78d6", "L: linear ridge": "#1baf7a", "G: Gaussian process, preset smoothness": "#eda100",
           "S: directions from simulation (ours)": "#eb6834", "R: directions from the shown runs": "#e87ba4"}
    T = D.groupby(["method", "k"]).error.mean().unstack("k")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    a = ax[0]
    for m, c in col.items():
        a.plot(range(len(T.columns)), T.loc[m], "-o", color=c, lw=2, ms=5, label=m)
    a.set_xticks(range(len(T.columns))); a.set_xticklabels([str(k) if k < 14 else "14 (leave one out)" for k in T.columns])
    nf = noise_floor()["single_run_error"]
    a.axhline(nf, color="#52514e", lw=1, ls="--"); a.text(0, nf - 0.022, "run-to-run scatter (two near-repeat pairs)", ha="left", fontsize=8, color="#52514e")
    a.axhline(0.3, color="#52514e", lw=1, ls=":"); a.text(len(T.columns) - 1, 0.308, "published figure", ha="right", fontsize=8, color="#52514e")
    a.set_ylim(0.25, 0.85); a.set_xlabel("real pilot runs shown (of 15)", fontsize=9); a.set_ylabel("mean error of the hidden runs, wt%", fontsize=9)
    a.set_title("15 real pilot runs (naphtha): shown runs against hidden runs", fontsize=10, loc="left"); a.legend(fontsize=8, frameon=False, loc="upper right")
    b = ax[1]; x = np.arange(5); w = 0.26
    b.bar(x - w, B1["measured change"], w, yerr=2 * B1["its standard error"], color="#0b0b0b", label="measured, real VGO pilot (bar: 2 standard errors)", error_kw=dict(lw=1, ecolor="#52514e"))
    b.bar(x, B1["simulator, fixed catalyst-to-oil"], w, color="#2a78d6", label="simulator, fixed catalyst-to-oil ratio")
    b.bar(x + w, B1["simulator, heat balance"], w, color="#eb6834", label="simulator, unit heat balance")
    b.axhline(0, color="#52514e", lw=0.8); b.set_xticks(x); b.set_xticklabels(["gas", "gasoline", "LCO", "residue", "coke"])
    b.set_ylabel("change of yield from 530 to 550 °C, wt%", fontsize=9); b.set_title("Is the simulator's response to temperature realistic?", fontsize=10, loc="left"); b.legend(fontsize=8, frameon=False, loc="upper right")
    for a in ax:
        a.grid(alpha=0.25); a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=8, colors="#52514e")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(out_dir=os.path.join(HERE, "out"), test=False):
    os.makedirs(out_dir, exist_ok=True)
    D = show_k(splits=20 if test else 300)
    D.to_csv(os.path.join(out_dir, "phase4_show_k.csv"), index=False)
    res = dict(noise=noise_floor(), lookup=lookup(), show_k=D, directions=sim_directions(), **part_b())
    res["table"], res["gains"] = table_a(D)
    res["figure"] = os.path.join(out_dir, "fig4_real_data.png")
    figure(D, res["B1"], res["figure"])
    return res
