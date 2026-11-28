"""Project 8, phase 3: what the atomic energies control in the microkinetic model.

S1  sensitivity of the rate, the calibrated error and the H2 order to each transition state and
    each adsorbed intermediate.
S2  random energy errors of a given size on all of them at once (the size measured for the
    universal atomic model in project 7 is 0.085 eV).
S3  one structural number, the Zn coverage, chosen on training experiments only.

    python atoms.py MODEL_TABLE_CSV OUT_DIR
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import classic
import micro

EV = 96.485                                            # kJ/mol per eV
ADSORBED = [n for n in micro.SURF if not n.startswith("*")]
SIZES = (0.02, 0.05, 0.085, 0.15)
_U = None


def _load(path):
    global _U
    if _U is None:
        _U = classic.load(path)
    return _U


def summary(U, raw):
    row, fp, cal = micro.score(U, raw, "")
    return dict(level=row["absolute_ratio"], median=row["median"], within20=row["within20"], **{k: fp[k] for k in ("Ea_kJ", "n_co", "n_co2", "n_h2")})


def sensitivity(U, delta=1.0):
    """Central differences with a 1 kJ/mol step; rate control is taken at the reference point."""
    ref = (U.ref_point == 1).to_numpy()
    rt = micro.R * U.t_k.to_numpy()
    rows = []
    items = [("transition state", s[0], f"R{s[0]}: {s[1]} = {s[2]}") for s in micro.STEPS] + [("adsorbed species", n, n) for n in ADSORBED]
    for kind, key, label in items:
        kw = (lambda d: dict(shift={key: d})) if kind == "transition state" else (lambda d: dict(species={key: d}))
        up, dn = micro.predict(U, **kw(delta)).rate.to_numpy(), micro.predict(U, **kw(-delta)).rate.to_numpy()
        su, sd = summary(U, up), summary(U, dn)
        rows.append(dict(kind=kind, item=label,
                         rate_control=float(np.mean((-rt * (np.log(up) - np.log(dn)) / (2 * delta))[ref])),
                         d_median_per_10kJ=(su["median"] - sd["median"]) / (2 * delta) * 10,
                         d_h2_order_per_10kJ=(su["n_h2"] - sd["n_h2"]) / (2 * delta) * 10,
                         d_Ea_per_10kJ=(su["Ea_kJ"] - sd["Ea_kJ"]) / (2 * delta) * 10))
    return pd.DataFrame(rows)


def _draw(args):
    path, size, seed = args
    U = _load(path)
    rng = np.random.default_rng(seed)
    ts = {s[0]: float(v) for s, v in zip(micro.STEPS, rng.normal(0, size * EV, micro.N_R))}
    sp = {n: float(v) for n, v in zip(ADSORBED, rng.normal(0, size * EV, len(ADSORBED)))}
    try:
        P = micro.predict(U, shift=ts, species=sp)
        raw = P.rate.to_numpy()
        if not np.all(np.isfinite(raw)) or np.any(raw <= 0) or P.residual.max() > 1e-6:
            return dict(size=size, seed=seed, ok=False)
        return dict(size=size, seed=seed, ok=True, **summary(U, raw))
    except Exception:                                   # a draw that cannot be solved is counted, not hidden
        return dict(size=size, seed=seed, ok=False)


def inject(path, n=400, sizes=SIZES, workers=4):
    jobs = [(path, s, 1000 * i + j) for i, s in enumerate(sizes) for j in range(n)]
    with ProcessPoolExecutor(workers) as ex:
        return pd.DataFrame(list(ex.map(_draw, jobs, chunksize=8)))


def inject_table(D, null=51.36):
    rows = []
    for size, g in D.groupby("size"):
        ok = g[g.ok]
        rows.append(dict(size_eV=size, draws=len(g), solved=len(ok),
                         level_p05=ok.level.quantile(0.05), level_p50=ok.level.median(), level_p95=ok.level.quantile(0.95),
                         median_error_p50=ok["median"].median(), median_error_p90=ok["median"].quantile(0.9),
                         beat_null=float((ok["median"] < null).sum() / len(g)),
                         h2_order_p05=ok.n_h2.quantile(0.05), h2_order_p95=ok.n_h2.quantile(0.95),
                         Ea_p05=ok.Ea_kJ.quantile(0.05), Ea_p95=ok.Ea_kJ.quantile(0.95)))
    T = pd.DataFrame(rows)
    T["survives"] = (T.beat_null >= 0.80) & (T.median_error_p50 <= 30)
    return T


def zinc_from_reactor(U, grid=None, n_boot=2000, seed=0):
    """Zn coverage chosen on the other experiments; the held-out experiment is then predicted."""
    grid = np.round(np.arange(0.05, 0.951, 0.05), 2) if grid is None else grid
    truth = U.rate_fresh.to_numpy()
    test = (U.ref_point == 0).to_numpy()
    cal = {float(g): classic.calibrated(micro.predict(U, phi=float(g)).rate.to_numpy(), U) for g in grid}
    err = {g: 100 * np.abs(c / truth - 1) for g, c in cal.items()}
    out, chosen = np.full(len(U), np.nan), {}
    for e in U[test].eid.unique():
        train = test & (U.eid != e).to_numpy()
        best = min(cal, key=lambda g: np.median(err[g][train]))
        chosen[e] = best
        hold = test & (U.eid == e).to_numpy()
        out[hold] = cal[best][hold]
    return out, chosen, {g: float(np.median(err[g][test])) for g in cal}


def paired(U, a, b, n=2000, seed=0):
    """Mean absolute % error of a minus b, resampling whole experiments."""
    test = (U.ref_point == 0).to_numpy()
    truth = U.rate_fresh.to_numpy()
    ea, eb = 100 * np.abs(a / truth - 1), 100 * np.abs(b / truth - 1)
    T = pd.DataFrame(dict(eid=U.eid[test], d=(ea - eb)[test]))
    groups = [g.d.to_numpy() for _, g in T.groupby("eid")]
    rng = np.random.default_rng(seed)
    means = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
    return float(T.d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main(path, out_dir=None, n=400, workers=4, quiet=False):
    U = _load(path)
    S = sensitivity(U)
    D = inject(path, n=n, workers=workers)
    T = inject_table(D)
    hyb, chosen, by_grid = zinc_from_reactor(U)
    test = (U.ref_point == 0).to_numpy()
    truth = U.rate_fresh.to_numpy()
    _, _, d1 = classic.main(path, None, quiet=True)
    graaf, power = d1["Graaf 1988"].to_numpy(), d1["power law"].to_numpy()
    H = dict(model="microkinetic + Zn coverage from the reactor, one experiment out", **classic.err(hyb[test], truth[test]))
    H["chosen_min"], H["chosen_max"] = min(chosen.values()), max(chosen.values())
    H["vs_graaf"] = paired(U, hyb, graaf)
    H["vs_power_law"] = paired(U, hyb, power)
    if not quiet:
        pd.set_option("display.width", 250)
        print("S1  the ten largest rate controls at the reference point")
        print(S.reindex(S.rate_control.abs().sort_values(ascending=False).index).head(10).round(3).to_string(index=False))
        print("\nS1  the six energies that move the H2 order most (per 10 kJ/mol)")
        print(S.reindex(S.d_h2_order_per_10kJ.abs().sort_values(ascending=False).index).head(6).round(3).to_string(index=False))
        print("\nS2  random energy errors on all transition states and adsorbed species")
        print(T.round(3).to_string(index=False))
        print("\nS3 ", {k: (np.round(v, 2) if not isinstance(v, str) else v) for k, v in H.items()})
    if out_dir:
        S.to_csv(f"{out_dir}/phase3_sensitivity.csv", index=False)
        D.to_csv(f"{out_dir}/phase3_draws.csv", index=False)
        T.to_csv(f"{out_dir}/phase3_injection.csv", index=False)
        pd.DataFrame([dict(zn=g, median_error=v) for g, v in by_grid.items()]).to_csv(f"{out_dir}/phase3_zinc_grid.csv", index=False)
        pd.DataFrame(dict(eid=U.eid, ref_point=U.ref_point, rate_fresh=truth, hybrid=hyb)).to_csv(f"{out_dir}/phase3_hybrid.csv", index=False)
    return S, D, T, H


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)


def figure(detail_csv, hybrid_csv, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = pd.read_csv(detail_csv)
    d["hybrid"] = pd.read_csv(hybrid_csv).hybrid
    t = d[d.ref_point == 0]
    lo, hi = t.rate_fresh.min() * 0.6, t.rate_fresh.max() * 1.6
    fig, ax = plt.subplots(figsize=(5.6, 5.3))
    x = np.array([lo, hi])
    ax.fill_between(x, 0.8 * x, 1.2 * x, color="#9aa5b1", alpha=0.25, lw=0, label="±20 %")
    ax.plot(x, x, color="#5c6670", lw=1)
    for name, col, mk, lab in (("microkinetic", "#b8457f", "D", "microkinetic, as published"),
                               ("Graaf 1988", "#2a6fb0", "o", "Graaf 1988, fitted law"),
                               ("hybrid", "#5f8a1f", "^", "microkinetic + one reactor number")):
        e = np.median(100 * np.abs(t[name] / t.rate_fresh - 1))
        ax.scatter(t.rate_fresh, t[name], s=30, color=col, marker=mk, edgecolor="white", linewidth=0.7,
                   label=f"{lab}  (median {e:.0f} %)", zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("Measured methanol rate at activity 1 (mol h$^{-1}$ kg$^{-1}$)")
    ax.set_ylabel("Predicted, one calibration number per charge")
    ax.set_title("Atomic model with one structural number from the reactor", loc="left", fontsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(alpha=0.25, which="both"); ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(path, dpi=160)
    return path


def by_charge(U, hybrid, published):
    """Median error of the two variants inside each catalyst charge."""
    truth, test = U.rate_fresh.to_numpy(), (U.ref_point == 0).to_numpy()
    rows = []
    for c in sorted(U.charge.unique()):
        m = test & (U.charge == c).to_numpy()
        if m.sum():
            rows.append(dict(charge=int(c), periods=int(m.sum()),
                             published=float(np.median(100 * np.abs(published[m] / truth[m] - 1))),
                             with_reactor_number=float(np.median(100 * np.abs(hybrid[m] / truth[m] - 1)))))
    return pd.DataFrame(rows)
