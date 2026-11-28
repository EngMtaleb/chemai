"""Project 8, phase 5: atomic energies as prior knowledge, the reactor data as evidence.

Five energies move: stability of formate on Cu/Zn and on Cu, barriers of R11, R15 and R17. Each has
a Gaussian prior around the published value. Everything else in the microkinetic model stays.

    python hybrid.py MODEL_TABLE_CSV OUT_DIR
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import classic
import micro

EV = 96.485
PARAMS = [("species", "HCOO_b"), ("species", "HCOO_a"), ("barrier", 11), ("barrier", 15), ("barrier", 17)]
NAMES = ["formate on Cu/Zn", "formate on Cu", "barrier R11", "barrier R15", "barrier R17"]
PRIOR = 0.085 * EV           # kJ/mol
NOISE = 0.06                 # scatter of ln(rate)
_U = None


def _load(path):
    global _U
    if _U is None:
        _U = classic.load(path)
    return _U


def rates(U, theta):
    species = {k: float(v) for (kind, k), v in zip(PARAMS, theta) if kind == "species"}
    shift = {k: float(v) for (kind, k), v in zip(PARAMS, theta) if kind == "barrier"}
    return micro.predict(U, shift=shift, species=species).rate.to_numpy()


def residuals(theta, U, train):
    raw = rates(U, theta)
    if not np.all(np.isfinite(raw)) or np.any(raw <= 0):
        return np.full(int(train.sum()) + len(theta), 1e3)
    cal = classic.calibrated(raw, U)
    return np.concatenate([(np.log(cal) - np.log(U.rate_fresh.to_numpy()))[train] / NOISE, np.asarray(theta) / PRIOR])


def fit(U, train, start=None):
    x0 = np.zeros(len(PARAMS)) if start is None else np.asarray(start, float)
    sol = least_squares(residuals, x0, args=(U, train), x_scale=PRIOR, diff_step=1e-2, xtol=1e-4, ftol=1e-5, max_nfev=120)
    return sol.x, sol


def _fold(args):
    path, eid, start = args
    U = _load(path)
    test = (U.ref_point == 0).to_numpy()
    hold = test & (U.eid == eid).to_numpy()
    theta, _ = fit(U, test & ~hold, start)
    cal = classic.calibrated(rates(U, theta), U)
    return eid, theta.tolist(), cal[hold].tolist()


def checks(path, theta, grid=(0.6, 0.8, 1.0, 1.2, 1.5), log=print):
    """H5: the authors' own fixed-bed runs with the fitted shifts. H6: one catalyst charge left out."""
    U = _load(path)
    species = {k: float(v) for (kind, k), v in zip(PARAMS, theta) if kind == "species"}
    shift = {k: float(v) for (kind, k), v in zip(PARAMS, theta) if kind == "barrier"}

    def bed(n):
        d = micro.check_fixed_bed(shift=shift, species=species, n_sites=n)
        return dict(sites=n, methanol=float(d.meoh_err.mean()), within20=float((d.meoh_err <= 20).mean()),
                    ratio=float((d.meoh_model / d.meoh_measured).median()), co=float(d.co_err.mean()), co2=float(d.co2_err.mean()))
    out = dict(untouched=bed(micro.N_SITES))
    runs = [bed(n) for n in grid]
    best = min(runs, key=lambda r: r["methanol"])
    runs += [bed(round(best["sites"] + d, 2)) for d in (-0.1, 0.1)]
    out["refitted"] = min(runs, key=lambda r: r["methanol"])
    out["H5"] = bool(out["refitted"]["methanol"] <= 16.5)
    test, truth = (U.ref_point == 0).to_numpy(), U.rate_fresh.to_numpy()
    for c in (6, 5):
        hold = test & (U.charge == c).to_numpy()
        th, _ = fit(U, test & ~hold)
        e = 100 * np.abs(classic.calibrated(rates(U, th), U)[hold] / truth[hold] - 1)
        out[f"without_charge_{c}"] = dict(trained_on=int((test & ~hold).sum()), tested_on=int(hold.sum()), median=float(np.median(e)),
                                         mean=float(e.mean()), worst=float(e.max()))
    out["H6"] = bool(out["without_charge_6"]["median"] <= 10 and out["without_charge_5"]["median"] <= 10)
    return out


def figure(pred_csv, detail_csv, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = pd.read_csv(detail_csv)
    d["hybrid"] = pd.read_csv(pred_csv).left_out
    t = d[d.ref_point == 0]
    lo, hi = t.rate_fresh.min() * 0.6, t.rate_fresh.max() * 1.6
    fig, ax = plt.subplots(figsize=(5.6, 5.3))
    x = np.array([lo, hi])
    ax.fill_between(x, 0.8 * x, 1.2 * x, color="#9aa5b1", alpha=0.25, lw=0, label="±20 %")
    ax.plot(x, x, color="#5c6670", lw=1)
    for name, col, mk, lab in (("microkinetic", "#b8457f", "D", "microkinetic, as published"),
                               ("Graaf 1988", "#2a6fb0", "o", "Graaf 1988, fitted law"),
                               ("hybrid", "#5f8a1f", "s", "microkinetic, atoms + reactor")):
        e = np.median(100 * np.abs(t[name] / t.rate_fresh - 1))
        ax.scatter(t.rate_fresh, t[name], s=30, color=col, marker=mk, edgecolor="white", linewidth=0.7,
                   label=f"{lab}  (median {e:.0f} %)", zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("Measured methanol rate at activity 1 (mol h$^{-1}$ kg$^{-1}$)")
    ax.set_ylabel("Predicted, one calibration number per charge")
    ax.set_title("Atomic energies as prior, reactor data as evidence", loc="left", fontsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(alpha=0.25, which="both"); ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(path, dpi=160)
    return path


def main(path, out_dir=None, workers=2, quiet=False, max_folds=None):
    U = _load(path)
    test = (U.ref_point == 0).to_numpy()
    truth = U.rate_fresh.to_numpy()
    theta, sol = fit(U, test)
    raw = rates(U, theta)
    row, fp, cal = micro.score(U, raw, "microkinetic, five energies fitted on all periods")
    meas = classic.fingerprint(np.log(truth), U, True)
    v = micro.verdict(row, fp, meas)
    eids = list(U[test].eid.unique())[:max_folds]
    done = test & U.eid.isin(eids).to_numpy()
    out = np.full(len(U), np.nan)
    thetas = []
    with ProcessPoolExecutor(workers) as ex:
        for eid, th, pred in ex.map(_fold, [(path, e, theta.tolist()) for e in eids]):
            out[test & (U.eid == eid).to_numpy()] = pred
            thetas.append(th)
    loo = classic.err(out[done], truth[done])
    out_full = np.where(np.isfinite(out), out, cal)            # only relevant when max_folds cuts the test short
    _, _, d1 = classic.main(path, None, quiet=True)
    graaf, power = d1["Graaf 1988"].to_numpy(), d1["power law"].to_numpy()
    import atoms
    res = dict(theta_kJ=dict(zip(NAMES, np.round(theta, 2).tolist())), theta_eV=dict(zip(NAMES, np.round(theta / EV, 3).tolist())),
               theta_fold_min=dict(zip(NAMES, np.round(np.min(thetas, axis=0), 2).tolist())),
               theta_fold_max=dict(zip(NAMES, np.round(np.max(thetas, axis=0), 2).tolist())),
               all_periods=dict(median=row["median"], mean=row["mean"], worst=row["worst"], within20=row["within20"], level=row["absolute_ratio"]),
               fingerprint={k: float(fp[k]) for k in ("Ea_kJ", "n_co", "n_co2", "n_h2")}, left_out=loo,
               vs_graaf=atoms.paired(U, out_full, graaf), vs_power_law=atoms.paired(U, out_full, power),
               H1=bool(loo["median"] <= 10.0), H2=bool(v["M3_fingerprint"]), M3_parts={k: bool(x) for k, x in v["M3_parts"].items()},
               H3=bool(np.all(np.abs(theta) <= 2 * PRIOR)), formate_in_atomic_range=bool(4.7 <= theta[0] <= 12.9))
    res["H4"] = bool(res["vs_graaf"][2] < 0)
    if not quiet:
        for k, x in res.items():
            print(k, x)
    if out_dir:
        import json
        json.dump(res, open(f"{out_dir}/phase5_hybrid.json", "w"), indent=1)
        pd.DataFrame(dict(eid=U.eid, charge=U.charge, ref_point=U.ref_point, rate_fresh=truth, left_out=out, fitted_all=cal)).to_csv(f"{out_dir}/phase5_predictions.csv", index=False)
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
