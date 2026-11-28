"""Project 8, phase 1: the bar. Do published rate laws, with their published parameters and no
fitting, describe the methanol rate measured in an independent open data set?

Truth: the steady periods of project 5 (gradientless reactor, so the rate is measured directly
and the gas composition is the one the catalyst sees).

    python classic.py MODEL_TABLE_CSV OUT_DIR
"""
import sys

import numpy as np
import pandas as pd

R = 8.314462  # J/mol/K
SPECIES = ["co", "co2", "h2", "h2o", "meoh"]


def k_eq(t):
    """Graaf et al. (1986) equilibrium constants, the same used in project 5."""
    return dict(co=10 ** (5139.0 / t - 12.621),          # CO + 2 H2 = CH3OH, bar^-2
                co2=10 ** (3066.0 / t - 10.592),         # CO2 + 3 H2 = CH3OH + H2O, bar^-2
                rwgs=10 ** (-2073.0 / t + 2.029))        # CO2 + H2 = CO + H2O


def graaf(t, p):
    """Graaf, Stamhuis, Beenackers, Chem. Eng. Sci. 43 (1988) 3185. mol CH3OH / kg / s."""
    a = lambda A, B: A * np.exp(B / (R * t))
    k_co2, k_rwgs, k_co = a(1.09e5, -87500), a(9.64e11, -152900), a(4.89e7, -113000)
    K_co, K_co2, K_w = a(2.16e-5, 46800), a(7.05e-7, 61700), a(6.37e-9, 84000)
    K = k_eq(t)
    den = (1 + K_co * p["co"] + K_co2 * p["co2"]) * (np.sqrt(p["h2"]) + K_w * p["h2o"])
    r_co = k_co * K_co * (p["co"] * p["h2"] ** 1.5 - p["meoh"] / (np.sqrt(p["h2"]) * K["co"])) / den
    r_co2 = k_co2 * K_co2 * (p["co2"] * p["h2"] ** 1.5 - p["meoh"] * p["h2o"] / (p["h2"] ** 1.5 * K["co2"])) / den
    return r_co + r_co2


def bussche(t, p):
    """Vanden Bussche and Froment, J. Catal. 161 (1996) 1. mol CH3OH / kg / s."""
    a = lambda A, B: A * np.exp(B / (R * t))
    k1 = a(1.07, 36696)
    K1, K2, K3 = 3453.38, a(0.499, 17197), a(6.62e-11, 124119)
    K = k_eq(t)
    den = 1 + K1 * p["h2o"] / p["h2"] + K2 * np.sqrt(p["h2"]) + K3 * p["h2o"]
    return k1 * p["co2"] * p["h2"] * (1 - p["meoh"] * p["h2o"] / (K["co2"] * p["h2"] ** 3 * p["co2"])) / den ** 3


MODELS = {"Graaf 1988": graaf, "Vanden Bussche-Froment 1996": bussche}


def load(path):
    D = pd.read_csv(path)
    L = D[D.activity.notna()]
    U = L[(L.settled == 1) & (L.feed_type == "co_and_co2")].reset_index(drop=True).copy()
    for c in ("co", "co2", "h2"):
        U["ln_p_" + c] = np.log(U[f"p_{c}_bar"])
    U["ln_eq"] = np.log((1 - U.eq_co).clip(lower=0.05))
    U["rate_fresh"] = U.rate_meoh_mol_h_kg / U.activity            # mol/h/kg at activity 1
    return U


def gas(U):
    return {s: U[f"p_{s}_bar"].clip(lower=1e-6).to_numpy() for s in SPECIES}


def calibrated(pred, U):
    """One number per charge, taken at that charge's reference condition only."""
    out = np.full(len(U), np.nan)
    for ch, g in U.groupby("charge"):
        ref = g[g.ref_point == 1]
        if len(ref):
            scale = np.exp(np.mean(np.log(ref.rate_fresh.to_numpy() / pred[ref.index])))
            out[g.index] = pred[g.index] * scale
    return out


def fingerprint(y_ln, U, charge_offsets):
    """The regression of project 5: ln(rate) - ln_eq on 1000/T and ln p; returns Ea and orders."""
    X = [U.inv_t.to_numpy(), U.ln_p_co.to_numpy(), U.ln_p_co2.to_numpy(), U.ln_p_h2.to_numpy()]
    cols = ["inv_t", "co", "co2", "h2"]
    if charge_offsets:
        for ch in sorted(U.charge.unique()):
            X.append((U.charge == ch).to_numpy(float))
    else:
        X.append(np.ones(len(U)))
    beta = np.linalg.lstsq(np.column_stack(X), y_ln - U.ln_eq.to_numpy(), rcond=None)[0]
    return dict(Ea_kJ=-R * beta[0], n_co=beta[1], n_co2=beta[2], n_h2=beta[3])


def power_law_loeo(U):
    """What fitting on this very catalyst achieves, one experiment left out at a time."""
    out = np.full(len(U), np.nan)
    y = np.log(U.rate_fresh.to_numpy())
    X = np.column_stack([U.inv_t, U.ln_p_co, U.ln_p_co2, U.ln_p_h2] + [(U.charge == c).astype(float) for c in sorted(U.charge.unique())])
    for e in U.eid.unique():
        te = (U.eid == e).to_numpy()
        b = np.linalg.lstsq(X[~te], (y - U.ln_eq.to_numpy())[~te], rcond=None)[0]
        out[te] = np.exp(X[te] @ b + U.ln_eq.to_numpy()[te])
    return out


def err(pred, truth):
    e = 100 * np.abs(pred / truth - 1)
    return dict(median=float(np.median(e)), mean=float(np.mean(e)), worst=float(np.max(e)),
                within20=float(np.mean(e <= 20)))


def main(path, out_dir=None, quiet=False):
    U = load(path)
    p, t = gas(U), U.t_k.to_numpy()
    test = (U.ref_point == 0).to_numpy()
    truth = U.rate_fresh.to_numpy()
    preds = {name: f(t, p) * 3600.0 for name, f in MODELS.items()}          # mol/h/kg
    rows, fp = [], [dict(model="measured (project 5 regression)", **fingerprint(np.log(truth), U, True))]
    null = calibrated(np.ones(len(U)), U)
    rows.append(dict(model="null rule: same rate as at the reference point", absolute_ratio=np.nan, **err(null[test], truth[test])))
    for name, raw in preds.items():
        ratio = raw[U.ref_point.to_numpy() == 1] / truth[U.ref_point.to_numpy() == 1]
        cal = calibrated(raw, U)
        rows.append(dict(model=name, absolute_ratio=float(np.exp(np.mean(np.log(ratio)))), **err(cal[test], truth[test])))
        fp.append(dict(model=name, **fingerprint(np.log(raw), U, False)))
    pl = power_law_loeo(U)
    rows.append(dict(model="fitted on this catalyst: power law, one experiment out", absolute_ratio=np.nan, **err(pl[test], truth[test])))
    scores, fps = pd.DataFrame(rows), pd.DataFrame(fp)
    detail = U[["segment_id", "eid", "charge", "ref_point", "t_reactor_c", "p_bar", "p_co_bar", "p_co2_bar", "p_h2_bar",
                "p_h2o_bar", "p_meoh_bar", "rate_fresh"]].copy()
    for name, raw in preds.items():
        detail[name] = calibrated(raw, U)
    detail["power law"] = pl
    if not quiet:
        pd.set_option("display.width", 220)
        print(f"{len(U)} settled periods, {int(test.sum())} away from the reference point in {U[test].eid.nunique()} experiments")
        print("\nRate away from the reference point, each law calibrated with one number per charge at the reference point (% error)")
        print(scores.round(2).to_string(index=False))
        print("\nKinetic fingerprint: the same regression applied to the measurements and to each law at the same conditions")
        print(fps.round(2).to_string(index=False))
    if out_dir:
        scores.to_csv(f"{out_dir}/phase1_scores.csv", index=False)
        fps.to_csv(f"{out_dir}/phase1_fingerprint.csv", index=False)
        detail.to_csv(f"{out_dir}/phase1_detail.csv", index=False)
    return scores, fps, detail


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)


def figure(detail_csv, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = pd.read_csv(detail_csv)
    t = d[d.ref_point == 0]
    lo, hi = t.rate_fresh.min() * 0.6, t.rate_fresh.max() * 1.6
    fig, ax = plt.subplots(figsize=(5.6, 5.3))
    x = np.array([lo, hi])
    ax.fill_between(x, 0.8 * x, 1.2 * x, color="#9aa5b1", alpha=0.25, lw=0, label="±20 %")
    ax.plot(x, x, color="#5c6670", lw=1)
    for name, col, mk in (("Vanden Bussche-Froment 1996", "#c98a2b", "s"), ("Graaf 1988", "#2a6fb0", "o"), ("power law", "#3d8f6b", "^")):
        e = np.median(100 * np.abs(t[name] / t.rate_fresh - 1))
        lab = {"power law": "fitted on this catalyst"}.get(name, name)
        ax.scatter(t.rate_fresh, t[name], s=30, color=col, marker=mk, edgecolor="white", linewidth=0.7,
                   label=f"{lab}  (median {e:.0f} %)", zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("Measured methanol rate at activity 1 (mol h$^{-1}$ kg$^{-1}$)")
    ax.set_ylabel("Predicted, one calibration number per charge")
    ax.set_title("Published rate laws on an independent open data set", loc="left", fontsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(alpha=0.25, which="both"); ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=160)
    return path
