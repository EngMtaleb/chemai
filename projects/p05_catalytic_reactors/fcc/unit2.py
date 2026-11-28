"""Phase 6: a heat-balanced steady-state FCC unit in four relations, and catalyst selection on it (PROGRAM.md, section 13).
Units: lb, degF, BTU; temperatures in kinetics in kelvin."""
import numpy as np

C_CAT, H_COMB, AIR, CP_AIR, T_AIR, LOSS_REG = 0.275, 16750.0, 14.5, 0.26, 350.0, 300.0
H_CRACK, CP_FEED, Q_MISC, E_ACT = 250.0, 0.75, 45.0, 56.0e3
T_REF = 527.0 * 9 / 5 + 32                                           # degF, riser of the base point
BASE = dict(conversion=70.8, cat_oil=6.6, coke=4.4)                  # catalyst C in the refinery of the blind file
K0 = BASE["conversion"] / (100 - BASE["conversion"]) / BASE["cat_oil"]
D0 = BASE["coke"] / BASE["cat_oil"]


def _kelvin(f): return (np.asarray(f, float) - 32) * 5 / 9 + 273.15


def regenerator_temperature(dcoke, Trx):
    """Relations 2 and 4 with 3: the temperature difference regenerator - riser is set by delta coke alone."""
    h0 = H_COMB - LOSS_REG + AIR * CP_AIR * T_AIR                    # net heat per lb coke = h0 - AIR*CP_AIR*Treg
    return (Trx + dcoke * h0 / (100 * C_CAT)) / (1 + dcoke * AIR * CP_AIR / (100 * C_CAT))


def solve(activity=1.0, coke_factor=1.0, Trx=T_REF, Tfeed=None, iters=60):
    """Conversion, catalyst-to-oil ratio, coke and regenerator temperature. Arguments may be arrays."""
    Tfeed = T_FEED if Tfeed is None else Tfeed
    activity, coke_factor, Trx, Tfeed = np.broadcast_arrays(*[np.asarray(v, float) for v in (activity, coke_factor, Trx, Tfeed)])
    dcoke = D0 * coke_factor
    Treg = regenerator_temperature(dcoke, Trx)
    arr = np.exp(-E_ACT / 8.314 * (1 / _kelvin(Trx) - 1 / _kelvin(T_REF)))
    co = np.full(activity.shape, BASE["cat_oil"])
    Treg = np.maximum(Treg, Trx + 20.0)                              # guard for absurd inputs
    for _ in range(iters):                                           # relation 3 with relation 1 inside; a contraction
        k = K0 * activity * co * arr
        X = 100 * k / (1 + k)
        co = (CP_FEED * (Trx - Tfeed) + H_CRACK * X / 100 + Q_MISC) / (C_CAT * (Treg - Trx))
    k = K0 * activity * co * arr; X = 100 * k / (1 + k)
    return dict(conversion=X, cat_oil=co, coke=dcoke * co, regenerator=Treg, delta_coke=dcoke)


def _calibrate_feed():
    Treg = regenerator_temperature(D0, T_REF)
    q = BASE["cat_oil"] * C_CAT * (Treg - T_REF)
    return float(T_REF - (q - H_CRACK * BASE["conversion"] / 100 - Q_MISC) / CP_FEED)


T_FEED = _calibrate_feed()


def invert(conversion, cat_oil, coke, Trx=T_REF):
    """Unit-level factors of a catalyst from what the unit showed."""
    arr = np.exp(-E_ACT / 8.314 * (1 / _kelvin(Trx) - 1 / _kelvin(T_REF)))
    return (conversion / (100 - conversion)) / (K0 * cat_oil * arr), (coke / cat_oil) / D0


def rule_a(lk):
    """Laboratory activity at the catalyst-to-oil ratio of the incumbent (no heat balance)."""
    k = K0 * np.exp(lk) * BASE["cat_oil"]
    return 100 * k / (1 + k) - BASE["conversion"]


# ------------------------------------------------------------------------------------------- U1
def behaviour():
    import pandas as pd
    cases = {"base": {}, "riser 10 F hotter": dict(Trx=T_REF + 10), "feed 50 F hotter": dict(Tfeed=T_FEED + 50), "delta coke 10 % lower": dict(coke_factor=0.9),
             "activity 10 % higher": dict(activity=1.1)}
    return pd.DataFrame({k: {a: float(b) for a, b in solve(**v).items()} for k, v in cases.items()}).T


# ------------------------------------------------------------------------------------------- U2 (consistency with the opened refinery data)
def consistency(lab_scores, unit):
    """lab_scores: lk, ld per catalyst (log-ratios to C); unit: conversion, cat_oil, coke per catalyst. Leave one catalyst out."""
    import pandas as pd
    au, du = {}, {}
    for c in unit.index:
        a, d = invert(unit.conversion[c], unit.cat_oil[c], unit.coke[c]); au[c], du[c] = np.log(a), np.log(d)
    rows, factors = [], {}
    for t in ("B", "D", "G"):
        others = [c for c in ("B", "D", "G") if c != t]
        lam_k = sum(lab_scores.lk[c] * au[c] for c in others) / sum(lab_scores.lk[c] ** 2 for c in others)
        lam_d = sum(lab_scores.ld[c] * du[c] for c in others) / sum(lab_scores.ld[c] ** 2 for c in others)
        factors[t] = (lam_k, lam_d)
        cal = solve(np.exp(lam_k * lab_scores.lk[t]), np.exp(lam_d * lab_scores.ld[t])); b = solve(np.exp(lab_scores.lk[t]), np.exp(lab_scores.ld[t]))
        rows.append(dict(catalyst=t, conv_unit=unit.conversion[t] - unit.conversion["C"], conv_Z=0.0, conv_A=float(rule_a(lab_scores.lk[t])),
                         conv_B=float(b["conversion"] - BASE["conversion"]), conv_cal=float(cal["conversion"] - BASE["conversion"]),
                         co_unit=unit.cat_oil[t] / unit.cat_oil["C"], co_B=float(b["cat_oil"] / BASE["cat_oil"]), co_cal=float(cal["cat_oil"] / BASE["cat_oil"]),
                         dcoke_unit=np.exp(du[t]), dcoke_cal=float(np.exp(lam_d * lab_scores.ld[t])), activity_unit=np.exp(au[t]), activity_cal=float(np.exp(lam_k * lab_scores.lk[t]))))
    return pd.DataFrame(rows).set_index("catalyst"), factors, (au, du)


# ------------------------------------------------------------------------------------------- U3 (catalyst selection in simulation)
SD = dict(lk=0.25, ld=0.35, lab_k=0.03, lab_d=0.10, dev=0.03, unit_conv=1.0, unit_ratio=0.03, lam=0.35)
CENTRE = (0.5, 0.3)


def refinery(rng, n_changes, centre=CENTRE, rho=0.0):
    """One refinery: its two carry-over factors, n past catalyst changes and one new catalyst (all relative to the incumbent).
    rho: how strongly laboratory activity and laboratory delta coke of a catalyst go together."""
    lam = np.array(centre) * np.exp(rng.normal(0, SD["lam"], 2))
    m = n_changes + 1
    lk, z = rng.normal(0, SD["lk"], m), rng.normal(0, 1, m)
    ld = SD["ld"] * (rho * lk / SD["lk"] + np.sqrt(1 - rho ** 2) * z)
    au = lam[0] * lk + rng.normal(0, SD["dev"], m); du = lam[1] * ld + rng.normal(0, SD["dev"], m)
    out = solve(np.exp(au), np.exp(du))
    truth = out["conversion"] - BASE["conversion"]
    lab_k, lab_d = lk + rng.normal(0, SD["lab_k"], m), ld + rng.normal(0, SD["lab_d"], m)
    conv_m = out["conversion"] + rng.normal(0, SD["unit_conv"], m)
    co_m = out["cat_oil"] * np.exp(rng.normal(0, SD["unit_ratio"], m)); coke_m = out["coke"] * np.exp(rng.normal(0, SD["unit_ratio"], m))
    a_m, d_m = invert(np.clip(conv_m, 5, 95), co_m, coke_m)
    return dict(lam=lam, lab_k=lab_k, lab_d=lab_d, au_meas=np.log(a_m), du_meas=np.log(d_m), truth=truth, n=n_changes)


def noise_of_unit_factors():
    """How uncertain the unit-level log-factors read from one catalyst change are (propagated once, at the base point)."""
    rng = np.random.default_rng(0); n = 20000
    conv = BASE["conversion"] + rng.normal(0, SD["unit_conv"], n); co = BASE["cat_oil"] * np.exp(rng.normal(0, SD["unit_ratio"], n)); ck = BASE["coke"] * np.exp(rng.normal(0, SD["unit_ratio"], n))
    a, d = invert(conv, co, ck)
    return float(np.log(a).std()), float(np.log(d).std())


def learn_expectations(n=4000, seed=77, centre=CENTRE):
    """What other simulated refineries teach: mean and spread of the two carry-over factors."""
    rng = np.random.default_rng(seed)
    lam = np.array(centre) * np.exp(rng.normal(0, SD["lam"], (n, 2)))
    return lam.mean(0), lam.std(0)


def judge(R, prior, sig, draws=400, rng=None):
    """All methods for the new catalyst (last entry) of refinery R. Returns predictions of the conversion difference."""
    n = R["n"]; lk, ld = R["lab_k"][-1], R["lab_d"][-1]
    out = {"Z: no difference": 0.0, "A: laboratory, same catalyst-to-oil": float(rule_a(lk)),
           "B: laboratory at heat balance, factors 1": float(solve(np.exp(lk), np.exp(ld))["conversion"] - BASE["conversion"])}
    pm, ps = prior
    post = []
    for x, y, s, m0, s0 in ((R["lab_k"][:n], R["au_meas"][:n], sig[0], pm[0], ps[0]), (R["lab_d"][:n], R["du_meas"][:n], sig[1], pm[1], ps[1])):
        s2 = s ** 2 + SD["dev"] ** 2
        if n:
            sxx, sxy = float(x @ x), float(x @ y)
            ls = float(np.clip(sxy / sxx, 0.0, 1.5)) if sxx > 0 else 1.0     # a fitted factor outside 0-1.5 is not believed
            prec = 1 / s0 ** 2 + sxx / s2
            post.append((ls, (m0 / s0 ** 2 + sxy / s2) / prec, np.sqrt(1 / prec)))
        else:
            post.append((np.nan, m0, s0))
    if n:
        out["B-cal: factors fitted on the refinery's own changes"] = float(solve(np.exp(post[0][0] * lk), np.exp(post[1][0] * ld))["conversion"] - BASE["conversion"])
    rng = np.random.default_rng(0) if rng is None else rng
    lam_k = rng.normal(post[0][1], post[0][2], draws); lam_d = rng.normal(post[1][1], post[1][2], draws)
    lk_t = lk + rng.normal(0, SD["lab_k"], draws); ld_t = ld + rng.normal(0, SD["lab_d"], draws)
    d = solve(np.exp(lam_k * lk_t + rng.normal(0, SD["dev"], draws)), np.exp(lam_d * ld_t + rng.normal(0, SD["dev"], draws)))["conversion"] - BASE["conversion"]
    out["ours: expectations from other refineries, updated"] = float(d.mean())
    return out, (float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95)), float((d > 0).mean()))


def selection_study(refineries=2000, ns=(0, 1, 2, 3, 5), centre=CENTRE, prior_centre=CENTRE, seed=1, rho=0.0):
    import pandas as pd
    prior, sig = learn_expectations(centre=prior_centre), noise_of_unit_factors()
    rows = []
    for n in ns:
        rng = np.random.default_rng(seed + 1000 * n)
        for i in range(refineries):
            R = refinery(rng, n, centre, rho); t = R["truth"][-1]
            pred, (lo, hi, pb) = judge(R, prior, sig, rng=rng)
            for m, p in pred.items():
                rows.append(dict(n=n, method=m, error=abs(p - t), truth=abs(t), call_right=float((p > 0) == (t > 0)) if abs(t) > 0.5 else np.nan,
                                 inside=float(lo <= t <= hi) if m.startswith("ours") else np.nan, width=hi - lo if m.startswith("ours") else np.nan))
    D = pd.DataFrame(rows)
    T = D.groupby(["method", "n"]).error.mean().unstack("n")
    C = D.groupby(["method", "n"]).call_right.mean().unstack("n")
    cov = D[D.method.str.startswith("ours")].groupby("n")[["inside", "width"]].mean()
    return T, C, cov, D


WORLDS = {"independent (as written)": dict(), "activity and coke go together": dict(rho=0.8),
          "wrong expectations, independent": dict(centre=(0.8, 0.6)), "wrong expectations, together": dict(centre=(0.8, 0.6), rho=0.8)}
OURS, BCAL, ZERO = "ours: expectations from other refineries, updated", "B-cal: factors fitted on the refinery's own changes", "Z: no difference"


def figure(C, T, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    a = ax[0]; x = np.arange(len(C)); w = 0.2
    for j, (col, lab, c) in enumerate((("conv_unit", "commercial unit", "#0b0b0b"), ("conv_A", "rule A: laboratory, same catalyst-to-oil", "#2a78d6"),
                                       ("conv_B", "rule B: laboratory at heat balance, as measured", "#1baf7a"), ("conv_cal", "heat balance with carry-over factors from the other catalysts", "#eb6834"))):
        a.bar(x + (j - 1.5) * w, C[col], w, color=c, label=lab)
    a.axhline(0, color="#52514e", lw=0.8); a.set_xticks(x); a.set_xticklabels(C.index); a.set_ylim(-9, 9.5)
    a.set_ylabel("conversion minus conversion of catalyst C, wt%", fontsize=9); a.set_xlabel("catalyst (real refinery; numbers already seen)", fontsize=9)
    a.set_title("Real refinery: laboratory differences carry over in part", fontsize=10, loc="left"); a.legend(fontsize=8, frameon=False, loc="upper left")
    b = ax[1]; ns = list(T.columns)
    for m, lab, c in ((ZERO, "no difference", "#52514e"), ("A: laboratory, same catalyst-to-oil", "rule A", "#2a78d6"), ("B: laboratory at heat balance, factors 1", "rule B, as measured", "#1baf7a"),
                      (BCAL, "factors fitted on the refinery's own changes", "#eda100"), (OURS, "ours: expectations from other refineries, updated", "#eb6834")):
        b.plot(range(len(ns)), T.loc[m], "-o", color=c, lw=2, ms=5, label=lab)
    b.set_xticks(range(len(ns))); b.set_xticklabels([str(n) for n in ns]); b.set_ylim(0, 5.6)
    b.set_xlabel("past catalyst changes on record at the refinery", fontsize=9); b.set_ylabel("error of the predicted conversion difference, wt%", fontsize=9)
    b.set_title("2 000 simulated refineries: judging a new catalyst from laboratory numbers", fontsize=10, loc="left"); b.legend(fontsize=8, frameon=False, loc="upper right")
    for a in ax:
        a.grid(alpha=0.25); a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=8, colors="#52514e")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(out_dir, test=False):
    import os, pandas as pd, scout as Sc, blind
    os.makedirs(out_dir, exist_ok=True)
    res = dict(behaviour=behaviour(), feed_temperature=T_FEED, worlds={})
    L, Un = blind.load(); sc, _ = Sc.scores(L)
    res["consistency"], res["factors"], _ = consistency(sc, Un[Un.table == 12].set_index("catalyst"))
    with np.errstate(all="ignore"):
        for name, kw in WORLDS.items():
            T, Cr, cov, D = selection_study(refineries=150 if test else 2000, **kw)
            res["worlds"][name] = dict(error=T, calls=100 * Cr, cover=cov, size=float(D[D.method == ZERO].error.mean()))
    res["figure"] = os.path.join(out_dir, "fig8_unit_model.png")
    figure(res["consistency"], res["worlds"]["activity and coke go together"]["error"], res["figure"])
    return res
