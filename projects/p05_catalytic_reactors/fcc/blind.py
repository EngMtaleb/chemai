"""Phase 5b: the blind test, run once with the procedure frozen in scout.py (PROGRAM.md, section 10)."""
import os, itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import scout as Sc

HERE = os.path.dirname(os.path.abspath(__file__))
PRIVATE = os.path.join(HERE, "private")
CATS = ["B", "C", "D", "G"]


def load():
    L = pd.read_csv(os.path.join(PRIVATE, "stratiev_lab.csv")); U = pd.read_csv(os.path.join(PRIVATE, "stratiev_unit.csv"))
    return L, U


def order_pairs(score, truth):
    """Pairs of catalysts put in the same order by the score as by the commercial value."""
    rows = []
    for x, y in itertools.combinations(CATS, 2):
        rows.append(dict(pair=f"{x}-{y}", predicted=x if score[x] > score[y] else y, unit=x if truth[x] > truth[y] else y, margin_unit=abs(truth[x] - truth[y])))
    R = pd.DataFrame(rows); R["right"] = R.predicted == R.unit
    return R


def main():
    L, U = load()
    sc, dof = Sc.scores(L)
    U12 = U[U.table == 12].set_index("catalyst"); U11 = U[U.table == 11].set_index("catalyst")
    conv = U12.conversion; ref = conv["C"]
    res = dict(scores=sc, dof=dof)
    # M1
    res["M1"] = {r: order_pairs(sc[r], conv) for r in ("a", "b")}
    # M2
    rows = []
    for c in ("B", "D", "G"):
        a = Sc.conversion_shift(sc.loc[c, "a"], sc.loc[c, "se_a"], dof, ref); b = Sc.conversion_shift(sc.loc[c, "b"], sc.loc[c, "se_b"], dof, ref)
        rows.append(dict(catalyst=c, unit=conv[c] - ref, rule_Z=0.0, rule_A=a[0], rule_B=b[0], B_low=b[1], B_high=b[2]))
    M2 = pd.DataFrame(rows).set_index("catalyst"); res["M2"] = M2
    res["M2_error"] = {r: float(np.abs(M2[r] - M2.unit).mean()) for r in ("rule_Z", "rule_A", "rule_B")}
    # M3: Table 11, conversion = 100 - LCO - HCO - SLO
    c11 = 100 - U11.lco - U11.hco - U11.slo
    b = Sc.conversion_shift(sc.loc["B", "b"], sc.loc["B", "se_b"], dof, c11["C"]); a = Sc.conversion_shift(sc.loc["B", "a"], sc.loc["B", "se_a"], dof, c11["C"])
    res["M3"] = dict(unit=float(c11["B"] - c11["C"]), rule_A=float(a[0]), rule_B=float(b[0]), B_low=float(b[1]), B_high=float(b[2]),
                     gasoline_unit=float(U11.gasoline["B"] - U11.gasoline["C"]), dry_gas_unit=float(U11.dry_gas["B"] - U11.dry_gas["C"]))
    # M4
    res["M4_dcoke"] = order_pairs(sc["ld"], U12.dcoke); res["M4_cat_oil"] = order_pairs(-sc["ld"], U12.cat_oil)
    res["M4_size"] = pd.DataFrame(dict(lab_ratio_to_C=np.exp(sc["ld"]), unit_ratio_to_C=U12.dcoke / U12.dcoke["C"], unit_cat_oil_ratio=U12.cat_oil / U12.cat_oil["C"])).loc[CATS]
    # M5
    inside = [(M2.B_low[c] <= M2.unit[c] <= M2.B_high[c]) for c in M2.index] + [res["M3"]["B_low"] <= res["M3"]["unit"] <= res["M3"]["B_high"]]
    res["M5"] = (int(sum(inside)), len(inside))
    # secondary and descriptive
    res["lab_table"] = {col: dict(additive=Sc.leave_one_cell(L, col)[1], pooled=Sc.leave_one_cell(L, col, True)[1],
                                  block_mean=float(np.mean([abs(np.log(L[col].iloc[i]) - np.log(L[col][(L.block == L.block.iloc[i]) & (L.index != L.index[i])]).mean()) for i in range(len(L))])))
                        for col in ("k", "dcoke")}
    C = L[L.catalyst == "C"]
    res["feeds"] = dict(k_with_kw=float(spearmanr(C.kw, C.k)[0]), dcoke_with_ccr=float(spearmanr(C.ccr, C.dcoke)[0]))
    res["pairs_B"] = Sc.pairs(sc.loc[CATS], dof, "b")
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    r = main()
    print("scores (log-ratios to catalyst C), dof", r["dof"]); print(r["scores"].round(3).to_string())
    for k in ("a", "b"): print("M1 rule", k.upper(), ":", int(r["M1"][k].right.sum()), "of 6"); print(r["M1"][k].round(2).to_string(index=False))
    print("M2:"); print(r["M2"].round(2).to_string()); print({k: round(v, 2) for k, v in r["M2_error"].items()})
    print("M3:", {k: round(v, 2) for k, v in r["M3"].items()})
    print("M4 delta coke:", int(r["M4_dcoke"].right.sum()), "of 6 | catalyst-to-oil:", int(r["M4_cat_oil"].right.sum()), "of 6"); print(r["M4_size"].round(3).to_string())
    print("M5:", r["M5"]); print("lab table:", r["lab_table"]); print("feeds:", r["feeds"]); print(r["pairs_B"].round(3).to_string(index=False))


def figure(res, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    a = ax[0]; M2 = res["M2"]; labels = list(M2.index) + ["B, same feed\n(constant coke)"]
    unit = list(M2.unit) + [res["M3"]["unit"]]; ra = list(M2.rule_A) + [res["M3"]["rule_A"]]; rb = list(M2.rule_B) + [res["M3"]["rule_B"]]
    lo = list(M2.B_low) + [res["M3"]["B_low"]]; hi = list(M2.B_high) + [res["M3"]["B_high"]]
    x = np.arange(len(labels)); w = 0.26
    a.bar(x - w, unit, w, color="#0b0b0b", label="commercial unit")
    a.bar(x, ra, w, color="#2a78d6", label="rule A: laboratory at the same catalyst-to-oil ratio")
    a.bar(x + w, rb, w, color="#eb6834", label="rule B: laboratory at the same coke (bar: 90 % range)", yerr=[np.array(rb) - np.array(lo), np.array(hi) - np.array(rb)], error_kw=dict(lw=1, ecolor="#52514e"))
    a.axhline(0, color="#52514e", lw=0.8); a.set_xticks(x); a.set_xticklabels(labels)
    a.set_ylabel("conversion minus conversion of catalyst C, wt%", fontsize=9); a.set_xlabel("catalyst", fontsize=9)
    a.set_title("Blind test: conversion in the commercial unit, predicted from laboratory numbers", fontsize=10, loc="left"); a.set_ylim(-9, 12.5); a.legend(fontsize=8, frameon=False, loc="upper left")
    b = ax[1]; S4 = res["M4_size"].drop(index="C"); x = np.arange(len(S4))
    b.bar(x - w, S4.lab_ratio_to_C, w, color="#2a78d6", label="Δ coke in the laboratory")
    b.bar(x, S4.unit_ratio_to_C, w, color="#0b0b0b", label="Δ coke in the commercial unit")
    b.bar(x + w, S4.unit_cat_oil_ratio, w, color="#eb6834", label="catalyst-to-oil ratio in the commercial unit")
    b.axhline(1, color="#52514e", lw=0.8); b.set_xticks(x); b.set_xticklabels(S4.index); b.set_ylim(0, 1.45)
    b.set_ylabel("ratio to catalyst C", fontsize=9); b.set_xlabel("catalyst", fontsize=9)
    b.set_title("Less coke per pass in the laboratory, more circulation in the unit", fontsize=10, loc="left"); b.legend(fontsize=8, frameon=False, loc="upper right", ncol=1)
    for a in ax:
        a.grid(alpha=0.25, axis="y"); a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=8, colors="#52514e")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
