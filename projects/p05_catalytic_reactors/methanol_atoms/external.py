"""Project 8, external test: the frozen model of phase 5 on the other laboratory's fixed-bed runs
(Table S1 of the supplement of Campos et al., rows 46 onward). Run once.

    python external.py OUT_DIR
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import hybrid
import micro

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = dict(theta_kJ=[1.88, -8.83, 0.66, -0.20, -11.31], sites=0.8)          # phase 5, fitted on all periods; H5
COLS = ["p", "flow", "t_c", "h2", "co", "co2", "co_out", "co2_out", "meoh_out"]


def load():
    d = pd.read_csv(f"{HERE}/data/campos_table_s1_rows46_on.csv", header=None, names=COLS)
    d["carbon"] = (d.co_out + d.co2_out + d.meoh_out) / (1 + 2 * d.meoh_out / 100) / (d.co + d.co2)
    d["kept"] = (d.carbon - 1).abs() <= 0.05
    d["share"] = d.co2 / (d.co + d.co2)
    d["sector"] = np.where(d.share < 0.001, "no CO2 in the feed", np.where(d.share <= 0.65, "CO2/COx up to 0.65", np.where(d.share <= 0.90, "0.65 to 0.90", "above 0.90")))
    return d


def simulate(d, shift=None, species=None, sites=micro.N_SITES):
    out = []
    for r in d.itertuples():
        try:
            out.append(micro.fixed_bed(r.p, r.flow, r.t_c, r.h2, r.co, r.co2, shift=shift, species=species, n_sites=sites)["meoh"])
        except Exception:                                # noqa: BLE001 - a run that cannot be simulated is counted
            out.append(np.nan)
    return np.array(out)


def main(out_dir=None):
    d = load()
    k = d[d.kept].reset_index(drop=True)
    th = FROZEN["theta_kJ"]
    k["published"] = simulate(k)
    k["frozen"] = simulate(k, shift={11: th[2], 15: th[3], 17: th[4]}, species={"HCOO_b": th[0], "HCOO_a": th[1]}, sites=FROZEN["sites"])
    for m in ("published", "frozen"):
        k[m + "_err"] = 100 * (k[m] / k.meoh_out - 1).abs()
    rows = []
    for name, g in [("all kept rows", k)] + list(k.groupby("sector")):
        rows.append(dict(rows=name, n=len(g), failed=int(g[["published", "frozen"]].isna().any(axis=1).sum()),
                         published=float(g.published_err.mean()), frozen=float(g.frozen_err.mean()),
                         published_within20=float((g.published_err <= 20).mean()), frozen_within20=float((g.frozen_err <= 20).mean()),
                         published_ratio=float((g.published / g.meoh_out).median()), frozen_ratio=float((g.frozen / g.meoh_out).median())))
    T = pd.DataFrame(rows)
    a = T.iloc[0]
    res = dict(copied=len(d), kept=len(k), dropped=int((~d.kept).sum()), table=T.to_dict("records"), E1=bool(a.frozen <= a.published + 5.0))
    if out_dir:
        k.to_csv(f"{out_dir}/external_rows.csv", index=False)
        json.dump(res, open(f"{out_dir}/external_result.json", "w"), indent=1)
    return res, T


if __name__ == "__main__":
    res, T = main(sys.argv[1] if len(sys.argv) > 1 else None)
    pd.set_option("display.width", 220)
    print("copied", res["copied"], "kept", res["kept"], "dropped", res["dropped"])
    print(T.round(2).to_string(index=False))
    print("E1:", res["E1"])
