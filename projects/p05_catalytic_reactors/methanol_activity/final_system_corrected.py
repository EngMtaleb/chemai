#!/usr/bin/env python3
"""The final-system table again, with and without the correction layer of phases 4g-4i, on the development folds.

Usage:
    python final_system_corrected.py CLEAN_DIR

Needs phase4i_samples.pkl (run phase4i_species.py first). Writes final_system_corrected.csv.
Layer: methanol unchanged; CO and CO2 = guarded boosting; water = guarded boosting, previous-experiment factor outside the guard.
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("final_system", os.path.join(HERE, "final_system.py"))
fs = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = fs      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(fs)
SP = ["meoh", "co", "co2", "h2o"]
LAYER = dict(meoh="baseline", co="ml_guard", co2="ml_guard", h2o="ml_guard_else_simple")


def main(clean_dir):
    P = pd.read_pickle(os.path.join(clean_dir, "phase4i_samples.pkl"))
    base = P[P.variant == "baseline"].reset_index(drop=True)
    corr = base.copy()
    for sp in SP:
        corr["sim_" + sp] = P[P.variant == LAYER[sp]].reset_index(drop=True)["sim_" + sp].to_numpy()
    rows = []
    for label, G in (("benchmarked system", base), ("with correction layer", corr)):
        for sp in SP:
            s = G[G["ok_" + sp]]
            ape = 100 * (s["sim_" + sp] / s["meas_" + sp] - 1).abs()
            F = pd.DataFrame(dict(eid=s.eid.to_numpy(), fold=s.fold.to_numpy(), err=np.log(s["sim_" + sp] / s["meas_" + sp]).to_numpy()))
            cov, _, hw = fs.ranges(F)
            r = dict(system=label, species=fs.NAME[sp], open_loop=float(ape.mean()), range_coverage=cov, range_half_width=hw)
            for minutes, k in ((15, 10), (30, 20), (60, 40)):
                Ff = fs.forecast_frame(G, sp, k)
                r["forecast_%d" % minutes] = float(100 * np.abs(np.exp(Ff.err) - 1).mean())
            rows.append(r)
    R = pd.DataFrame(rows)
    for label in R.system.unique():
        m = R[R.system == label].drop(columns=["system", "species"]).mean()
        R.loc[len(R)] = {"system": label, "species": "mean of the four", **m.to_dict()}
    R.to_csv(os.path.join(clean_dir, "final_system_corrected.csv"), index=False)
    pd.set_option("display.width", 200)
    print("development folds: %d experiments" % base.eid.nunique())
    print(R.sort_values(["system", "species"]).round(2).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
