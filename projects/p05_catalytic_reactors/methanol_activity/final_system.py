#!/usr/bin/env python3
"""Phase 4f: the final system in one table - open loop, corrected forecast, ranges, envelope.

Usage:
    python final_system.py CLEAN_DIR

Reads the per-sample predictions of phase 4e (reversible_shift) and the score files of the earlier phases.
Writes final_system.csv and final_ladder.csv.
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("phase4e_reversible", os.path.join(HERE, "phase4e_reversible.py"))
p4e = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p4e      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(p4e)
p4, p2 = p4e.p4, p4e.p2
SP = p4.SPECIES
NAME = dict(meoh="CH3OH", co="CO", co2="CO2", h2o="H2O")
ENV = ["temp_c", "p_bar", "flow_nl_min", "x_co", "x_co2", "x_h2"]


def weighted_quantile(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / np.sum(w)
    return float(x[o][np.searchsorted(c, q)])


def forecast_frame(g, sp, k):
    """Signed log error of the corrected forecast k samples ahead, one row per forecast."""
    rows = []
    for e, s in g[g["ok_" + sp]].sort_values("t").groupby("eid"):
        x = np.log(s["meas_" + sp].to_numpy() / np.maximum(s["sim_" + sp].to_numpy(), 1e-9))
        t = s.t.to_numpy()
        i = np.arange(5, len(x) - k)
        if len(i) == 0:
            continue
        dt = (t[i + k] - t[i]) / np.timedelta64(1, "s")
        ok = (dt > 0.8 * k * 92) & (dt < 1.25 * k * 92)
        rows.append(pd.DataFrame(dict(eid=e, fold=int(s.fold.iloc[0]), err=x[i[ok]] - x[i[ok] + k])))
    return pd.concat(rows, ignore_index=True)


def ranges(F):
    """F has eid, fold, err (log). Returns coverage of the 90 % range built without the scored fold, and its half-width."""
    inside, width = [], []
    for k in sorted(F.fold.unique()):
        cal, te = F[F.fold != k], F[F.fold == k]
        w = (1.0 / cal.groupby("eid").eid.transform("size")).to_numpy()
        q = weighted_quantile(np.abs(cal.err.to_numpy()), w, 0.9)
        inside.append(np.abs(te.err.to_numpy()) <= q)
        width.append(100 * (np.exp(q) - 1))
    ins = np.concatenate(inside)
    by = pd.Series(ins).groupby(pd.concat([F[F.fold == k].eid for k in sorted(F.fold.unique())]).to_numpy()).mean()
    return 100 * ins.mean(), 100 * by.mean(), float(np.mean(width))


def main(clean_dir):
    P = pd.read_pickle(os.path.join(clean_dir, "phase4e_samples.pkl"))
    P = P[P.variant == "reversible_shift"].reset_index(drop=True)
    rows = []
    for sp in SP:
        s = P[P["ok_" + sp]]
        ape = 100 * (s["sim_" + sp] / s["meas_" + sp] - 1).abs()
        F = pd.DataFrame(dict(eid=s.eid.to_numpy(), fold=s.fold.to_numpy(), err=np.log(s["sim_" + sp] / s["meas_" + sp]).to_numpy()))
        cov, cov_e, hw = ranges(F)
        row = dict(species=NAME[sp], open_loop_mape=ape.mean(), open_loop_median=ape.median(),
                   range_coverage_pct=cov, range_coverage_per_experiment_pct=cov_e, range_half_width_pct=hw)
        for minutes, k in ((15, 10), (30, 20), (60, 40)):
            Ff = forecast_frame(P, sp, k)
            row["forecast_%d_mape" % minutes] = float(100 * np.abs(np.exp(Ff.err) - 1).mean())
            row["forecast_%d_median" % minutes] = float(100 * np.abs(np.exp(Ff.err) - 1).median())
            if minutes == 30:
                c2, c2e, hw2 = ranges(Ff)
                row.update(forecast_30_range_coverage_pct=c2, forecast_30_range_half_width_pct=hw2)
        rows.append(row)
    R = pd.DataFrame(rows)
    R.loc[len(R)] = {"species": "mean of the four", **R.drop(columns="species").mean().to_dict()}

    # ---- envelope ----------------------------------------------------------------------------------------
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    blocks, _ = p2.build_blocks(clean_dir)
    feat = []
    for b in blocks:
        i = b["idx"]
        tot = b["nco"][i] + b["nco2"][i] + b["nh2"][i] + b["nn2"][i]
        feat.append(pd.DataFrame(dict(eid=b["eid"], t=b["t"], temp_c=b["temp"][i] - 273.15, p_bar=b["p"][i],
                                      flow_nl_min=tot * 22.414 / 60, x_co=b["nco"][i] / tot, x_co2=b["nco2"][i] / tot,
                                      x_h2=b["nh2"][i] / tot)))
    X = P.merge(pd.concat(feat, ignore_index=True), on=["eid", "t"], how="left")
    X["outside"] = False
    S = X[X.ok_meoh]
    for k in sorted(X.fold.unique()):
        tr = S[S.fold != k]
        lo, hi = tr[ENV].min(), tr[ENV].max()
        span = hi - lo
        m = X.fold == k
        X.loc[m, "outside"] = ((X.loc[m, ENV] < lo - 0.02 * span) | (X.loc[m, ENV] > hi + 0.02 * span)).any(axis=1)
    env = []
    for sp in SP:
        s = X[X["ok_" + sp]]
        ape = 100 * (s["sim_" + sp] / s["meas_" + sp] - 1).abs()
        env.append(dict(species=NAME[sp], samples_outside=int(s.outside.sum()), share_outside_pct=100 * s.outside.mean(),
                        mape_inside=ape[~s.outside].mean(), mape_outside=ape[s.outside].mean() if s.outside.any() else np.nan,
                        experiments_with_outside=int(s[s.outside].eid.nunique())))
    Env = pd.DataFrame(env)
    R = R.merge(Env, on="species", how="left")
    R.to_csv(os.path.join(clean_dir, "final_system.csv"), index=False)

    # ---- the ladder: what each step of the programme was worth ----------------------------------------------
    def tot(path, variant):
        d = pd.read_csv(os.path.join(clean_dir, path))
        g = d[d.variant == variant].set_index("species").mape
        return [g["meoh"], g["co"], g["co2"], g["h2o"], g.mean()]
    p2s = pd.read_csv(os.path.join(clean_dir, "phase2_scores.csv")).set_index("variant").mape_pooled
    ladder = [("no dynamics (steady state at every instant)", [p2s["steady"], np.nan, np.nan, np.nan, np.nan]),
              ("reactor mixing, kinetics from steady periods", [p2s["mixing"], np.nan, np.nan, np.nan, np.nan]),
              ("+ kinetics refitted on whole trajectories; CO2 inert, no water", tot("phase4_scores.csv", "methanol_only")),
              ("+ water by a rate law with its own activity exponent", tot("phase4b_scores.csv", "water_own_exponent")),
              ("+ water from the shift equilibrium, relaxed", tot("phase4d_scores.csv", "shift_equilibrium_relaxed")),
              ("+ reversible shift reaction in the balance (final model)", tot("phase4e_scores.csv", "reversible_shift")),
              ("final model + last-gap correction, 30 minutes ahead", tot("phase4e_scores.csv", "reversible_shift + last gap (30 min ahead)"))]
    Ld = pd.DataFrame([[n] + v for n, v in ladder], columns=["step", "CH3OH", "CO", "CO2", "H2O", "total"])
    Ld.to_csv(os.path.join(clean_dir, "final_ladder.csv"), index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print("FINAL SYSTEM - %d scored GC samples, %d experiments, five folds" % (int(P.ok_meoh.sum()), P.eid.nunique()))
    print(R[["species", "open_loop_mape", "open_loop_median", "forecast_15_mape", "forecast_30_mape", "forecast_60_mape",
             "forecast_30_median"]].round(2).to_string(index=False))
    print("\n90 % ranges")
    print(R[["species", "range_coverage_pct", "range_coverage_per_experiment_pct", "range_half_width_pct",
             "forecast_30_range_coverage_pct", "forecast_30_range_half_width_pct"]].round(1).to_string(index=False))
    print("\nenvelope")
    print(Env.round(2).to_string(index=False))
    print("experiments with samples outside:", sorted(X[X.outside & X.ok_meoh].eid.unique().tolist()))
    print("\nladder")
    print(Ld.round(2).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
