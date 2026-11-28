#!/usr/bin/env python3
"""Step 4: the modelling table - one row per steady period, with its activity label.

Usage:
    python build_dataset.py CLEAN_DIR

Reads steady_segments.csv and activity_timeline.csv; writes model_table.csv.

The rate of a gradientless (Berty) reactor is measured directly: r = F_MeOH / m_cat, and the gas the
catalyst sees is the outlet gas. So every steady period gives one point of
    r = activity x f(T, partial pressures in the reactor).

Activity label of a period: the control-run activity of the same experiment; with two control runs
it is interpolated in time between them. Experiments without a control run have no label.

Equilibrium constants: Graaf, Sijtsema, Stamhuis & Joosten, Chem. Eng. Sci. 41 (1986) 2883.
"""
import os
import sys

import numpy as np
import pandas as pd

Y = ["y_meoh", "y_co2", "y_co", "y_h2", "y_h2o", "y_n2"]


def main(clean_dir):
    S = pd.read_csv(os.path.join(clean_dir, "steady_segments.csv"), parse_dates=["t0", "t1"])
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"])
    D = S[S.has_outlet == 1].copy()

    # ---- activity label ---------------------------------------------------------------------
    lab, kind = [], []
    by = {e: g.sort_values("t1") for e, g in T.groupby("eid")}
    for r in D.itertuples():
        g = by.get(r.eid)
        if g is None:
            lab.append(np.nan); kind.append("none"); continue
        x = (g.t1 - g.t1.iloc[0]).dt.total_seconds().to_numpy()
        xi = (r.t1 - g.t1.iloc[0]).total_seconds()
        lab.append(float(np.interp(xi, x, g.activity.to_numpy())))
        if r.ref_point == 1:
            kind.append("control_run")
        elif len(g) == 1:
            kind.append("single_control_run")
        else:
            kind.append("interpolated" if x[0] <= xi <= x[-1] else "nearest_control_run")
    D["activity"] = lab
    D["label_kind"] = kind
    D["n_control_runs"] = D.eid.map(T.groupby("eid").size()).fillna(0).astype(int)

    # ---- what the catalyst sees: reactor partial pressures (GC fractions normalised to one) -----
    for c in Y:
        D["p_" + c[2:] + "_bar"] = D[c] / D.y_sum * D.p_bar
    D["t_k"] = D.t_reactor_c + 273.15
    D["inv_t"] = 1000.0 / D.t_k
    D["whsv_mol_h_kg"] = 1000 * D.n_total_mol_h / D.catalyst_mass_g_used
    # approach to equilibrium of CO + 2 H2 = CH3OH and CO2 + 3 H2 = CH3OH + H2O (1 = at equilibrium)
    k1 = 10 ** (5139.0 / D.t_k - 12.621)
    k3 = 10 ** (3066.0 / D.t_k - 10.592)
    D["eq_co"] = D.p_meoh_bar / (D.p_co_bar * D.p_h2_bar ** 2) / k1
    D["eq_co2"] = D.p_meoh_bar * D.p_h2o_bar.clip(lower=0) / (D.p_co2_bar * D.p_h2_bar ** 3) / k3
    D["ln_rate_per_activity"] = np.log(D.rate_meoh_mol_h_kg / D.activity)

    keep = ["segment_id", "eid", "charge", "t0", "t1", "dur_min", "feed_type", "settled", "ref_feed", "ref_point",
            "activity", "label_kind", "n_control_runs", "rate_meoh_mol_h_kg", "ln_rate_per_activity",
            "t_reactor_c", "t_k", "inv_t", "p_bar", "whsv_mol_h_kg", "flow_nl_min", "x_co", "x_co2", "x_h2", "x_n2",
            "p_co_bar", "p_co2_bar", "p_h2_bar", "p_h2o_bar", "p_meoh_bar", "p_n2_bar", "eq_co", "eq_co2",
            "carbon_conversion", "meoh_drift_pct_h", "y_meoh_rel_sd_pct", "bal_c", "bal_h"]
    D[keep].to_csv(os.path.join(clean_dir, "model_table.csv"), index=False)

    L = D[D.activity.notna()]
    use = L[(L.settled == 1) & (L.feed_type == "co_and_co2")]
    print("periods with outlet data: %d | with an activity label: %d (%d experiments)" % (len(D), len(L), L.eid.nunique()))
    print("label kinds:", L.label_kind.value_counts().to_dict())
    print("settled, CO+CO2 feed, labelled (the modelling set): %d periods, %d experiments | control runs %d, other %d"
          % (len(use), use.eid.nunique(), (use.ref_point == 1).sum(), (use.ref_point == 0).sum()))
    print("experiments in the modelling set with at least one non-control period:", use[use.ref_point == 0].eid.nunique())
    print("approach to equilibrium (modelling set): CO route max %.3f median %.3f | CO2 route max %.3f median %.3f"
          % (use.eq_co.max(), use.eq_co.median(), use.eq_co2.max(), use.eq_co2.median()))
    print("ranges: T %.0f-%.0f C | p_CO %.2f-%.2f | p_CO2 %.2f-%.2f | p_H2 %.1f-%.1f bar | rate/activity %.0f-%.0f mol/h/kg"
          % (use.t_reactor_c.min(), use.t_reactor_c.max(), use.p_co_bar.min(), use.p_co_bar.max(), use.p_co2_bar.min(),
             use.p_co2_bar.max(), use.p_h2_bar.min(), use.p_h2_bar.max(),
             np.exp(use.ln_rate_per_activity.min()), np.exp(use.ln_rate_per_activity.max())))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
