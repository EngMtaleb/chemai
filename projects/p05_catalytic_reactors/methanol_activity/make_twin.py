#!/usr/bin/env python3
"""A synthetic record with a known true activity, to test the template (and to try it before using real data).

Usage:
    python make_twin.py OUT.csv [seed]

Three catalyst charges, 24 campaigns each. A campaign starts with a reference measurement at fixed conditions
(the "control run": its activity is written to every row of the campaign, with 2 % laboratory noise) and continues
with three to six periods at other conditions. The true activity falls from campaign to campaign and also moves
inside a campaign. The generating law has an inhibition term the template's model does not contain, each charge
has its own analyser bias, and the performance carries 2 % noise.
"""
import sys

import numpy as np
import pandas as pd


def make(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    t = pd.Timestamp("2030-01-01")
    for u, (shift, bias) in enumerate([(0.0, 1.00), (0.25, 1.08), (-0.15, 0.94)], start=1):
        a = 1.0
        for c in range(24):
            a *= rng.uniform(0.90, 1.0)                      # loss between campaigns
            a_now = a
            ref_value = None
            for k in range(1 + int(rng.integers(3, 7))):
                if k == 0:
                    T, pco, pco2, ph2 = 503.0, 6.0, 2.0, 30.0   # the reference conditions
                else:
                    T = rng.uniform(483, 518); pco = rng.uniform(2, 9); pco2 = rng.uniform(0.6, 4); ph2 = rng.uniform(15, 38)
                    a_now *= np.exp(rng.normal(0, 0.04))        # the activity moves inside the campaign
                ln_f = 20.0 + shift - 9.5 * 1000.0 / T + 0.45 * np.log(pco) + 0.15 * np.log(pco2) + 0.8 * np.log(ph2) - np.log(1 + 0.12 * pco2)
                perf = a_now * np.exp(ln_f) * bias * np.exp(rng.normal(0, 0.02))
                if k == 0:
                    ref_value = a_now * np.exp(rng.normal(0, 0.02))
                t += pd.Timedelta(hours=float(rng.uniform(1, 3)))
                rows.append(dict(campaign="U%d_C%02d" % (u, c + 1), charge=u, time=t, is_reference=int(k == 0), T_K=T, p_co=pco, p_co2=pco2, p_h2=ph2,
                                 rate=perf, activity_ref=ref_value, activity_true=a_now))
            t += pd.Timedelta(days=float(rng.uniform(0.5, 3)))
    return pd.DataFrame(rows)


CONFIG = dict(performance="rate", activity_ref="activity_ref", campaign="campaign", time="time", unit="charge", is_reference="is_reference",
              temperature_K="T_K", log_conditions=["p_co", "p_co2", "p_h2"], activity_true="activity_true")

if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    make(int(sys.argv[2]) if len(sys.argv) == 3 else 0).to_csv(sys.argv[1], index=False)
