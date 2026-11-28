#!/usr/bin/env python3
"""Phase 2 figure: measured against simulated methanol for three held-out experiments.

Usage:
    python phase2_figure.py CLEAN_DIR FIGURE_DIR [variant]
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("make_figures", os.path.join(HERE, "make_figures.py"))
mf = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mf      # so that compiled functions can be reloaded from the cache
spec.loader.exec_module(mf)
plt = mf.plt
SHOW = (("MeOH_043", "periodic forcing, 20 cycles"), ("MeOH_025", "temperature steps"), ("MeOH_063", "start-up, the weak spot"))


def main(clean, figs, variant="mixing_refit"):
    P, _ = pd.read_pickle(os.path.join(clean, "phase2_cache", variant + ".pkl"))
    fig, axes = plt.subplots(len(SHOW), 1, figsize=(8.6, 8.2))
    for ax, (e, what) in zip(axes, SHOW):
        g = P[P.eid == e].sort_values("t")
        h = (g.t - g.t.iloc[0]).dt.total_seconds() / 3600
        s = g[g.scored]
        mape = 100 * (s.simulated / s.measured - 1).abs().mean()
        ax.plot(h, g.simulated, color=mf.BLUE, label="Simulated from the inlet log")
        ax.scatter(h, g.measured, s=14, color=mf.ORANGE, edgecolor=mf.SURFACE, linewidth=0.4, zorder=3, label="Measured (GC)")
        ax.set_title("%s — %s — error %.1f %%" % (e.replace("MeOH_", "Experiment "), what, mape), fontsize=10)
        ax.set_ylabel("Methanol / nitrogen")
        ax.set_ylim(0, None)
    axes[0].legend(loc="upper right", ncol=2)
    axes[-1].set_xlabel("Hours since the start of the experiment")
    fig.tight_layout()
    mf.save(fig, figs, "fig6_dynamic_model.png")
    print("written fig6_dynamic_model.png for", variant)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
