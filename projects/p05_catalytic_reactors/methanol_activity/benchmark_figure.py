#!/usr/bin/env python3
"""Figure of the external benchmark: test error per species, published models against this system.

Usage:
    python benchmark_figure.py CLEAN_DIR FIGURE_DIR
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
COLS = ["CH3OH", "CO", "CO2", "H2", "H2O", "N2", "total_six"]
LAB = ["CH3OH", "CO", "CO2", "H2", "H2O", "N2", "Mean of six"]
PUB = {"Published, mechanistic": [12.70, 8.72, 6.79, 6.45, 11.00, 8.75], "Published, hybrid": [10.00, 9.05, 6.68, 6.33, 10.20, 8.65]}


def main(clean, figs):
    R = pd.read_csv(os.path.join(clean, "benchmark_rescored.csv")).set_index("row")
    series = [(k, v + [float(np.mean(v))], c) for (k, v), c in zip(PUB.items(), (mf.NEUTRAL, mf.ORANGE))]
    series.append(("This system, same split", R.loc["first run (the benchmarked system)", COLS].tolist(), mf.BLUE))
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x, w = np.arange(len(COLS), dtype=float), 0.25
    x[-1] += 0.35
    for i, (name, v, c) in enumerate(series):
        bars = ax.bar(x + (i - 1) * (w + 0.02), v, w, color=c, label=name)
        for xi, vi in zip(x + (i - 1) * (w + 0.02), v):
            if i == 2 or xi > x[-1] - 0.5:
                ax.text(xi, vi + 0.25, "%.1f" % vi, ha="center", va="bottom", fontsize=8.5, color=mf.INK)
    ax.set_xticks(x)
    ax.set_xticklabels(LAB)
    ax.set_ylabel("Test error, MAPE of the outlet mole fraction (%)")
    ax.text(0.99, -0.16, "Samples and error definition taken from the authors' code", transform=ax.transAxes, ha="right", fontsize=8, color=mf.INK2 if hasattr(mf, "INK2") else "#52514e")
    ax.set_title("Ten test experiments of the published split — error per species", fontsize=10.5)
    ax.legend(loc="upper center", ncol=3)
    ax.set_ylim(0, 16.5)
    fig.tight_layout()
    mf.save(fig, figs, "fig7_external_benchmark.png")
    print("written fig7_external_benchmark.png")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
