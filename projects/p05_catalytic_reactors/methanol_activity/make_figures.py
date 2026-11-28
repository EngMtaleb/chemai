#!/usr/bin/env python3
"""Step 7: the figures of the write-up, drawn from the result tables only.

Usage:
    python make_figures.py CLEAN_DIR FIGURE_DIR
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SURFACE, INK, INK2, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#9b9a95"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
CHARGE_COLOR = {5: BLUE, 6: ORANGE, 12: AQUA}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 1, "grid.linestyle": "-", "axes.axisbelow": True, "legend.frameon": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "lines.linewidth": 2,
})


def pct(x):
    return 100 * (np.exp(np.abs(np.asarray(x, dtype=float))) - 1)


def dots(ax, x, y, color, label=None, size=52, **kw):
    return ax.scatter(x, y, s=size, color=color, edgecolor=SURFACE, linewidth=1.5, label=label, zorder=3, **kw)


def save(fig, folder, name):
    fig.savefig(os.path.join(folder, name), dpi=160, bbox_inches="tight")
    plt.close(fig)


def main(clean, figs):
    os.makedirs(figs, exist_ok=True)
    T = pd.read_csv(os.path.join(clean, "activity_timeline.csv"))
    X = pd.read_csv(os.path.join(clean, "sensor_experiments.csv"))
    Sc = pd.read_csv(os.path.join(clean, "sensor_scores.csv"))
    CO = pd.read_csv(os.path.join(clean, "sensor_charge_out.csv"))
    A = pd.read_csv(os.path.join(clean, "tracking_staleness.csv"))
    V = pd.read_csv(os.path.join(clean, "tracking_staleness_experiments.csv"))
    C = pd.read_csv(os.path.join(clean, "tracking_trace.csv"))

    # ---- 1. activity over time on stream ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for c, g in T.groupby("charge"):
        g = g.sort_values("runtime_d")
        ax.plot(g.tos_published_d, g.activity, color=CHARGE_COLOR[c], linewidth=1, alpha=0.45, zorder=2)
        dots(ax, g.tos_published_d, g.activity, CHARGE_COLOR[c], "Charge %d (%d control runs)" % (c, len(g)))
        ax.annotate("charge %d" % c, (g.tos_published_d.iloc[-1], g.activity.iloc[-1]), xytext=(7, 4),
                    textcoords="offset points", color=INK2, fontsize=9)
    ax.set_xlabel("Time on stream as published (days)")
    ax.set_ylabel("Activity (first control run = 1)")
    ax.set_ylim(0, 1.05); ax.set_xlim(-0.3, 13.6)
    ax.set_title("Activity does not fall smoothly: it also recovers between and inside experiments")
    ax.legend(loc="upper right")
    save(fig, figs, "fig1_activity_timeline.png")

    # ---- 2. sensor against the control run ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.plot([0, 1.05], [0, 1.05], color=NEUTRAL, linewidth=1, zorder=1)
    ax.errorbar(X.activity, X.est_hybrid, yerr=[X.est_hybrid - X.lo90, X.hi90 - X.est_hybrid], fmt="none",
                ecolor=BLUE, elinewidth=1, alpha=0.45, zorder=2)
    dots(ax, X.activity, X.est_hybrid, BLUE)
    worst = X.assign(e=pct(X.err_hybrid)).sort_values("e", ascending=False).head(2)
    for r in worst.itertuples():
        ax.annotate("%s  (%.0f %% off)" % (r.eid.replace("MeOH_", "run "), r.e), (r.activity, r.est_hybrid),
                    xytext=(8, -12), textcoords="offset points", color=INK2, fontsize=9)
    ax.set_xlabel("Activity measured by the control run")
    ax.set_ylabel("Activity from the sensor (no control run used)")
    ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05); ax.set_aspect("equal")
    ax.set_title("27 experiments the model never saw\nbars: 90 % range")
    save(fig, figs, "fig2_sensor_vs_control_run.png")

    # ---- 3. methods compared, two tests -----------------------------------------------------------------------
    names = {"hybrid": "Hybrid (physics + ML)", "physics": "Physics (rate law)", "ml_reactor": "ML, reactor gas",
             "ml_feed": "ML, feed settings", "time_law": "Deactivation law in time",
             "previous_control_run": "Previous control run", "mean_of_others": "Mean activity"}
    one = Sc[Sc.test == "activity of an experiment (leave one experiment out)"].set_index("method").median_abs_pct
    ex = CO[CO.eid.isin(V.eid)].groupby("eid")[["err_hybrid", "err_physics", "err_ml_reactor", "err_ml_feed"]].mean()
    two = {k[4:]: np.median(pct(ex[k])) for k in ex.columns}
    two["time_law"] = np.median(pct(V.err_time_law_other_charges))
    two["previous_control_run"] = np.median(pct(V.err_held_1))
    order = ["hybrid", "physics", "ml_reactor", "ml_feed", "time_law", "previous_control_run", "mean_of_others"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), sharey=True)
    panels = (("Another experiment of a known charge\n(%d experiments)" % len(X), one.to_dict()),
              ("A catalyst charge never seen, one calibration run\n(%d experiments)" % len(V), two))
    for ax, (title, vals) in zip(axes, panels):
        ks = order[::-1]
        v = [vals.get(k, 0.0) for k in ks]
        col = [BLUE if k in ("hybrid", "physics", "ml_reactor", "ml_feed") else NEUTRAL for k in ks]
        ax.barh([names[k] for k in ks], v, color=col, height=0.55)
        for i, k in enumerate(ks):
            ax.text(v[i] + 0.6, i, "%.1f %%" % v[i] if k in vals else "not applicable", va="center",
                    color=INK if k in vals else INK2, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Median error of the activity estimate (%)")
        ax.set_xlim(0, max(v) * 1.18); ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=NEUTRAL)]
    fig.legend(handles, ["Sensor: activity from the running data", "Baseline: no sensor"], loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, figs, "fig3_methods.png")

    # ---- 4. how stale may the last control run be ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    h = A[A.method == "last control run held"].sort_values("control_run_age_experiments")
    f = A[A.method == "held + sensor"].sort_values("control_run_age_experiments")
    alone = A[A.method.str.startswith("sensor alone")].median_abs_pct.iloc[0]
    xs = np.arange(len(h))
    ax.plot(xs, h.median_abs_pct, color=ORANGE, marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.5,
            label="Hold the last control run")
    ax.plot(xs, f.median_abs_pct, color=BLUE, marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.5,
            label="Last control run + sensor")
    ax.axhline(alone, color=NEUTRAL, linewidth=1)
    ax.text(len(xs) - 1, alone + 1.2, "sensor alone, no control run after the first: %.1f %%" % alone, ha="right",
            color=INK2, fontsize=9)
    ax.annotate("%.0f %%" % h.median_abs_pct.iloc[-1], (xs[-1], h.median_abs_pct.iloc[-1]), xytext=(8, -3),
                textcoords="offset points", color=INK, fontsize=9)
    ax.annotate("%.1f %%" % f.median_abs_pct.iloc[-1], (xs[-1], f.median_abs_pct.iloc[-1]), xytext=(8, -12),
                textcoords="offset points", color=INK, fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(["1", "2", "4", "8"])
    ax.set_xlabel("Age of the last control run (experiments ago)")
    ax.set_ylabel("Median error of the activity (%)")
    ax.set_ylim(0, h.median_abs_pct.max() * 1.15); ax.set_xlim(-0.2, len(xs) - 0.55)
    ax.set_title("An old control run goes stale fast; the sensor does not")
    ax.legend(loc="upper left")
    save(fig, figs, "fig4_stale_control_run.png")

    # ---- 5. trace inside a 74-hour run -------------------------------------------------------------------------------
    g = C[(C.eid == "MeOH_026") & (C.in_constant_period == 1) & (C.outside_envelope == 0)
          & (C.min_since_change >= 30)].copy()
    g["smooth"] = g.activity_sensor.rolling(21, center=True, min_periods=5).median()
    ctl = T[T.eid == "MeOH_026"]
    line = np.interp(g.hours, ctl.elapsed_in_file_h, ctl.activity)
    gap = 100 * np.abs(g.smooth / line - 1).max()
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.plot(g.hours, g.smooth, color=BLUE, label="Sensor, every GC sample (median of 21)")
    dots(ax, ctl.elapsed_in_file_h, ctl.activity, ORANGE, "Control run", size=80)
    ax.set_xlabel("Hours since the start of the experiment")
    ax.set_ylabel("Activity")
    ax.set_ylim(0.40, 0.60)
    ax.set_title("One 74-hour experiment, never seen by the model:\nthe sensor stays within %.0f %% of the line between its two control runs" % np.ceil(gap))
    ax.legend(loc="lower right")
    save(fig, figs, "fig5_trace_74h.png")
    print("figures written:", sorted(os.listdir(figs)))
    print("fig3 panel 2 values:", {k: round(v, 2) for k, v in two.items()})
    mid = g[(g.hours > 2) & (g.hours < 70)]
    print("fig5: %d samples | sensor on the other feed: first 5 h %.3f, last 5 h %.3f | control runs %s | largest gap to "
          "the line between the control runs %.2f %%"
          % (len(g), mid[mid.hours < 7].activity_sensor.median(), mid[mid.hours > 65].activity_sensor.median(),
             ctl.activity.round(3).tolist(), gap))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
