"""The project page's figure, drawn from results/summary.json, in a light and a dark version.

    python projects/p05_catalytic_reactors/figures/make_figures.py

six_questions   for each of the six questions: the comparison and our answer (error, lower is better)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
S = json.loads((HERE.parent / "results" / "summary.json").read_text())

THEMES = {   # the same two themes as the other projects' figures
    "light": dict(bg="#ffffff", ink="#0b0b0b", ink2="#52514e", muted="#898781", grid="#e1e0d9", axis="#c3c2b7",
                  ours="#2a78d6", context="#b9b7af"),
    "dark": dict(bg="#0d1117", ink="#f0efec", ink2="#c3c2b7", muted="#898781", grid="#2c2c2a", axis="#383835",
                 ours="#3987e5", context="#5d5c57"),
}
FONT = "Inter" if any(f.name == "Inter" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 10.5})


def fig_six(mode):
    t = THEMES[mode]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), dpi=160)
    fig.patch.set_facecolor(t["bg"])
    fig.subplots_adjust(left=0.05, right=0.97, top=0.80, bottom=0.07, hspace=0.62, wspace=0.16)
    fig.text(0.05, 0.945, "Six questions about a catalyst, on real data", fontsize=15, fontweight="semibold", color=t["ink"])
    fig.text(0.05, 0.895, "Error of the comparison and of our answer in each test. Lower is better. Each panel has its own unit.",
             fontsize=10, color=t["ink2"])
    for r, part in enumerate(("methanol", "fcc")):
        for c, q in enumerate(S[part]):
            ax = axes[r][c]
            ax.set_facecolor(t["bg"])
            names = [q["compare"][0], q["ours"][0]]
            vals = [q["compare"][1], q["ours"][1]]
            bars = ax.barh([0, 1], vals[::-1], color=[t["ours"], t["context"]], height=0.42)
            for b, v, n in zip(bars, vals[::-1], names[::-1]):
                ax.text(v + max(vals) * 0.03, b.get_y() + b.get_height() / 2, f"{v:g}", va="center", fontsize=11.5,
                        fontweight="semibold", color=t["ink"])
                ax.text(0, b.get_y() + b.get_height() + 0.06, n, va="bottom", fontsize=10, color=t["ink2"])
            ax.set_ylim(-0.35, 1.6)
            ax.set_yticks([])
            ax.set_xlim(0, max(vals) * 1.22)
            for s in ("top", "right", "bottom", "left"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=t["ink2"], length=0)
            ax.set_xticks([])
            label = ("Methanol" if part == "methanol" else "FCC") + f" · question {c + 1}"
            ax.set_title(f"{label}\n{q['q']}", loc="left", fontsize=10.5, color=t["ink"], fontweight="semibold", pad=8)
            ax.set_xlabel(q["unit"], fontsize=9, color=t["muted"], loc="left")
    fig.savefig(HERE / f"six_questions_{mode}.png", facecolor=t["bg"])
    plt.close(fig)


if __name__ == "__main__":
    for m in THEMES:
        fig_six(m)
