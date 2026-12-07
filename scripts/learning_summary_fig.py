"""Poster summary of both learning experiments (figure 11_learning).

Left: burn-in (one practice week + one review, then a scored test week; 6 normal weeks).
Right: 12-week learning curve (weekly review + running notebook), weeks 2-12 (after the first review).
Bars: mean % of perfect-foresight RT profit without vs with the reviews; dots: individual repeats.
Inputs come from scripts/burnin_compare.py and scripts/learning_curve_compare.py (run those first).

  uv run python scripts/learning_summary_fig.py      # POSTER=1 for poster size
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures as F  # noqa: E402

ROOT = F.ROOT
plt = F.plt


def burnin() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "results" / "burnin" / "runs.csv")
    d["model"] = d.model.map(F.SHORT)
    d["with"] = d.arm == "practice + review"
    # per repeat: mean over the 6 test weeks
    return d.groupby(["model", "with", "rep"]).pct.mean().reset_index()


def curve() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "results" / "learning_curve" / "weekly.csv")
    d = d[d.week >= 2]
    d["with"] = d.arm == "memory"
    return d.groupby(["model", "with", "rep"]).pct.mean().reset_index()


def main():
    panels = [(burnin(), "One practice week + review,\nthen a scored week (6 weeks)"),
              (curve(), "12 weeks, notebook rewritten\nevery week (weeks 2–12)")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 2.55) if F.POSTER else (10.5, 3.8), sharey=True,
                             gridspec_kw={"wspace": 0.12})
    w = 0.36
    for ax, (d, title) in zip(axes, panels):
        models = [m for m in ["luna", "sol"] if m in set(d.model)]
        for i, m in enumerate(models):
            c = F.MODEL_COLOR[m]
            means = {}
            for j, flag in enumerate([False, True]):
                r = d[(d.model == m) & (d["with"] == flag)].pct
                x = i + (j - 0.5) * w
                v = r.mean()
                means[flag] = v
                ax.bar(x, v, w - 0.04, color=c if flag else "#b8b8b8", hatch="///" if (flag and m == "sol") else None,
                       edgecolor="white", linewidth=0)
                ax.scatter(np.full(len(r), x), r, s=26, color=F.INK, zorder=3, lw=0, alpha=0.7)
                ax.text(x, 3, f"{v:.0f}", ha="center", va="bottom", fontsize=F.fs(9.5), fontweight="bold",
                        color=F.INK, bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9))
            diff = means[True] - means[False]
            top = d[d.model == m].pct.max()
            ax.text(i, top + 4, f"{diff:+.0f} pts".replace("-", "−"), ha="center", va="bottom", fontsize=F.fs(10), fontweight="bold",
                    color=F.INK)
        ax.set_xticks(range(len(models)), [F.MODEL_NAME[m].replace(" (", "\n(") for m in models])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, 100)
        ax.set_title(title, loc="left", fontsize=F.fs(9.5), color=F.INK2)
        F.style_axis(ax, xgrid=False, ygrid=True)
    axes[0].set_ylabel("% of perfect-foresight\nRT profit")
    F.save(fig, "11_learning")
    plt.close(fig)


if __name__ == "__main__":
    main()
