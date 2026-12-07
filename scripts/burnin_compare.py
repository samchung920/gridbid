"""Compare L2 with a practice week + review (tag burnin) against plain L2 (tag main), same test weeks.

Metric: test-week net profit as % of RT-only perfect-foresight profit on that week (oracle_rt
from the main runs). Per week: mean over repeats; difference = burn-in minus control, paired by
week; 90% bootstrap interval over weeks.

  uv run python scripts/burnin_compare.py
"""

from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd

from gridbid.experiments import ROOT

RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "burnin"


def oracle() -> dict:
    o = {}
    for f in glob.glob(str(RUNS / "*" / "oracle_rt__none__*__wk2025-*__r0" / "summary.json")):
        s = json.load(open(f))
        o[s["window"]] = s["net_profit"]
    return o


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    orc = oracle()
    rows = []
    for f in glob.glob(str(RUNS / "burnin" / "*" / "summary.json")):
        s = json.load(open(f))
        rows.append(dict(arm="practice + review", model=s["model"], week=s["window"], rep=s["rep"],
                         pct=100 * s["test_net"] / orc[s["window"]], cost=s.get("usage_cost_usd", 0),
                         soc0=s.get("test_start_soc")))
    weeks = {r["week"] for r in rows}
    models = {r["model"] for r in rows}
    for f in glob.glob(str(RUNS / "main" / "llm2__*" / "summary.json")):
        s = json.load(open(f))
        if s["model"] in models and s["window"] in weeks:
            rows.append(dict(arm="control (no practice)", model=s["model"], week=s["window"], rep=s["rep"],
                             pct=100 * s["net_profit"] / orc[s["window"]], cost=s.get("usage_cost_usd", 0)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "runs.csv", index=False)
    w = d.groupby(["model", "arm", "week"]).pct.mean().unstack("arm")
    print("% of perfect-foresight RT profit, per test week (mean over repeats)")
    print(w.round(1).to_string())
    rng = np.random.default_rng(0)
    out = []
    for m, g in w.groupby(level=0):
        g = g.dropna()
        diff = (g["practice + review"] - g["control (no practice)"]).to_numpy()
        boots = [rng.choice(diff, len(diff)).mean() for _ in range(20000)]
        out.append(dict(model=m, weeks=len(g), control=g["control (no practice)"].mean(),
                        burnin=g["practice + review"].mean(), diff=diff.mean(),
                        lo=np.percentile(boots, 5), hi=np.percentile(boots, 95),
                        better_weeks=int((diff > 0).sum())))
    t = pd.DataFrame(out).round(1)
    t.to_csv(OUT / "summary.csv", index=False)
    print("\n", t.to_string(index=False))
    print("\nburn-in API cost: $%.2f" % d[d.arm == "practice + review"].cost.sum())


def figure():
    """Paired dot plot: control vs practice + review, per test week, per model."""
    import os, sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import figures as F
    d = pd.read_csv(OUT / "runs.csv")
    w = d.groupby(["model", "arm", "week"]).pct.mean().unstack("arm")
    fig, axes = F.plt.subplots(1, 2, figsize=(9, 4.4) if F.POSTER else (9, 4), sharey=True)
    for ax, model in zip(axes, ["gpt-6-luna", "gpt-6.2-sol"]):
        g = w.loc[model]
        c = F.MODEL_COLOR[F.SHORT[model]]
        for _, r in g.iterrows():
            ax.plot([0, 1], [r["control (no practice)"], r["practice + review"]], color=F.AXIS, lw=1.2, zorder=1)
        ax.scatter(np.zeros(len(g)), g["control (no practice)"], s=50, color=F.INK2, zorder=2)
        ax.scatter(np.ones(len(g)), g["practice + review"], s=50, color=c, zorder=2)
        m0, m1 = g["control (no practice)"].mean(), g["practice + review"].mean()
        ax.plot([-0.18, 0.18], [m0, m0], color=F.INK, lw=3)
        ax.plot([0.82, 1.18], [m1, m1], color=c, lw=3)
        ax.text(-0.22, m0, f"{m0:.0f}", ha="right", va="center", fontsize=F.fs(9.5), fontweight="bold")
        ax.text(1.22, m1, f"{m1:.0f}", ha="left", va="center", fontsize=F.fs(9.5), fontweight="bold", color=c)
        ax.set_xticks([0, 1], ["no practice", "practice week\n+ review"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(F.MODEL_NAME[F.SHORT[model]], loc="left", fontsize=F.fs(10))
        F.style_axis(ax)
    axes[0].set_ylabel("% of perfect-foresight RT profit\n(test week)")
    F.save(fig, "10_burnin")
    F.plt.close(fig)


if __name__ == "__main__":
    main()  # writes results/burnin/runs.csv, summary.csv
    figure()  # results/figures[/poster]/10_burnin (POSTER=1 for poster size)
