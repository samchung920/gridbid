"""Analyze the 12-week learning-curve runs (tag learning_curve) and draw the figure.

Per week: net profit as % of that week's RT-only perfect-foresight profit (oracle run per week,
no LLM). Reference: the rolling optimizer run continuously over the same 84 days.
Learning = memory minus control, by week of experience; early (weeks 2-4) vs late (weeks 9-12).

  uv run python scripts/learning_curve_compare.py         # POSTER=1 for poster-size figure
"""

from __future__ import annotations

import glob
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures as F  # noqa: E402  (shared style, palette, POSTER switch)
from learning_curve import END, START, TAG  # noqa: E402

from gridbid.battery import BatterySpec  # noqa: E402
from gridbid.data.ercot import load_prices  # noqa: E402
from gridbid.experiments import ROOT, RUNS  # noqa: E402
from gridbid.operators.baselines import OracleOperator, RollingOptimizerOperator  # noqa: E402
from gridbid.sim import TZ, Simulator  # noqa: E402

OUT = ROOT / "results" / "learning_curve"
plt = F.plt


def week_of(dates) -> np.ndarray:
    return np.array([(pd.Timestamp(d).date() - START).days // 7 + 1 for d in dates])


def references():
    f = OUT / "references.csv"
    if f.exists():
        return pd.read_csv(f, index_col=0)
    spec = BatterySpec.from_yaml(ROOT / "configs" / "battery_100mw_200mwh.yaml")
    prices = load_prices("HB_WEST", [2024, 2025])
    orc = {}
    for w in range(12):
        a = START + timedelta(days=7 * w)
        orc[w + 1] = Simulator(prices, spec, a, a + timedelta(days=6), dam_enabled=False).run(
            OracleOperator(use_dam=False)).summary["net_profit"]
    lg = Simulator(prices, spec, START, END).run(RollingOptimizerOperator()).ledger
    opt = lg["net"].groupby(week_of(lg.index.tz_convert(TZ).date)).sum()
    ref = pd.DataFrame({"oracle_rt": pd.Series(orc), "opt": opt})
    OUT.mkdir(parents=True, exist_ok=True)
    ref.to_csv(f)
    return ref


def main():
    ref = references()
    rows = []
    for f in glob.glob(str(RUNS / TAG / "*" / "summary.json")):
        s = json.load(open(f))
        daily = pd.read_csv(Path(f).parent / "daily_profit.csv", index_col=0)["net"]
        wk = daily.groupby(week_of(daily.index)).sum()
        for w, v in wk.items():
            rows.append(dict(model=F.SHORT.get(s["model"], s["model"]), arm=s["arm"], rep=s["rep"], week=w,
                             pct=100 * v / ref.loc[w, "oracle_rt"]))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "weekly.csv", index=False)
    opt_pct = 100 * ref["opt"] / ref["oracle_rt"]
    m = d.groupby(["model", "arm", "week"]).pct.mean().unstack("arm")
    m["gap"] = m["memory"] - m["control"]
    print(m.round(1).to_string())
    print("\noptimizer by week:", opt_pct.round(1).to_dict())
    summ = []
    for model, g in m.groupby(level=0):
        g = g.droplevel(0)
        early, late = g.loc[2:4, "gap"].mean(), g.loc[9:12, "gap"].mean()
        slope = np.polyfit(g.index[1:], g["gap"].iloc[1:], 1)[0]
        summ.append(dict(model=model, wk1_gap=g.loc[1, "gap"], gap_wk2_4=early, gap_wk9_12=late,
                         gap_all=g.loc[2:, "gap"].mean(), slope_per_week=slope,
                         memory_mean=g["memory"].mean(), control_mean=g["control"].mean(), opt_mean=opt_pct.mean()))
    t = pd.DataFrame(summ).round(1)
    t.to_csv(OUT / "summary.csv", index=False)
    print("\n", t.to_string(index=False))

    # figure: memory - control gap by week, per model (individual repeats as faint dots)
    fig, ax = plt.subplots(figsize=(8, 4.6) if F.POSTER else (8, 4.2))
    ax.axhline(0, color=F.INK2, lw=1)
    rep = d.pivot_table(index=["model", "rep", "week"], columns="arm", values="pct")
    rep["gap"] = rep["memory"] - rep["control"]
    for model in ["luna", "sol"]:
        if model not in m.index.get_level_values(0):
            continue
        c = F.MODEL_COLOR[model]
        g = m.loc[model]
        r = rep.loc[model].reset_index()
        ax.scatter(r.week + (-0.08 if model == "luna" else 0.08), r.gap, s=22, color=c, alpha=0.35, lw=0)
        ax.plot(g.index, g["gap"], color=c, lw=2.2, ls=F.MODEL_LS[model], marker=F.MODEL_MARKER[model], ms=7, mec="white", mew=1.5, label=F.MODEL_NAME[model])
    ax.axvspan(0.5, 1.5, color=F.GRID, alpha=0.6, lw=0)
    ax.text(1, ax.get_ylim()[1], "no review\nyet", ha="center", va="top", fontsize=F.fs(8), color=F.INK2)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Week of experience (Feb 3 – Apr 27, 2025)")
    ax.set_ylabel("Memory minus no-memory\n(points of % of perfect-foresight profit)")
    F.style_axis(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False)
    F.save(fig, "9_learning_curve")
    plt.close(fig)


if __name__ == "__main__":
    main()
