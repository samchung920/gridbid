"""Do agents improve over a run? (2025 test weeks, tag main)

Each run is one week (7 delivery days). Decisions for delivery day k are made on day k-1, so
the agent's own-profit feedback first reaches the decisions for day 3 (day 1 is complete by
then). Days 1-2: no feedback yet; days 3-7: 1-5 days of feedback.

Per day we compute the gap to the rolling optimizer on the same day, in % of that week's mean
daily perfect-foresight (RT-only) profit, so days of different size are comparable. The chat
baseline gets no feedback and serves as the control for weekday / market effects.

  uv run python scripts/learning.py
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs" / "main"
OUT = ROOT / "results" / "figures"
SPIKE_WEEKS = {"wk2025-01", "wk2025-05"}
SHORT = {"gpt-6-luna": "luna", "claude-haiku-5.5": "haiku", "gpt-6.2-sol": "sol", "claude-sonnet-5.5": "sonnet"}


def daily(run_dir: Path) -> pd.Series:
    return pd.read_csv(run_dir / "daily_profit.csv", index_col=0)["net"]


def main():
    rows = []
    base = {}
    for d in glob.glob(str(RUNS / "*__none__*")):
        s = json.load(open(Path(d) / "summary.json"))
        base[(s["kind"], s["window"])] = daily(Path(d))
    for d in glob.glob(str(RUNS / "*")):
        s = json.load(open(Path(d) / "summary.json"))
        if not s.get("model") or s["model"] == "none":
            continue
        w = s["window"]
        net = daily(Path(d))
        opt, orc = base[("opt", w)], base[("oracle_rt", w)]
        scale = orc.mean()
        for i, (day, v) in enumerate(net.items(), start=1):
            rows.append(dict(op=f"{s['kind']}·{SHORT.get(s['model'], s['model'])}", kind=s["kind"],
                             model=SHORT.get(s["model"], s["model"]), week=w, rep=s["rep"], day_n=i,
                             gap=100 * (v - opt[day]) / scale, pct=100 * v / scale))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "learning_daily.csv", index=False)

    def table(sub, label):
        t = sub.groupby(["kind", "day_n"]).gap.mean().unstack().round(1)
        early = sub[sub.day_n <= 2].groupby("kind").gap.mean()
        late = sub[sub.day_n >= 5].groupby("kind").gap.mean()
        t["late−early"] = (late - early).round(1)
        # bootstrap over runs (week x rep) of the late-minus-early change
        ci = {}
        rng = np.random.default_rng(0)
        for k, g in sub.groupby("kind"):
            per_run = g.groupby(["week", "rep"]).apply(
                lambda x: x[x.day_n >= 5].gap.mean() - x[x.day_n <= 2].gap.mean()).values
            b = [rng.choice(per_run, len(per_run)).mean() for _ in range(5000)]
            ci[k] = f"[{np.percentile(b, 5):.0f}, {np.percentile(b, 95):.0f}]"
        t["90% CI"] = pd.Series(ci)
        print(f"\n{label}: gap to the optimizer by day of run (points of mean daily perfect-foresight profit)")
        print(t.to_string())

    normal = df[~df.week.isin(SPIKE_WEEKS)]
    for m in ["luna", "haiku", "sol"]:
        table(normal[normal.model == m], f"{m}, 6 normal weeks")


if __name__ == "__main__":
    main()
