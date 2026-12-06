"""Paired comparisons on the 2025 test weeks: per-week difference in % of RT oracle
(mean over repeats), wins out of weeks, and a bootstrap 90% interval over weeks.

  uv run python scripts/compare.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from figures import SPIKE_WEEKS, load, weekly_pct  # noqa: E402

PAIRS = [("L3 · luna", "Chat · sol"), ("L3 · haiku", "Chat · sol"), ("L3 · sol", "Chat · sol"),
         ("L3 · luna", "L3 · sol"), ("L4 · haiku", "L4 · sol"), ("L3 · luna", "Rolling optimizer (DAM+RT)"),
         ("L3 · luna", "L0 · luna"), ("L3 · sol", "L0 · sol"), ("L4 · luna", "Backtest selector (no LLM)"),
         ("L4 · sol", "Backtest selector (no LLM)"), ("L4 · luna", "L3 · luna"),
         ("Chat · sol", "Rolling optimizer (RT only)")]


def boot(x, n=20000, seed=0):
    r = np.random.default_rng(seed)
    m = r.choice(x, (n, len(x))).mean(axis=1)
    return np.percentile(m, [5, 95])


def main():
    d = weekly_pct(load("main"))
    w = d.groupby(["op", "week"]).pct.mean().unstack()
    rows = []
    for a, b in PAIRS:
        for name, cols in (("normal 6", [c for c in w.columns if c not in SPIKE_WEEKS]), ("all 8", list(w.columns))):
            diff = (w.loc[a, cols] - w.loc[b, cols]).values
            lo, hi = boot(diff)
            rows.append(dict(a=a, b=b, weeks=name, mean_diff=diff.mean(), wins=f"{(diff > 0).sum()}/{len(diff)}",
                             ci90_lo=lo, ci90_hi=hi))
    t = pd.DataFrame(rows).round(1)
    t.to_csv(Path(__file__).resolve().parents[1] / "results" / "figures" / "paired_comparisons.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
