"""As-of backtests: how would a strategy have done over the last few complete days?

Used by the L4 agent's `backtest` tool and by the non-LLM `select` baseline. A backtest
runs the ordinary Simulator on a copy of the prices that contains only rows already
published at decision time (RT price published), so it cannot see the future.

Strategies are small parameter families of the conventional operators:
  optimizer  {use_dam: bool, terminal_frac: 0..1, margin: $/MWh}
  threshold  {lo_q: 0..1, hi_q: 0..1}
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from .operators.baselines import OracleOperator, RollingOptimizerOperator, ThresholdOperator
from .sim import Operator, Simulator

STRATEGIES = {
    "optimizer": {"use_dam": True, "terminal_frac": 0.5, "margin": 0.0},
    "threshold": {"lo_q": 0.25, "hi_q": 0.75},
}

# Fixed candidate grid for the `select` baseline (chosen on 2024 dev weeks, not 2025).
GRID = [
    ("optimizer", {"use_dam": False, "terminal_frac": 0.5, "margin": 0.0}),
    ("optimizer", {"use_dam": False, "terminal_frac": 0.5, "margin": 10.0}),
    ("optimizer", {"use_dam": False, "terminal_frac": 0.2, "margin": 0.0}),
    ("optimizer", {"use_dam": True, "terminal_frac": 0.5, "margin": 0.0}),
    ("optimizer", {"use_dam": True, "terminal_frac": 0.5, "margin": 10.0}),
    ("threshold", {"lo_q": 0.25, "hi_q": 0.75}),
    ("threshold", {"lo_q": 0.15, "hi_q": 0.85}),
    ("threshold", {"lo_q": 0.35, "hi_q": 0.65}),
]


def clean_params(strategy: str, params: dict | None) -> dict:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; use one of {list(STRATEGIES)}")
    p = dict(STRATEGIES[strategy])
    for k, v in (params or {}).items():
        if k not in p:
            raise ValueError(f"unknown parameter {k!r} for {strategy}; allowed: {list(p)}")
        p[k] = bool(v) if isinstance(p[k], bool) else float(v)
    if strategy == "optimizer":
        p["terminal_frac"] = float(np.clip(p["terminal_frac"], 0, 1))
        p["margin"] = float(np.clip(p["margin"], -50, 200))
    else:
        p["lo_q"] = float(np.clip(p["lo_q"], 0.01, 0.99))
        p["hi_q"] = float(np.clip(p["hi_q"], 0.01, 0.99))
        if p["hi_q"] <= p["lo_q"]:
            raise ValueError("hi_q must be above lo_q")
    return p


def make_strategy(strategy: str, params: dict | None = None) -> Operator:
    p = clean_params(strategy, params)
    if strategy == "optimizer":
        return RollingOptimizerOperator(use_dam=p["use_dam"], terminal_frac=p["terminal_frac"], margin=p["margin"])
    return ThresholdOperator(lo_q=p["lo_q"], hi_q=p["hi_q"])


def asof_prices(data) -> pd.DataFrame:
    """Rows of the price frame whose RT price is published at data.now."""
    return data._p.iloc[: data._rt_n]


def complete_days(frame: pd.DataFrame, n: int) -> list:
    counts = frame.dropna(subset=["rt_price"]).groupby("local_date").size()
    full = [d for d, c in counts.items() if c >= 92]  # 92..100 intervals (DST days)
    return full[-n:]


def backtest(data, spec, strategy: str, params: dict | None = None, days: int = 7,
             with_oracle: bool = True) -> dict:
    """Run `strategy` over the last `days` complete published days. Returns per-day profits,
    the total, and the RT-only perfect-foresight total on the same days."""
    frame = asof_prices(data)
    ds = complete_days(frame, days + 1)[1:]  # keep one earlier day so DAM history exists
    if len(ds) < 2:
        raise ValueError("not enough published history to backtest yet")
    start, end = ds[0], ds[-1]
    sim = Simulator(frame, spec, start, end)
    res = sim.run(make_strategy(strategy, params))
    daily = res.ledger["net"].groupby(res.ledger.index.tz_convert("US/Central").date).sum()
    out = {"strategy": strategy, "params": clean_params(strategy, params), "days": len(daily),
           "daily": [float(v) for v in daily.values], "total": float(daily.sum())}
    if with_oracle:
        o = Simulator(frame, spec, start, end, dam_enabled=False).run(OracleOperator(use_dam=False))
        out["oracle_rt_total"] = float(o.summary["net_profit"])
    return out


def last_day_review(data, spec) -> dict | None:
    """Perfect-foresight RT-only profit on the last complete published day (hindsight)."""
    frame = asof_prices(data)
    ds = complete_days(frame, 1)
    if not ds:
        return None
    d = ds[0]
    o = Simulator(frame, spec, d, d, dam_enabled=False).run(OracleOperator(use_dam=False))
    return {"day": d, "oracle_rt": float(o.summary["net_profit"])}


class SelectOperator(Operator):
    """Non-LLM control for L4: each day, backtest every GRID strategy on the last 7 days
    and run the best one. Shows what plain backtest selection achieves without an LLM."""

    name = "select_backtest"

    def __init__(self, days: int = 7):
        self.days = days
        self.choice: dict = {}
        self.history: list = []

    def _pick(self, obs):
        d = obs.delivery_day
        if d not in self.choice:
            best, best_v = None, -np.inf
            for strat, params in GRID:
                try:
                    v = backtest(obs.data, obs.spec, strat, params, self.days, with_oracle=False)["total"]
                except ValueError:
                    continue
                if v > best_v:
                    best, best_v = (strat, params), v
            self.choice[d] = best or ("optimizer", {"use_dam": False})
            self.history.append({"day": str(d), "strategy": self.choice[d][0], **self.choice[d][1]})
        return make_strategy(*self.choice[d])

    def dam_bids(self, obs):
        return self._pick(obs).dam_bids(obs)

    def rt_bids(self, obs):
        return self._pick(obs).rt_bids(obs)

    def usage(self):
        import collections
        c = collections.Counter(f"{h['strategy']}" + ("+dam" if h.get("use_dam") else "") for h in self.history)
        return {"choices": str(dict(c))}
