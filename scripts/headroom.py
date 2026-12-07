"""How much could anyone gain on top of the rolling optimizer? (no LLM, no API cost)

Two ceilings, both using hindsight on purpose (they are upper bounds, not strategies):

  A. Perfect price forecast: the same rolling optimizer and bid curves, but the forecast it
     plans with is the actual price (DAM decision: D's actual DAM prices; RT decision: D's
     actual RT prices). Ceiling for ANY extra information that only improves the forecast.
  B. Best adjustments in hindsight: the optimizer keeps its normal forecast, and each day
     gets the best of a small grid of adjustments an agent could make (chosen greedily,
     day by day, scoring each choice by profit through the next day). Ceiling for an
     agent that adjusts the optimizer with these knobs.

Knobs (per delivery day): dam_frac (share of the planned DAM position actually offered),
morning / evening forecast multipliers (local hours 6-9 / 17-21), terminal SOC fraction,
margin ($/MWh required beyond break-even).

  uv run python scripts/headroom.py [--sets test_weeks dev_weeks] [--workers 8]
"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta

import numpy as np
import pandas as pd

from gridbid.battery import BatterySpec
from gridbid.data.ercot import load_prices
from gridbid.experiments import ROOT, windows
from gridbid.operators.baselines import (RollingOptimizerOperator, _same_hour_forecast, curves_from_plan)
from gridbid.sim import DT_H, TZ, Simulator

OUT = ROOT / "results" / "headroom"
DEFAULT = dict(dam_frac=1.0, morning=1.0, evening=1.0, terminal=0.5, margin=0.0)
GRID = dict(dam_frac=[0.0, 0.5, 1.0], morning=[1.0, 1.5], evening=[1.0, 1.5, 3.0],
            terminal=[0.25, 0.5, 0.75], margin=[0.0, 15.0])
SETTINGS = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]


def set_grid(fixed_terminal: bool):
    global SETTINGS
    g = {**GRID, "terminal": [0.5]} if fixed_terminal else GRID
    SETTINGS = [dict(zip(g, v)) for v in itertools.product(*g.values())]


def _day_of(hours):
    return hours[-1].tz_convert(TZ).date()


class KnobOptimizer(RollingOptimizerOperator):
    """Rolling optimizer whose plan can be adjusted per delivery day."""

    name = "knob_optimizer"

    def __init__(self, knobs: dict | None = None):
        super().__init__()
        self.knobs = knobs or {}

    def _k(self, hours):
        return {**DEFAULT, **self.knobs.get(_day_of(hours), {})}

    def _shape(self, f, hours, k):
        h = np.array([t.tz_convert(TZ).hour for t in hours])
        g = f.copy()
        g[(h >= 6) & (h <= 9)] *= k["morning"]
        g[(h >= 17) & (h <= 21)] *= k["evening"]
        return g

    def _plan_k(self, obs, hours, f, k):
        lp_f = np.repeat(f, 4)
        from gridbid.optimize import solve_dispatch
        lp = solve_dispatch(obs.spec, lp_f, obs.soc_mwh, DT_H, terminal_soc_min=k["terminal"] * obs.spec.energy_mwh)
        return lp.net.reshape(-1, 4).mean(axis=1)

    def _dam_forecast(self, obs):
        return _same_hour_forecast(obs.data.dam_prices(pd.Timedelta(days=7)), obs.target_hours)

    def _rt_forecast(self, obs):
        hours = obs.target_hours
        dam = obs.data.dam_prices(pd.Timedelta(days=3))
        fallback = _same_hour_forecast(obs.data.rt_prices(pd.Timedelta(days=7)), hours)
        f = np.array([float(dam.get(h, np.nan)) for h in hours])
        return np.where(np.isnan(f), fallback, f)

    def dam_bids(self, obs):
        hours = obs.target_hours
        if not hours:
            return {}
        k = self._k(hours)
        f = self._shape(self._dam_forecast(obs), hours, k)
        plan = self._plan_k(obs, hours, f, k) * k["dam_frac"]
        return curves_from_plan(plan, f, obs.spec, hours, opportunistic=False, margin=k["margin"])

    def rt_bids(self, obs):
        hours = obs.target_hours
        if not hours:
            return {}
        k = self._k(hours)
        f = self._shape(self._rt_forecast(obs), hours, k)
        plan = self._plan_k(obs, hours, f, k)
        return curves_from_plan(plan, f, obs.spec, hours, margin=k["margin"])


class PerfectForecastOptimizer(KnobOptimizer):
    """Ceiling A: plans with the actual prices (hindsight)."""

    name = "perfect_forecast_optimizer"
    sees_future = True

    def on_start(self, sim):
        w = sim.window
        self.rt_hourly = w.groupby("hour_start")["rt_price"].mean()
        self.dam_actual = w.groupby("hour_start")["dam_price"].first()

    def _dam_forecast(self, obs):
        base = super()._dam_forecast(obs)
        return np.array([float(self.dam_actual.get(h, b)) for h, b in zip(obs.target_hours, base)])

    def _rt_forecast(self, obs):
        base = super()._rt_forecast(obs)
        return np.array([float(self.rt_hourly.get(h, b)) for h, b in zip(obs.target_hours, base)])


def _sim(prices, spec, start, end, op):
    res = Simulator(prices, spec, start, end).run(op)
    return float(res.ledger["net"].sum()), res


def run_window(args):
    name, start, end, prices, spec, fixed_terminal = args
    set_grid(fixed_terminal)
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    base_total, base_res = _sim(prices, spec, start, end, KnobOptimizer())
    pf_total, _ = _sim(prices, spec, start, end, PerfectForecastOptimizer())
    # Ceiling B: greedy day by day
    chosen: dict = {}
    for i, d in enumerate(days):
        horizon = days[min(i + 1, len(days) - 1)]
        best, best_v = None, -np.inf
        for s in SETTINGS:
            v, _ = _sim(prices, spec, start, horizon, KnobOptimizer({**chosen, d: s}))
            if v > best_v + 1e-6:
                best, best_v = s, v
        chosen[d] = best
    knob_total, knob_res = _sim(prices, spec, start, end, KnobOptimizer(chosen))
    # single best constant setting for the whole week (hindsight, but one choice per week)
    const = []
    for s in SETTINGS:
        v, _ = _sim(prices, spec, start, end, KnobOptimizer({d: s for d in days}))
        const.append((v, s))
    const_v, const_s = max(const, key=lambda x: x[0])
    return dict(window=name, start=str(start), opt=base_total, perfect_forecast=pf_total,
                best_knobs_daily=knob_total, best_knobs_week=const_v, week_setting=const_s,
                all_constant=[dict(setting=s, net=v) for v, s in const],
                daily_settings={str(d): s for d, s in chosen.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["test_weeks", "dev_weeks"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fixed-terminal", action="store_true", help="keep end-of-day SOC at 50%% (no terminal knob)")
    a = ap.parse_args()
    spec = BatterySpec.from_yaml(ROOT / "configs" / "battery_100mw_200mwh.yaml")
    out = OUT / ("fixed_terminal" if a.fixed_terminal else "all_knobs")
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for ws in a.sets:
        for name, s, e in windows(ws):
            prices = load_prices("HB_WEST", sorted({s.year - (1 if s.month == 1 else 0), s.year}))
            jobs.append((name, s, e, prices, spec, a.fixed_terminal))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run_window, jobs))
    # perfect-foresight RT-only profit from the main runs, for the % metric
    for r in rows:
        for p in (ROOT / "results" / "runs").glob(f"*/oracle_rt__none__*__{r['window']}__r0"):
            r["oracle_rt"] = json.loads((p / "summary.json").read_text())["net_profit"]
            break
    (out / "headroom.json").write_text(json.dumps(rows, indent=2, default=str))
    df = pd.DataFrame(rows).set_index("window")
    cols = ["opt", "best_knobs_week", "best_knobs_daily", "perfect_forecast"]
    pct = df[cols].div(df["oracle_rt"], axis=0) * 100
    pct.to_csv(out / "headroom_pct.csv")
    print("\n% of perfect-foresight RT-only profit")
    print(pct.round(1).to_string())
    spike = pct.index.isin(["wk2025-01", "wk2025-05"])
    test = pct.index.str.startswith("wk2025")
    # tuned constant: the single setting with the best mean % on the 2024 dev weeks, applied to 2025
    tab = pd.DataFrame([dict(window=r["window"], key=json.dumps(c["setting"], sort_keys=True),
                             pct=100 * c["net"] / r["oracle_rt"]) for r in rows for c in r["all_constant"]])
    piv = tab.pivot(index="key", columns="window", values="pct")
    dev_cols = [c for c in piv.columns if c.startswith("wk2024")]
    best_key = piv[dev_cols].mean(axis=1).idxmax()
    pct["dev_tuned_const"] = piv.loc[best_key].reindex(pct.index)
    print("dev-tuned constant setting:", best_key)
    pct.to_csv(out / "headroom_pct.csv")
    for lab, m in [("test, normal 6", test & ~spike), ("test, all 8", test), ("dev 2024", ~test)]:
        if m.any():
            print(f"{lab:16s}", pct[m].mean().round(1).to_dict())


if __name__ == "__main__":
    main()
