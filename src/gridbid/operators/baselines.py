"""Non-LLM operators: idle, perfect-foresight oracle, threshold rule, rolling optimizer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..market import PRICE_CAP, PRICE_FLOOR, BidCurve, Segment
from ..optimize import solve_dispatch
from ..sim import DT_H, TZ, Observation, Operator, Simulator


class IdleOperator(Operator):
    """Never bids. Must earn exactly $0 (smoke-test invariant)."""

    name = "idle"


class OracleOperator(Operator):
    """Perfect foresight upper bound. Solves one LP over the whole window with
    actual prices, then replays that plan through the simulator as
    self-schedules. It is the only operator that sees the future."""

    sees_future = True

    def __init__(self, use_dam: bool = True):
        self.use_dam = use_dam
        self.name = "oracle_two_settlement" if use_dam else "oracle_rt_only"

    def on_start(self, sim: Simulator):
        w = sim.window
        hours = pd.Index(w["hour_start"].unique())
        hour_of_interval = hours.get_indexer(w["hour_start"])
        day_of_hour = pd.factorize(pd.Series(hours.tz_convert(TZ).date))[0]
        dam = w.groupby("hour_start")["dam_price"].first().reindex(hours).to_numpy()
        use_dam = self.use_dam and sim.dam_enabled
        self.lp = solve_dispatch(
            sim.spec, w["rt_price"].to_numpy(), sim.spec.initial_soc, DT_H,
            dam_prices=dam if use_dam else None,
            hour_of_interval=hour_of_interval if use_dam else None,
            day_of_hour=day_of_hour if use_dam else None,
        )
        self.awards = dict(zip(hours, self.lp.dam)) if use_dam else {}
        self.plan = dict(zip(w.index, self.lp.net))

    def dam_bids(self, obs):
        return {h: BidCurve.self_schedule(self.awards.get(h, 0.0)) for h in obs.target_hours}

    def rt_bids(self, obs):
        out = {}
        for h in obs.target_hours:
            for k in range(4):
                t = h + pd.Timedelta(minutes=15 * k)
                if t in self.plan:
                    out[t] = BidCurve.self_schedule(round(float(self.plan[t]), 9))
        return out


class ThresholdOperator(Operator):
    """Real-time only. Each day: charge at full power when the RT price is at or
    below the 25th percentile of the last 7 days of published RT prices,
    discharge at full power at or above the 75th percentile."""

    name = "rule_threshold"

    def __init__(self, lo_q: float = 0.25, hi_q: float = 0.75):
        self.lo_q, self.hi_q = lo_q, hi_q

    def rt_bids(self, obs):
        hist = obs.data.rt_prices(pd.Timedelta(days=7))
        if len(hist) < 96:
            return {}
        lo, hi = float(hist.quantile(self.lo_q)), float(hist.quantile(self.hi_q))
        if hi <= lo:
            hi = lo + 1.0
        P = obs.spec.power_mw
        curve = BidCurve(buy=[Segment(lo, P)], sell=[Segment(hi, P)])
        return {h: curve for h in obs.target_hours}


def _same_hour_forecast(hist: pd.Series, target_hours: list[pd.Timestamp], days: int = 7) -> np.ndarray:
    """Mean of the same local hour over the last `days` days of `hist`."""
    if hist.empty:
        return np.zeros(len(target_hours))
    h_local = hist.index.tz_convert(TZ).hour
    by_hour = hist.groupby(h_local).mean()
    overall = float(hist.mean())
    return np.array([float(by_hour.get(t.tz_convert(TZ).hour, overall)) for t in target_hours])


def curves_from_plan(plan_mw: np.ndarray, forecast: np.ndarray, spec, hours: list[pd.Timestamp],
                     opportunistic: bool = True, margin: float = 0.0) -> dict:
    """Turn an hourly MW plan into price-responsive bid curves.

    Planned discharge is offered at a break-even price (what the stored energy
    cost to buy, grossed up for losses and wear); planned charging is bid at
    the break-even price of the energy it will later be sold at. Spare power
    is offered only for extreme prices (spikes or negative prices).
    """
    P = spec.power_mw
    rte = spec.round_trip_eff
    wear = spec.degradation_cost_per_mwh
    charge_h = plan_mw < -1e-3
    dis_h = plan_mw > 1e-3
    f = np.asarray(forecast, float)
    buy_ref = f[charge_h].mean() if charge_h.any() else np.quantile(f, 0.25)
    sell_ref = f[dis_h].mean() if dis_h.any() else np.quantile(f, 0.75)
    be_sell = buy_ref / rte + wear + margin  # don't sell for less than the energy cost
    be_buy = sell_ref * rte - wear - margin  # don't buy for more than it will sell for
    if be_buy >= be_sell:
        mid = 0.5 * (be_buy + be_sell)
        be_buy, be_sell = mid - 1.0, mid + 1.0
    spike = max(1.5 * float(np.max(f)), be_sell + 50.0, 150.0)
    low = min(0.0, float(np.min(f)) - 20.0, be_buy - 20.0)
    out = {}
    for q, h in zip(plan_mw, hours):
        q = float(np.clip(q, -P, P))
        sell, buy = [], []
        q = float(np.trunc(q * 10) / 10)  # 0.1 MW resolution (shorter prompts, still <= P)
        if q > 1e-3:
            sell.append(Segment(round(be_sell, 2), q))
            if P - q > 1e-3:
                sell.append(Segment(round(spike, 2), P - q))
            buy.append(Segment(round(low, 2), P))
        elif q < -1e-3:
            buy.append(Segment(round(be_buy, 2), -q))
            if P + q > 1e-3:
                buy.append(Segment(round(low, 2), P + q))
            sell.append(Segment(round(spike, 2), P))
        else:
            buy.append(Segment(round(low, 2), P))
            sell.append(Segment(round(spike, 2), P))
        if not opportunistic:  # keep only the planned position (used for DAM bids)
            if q > 1e-3:
                sell, buy = sell[:1], []
            elif q < -1e-3:
                buy, sell = buy[:1], []
            else:
                buy, sell = [], []
        out[h] = BidCurve(buy=buy, sell=sell)
    return out


class RollingOptimizerOperator(Operator):
    """Forecast + LP, re-planned every day (the strongest conventional method).

    DAM (10:00 D-1): forecast D's DAM prices as the same-hour average of the
    last 7 published DAM days; plan with the LP; offer the planned hourly
    position into the DAM at break-even prices.
    RT (14:30 D-1): D's DAM prices are now public and serve as the RT price
    forecast; re-plan from the next open hour to the end of D and submit
    price-responsive RT curves.
    """

    name = "rolling_optimizer"

    def __init__(self, use_dam: bool = True, terminal_frac: float = 0.5, margin: float = 0.0):
        self.use_dam = use_dam
        self.terminal_frac = terminal_frac
        self.margin = margin  # extra $/MWh required beyond break-even before trading

    def _plan(self, obs: Observation, hours: list[pd.Timestamp], hourly_forecast: np.ndarray):
        rt_f = np.repeat(hourly_forecast, 4)
        lp = solve_dispatch(obs.spec, rt_f, obs.soc_mwh, DT_H,
                            terminal_soc_min=self.terminal_frac * obs.spec.energy_mwh)
        return lp.net.reshape(-1, 4).mean(axis=1)

    def dam_bids(self, obs):
        if not self.use_dam:
            return {}
        hist = obs.data.dam_prices(pd.Timedelta(days=7))
        f = _same_hour_forecast(hist, obs.target_hours)
        plan = self._plan(obs, obs.target_hours, f)
        return curves_from_plan(plan, f, obs.spec, obs.target_hours, opportunistic=False,
                                margin=self.margin) if len(plan) else {}

    def rt_bids(self, obs):
        hours = obs.target_hours
        if not hours:
            return {}
        dam = obs.data.dam_prices(pd.Timedelta(days=3))
        fallback = _same_hour_forecast(obs.data.rt_prices(pd.Timedelta(days=7)), hours)
        f = np.array([float(dam.get(h, np.nan)) for h in hours])
        f = np.where(np.isnan(f), fallback, f)
        plan = self._plan(obs, hours, f)
        return curves_from_plan(plan, f, obs.spec, hours, margin=self.margin)
