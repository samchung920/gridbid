"""The market simulation: decision clock, as-of data access, clearing, settlement.

Timeline for each delivery day D (local Central time):

  D-1 10:00  DAM decision : operator submits hourly DAM bid curves for D.
                            They clear against the historical DAM price of D,
                            which the operator cannot see until 14:00.
  D-1 14:30  RT decision  : DAM prices and the operator's DAM awards for D are
                            now public. Operator submits hourly real-time bid
                            curves for any hour starting >= 1 hour from now
                            through the end of D (so it can also revise the
                            rest of D-1).
  hourly     (optional)   : in hourly mode the operator may replace the RT
                            curve for the hour that starts one hour later.
  every 15 min            : the RT curve for that hour clears against the
                            historical 15-minute RT settlement point price;
                            the battery dispatches what cleared, limited by
                            its power and SOC limits.

Settlement (two-settlement, no hedges, price taker):
  DAM  : award_mw * dam_price * 1h            (hourly, paid on the award)
  RT   : (delivered_mw - award_mw) * rt_price * 0.25h   (each 15 minutes)
  wear : degradation_cost * discharged_MWh
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from .battery import Battery, BatterySpec
from .market import BidCurve, BidError, trim_dam_awards

TZ = "US/Central"
DT_H = 0.25
DAM_DECISION_LOCAL = (10, 0)
RT_DECISION_LOCAL = (14, 30)
RT_UPDATE_LEAD = pd.Timedelta(hours=1)


def local_ts(d: date, hour: int, minute: int = 0) -> pd.Timestamp:
    """A local wall-clock time on date d, as a UTC timestamp."""
    return pd.Timestamp(datetime(d.year, d.month, d.day, hour, minute)).tz_localize(TZ).tz_convert("UTC")


# --------------------------------------------------------------------------------------
# As-of data access. This is the ONLY way an operator (or its tools) sees prices.
# --------------------------------------------------------------------------------------
def _utc64(x) -> np.ndarray:
    """tz-aware timestamps -> naive UTC datetime64 (for searchsorted)."""
    s = pd.Series(x) if not isinstance(x, pd.Series) else x
    return pd.to_datetime(s, utc=True).dt.tz_localize(None).to_numpy()


class PriceStore:
    """Prices plus precomputed publish-time indexes (built once per run)."""

    def __init__(self, prices: pd.DataFrame):
        self.p = prices
        self.rt_pub = _utc64(prices["rt_publish"])
        if not (np.diff(self.rt_pub.astype("int64")) >= 0).all():
            raise ValueError("RT publish times must be sorted")
        self.dam = prices.groupby("hour_start", sort=True).agg(
            dam_price=("dam_price", "first"), dam_publish=("dam_publish", "first"))
        self.dam_pub = _utc64(self.dam["dam_publish"])
        if not (np.diff(self.dam_pub.astype("int64")) >= 0).all():
            raise ValueError("DAM publish times must be sorted")


class DataView:
    """Read-only view of prices that were published at or before `now`."""

    def __init__(self, store: PriceStore, now: pd.Timestamp):
        self._p = store.p
        self.now = now
        t = now.tz_convert("UTC").tz_localize(None).to_datetime64()
        self._rt_n = int(np.searchsorted(store.rt_pub, t, side="right"))
        self._dam = store.dam
        self._dam_n = int(np.searchsorted(store.dam_pub, t, side="right"))

    def rt_prices(self, lookback: pd.Timedelta = pd.Timedelta(days=7)) -> pd.Series:
        """15-minute RT prices already published, most recent `lookback`."""
        s = self._p["rt_price"].iloc[: self._rt_n]
        return s[s.index >= self.now - lookback - pd.Timedelta(hours=1)].dropna().copy()

    def dam_prices(self, lookback: pd.Timedelta = pd.Timedelta(days=7)) -> pd.Series:
        """Hourly DAM prices already published (may include tomorrow after 14:00)."""
        s = self._dam["dam_price"].iloc[: self._dam_n]
        return s[s.index >= self.now - lookback].copy()

    def last_rt_price(self) -> float | None:
        s = self._p["rt_price"].iloc[max(0, self._rt_n - 8): self._rt_n].dropna()
        return float(s.iloc[-1]) if len(s) else None


@dataclass
class Observation:
    now: pd.Timestamp  # UTC
    kind: str  # "dam" | "rt" | "rt_update"
    delivery_day: date
    target_hours: list[pd.Timestamp]  # UTC hour starts the operator may bid on
    soc_mwh: float
    spec: BatterySpec
    data: DataView
    dam_awards: dict[pd.Timestamp, float]  # published awards (after 14:00 D-1)
    rt_curves: dict[pd.Timestamp, BidCurve]  # own curves on file for future hours
    pnl_to_date: float
    last_error: str | None = None
    daily_net: dict = field(default_factory=dict)  # own net profit per completed local day

    @property
    def now_local(self) -> pd.Timestamp:
        return self.now.tz_convert(TZ)


class Operator:
    """Base class. Override any of the three hooks; returning {} means no bids."""

    name = "base"
    sees_future = False  # only the perfect-foresight oracle sets this

    def on_start(self, sim: "Simulator"):  # noqa: D401 - optional hook
        pass

    def dam_bids(self, obs: Observation) -> dict[pd.Timestamp, BidCurve]:
        return {}

    def rt_bids(self, obs: Observation) -> dict[pd.Timestamp, BidCurve]:
        return {}

    def rt_update(self, obs: Observation) -> dict[pd.Timestamp, BidCurve]:
        return {}

    def usage(self) -> dict:
        """Token / cost accounting for LLM operators."""
        return {}


@dataclass
class RunResult:
    operator: str
    ledger: pd.DataFrame
    decisions: list[dict] = field(default_factory=list)
    summary: dict = field(default_factory=dict)


class Simulator:
    def __init__(self, prices: pd.DataFrame, spec: BatterySpec, start: date, end: date,
                 hourly_updates: bool = False, dam_enabled: bool = True):
        """Simulate delivery days start..end inclusive (local dates)."""
        self.prices = prices
        self.store = PriceStore(prices)
        self.spec = spec
        self.start, self.end = start, end
        self.hourly_updates = hourly_updates
        self.dam_enabled = dam_enabled
        t0, t1 = local_ts(start, 0), local_ts(end + timedelta(days=1), 0)
        self.window = prices[(prices.index >= t0) & (prices.index < t1)]
        if self.window.empty:
            raise ValueError("no prices in the simulation window")

    # ----------------------------------------------------------------------------------
    def _hours_of(self, d: date) -> list[pd.Timestamp]:
        t0, t1 = local_ts(d, 0), local_ts(d + timedelta(days=1), 0)
        return list(pd.date_range(t0, t1, freq="h", inclusive="left"))

    def _events(self) -> list[tuple[pd.Timestamp, int, str, date]]:
        ev = []
        d = self.start
        while d <= self.end:
            prev = d - timedelta(days=1)
            if self.dam_enabled:
                ev.append((local_ts(prev, *DAM_DECISION_LOCAL), 0, "dam", d))
            ev.append((local_ts(prev, *RT_DECISION_LOCAL), 1, "rt", d))
            if self.hourly_updates:
                for h in self._hours_of(d):
                    ev.append((h - RT_UPDATE_LEAD, 2, "rt_update", d))
            d += timedelta(days=1)
        ev.sort(key=lambda e: (e[0], e[1]))
        return ev

    def run(self, op: Operator, progress: bool = False, until: pd.Timestamp | None = None) -> RunResult:
        """Run the operator. Intervals are simulated up to the first missing RT price (live
        mode); decision events up to `until` still fire after that."""
        spec = self.spec
        battery = Battery(spec)
        p = self.window
        dam_awards: dict[pd.Timestamp, float] = {}  # cleared (hidden until publish)
        dam_publish: dict[pd.Timestamp, pd.Timestamp] = {}
        rt_curves: dict[pd.Timestamp, BidCurve] = {}
        decisions: list[dict] = []
        rows = []
        pnl = 0.0
        daily: dict = {}
        last_error: str | None = None
        op.on_start(self)
        events = self._events()
        ei = 0
        idx = p.index
        rt = p["rt_price"].to_numpy()
        damp = p["dam_price"].to_numpy()
        hour_start = p["hour_start"].to_numpy()
        local_dates = p["local_date"].to_numpy()
        current_day = None
        dam_hour_price = self.store.dam["dam_price"].dropna()  # includes hours with no RT price yet
        t_wall = time.time()

        def visible_awards(now):
            return {h: a for h, a in dam_awards.items() if dam_publish[h] <= now and h >= now - pd.Timedelta(hours=1)}

        def fire(ev):
            nonlocal last_error
            now, _, kind, day = ev
            if kind == "dam":
                targets = self._hours_of(day)
            elif kind == "rt":
                targets = [h for h in self._hours_of(day - timedelta(days=1)) + self._hours_of(day)
                           if h >= now + RT_UPDATE_LEAD and h >= idx[0]]
            else:
                targets = [now + RT_UPDATE_LEAD]
            obs = Observation(
                now=now, kind=kind, delivery_day=day, target_hours=targets, soc_mwh=battery.soc,
                spec=spec, data=DataView(self.store, now), dam_awards=visible_awards(now),
                rt_curves={h: c for h, c in rt_curves.items() if h >= now}, pnl_to_date=pnl,
                last_error=last_error,
                daily_net={d: v for d, v in daily.items() if d < now.tz_convert(TZ).date()},
            )
            t = time.time()
            hook = {"dam": op.dam_bids, "rt": op.rt_bids, "rt_update": op.rt_update}[kind]
            try:
                bids = hook(obs) or {}
                err = None
            except Exception as exc:  # an operator crash = no bids this round
                bids, err = {}, f"{type(exc).__name__}: {exc}"
            accepted, rejected = {}, []
            target_set = set(targets)
            for h, curve in bids.items():
                h = pd.Timestamp(h)
                # keys may be hour starts (curve applies to all four intervals)
                # or 15-minute interval starts inside an open hour (RT only)
                if h not in target_set and (kind == "dam" or h.floor("h") not in target_set):
                    rejected.append((str(h), "hour not open for bidding"))
                    continue
                try:
                    accepted[h] = curve.validate(spec.power_mw)
                except BidError as exc:
                    rejected.append((str(h), str(exc)))
            if kind == "dam":
                hours = self._hours_of(day)
                raw = [accepted.get(h, BidCurve()).cleared_net_mw(float(dam_hour_price.get(h, np.nan)))
                       if h in dam_hour_price.index else 0.0 for h in hours]
                awards, trimmed = trim_dam_awards(raw, spec.power_mw, spec.energy_mwh / spec.charge_eff)
                pub = local_ts(day - timedelta(days=1), 14, 0)
                for h, a in zip(hours, awards):
                    dam_awards[h] = a
                    dam_publish[h] = pub
            else:
                trimmed = 0
                rt_curves.update(accepted)
            last_error = err or (f"rejected: {rejected[:3]}" if rejected else None)
            decisions.append({
                "time": now, "kind": kind, "day": str(day), "n_bids": len(bids), "n_accepted": len(accepted),
                "rejected": rejected, "error": err, "dam_trimmed_hours": trimmed, "soc": battery.soc,
                "seconds": time.time() - t,
                "bids": {str(h): c.to_dict() for h, c in accepted.items()},
            })

        missing = np.flatnonzero(np.isnan(rt))
        n_real = int(missing[0]) if len(missing) else len(p)
        for i in range(n_real):
            t = idx[i]
            while ei < len(events) and events[ei][0] <= t:
                fire(events[ei])
                ei += 1
            if local_dates[i] != current_day:
                current_day = local_dates[i]
                battery.new_day()
                if progress and pd.Timestamp(current_day).day == 1:
                    print(f"  [{op.name}] {current_day}  pnl=${pnl:,.0f}  ({time.time() - t_wall:.0f}s)", flush=True)
            h = pd.Timestamp(hour_start[i])
            curve = rt_curves.get(t)
            if curve is None:
                curve = rt_curves.get(h)
            price = float(rt[i])
            requested = curve.cleared_net_mw(price) if curve is not None else 0.0
            r = battery.step(requested, DT_H)
            award = dam_awards.get(h, 0.0)
            delivered = r.discharge_mw - r.charge_mw
            rev_da = award * float(damp[i]) * DT_H  # hourly award spread over 4 intervals
            rev_rt = (delivered - award) * price * DT_H
            wear = spec.degradation_cost_per_mwh * r.discharge_mw * DT_H
            net = rev_da + rev_rt - wear
            pnl += net
            daily[local_dates[i]] = daily.get(local_dates[i], 0.0) + net
            rows.append((t, price, float(damp[i]), award, requested, r.charge_mw, r.discharge_mw,
                         r.soc_start, r.soc_end, r.curtailed_mw, rev_da, rev_rt, wear, net))
        while until is not None and ei < len(events) and events[ei][0] <= until:
            fire(events[ei])
            ei += 1
        ledger = pd.DataFrame(rows, columns=[
            "interval_start", "rt_price", "dam_price", "dam_award_mw", "requested_mw", "charge_mw",
            "discharge_mw", "soc_start", "soc_end", "curtailed_mw", "rev_dam", "rev_rt", "wear_cost", "net",
        ]).set_index("interval_start")
        res = RunResult(op.name, ledger, decisions)
        res.summary = summarize(ledger, spec, decisions, op.usage())
        res.summary["operator"] = op.name
        res.summary["wall_seconds"] = time.time() - t_wall
        return res


def summarize(ledger: pd.DataFrame, spec: BatterySpec, decisions: list[dict], usage: dict) -> dict:
    days = len(ledger) * DT_H / 24
    discharged = ledger["discharge_mw"].sum() * DT_H
    charged = ledger["charge_mw"].sum() * DT_H
    net = ledger["net"].sum()
    out = {
        "days": round(days, 2),
        "net_profit": net,
        "rev_dam": ledger["rev_dam"].sum(),
        "rev_rt": ledger["rev_rt"].sum(),
        "wear_cost": ledger["wear_cost"].sum(),
        "profit_per_kw_year": net / (spec.power_mw * 1000) * 365 / max(days, 1e-9),
        "charged_mwh": charged,
        "discharged_mwh": discharged,
        "cycles": discharged / spec.energy_mwh,
        "cycles_per_day": discharged / spec.energy_mwh / max(days, 1e-9),
        "curtailed_mwh": ledger["curtailed_mw"].sum() * DT_H,
        "dam_abs_award_mwh": ledger["dam_award_mw"].abs().sum() * DT_H,
        "dam_trimmed_hours": sum(d.get("dam_trimmed_hours", 0) for d in decisions),
        "rejected_bids": sum(len(d.get("rejected", [])) for d in decisions),
        "operator_errors": sum(1 for d in decisions if d.get("error")),
        "decisions": len(decisions),
    }
    out.update({f"usage_{k}": v for k, v in usage.items()})
    if "cost_usd" in usage:
        out["net_profit_after_api"] = net - usage["cost_usd"]
    return out
