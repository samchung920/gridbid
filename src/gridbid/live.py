"""Live paper trading against current ERCOT prices (via gridstatus).

Each tick:
  1. Refresh prices: DAM hourly for the last ~21 days and tomorrow once published; RT
     15-minute for the last few days (ERCOT keeps ~5 days of RT reports online). Days
     that are complete are cached and not re-downloaded.
  2. Re-run the ordinary `Simulator` from the live start date to the end of the latest
     DAM day, `until=now`. Every operator is wrapped in `CachedOperator`: the first time a
     decision event comes up, the real operator is called and its bids are appended to
     bids.jsonl with the wall-clock time and a SHA-256 of the bids; on later ticks the
     cached bids are replayed. Intervals settle as their RT prices are published.
So live trading uses exactly the same clearing and settlement code as the backtests, and
every bid is on disk, timestamped, before the prices it trades against exist.

Note: the live market runs under ERCOT's RTC+B design (since 2025-12-05). GridBid still
models it as energy only, price taker: "what these bids would have earned at actual prices".
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .battery import BatterySpec
from .data.ercot import DAM_PUBLISH_HOUR_LOCAL, RT_PUBLISH_LAG, TZ
from .market import BidCurve
from .sim import Operator, Simulator

LIVE = Path(__file__).resolve().parents[2] / "results" / "live"
FAR_FUTURE = pd.Timestamp("2200-01-01", tz="UTC")


# ------------------------------------------------------------------------------ data
class LiveData:
    def __init__(self, location: str, cache: Path):
        self.location = location
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)

    def _fetch(self, market: str, d: date) -> pd.DataFrame:
        from gridstatus import Ercot, Markets

        mk = Markets.DAY_AHEAD_HOURLY if market == "dam" else Markets.REAL_TIME_15_MIN
        df = Ercot().get_spp(date=pd.Timestamp(d), market=mk, location_type="Trading Hub")
        df = df[df["Location"] == self.location]
        return pd.DataFrame({"interval_start": pd.to_datetime(df["Interval Start"]).dt.tz_convert("UTC"),
                             "price": df["SPP"].astype(float)})

    def day(self, market: str, d: date, complete_after: pd.Timestamp) -> pd.DataFrame:
        """Cached if the day is complete (all its prices published before `complete_after`)."""
        path = self.cache / f"{market}_{d}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        try:
            df = self._fetch(market, d)
        except Exception as exc:  # not yet published / outside ERCOT's online window
            print(f"[live] no {market} for {d}: {type(exc).__name__}")
            return pd.DataFrame(columns=["interval_start", "price"])
        expected = 24 if market == "dam" else 96
        end_of_day = pd.Timestamp(d + timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
        if len(df) >= expected - 1 and complete_after > end_of_day + pd.Timedelta(minutes=45):
            df.to_parquet(path)
        return df

    def frame(self, start: date, now: pd.Timestamp, dam_days: int = 21, rt_days: int = 5) -> pd.DataFrame:
        """Prices in `load_prices` schema, from `start - dam_days` to the last published DAM day.
        RT rows not yet published have NaN price and an infinite publish time."""
        today = now.tz_convert(TZ).date()
        first = min(start, today) - timedelta(days=dam_days)
        dam = []
        d = first
        while d <= today + timedelta(days=1):
            dam.append(self.day("dam", d, now))
            d += timedelta(days=1)
        dam = pd.concat(dam).drop_duplicates("interval_start").set_index("interval_start")["price"].sort_index()
        if dam.empty:
            raise RuntimeError("no DAM prices fetched")
        rt = []
        d = max(first, today - timedelta(days=rt_days))
        while d <= today:
            rt.append(self.day("rt", d, now))
            d += timedelta(days=1)
        rt = pd.concat(rt).drop_duplicates("interval_start").set_index("interval_start")["price"].sort_index()
        last_hour = dam.index.max()
        idx = pd.date_range(dam.index.min(), last_hour + pd.Timedelta(minutes=45), freq="15min")
        hour = idx.floor("h")
        df = pd.DataFrame(index=idx)
        df["rt_price"] = rt.reindex(idx).to_numpy()
        df["interval_end"] = idx + pd.Timedelta(minutes=15)
        # Rows up to the last fetched RT price are "published" (older days outside ERCOT's
        # online RT window stay NaN and are skipped by DataView). Rows after it do not
        # exist yet: infinite publish time, so no operator can see them.
        last_rt = df["rt_price"].last_valid_index()
        pub = df["interval_end"] + RT_PUBLISH_LAG
        df["rt_publish"] = pub.where(df.index <= last_rt, FAR_FUTURE) if last_rt is not None else FAR_FUTURE
        df["hour_start"] = hour
        df["dam_price"] = dam.reindex(hour).to_numpy()
        local = idx.tz_convert(TZ)
        dam_pub = (local.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=DAM_PUBLISH_HOUR_LOCAL)).tz_convert("UTC")
        df["dam_publish"] = dam_pub
        df["local_time"] = local
        df["local_date"] = local.date
        df = df[df["dam_price"].notna()]
        df.index.name = "interval_start"
        return df


# ------------------------------------------------------------------------------ operators
class CachedOperator(Operator):
    """Calls the real operator once per decision event; replays the cached bids afterwards."""

    def __init__(self, inner: Operator, log_path: Path):
        self.inner = inner
        self.name = inner.name
        self.log_path = log_path
        self.cache: dict[str, dict] = {}
        if log_path.exists():
            for line in log_path.read_text().splitlines():
                rec = json.loads(line)
                self.cache[rec["event"]] = rec

    def on_start(self, sim):
        self.inner.on_start(sim)

    def usage(self):
        return self.inner.usage()

    def _decide(self, obs, hook):
        key = f"{obs.kind}|{obs.now.isoformat()}"
        if key not in self.cache:
            t = pd.Timestamp.now(tz="UTC")
            bids = hook(obs) or {}
            payload = {str(h): c.to_dict() for h, c in bids.items()}
            blob = json.dumps(payload, sort_keys=True)
            rec = {"event": key, "operator": self.name, "decided_at": t.isoformat(),
                   "late_by_s": max(0.0, (t - obs.now).total_seconds()),
                   "sha256": hashlib.sha256((key + blob).encode()).hexdigest(), "bids": payload}
            with self.log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            self.cache[key] = rec
        return {pd.Timestamp(h): BidCurve.from_dict(c) for h, c in self.cache[key]["bids"].items()}

    def dam_bids(self, obs):
        return self._decide(obs, self.inner.dam_bids)

    def rt_bids(self, obs):
        return self._decide(obs, self.inner.rt_bids)

    def rt_update(self, obs):
        return self._decide(obs, self.inner.rt_update)


def tick(name: str, start: date, operators: list[Operator], location: str = "HB_WEST",
         spec: BatterySpec | None = None, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """One live step for every operator. Returns a summary table."""
    spec = spec or BatterySpec()
    now = now or pd.Timestamp.now(tz="UTC")
    root = LIVE / name
    root.mkdir(parents=True, exist_ok=True)
    data = LiveData(location, LIVE / "_prices" / location)
    prices = data.frame(start, now)
    last_dam_day = prices["local_date"].max()
    end = max(start, last_dam_day)
    rows = []
    for op in operators:
        safe = op.name.replace("/", "_").replace("[", "_").replace("]", "")
        cached = CachedOperator(op, root / f"bids__{safe}.jsonl")
        res = Simulator(prices, spec, start, end).run(cached, until=now)
        res.ledger.to_csv(root / f"ledger__{safe}.csv")
        s = res.summary
        rows.append({"operator": op.name, "settled_intervals": len(res.ledger), "net_profit": s["net_profit"],
                     "rev_dam": s["rev_dam"], "rev_rt": s["rev_rt"], "decisions": len(cached.cache),
                     "soc_now": float(res.ledger["soc_end"].iloc[-1]) if len(res.ledger) else spec.initial_soc})
    table = pd.DataFrame(rows).sort_values("net_profit", ascending=False)
    table.to_csv(root / "leaderboard.csv", index=False)
    (root / "status.json").write_text(json.dumps({
        "updated": now.isoformat(), "start": str(start), "last_dam_day": str(last_dam_day),
        "last_rt_interval": str(prices["rt_price"].last_valid_index()),
    }, indent=2))
    return table
