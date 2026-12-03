"""Synthetic price frames with the same schema as `ercot.load_prices` (for tests)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .ercot import DAM_PUBLISH_HOUR_LOCAL, RT_PUBLISH_LAG, TZ


def make_prices(start: date, days: int, rt=None, dam=None, seed: int = 0) -> pd.DataFrame:
    """rt(local_ts) / dam(local_hour_ts) -> price. Defaults: noisy daily shape."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start).tz_localize(TZ)
    t1 = pd.Timestamp(start + timedelta(days=days)).tz_localize(TZ)
    idx_local = pd.date_range(t0, t1, freq="15min", inclusive="left")
    idx = idx_local.tz_convert("UTC")
    hour = idx.floor("h")
    local = idx.tz_convert(TZ)

    def default_dam(h_local):
        return 30 + 40 * np.sin((h_local.hour - 9) / 24 * 2 * np.pi)

    dam_fn = dam or default_dam
    dam_by_hour = {h: float(dam_fn(h.tz_convert(TZ))) for h in pd.Index(hour).unique()}
    dam_vals = np.array([dam_by_hour[h] for h in hour])
    if rt is None:
        rt_vals = dam_vals + rng.normal(0, 15, len(idx))
    else:
        rt_vals = np.array([float(rt(t)) for t in local])
    day_local = local.normalize()
    dam_pub = (day_local - pd.Timedelta(days=1) + pd.Timedelta(hours=DAM_PUBLISH_HOUR_LOCAL)).tz_convert("UTC")
    df = pd.DataFrame(
        {
            "rt_price": rt_vals,
            "rt_publish": idx + pd.Timedelta(minutes=15) + RT_PUBLISH_LAG,
            "interval_end": idx + pd.Timedelta(minutes=15),
            "hour_start": hour,
            "dam_price": dam_vals,
            "dam_publish": dam_pub,
            "local_time": local,
            "local_date": local.date,
        },
        index=idx,
    )
    df.index.name = "interval_start"
    return df
