"""ERCOT price data: gridstatus first, ERCOT public archives as the backup.

Both sources are ERCOT's own public reports:
  - DAM hourly settlement point prices   (NP4-180-ER yearly archive)
  - RTM 15-minute settlement point prices (NP6-785-ER yearly archive)

gridstatus downloads and parses those archives for us. If gridstatus fails
(API change, parsing bug), `fetch_year_ercot_direct` reads the same ERCOT
archive zip itself, so the numbers are identical either way.

Every cached row carries `publish_time`, the earliest moment a market
participant could have seen that price. The simulator only shows an operator
rows whose publish_time is at or before the decision time.
"""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import pandas as pd

TZ = "US/Central"
CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"

# Publication lags (conservative). ERCOT posts DAM results around 13:30 on the
# day before delivery; we treat them as visible at 14:00. RT 15-minute SPPs
# post a few minutes after the interval ends; we treat them as visible 15
# minutes after the interval ends.
DAM_PUBLISH_HOUR_LOCAL = 14
RT_PUBLISH_LAG = pd.Timedelta(minutes=15)


def _cache_path(market: str, year: int) -> Path:
    return CACHE_DIR / f"ercot_{market}_spp_{year}.parquet"


def _normalize(df: pd.DataFrame, market: str) -> pd.DataFrame:
    """Normalize a gridstatus SPP frame to our schema."""
    out = pd.DataFrame(
        {
            "interval_start": pd.to_datetime(df["Interval Start"]).dt.tz_convert(TZ),
            "interval_end": pd.to_datetime(df["Interval End"]).dt.tz_convert(TZ),
            "location": df["Location"].astype(str),
            "location_type": df["Location Type"].astype(str),
            "price": df["SPP"].astype(float),
        }
    )
    out["market"] = market
    if market == "dam":
        # visible at 14:00 local on the day before the delivery day
        day = out["interval_start"].dt.normalize()
        out["publish_time"] = day - pd.Timedelta(days=1) + pd.Timedelta(hours=DAM_PUBLISH_HOUR_LOCAL)
    else:
        out["publish_time"] = out["interval_end"] + RT_PUBLISH_LAG
    return out.sort_values(["location", "interval_start"]).reset_index(drop=True)


def fetch_year_gridstatus(market: str, year: int, verbose: bool = False) -> pd.DataFrame:
    import gridstatus

    ercot = gridstatus.Ercot()
    if market == "dam":
        raw = ercot.get_dam_spp(year=year, verbose=verbose)
    elif market == "rt":
        raw = ercot.get_rtm_spp(year=year, verbose=verbose)
    else:
        raise ValueError(market)
    return _normalize(raw, market)


def fetch_year_ercot_direct(market: str, year: int) -> pd.DataFrame:
    """Backup path: read ERCOT's yearly archive without gridstatus parsing."""
    import requests

    report = {"dam": 13060, "rt": 13061}[market]  # NP4-180-ER / NP6-785-ER report type ids
    listing = requests.get(
        "https://www.ercot.com/misapp/servlets/IceDocListJsonWS",
        params={"reportTypeId": report},
        timeout=60,
    ).json()
    docs = listing["ListDocsByRptTypeRes"]["DocumentList"]
    doc = next(d["Document"] for d in docs if f"{year}.zip" in d["Document"]["ConstructedName"])
    url = f"https://www.ercot.com/misdownload/servlets/mirDownload?doclookupId={doc['DocID']}"
    blob = requests.get(url, timeout=600).content
    zf = zipfile.ZipFile(io.BytesIO(blob))
    xlsx = zf.read(zf.namelist()[0])
    sheets = pd.read_excel(io.BytesIO(xlsx), sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)
    df = df.dropna(subset=["Delivery Date"])
    date = pd.to_datetime(df["Delivery Date"])
    hour_ending = df["Delivery Hour"].astype(int)
    if market == "rt":
        start = date + pd.to_timedelta(hour_ending - 1, unit="h") + pd.to_timedelta((df["Delivery Interval"].astype(int) - 1) * 15, unit="min")
        length = pd.Timedelta(minutes=15)
        price_col = "Settlement Point Price"
    else:
        start = date + pd.to_timedelta(hour_ending - 1, unit="h")
        length = pd.Timedelta(hours=1)
        price_col = "Settlement Point Price"
    dst_flag = df.get("Repeated Hour Flag", pd.Series("N", index=df.index)).astype(str).eq("Y")
    start = start.dt.tz_localize(TZ, ambiguous=~dst_flag.values, nonexistent="shift_forward")
    gs_like = pd.DataFrame(
        {
            "Interval Start": start,
            "Interval End": start + length,
            "Location": df["Settlement Point Name"],
            "Location Type": df.get("Settlement Point Type", pd.Series("", index=df.index)),
            "SPP": df[price_col],
        }
    )
    return _normalize(gs_like, market)


def load_year(market: str, year: int, refresh: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Load one market-year of hub/load-zone SPPs, downloading on first use."""
    path = _cache_path(market, year)
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        df = fetch_year_gridstatus(market, year, verbose=False)
        source = "gridstatus"
    except Exception as exc:  # fall back to reading ERCOT's archive directly
        if verbose:
            print(f"[data] gridstatus failed for {market} {year}: {exc!r}; trying ERCOT archive directly")
        df = fetch_year_ercot_direct(market, year)
        source = "ercot_direct"
    df["source"] = source
    df.to_parquet(path, index=False)
    if verbose:
        print(f"[data] {market} {year}: {len(df):,} rows from {source} in {time.time() - t0:.0f}s -> {path.name}")
    return df


def load_prices(location: str, years: list[int]) -> pd.DataFrame:
    """Return one frame with both markets for one settlement point.

    Index: 15-minute interval start in UTC (DST-safe; Central offsets are
    whole hours, so flooring to the hour in UTC equals the local hour).
    Columns: rt_price, rt_publish, dam_price (the DAM price of the hour that
    contains the interval), dam_publish, hour_start (UTC), local_time, local_date.
    """
    rt = pd.concat([load_year("rt", y) for y in years])
    dam = pd.concat([load_year("dam", y) for y in years])
    rt = rt[rt["location"] == location].copy()
    dam = dam[dam["location"] == location].copy()
    if rt.empty or dam.empty:
        raise ValueError(f"No prices for location {location!r}")
    for f in (rt, dam):
        for c in ("interval_start", "interval_end", "publish_time"):
            f[c] = f[c].dt.tz_convert("UTC")
    rt = rt.drop_duplicates("interval_start").set_index("interval_start").sort_index()
    dam = dam.drop_duplicates("interval_start").set_index("interval_start").sort_index()
    out = pd.DataFrame(
        {
            "rt_price": rt["price"],
            "rt_publish": rt["publish_time"],
            "interval_end": rt["interval_end"],
        }
    )
    hour = out.index.floor("h")
    out["hour_start"] = hour
    out["dam_price"] = dam["price"].reindex(hour).to_numpy()
    out["dam_publish"] = dam["publish_time"].reindex(hour).to_numpy()
    local = out.index.tz_convert(TZ)
    out["local_time"] = local
    out["local_date"] = local.date
    out.index.name = "interval_start"
    return out
