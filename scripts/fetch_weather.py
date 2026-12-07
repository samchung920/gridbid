"""Fetch archived AS-ISSUED weather forecasts for Texas (Open-Meteo Previous Runs API, free, no key).

Every value is the forecast made 48 hours before its valid hour (`_previous_day2`). For a DAM
decision at 10:00 on D-1, the newest forecast used (valid 23:00 on D) was made at 23:00 on D-2,
11 hours before the decision, so nothing here was unknown at decision time. Coverage starts
2024-01-20 (temperature, solar) and 2024-02-17 (wind).

Locations: load centers (Dallas, Houston, San Antonio, Austin), the battery's hub (Midland,
HB_WEST), West Texas / Panhandle wind (Sweetwater, Amarillo) and far-west solar (Fort Stockton).

  uv run python scripts/fetch_weather.py   -> data/processed/weather_d2_2024_2025.parquet
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "weather_d2_2024_2025.parquet"
SITES = {
    "dallas": (32.78, -96.80), "houston": (29.76, -95.37), "san_antonio": (29.42, -98.49),
    "austin": (30.27, -97.74), "midland": (31.99, -102.08), "sweetwater": (32.47, -100.41),
    "amarillo": (35.22, -101.83), "fort_stockton": (30.89, -102.88),
}
VARS = ["temperature_2m", "wind_speed_100m", "shortwave_radiation", "cloud_cover"]
CHUNKS = [("2024-01-20", "2024-06-30"), ("2024-07-01", "2024-12-31"),
          ("2025-01-01", "2025-06-30"), ("2025-07-01", "2025-12-04")]
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"


def fetch(lat, lon, a, b):
    q = (f"{URL}?latitude={lat}&longitude={lon}&hourly={','.join(v + '_previous_day2' for v in VARS)}"
         f"&start_date={a}&end_date={b}&timezone=UTC")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(q, timeout=120) as r:
                return json.load(r)["hourly"]
        except Exception as e:  # noqa: BLE001 - retry transient errors
            print("  retry", attempt + 1, e)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed {lat},{lon} {a}..{b}")


def main():
    frames = []
    for site, (lat, lon) in SITES.items():
        for a, b in CHUNKS:
            h = fetch(lat, lon, a, b)
            df = pd.DataFrame(h)
            df["time"] = pd.to_datetime(df["time"], utc=True)
            df.columns = [c.replace("_previous_day2", "") for c in df.columns]
            df["site"] = site
            frames.append(df)
            print(f"{site:14s} {a}..{b}: {len(df)} rows, {df[VARS].notna().mean().round(3).to_dict()}")
            time.sleep(0.5)
    out = pd.concat(frames).rename(columns={"time": "valid_utc"})
    out["lead_h"] = 48
    out.to_parquet(OUT, index=False)
    print("->", OUT, out.shape)


if __name__ == "__main__":
    main()
