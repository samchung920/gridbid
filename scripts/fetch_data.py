"""Download and cache ERCOT DAM + RT hub prices for the given years.

Usage: uv run python scripts/fetch_data.py 2024 2025
"""

import sys

from gridbid.data.ercot import load_year

years = [int(y) for y in sys.argv[1:]] or [2024, 2025]
for year in years:
    for market in ("dam", "rt"):
        df = load_year(market, year)
        hubs = sorted(df.loc[df["location"].str.startswith("HB_"), "location"].unique())
        print(f"  {market} {year}: {df['interval_start'].min()} -> {df['interval_start'].max()}, hubs={hubs}")
