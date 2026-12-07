# Part 2: Can anything beat the optimizer?

Part 1 found that no LLM setup reliably beats the rolling optimizer. The best agent (L3 with
gpt-6-luna) tied it by mostly submitting the optimizer's plan. Part 2 asks why, before spending
more on agents: how much profit is left above the optimizer, where it sits, and whether any
information that was public at decision time could predict it. Everything in part 2 runs without
an LLM and cost $0 in API calls.

## 1. How much room is there? (hindsight upper bounds)

We gave the optimizer five settings an agent could plausibly change each day:
- the share of its planned day-ahead (DAM) position actually offered (0, 50 or 100%);
- multipliers on its price forecast for the morning (6–9 h) and evening (17–21 h);
- the end-of-day state of charge;
- the margin it requires above break-even before trading.

We then searched for the best settings **using the actual prices**. That makes every number below
an upper bound, not a strategy. End-of-day charge is held at 50%. When it was free to vary, the
search always emptied the battery, but only because charge left at the end of a 7-day window has
no value.

| % of perfect-foresight RT profit, 2025 test weeks | Normal 6 | All 8 |
|---|---|---|
| Rolling optimizer (achieved) | 91 | 69 |
| Best LLM agent, L3 · luna (achieved) | 89 | 74 |
| Best single fixed setting, tuned on 2024 (achieved) | 91 | 69 |
| Skip day-ahead on the right days (hindsight) | 95 | 88 |
| Best setting chosen each week (hindsight) | 94 | 91 |
| Best settings chosen each day (hindsight, 36 options) | 104 | 103 |
| Perfect price forecast, same bids (hindsight) | 115 | 94 |

Figure: `results/figures/6_headroom.png`. Script: `scripts/headroom.py`.

What this shows:
- **No free gain.** The best fixed setting on the 2024 dev weeks is exactly the optimizer's default,
  so the baseline is already tuned. Any gain has to come from reacting to something day by day.
- **In normal weeks the forecast is the bottleneck.** A perfect price forecast is worth +24 points,
  while choosing settings with hindsight on top of the existing forecast reaches +3 to +13.
- **In spike weeks the problem is the day-ahead commitment.** A perfect price forecast still does
  badly in Jan (25%) and May (41%): it sells day-ahead into hours where real time spikes higher.
  Skipping day-ahead on the right days lifts May from 50% to 105%.
- The per-day bound is optimistic: picking the best of 36 options per day with hindsight partly
  fits noise.

## 2. Do weather forecasts predict it?

We downloaded archived weather forecasts **as they were issued**, from the Open-Meteo Previous Runs
API (`scripts/fetch_weather.py`). Each value is the forecast made 48 hours before its hour, so it was
public at the 10:00 day-ahead deadline the day before. Sites: temperature in the four big load
centers (Dallas, Houston, San Antonio, Austin), wind at Sweetwater, Amarillo and Midland, and solar at
Fort Stockton and Midland. The archive starts 2024-01-20 for temperature and solar and 2024-02-17 for
wind. We tested on 312 days of 2024 only, with month-blocked cross-validation, and left 2025 untouched.

| Target (2024) | Past prices only | + weather | Weather alone | Weather shuffled across days (placebo) |
|---|---|---|---|---|
| Spike day (24 days), AUC | 0.37 | 0.61 | 0.66 | 0.50 |
| Error in forecast daily price range, R² | −0.06 | 0.02 | 0.09 | −0.09 |

| Hourly day-ahead price forecast, 2024 | Average error ($/MWh) | Rank correlation of hours within a day |
|---|---|---|
| Optimizer (same-hour mean of last 7 days) | 16.3 | 0.73 |
| Ridge regression, prices + weather | 14.3 | 0.72 |

Weather makes price *levels* 12% more accurate but does not rank the hours within a day any better,
and the ranking is what decides when the battery charges and discharges. The clearest pattern is
West Texas evening wind falling compared with the previous week (correlation about −0.2 to −0.3
with spikes and with wider daily price ranges). The spike warning is weak: AUC 0.66 on 24 events.

## 3. Do ERCOT's grid alerts predict it?

Text alerts are the kind of input an LLM can use and an LP cannot. ERCOT's detailed operations log
only goes back six months, and its market-notice archive holds only administrative notices. Its
press releases do go back: they contain all 7 public grid alerts (Weather Watches and conservation
appeals) issued in 2024–2025 (`data/processed/ercot_alerts_2024_2025.csv`).

- Spike days at HB_WEST in 2024–2025 (real-time maximum > 2× day-ahead maximum and > $150/MWh): 41.
- Spike days covered by an alert: **2 (5%)**. Alerted days that spiked: 2 of 16.
- Share of all day-ahead-sell losses that fell on alerted days: 4.6%.
- Neither 2025 spike week (Jan 13–19, May 12–18) had an alert, and none of the 11 held-out weeks does.

Price spikes at the West hub are mostly local events, such as West Texas transmission congestion,
not statewide shortages, so statewide alerts miss them. An alert-reading agent would see the same
input as the plain optimizer on every held-out day, so we did not spend API budget on it.

## 4. Conclusion

The rolling optimizer captures 91% of perfect-foresight profit in normal weeks. With hindsight there
is real room above it: about +3 to +13 points in normal weeks from day-by-day adjustments, +24 from a
perfect forecast, and +20 to +34 over all 8 weeks, mostly from not selling day-ahead before a spike.
But neither of the public signals we could collect and replay without leakage predicts that room
well. Two-day weather forecasts don't improve the hour ranking, and ERCOT's public alerts precede
only 5% of hub spike days. An LLM can only beat the optimizer here by using information the
optimizer doesn't have, and with these public inputs that information isn't there. The likely
sources are local: congestion and outage data, nodal forecasts, and shorter-lead weather updates.
That points to the LLM's role as a supervisor that sits on top of the optimizer and reads sources
it can't, not a replacement for it.

## Limitations

- Hindsight bounds depend on the settings we chose. A richer action space could show more room.
- Signal tests use 2024 only, a single hub, and ridge regression. A stronger forecaster
  (gradient boosting, more sites, shorter lead times for the real-time decision) could do better.
- The alert list covers public press releases only. Operating Condition Notices and Advisories for
  2024–2025 survive only in patchy Internet Archive snapshots, which we did not use, because a
  missing snapshot would look the same as no alert.
- The held-out weeks (fourth Monday of each month, Jan–Nov 2025) were fixed in
  `configs/windows.yaml` before any weather data was fetched. They remain unused.

## Reproduce

```bash
uv run python scripts/headroom.py --fixed-terminal      # results/headroom/fixed_terminal/
uv run python scripts/dam_skip_ceiling.py               # results/headroom/dam_skip_ceiling.csv
uv run python scripts/fetch_weather.py                   # data/processed/weather_d2_2024_2025.parquet
uv run python scripts/weather_signal.py                  # results/weather/signal_2024.csv
uv run python scripts/weather_forecast_test.py           # results/weather/forecast_test_2024.csv
uv run python scripts/alerts_check.py                   # results/weather/alerts_vs_spikes.csv
uv run python scripts/figures.py                         # results/figures/6_headroom.png
```
