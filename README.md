# GridBid

Can an LLM agent beat a battery-trading optimizer? GridBid is a market simulator, an LLM agent
harness and a benchmark for running a grid battery on historical ERCOT prices
(CS2680 final project, product track, Samuel Chung).

GridBid replays ERCOT day-ahead (DAM) and real-time (RT) settlement point prices and lets an
operator, either an LLM agent or a conventional optimizer, run a 100 MW / 200 MWh battery: hourly
DAM bids the day before, then RT bid curves cleared every 15 minutes and settled like a
price-taking merchant battery. Every operator plays the same market under the same physics and
the same as-of data access, so results are comparable.

**Main result.** No LLM setup reliably beat the rolling optimizer (forecast + linear program).
The best agent, a cheap model with the optimizer as a tool, tied it in normal weeks (89 vs 91% of
perfect-foresight real-time profit). The frontier model overrode the optimizer in 99% of hours and
earned less at about 35× the cost. Weekly hindsight reviews made agents worse. With hindsight
there is room above the optimizer, but no public signal we tested predicts it.

- Poster: [`poster/gridbid_poster.pdf`](poster/gridbid_poster.pdf) (source `poster/poster.html`, build `bash poster/build.sh`)
- Part 2 write-up (headroom, weather, alerts): [`docs/part2_beating_the_optimizer.md`](docs/part2_beating_the_optimizer.md)

## Install

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the locked dependencies.

```bash
uv sync
uv run pytest -q                                  # 57 tests, ~30 s, no API calls
uv run python scripts/fetch_data.py 2024 2025     # ERCOT DAM + RT hub prices, ~2 min, no login
uv run python scripts/fetch_weather.py            # archived weather forecasts (part 2 only)
```

Price and weather data are not committed. The two fetch scripts recreate them in `data/`.

## Reproduce the figures (no API key needed)

All raw measurements behind the figures are committed under `results/`. Each run directory in
`results/runs/<tag>/<run-id>/` holds `summary.json` (profit, cost, tokens, tool use),
`daily_profit.csv` and, for LLM runs, `transcripts.jsonl` (every prompt, reply and tool call).
The per-interval `ledger.parquet` files are not committed (size).

```bash
uv run python scripts/figures.py                  # figures 1-8 + results/figures/summary_table.csv
uv run python scripts/learning_curve_compare.py   # figure 9
uv run python scripts/burnin_compare.py           # figure 10
uv run python scripts/learning_summary_fig.py     # figure 11 (run the two above first)
POSTER=1 uv run python scripts/figures.py         # poster-size versions in results/figures/poster/
```

| Figure | What it shows | Script | Data |
|---|---|---|---|
| `1_headline` | Profit by operator, 2025 test weeks | `scripts/figures.py` | `results/runs/main/` |
| `2_tool_ladder` | Profit by tool level L0-L4, per model | `scripts/figures.py` | `results/runs/main/` |
| `3_by_week` | Profit per operator per test week | `scripts/figures.py` | `results/runs/main/` |
| `4_cost_vs_profit` | API cost per day vs profit | `scripts/figures.py` | `results/runs/main/` |
| `5_battery_size` | Baselines across battery durations | `scripts/figures.py` | `results/runs/sizes/` |
| `6_headroom` | Achieved profit vs hindsight upper bounds | `scripts/figures.py` | `results/headroom/` (from `scripts/headroom.py`, `scripts/dam_skip_ceiling.py`) |
| `7_trust` | Share of decisions submitting the optimizer's plan, profit, cost (L3) | `scripts/figures.py` | `results/runs/main/llm3__*` |
| `8_scoreboard` | Normal weeks vs all weeks, every operator | `scripts/figures.py` | `results/runs/main/` |
| `9_learning_curve` | Memory minus control, by week of experience | `scripts/learning_curve_compare.py` | `results/runs/learning_curve/` -> `results/learning_curve/` |
| `10_burnin` | Practice week + review vs none, per test week | `scripts/burnin_compare.py` | `results/runs/burnin/` -> `results/burnin/` |
| `11_learning` | Both learning experiments, summary bars | `scripts/learning_summary_fig.py` | `results/burnin/`, `results/learning_curve/` |

Paired comparisons with bootstrap intervals: `uv run python scripts/compare.py`.
Weather and alert signal tests (part 2): `scripts/weather_signal.py`, `scripts/weather_forecast_test.py`,
`scripts/alerts_check.py` -> `results/weather/`.

## Re-run the experiments (needs course API access)

LLM runs call models through the course API router. Copy `.env.example` to `.env`, fill in the
base URL and your key (never commit `.env`), and check it with `uv run python scripts/check_api.py`.
The client enforces a hard spend cap (`SPEND_CAP_USD`) and logs every call to `results/spend/`.

| Experiment | Command | API cost |
|---|---|---|
| Baselines, oracles (no LLM) | `uv run python scripts/run.py --tag main --windows test_weeks --operators baselines` | $0 |
| Tool ladder L0-L4, 3 repeats | `bash scripts/overnight.sh` (steps and budgets inside; see `docs/runbook.md`) | ~$56 incl. pilot and dev runs |
| Burn-in review | `uv run python scripts/burnin.py` | ~$16 |
| 12-week learning curve | `uv run python scripts/learning_curve.py` | ~$35 |
| Headroom, weather, alerts | `scripts/headroom.py`, `scripts/dam_skip_ceiling.py`, `scripts/weather_*.py`, `scripts/alerts_check.py` | $0 |
| Live paper trading | `uv run python scripts/live.py --name live --start 2026-12-03 --operators rule opt opt_rt` | $0 (baselines) |

Finished runs are skipped, so every command resumes where it stopped. Total API spend for all
reported results: **$106.68** (`results/spend/spend.jsonl`).

## Setup behind every reported number

- **Market and battery:** ERCOT hub HB_WEST; 100 MW / 200 MWh, 93% charge and discharge
  efficiency, $10/MWh wear, starts half full (`configs/battery_100mw_200mwh.yaml`). Price taker,
  two-settlement, no ancillary services. Rules: [`docs/design.md`](docs/design.md).
- **Workload:** 8 test weeks of 2025 (7 days from the second Monday of Jan, Feb, Apr, May, Jul,
  Aug, Oct, Nov; Jan and May are the price-spike weeks); 6 dev weeks of 2024 for all tuning
  (`configs/windows.yaml`). The learning curve runs 2025-02-03 to 2025-04-27.
- **Metric:** net profit as % of the RT-only perfect-foresight profit on the same days. Operators
  also trade day-ahead, so scores can exceed 100. Against a perfect two-market trader the
  optimizer scores about 41 instead of 91.
- **Models:** `gpt-6-luna` and `claude-haiku-5.5` (cheap), `gpt-6.2-sol` (frontier), through the
  course API router; 3 repeats per configuration on the test weeks, 2 for the learning experiments.
- **Leakage controls:** real dates are masked in every prompt; operators read prices only through
  an as-of view keyed on publish times; tests check that no decision or prompt changes when future
  prices are scrambled, and that a deliberately cheating operator is caught (`tests/`).
- **Hardware and software:** Apple M2 laptop (8 cores, 8 GB), macOS 14.5; uv 0.8.15,
  Python 3.12.13, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1 (HiGHS LP solver), matplotlib 3.11.2,
  gridstatus 0.37.0, openai 3.62.2. Exact versions are pinned in `uv.lock`.

## Repository layout

```
src/gridbid/      simulator (sim.py), market rules, battery, LP (optimize.py), baselines, LLM agent and client, live loop
scripts/          data fetch, experiment runners, analysis and figure scripts
configs/          battery and evaluation-window definitions
results/          raw run outputs, analysis tables, figures, spend log
tests/            simulator, LP, leakage and LLM-harness tests
docs/             proposal, design, experiment plan, related work, runbook, part 2 write-up
poster/           poster source, build script and PDF
```

## Docs

- [`docs/proposal.md`](docs/proposal.md): project proposal (course format)
- [`docs/design.md`](docs/design.md): market rules, battery physics, decision clock, leakage rules
- [`docs/related_work.md`](docs/related_work.md): closest tools and papers, and the gap
- [`docs/experiment_plan.md`](docs/experiment_plan.md): baselines, metrics, protocol
- [`docs/part2_beating_the_optimizer.md`](docs/part2_beating_the_optimizer.md): headroom, weather and alert analysis
- [`docs/runbook.md`](docs/runbook.md): exact commands for every stage
- [`docs/model_budget.md`](docs/model_budget.md): models and API budget
- [`AI_USE_LOG.md`](AI_USE_LOG.md): log for the AI-use note

## Data

ERCOT public reports NP4-180-ER (DAM hourly settlement point prices) and NP6-785-ER (RT 15-minute
settlement point prices), downloaded through [gridstatus](https://github.com/gridstatus/gridstatus).
Archived weather forecasts from the Open-Meteo Previous Runs API. ERCOT grid alerts from ERCOT
press releases, compiled by hand into `data/processed/ercot_alerts_2024_2025.csv` (committed).
