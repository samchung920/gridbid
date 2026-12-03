# GridBid

An LLM battery operator and benchmark on historical ERCOT prices (CS2680 final project, product track).

GridBid replays ERCOT day-ahead and real-time settlement point prices and lets an operator
(an LLM agent or a conventional optimizer) run a grid battery: day-ahead bids, then real-time
bid curves, cleared and settled like a price-taking merchant battery. Every operator plays the
same market under the same physics and the same as-of data access, so results are comparable.

**Status:** simulator, data pipeline, baselines, LLM operator ladder (L0–L3), experiment
runner, leaderboard and live paper trading all run; 48 tests pass. LLM results need course API
credentials. See [`docs/runbook.md`](docs/runbook.md) for every command.

## Docs

- [`docs/proposal.md`](docs/proposal.md): project proposal (course format)
- [`docs/design.md`](docs/design.md): market rules, battery physics, decision clock, leakage rules
- [`docs/related_work.md`](docs/related_work.md): closest tools and papers, and the gap
- [`docs/plan.md`](docs/plan.md): schedule, smoke test, decisions log
- [`docs/runbook.md`](docs/runbook.md): exact commands for pilot, dev, test weeks, full year, sizes, live
- [`docs/model_budget.md`](docs/model_budget.md): models to test and API budget
- [`AI_USE_LOG.md`](AI_USE_LOG.md): running log for the AI-use note

## Quick start

Requires [uv](https://docs.astral.sh/uv/) (Python 3.12 is installed automatically).

```bash
uv sync
uv run python scripts/fetch_data.py 2024 2025   # ERCOT DAM + RT hub prices, ~2 minutes, no login
```

```python
from datetime import date
from gridbid.data.ercot import load_prices
from gridbid.battery import BatterySpec
from gridbid.sim import Simulator
from gridbid.operators.baselines import RollingOptimizerOperator, OracleOperator

prices = load_prices("HB_WEST", [2024, 2025])
sim = Simulator(prices, BatterySpec(), date(2025, 7, 1), date(2025, 7, 7))
print(sim.run(RollingOptimizerOperator()).summary)
print(sim.run(OracleOperator(use_dam=False)).summary)
```

## Data

ERCOT public reports NP4-180-ER (DAM hourly SPPs) and NP6-785-ER (RT 15-minute SPPs),
downloaded through [gridstatus](https://github.com/gridstatus/gridstatus). Data files are not
committed; `scripts/fetch_data.py` recreates them.
