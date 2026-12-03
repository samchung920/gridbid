# GridBid design: the market game, the physics, and the leakage rules

Status: v0.1, 2026-12-02. This is the contract every operator plays under. Change it only
before the main experiment, and record any change in `docs/plan.md`.

## 1. Setting

- **Market:** ERCOT energy only, as it ran before the RTC+B redesign (live 2025-12-05).
  Two settlement: day-ahead market (DAM, hourly) plus real-time market (RT, 15-minute
  settlement point prices).
- **Location:** one settlement point, default `HB_WEST` (hub). Hubs and load zones from
  2011 onward are available.
- **Price taker:** the battery's bids never change historical prices.
- **No hedges:** no bilateral contracts, tolls, or financial hedges. Every MWh is bought
  or sold at the DAM or RT price.
- **Out of scope (stated limitations):** ancillary services (real ERCOT batteries also earn
  reserve revenue, so our numbers understate total revenue), nodal congestion (hub
  prices), 5-minute SCED dispatch (we settle at 15 minutes), RTC+B rules.

## 2. Battery physics (enforced by the simulator, never trusted to the operator)

Default `configs/battery_100mw_200mwh.yaml`:

| Parameter | Default | Rule |
|---|---|---|
| Power rating | 100 MW | Charge rate and discharge rate each in [0, 100] MW |
| Energy capacity | 200 MWh | Stored energy in [0, 200] MWh, never negative, never above capacity |
| Charge efficiency | 0.93 | Grid MWh × 0.93 enters storage |
| Discharge efficiency | 0.93 | Storage MWh × 0.93 reaches the grid (round trip 86.5%) |
| Starting charge | 50% | 100 MWh at the start of every run |
| Wear cost | $10/MWh discharged | Charged in settlement |
| Cycle limit | none (optional) | Max discharged MWh per day = limit × capacity |

State update per 15-minute interval (dt = 0.25 h):
`soc[t+1] = soc[t] + 0.93 × charge × dt − discharge × dt / 0.93`.

Charging and discharging in the same interval is impossible. If a cleared bid asks for more
than the power rating, or would push stored energy outside [0, capacity], the simulator
delivers the largest feasible amount and logs the difference as `curtailed_mw`. Every step
asserts these invariants and the run aborts if one fails.

## 3. Bids and clearing

A **bid curve** covers one hour. It has up to 3 buy segments and 3 sell segments:

- sell (p, q): discharge q MW if the clearing price ≥ p
- buy (p, q): charge q MW if the clearing price ≤ p

Validity: total sell ≤ power rating, total buy ≤ power rating, highest buy price < lowest
sell price, prices in [−$1,000, $10,000]. A sell at the floor always clears and a buy at the
cap always clears ("self-schedule"). Invalid curves are rejected with a message the operator
sees at its next decision.

RT curves may also be keyed to a single 15-minute interval, which overrides the hourly curve
for that interval. The oracle uses this to replay its exact plan.

**DAM deliverability rule ("no naked day-ahead positions").** The cumulative grid-side energy
position implied by a day's DAM awards (MWh, starting at 0 at midnight) may not swing by more
than capacity ÷ charge efficiency (215 MWh for the default battery: the grid energy needed to
fill it from empty). Awards that break the rule are trimmed in hour order. This stops, for
example, selling 100 MW in all 24 hours with a 200 MWh battery, but still allows day-ahead
positions that are later settled against real-time prices.

## 4. Decision clock

For each delivery day D (Central time):

| When | Decision | Operator can see | Operator cannot see |
|---|---|---|---|
| D−1 10:00 | DAM bid curves for D's hours | RT prices published by 10:00; DAM prices through D−1 | DAM prices for D (published 14:00), any later RT price |
| D−1 14:30 | RT bid curves for every hour starting ≥ 1 h later through end of D | Its DAM awards for D and D's DAM prices; RT prices published by 14:30 | RT prices for any interval not yet published |
| Each hour (hourly mode only) | Replace the RT curve for the hour starting 1 h later | Everything published by then | Same |
| Every 15 min | Nothing: the curve on file clears against the historical RT price | | |

Publication lags (conservative): DAM results visible at 14:00 on D−1. An RT 15-minute price
is visible 15 minutes after its interval ends.

## 5. Settlement

Per 15-minute interval *t* in hour *h*:

```
revenue_dam = dam_award[h] × dam_price[h] × 0.25
revenue_rt  = (delivered[t] − dam_award[h]) × rt_price[t] × 0.25
wear        = wear_cost × discharge[t] × 0.25
net         = revenue_dam + revenue_rt − wear
```

## 6. Information-leakage rules

1. **As-of data only.** Every price row carries `publish_time`. Operators and their tools only
   reach data through `DataView`, which returns rows with `publish_time ≤ now`.
2. **Commit, then reveal.** Bids are validated and stored before the interval or market
   clears and cannot change afterwards.
3. **Forecasts as issued.** Any forecast input uses the version published at the time, never
   later revisions or actuals.
4. **Tools share the gate.** Forecast, optimizer, and query tools all read from the same
   `DataView`.
5. **Masked dates for LLMs.** Prompts show month, weekday, hour, and "Day N", never the year
   or exact date, so models cannot recall known historical events.
6. **Time-based split.** Tune on 2024. Test on 2025 (Jan 1 – Dec 4). Live paper trading is a
   separate track. No tuning on test data.
7. **Scramble test.** Replacing all data published after a decision time with random numbers
   must leave every operator's inputs (including exact LLM prompts, compared by hash) and
   outputs unchanged. This runs in the test suite.
8. **Only the oracle sees the future.** The perfect-foresight oracle is an upper bound,
   flagged `sees_future = True`, never ranked as a competitor.

## 7. Operators

| Operator | Kind | What it does |
|---|---|---|
| `idle` | sanity | Never bids; must earn exactly $0 |
| `oracle_rt_only` | upper bound | LP with perfect foresight, RT only (physical arbitrage bound) |
| `oracle_two_settlement` | upper bound | LP with perfect foresight in both markets (includes DAM/RT spread capture) |
| `rule_threshold` | baseline | Charge below the 25th percentile, discharge above the 75th, of the last 7 days of RT prices |
| `rolling_optimizer` | strongest conventional | Same-hour average forecast, LP re-planned daily, break-even bid curves, DAM + RT |
| `llm_direct` (L0) | LLM | Prompt with recent prices and state; outputs bid curves as JSON |
| `llm_data_tools` (L1) | LLM | + tools to query its own price history |
| `llm_forecast_tool` (L2) | LLM | + a price forecast tool |
| `llm_optimizer_tool` (L3) | LLM | + the LP optimizer as a tool; can accept or change its output |

Tool-use metrics: tool calls per decision, invalid calls, override rate (how often L3 changes
the optimizer's curves), and override value (profit of L3 minus a shadow run that always
accepts the optimizer).

## 8. Metrics

Net profit ($ and $/kW-yr), profit by component (DAM, RT, wear), % of each oracle, cycles per
day, curtailed MWh, DAM hours trimmed, rejected bids, operator errors, and for LLMs tokens,
API cost, seconds per decision, and profit after API cost.
