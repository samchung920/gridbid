# Proposal: GridBid, an LLM battery operator and benchmark on historical ERCOT prices

CS2680 final project, product track. Draft 2026-12-02.

## 1. Title and summary

GridBid replays historical ERCOT day-ahead and real-time prices and lets a battery operator
(an LLM agent or a conventional optimizer) make the decisions a real merchant battery makes:
day-ahead bids, then real-time bid curves. Every operator plays the same market under the
same rules and data access, so GridBid is both a tool for a developer evaluating a battery
size or an operating strategy, and a leaderboard comparing models and agent designs by profit.

## 2. Problem

Battery developers and analysts need to know what a battery of a given size would have earned
in ERCOT under a given strategy. Today that means a one-off spreadsheet or custom script per
question, with results that are not comparable across analyses. LLM agents are now proposed
as automated operators, but there is no reproducible way to measure how much money they make.

## 3. Existing work and the gap

See `docs/related_work.md`. The closest tools are esrpy (ERCOT RT optimizer backtest),
AlphaSearch (LLM selects a controller), and a LangGraph prototype (LLM calls an optimizer on
synthetic prices). LLM benchmarks in energy test one-shot analytics, not sequential operation.

**Gap:** no open tool lets a developer swap battery sizes and decision-makers (rules,
optimizers, LLM agents) against the same historical ERCOT prices and get comparable profit
results, including LLM cost, from one command.

## 4. Claim

1. **Tool:** evaluating a new battery size or operator over a full year takes one config
   change and one command (< 5 minutes of developer effort) versus hours by hand.
2. **Agents:** an LLM agent with the optimizer as a tool earns ≥ 90% of the rolling
   optimizer's profit; LLM agents without tools earn materially less. Reported either way.

## 5. Design

See `docs/design.md` for the full market rules, physics, and leakage rules.

- Data: ERCOT public DAM and RT settlement point prices via `gridstatus` (ERCOT archives as
  backup), 2024–2025, one hub (default HB_WEST).
- Simulator: price-taker two-settlement market, hourly bid curves, 15-minute RT clearing,
  battery physics enforced by the simulator.
- Operators: idle, two perfect-foresight oracles (upper bounds), threshold rule, rolling
  optimizer, and an LLM ladder L0–L3 (direct, data tools, forecast tool, optimizer tool).
- Live mode: paper trading against current ERCOT prices via `gridstatus`, bids stored with
  timestamps before prices exist.
- We write: simulator, operators, tools, evaluation harness. We reuse: gridstatus, scipy/HiGHS,
  the course model API.

## 6. Evaluation plan

- Baselines: rolling optimizer (strongest conventional method); by-hand analysis, timed.
  Profit also reported as % of each perfect-foresight oracle.
- Workload: tune on 2024; test on 2025-01-01 to 2025-12-04 (all pre-RTC+B), fixed before any
  test run. Battery sizes 100 MW × {1, 2, 4} h.
- Metrics: see `docs/design.md` §8.
- Protocol: LLM runs repeated 3 times on 12 sampled weeks (one per month, chosen by rule
  before running) to measure run-to-run variation; full-year runs once per configuration.
- Ablations: each LLM ladder step; daily vs. hourly decisions; DAM on vs. off; untuned vs.
  tuned prompts.

## 7. Goals

- **75%:** simulator + baselines over 2025; one LLM operator on one model on sampled weeks.
- **100%:** L0–L3 × 2–3 models, full-year runs, three battery sizes, ablations, live paper
  trading running, leaderboard command, figures.
- **125%:** hourly-update LLM operators over the full year, multi-agent operator, replay
  viewer for the demo, ancillary services for the optimizer.

## 8. Plan and resources

See `docs/plan.md`. Compute: laptop (8 cores). Models: course API (hybridInference proxy).
Cost controlled by a hard spending cap in code and a pilot run before any large batch.

## 9. References

ERCOT NP4-180-ER and NP6-785-ER price archives; gridstatus; scipy/HiGHS; esrpy; AlphaSearch;
arXiv 2606.26346; arXiv 2605.15230; arXiv 2603.08477; Modo Energy ERCOT index; Stem ERCOT
benchmarking whitepaper; Yao et al., ReAct (2023).
