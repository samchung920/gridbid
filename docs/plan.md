# Plan and log

## Deadlines

| Date | Deliverable |
|---|---|
| Fri 2026-12-04 (morning) | Poster to print, with preliminary results |
| Mon 2026-12-07, 9:00–13:00 | Poster session and demo (SEC 1.402) |
| Tue 2026-12-08, 23:59 | Blog post PR + this repository |

## Schedule

| When | Work |
|---|---|
| Wed 12-02 evening | Repo, data pipeline, simulator, physics, baselines, smoke test |
| Wed 12-02 overnight | LLM operators L0–L3, tools, live paper-trading runner, figure scripts |
| Thu 12-03 | Pilot LLM runs on 2024 weeks (measure cost), then sampled 2025 test weeks; comparison tools (esrpy etc.); time the by-hand baseline; poster draft |
| Fri 12-04 morning | Final poster figures, send to print |
| Fri–Sun | Full-year runs, battery sizes, ablations, live trading, demo |
| Mon–Tue | Poster session; blog post with AI-use note; reproducibility pass |

## Smoke test (gate before overnight runs)

1. Physics unit tests: power and energy limits, no negative or over-full storage, no
   simultaneous charge and discharge, energy balance.
2. Clearing and settlement unit tests on a hand-computed toy day.
3. Leakage scramble test on every operator.
4. `idle` earns exactly $0.
5. Oracle LP objective equals the oracle's simulated profit (settlement consistency).
6. Every operator earns ≤ the matching oracle on the same window.
7. Real-data run on sample 2025 weeks; magnitudes checked against esrpy's published week.

## Decisions log

- 2026-12-02: Product track. Energy only (DAM + RT two-settlement); ancillary services out.
  Live paper trading via gridstatus replaces ancillary services as the extension.
- 2026-12-02: Battery default 100 MW / 200 MWh, 0.93/0.93 efficiency, $10/MWh wear.
- 2026-12-02: DAM deliverability rule ignores losses so the LP and simulator enforce the same
  linear rule.
- 2026-12-02: Two oracles reported. On 2025-07-01..07 the two-settlement oracle earned
  2.6× the RT-only oracle, because perfect foresight of the DAM/RT spread is very valuable;
  the RT-only oracle is the physical-arbitrage bound.
- 2026-12-02: DAM deliverability band widened to E / charge_eff (215 MWh for the default
  battery) in both the LP and the simulator; rolling optimizer's DAM trims fell from 482 to 193.
- 2026-12-02: LLM ladder fixed at four rungs (L0 direct, L1 data tools, L2 forecast tool, L3
  optimizer tool); plain-JSON action protocol so any course model can play.
- 2026-12-02: Live paper trading started for delivery from 2026-12-03 with the free baselines;
  LLM operators join once credentials are in `.env`.
