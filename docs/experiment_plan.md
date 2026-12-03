# Experiment plan (frozen 2026-12-02, before any 2025 LLM run)

This fixes the workload, operators, metrics, protocol and budget before the main experiment,
as the course requires ("Fix the workload, task set, and metrics before the main experiment").

## 1. What the pilot and the free baselines showed

- Pilot (one 2024 day, 6 models, L0 and L3): every model followed the protocol (0 fallbacks).
  Two L3 agents submitted the optimizer's plan unchanged and lost $494 on a day the optimizer
  plan was poor; the strongest L0 earned 83% of the RT-only perfect-foresight profit.
- Free baselines on 14 sampled weeks (98 days; 6 dev weeks 2024, 8 test weeks 2025):
  - The RT-only rolling optimizer loses to the simple threshold rule on about a third of days
    (38% of dev days, 30% of test days). One pilot day cannot tell a good tool from a bad one.
  - The DAM + RT rolling optimizer averages 81% of the RT-only oracle but swings widely
    (std 53 points); it lost $154k in the Jan 2025 test week by selling day-ahead before a
    real-time price spike, and earned 2× the RT-only optimizer in other weeks.
  - Picking whichever strategy did best on the last 7 days (no LLM) reached only 67%.

## 2. Harness problems found and fixed (harness v2)

| Problem in v1 | Fix in v2 |
|---|---|
| L1–L3 saw no price history unless they spent tool calls on it, so higher rungs started with *less* information than L0 (a confound in the ladder). | Every rung gets the same base prompt (7 days of DAM and RT prices); each rung only adds tools. |
| `run_optimizer` reported "expected profit" against its own forecast, which reads as a promise. The agent had no way to know the tool is wrong a third of the time. | The optimizer output says the profit assumes a correct forecast and adds its **track record**: what the same method earned on each of the last 7 days next to perfect foresight. |
| `check_bids` only evaluated bids against the median forecast. | `check_bids` also **replays the exact curves on each of the last 7 days of actual prices** (mean and worst day). |
| Before DAM prices were published, the forecast for DAM bids used RT history, though DAM bids clear at DAM prices. | Forecast for unpublished hours uses same-hour DAM history (as the rolling optimizer does). |
| Feedback after each decision was only "submitted, N hours active". | The prompt reports the agent's own profit for each of the last 7 days and, at DAM time, what perfect foresight would have earned yesterday. |

All of this uses only data published before the decision. A new test checks that every
message an agent sees before time T (tool outputs, backtests, replays, feedback) is
identical when all prices unpublished at T are scrambled (`tests/test_llm.py`).

## 3. Operators

| Operator | What it is | Role |
|---|---|---|
| idle, threshold rule, rolling optimizer (RT only; DAM+RT) | conventional | baselines |
| `select_backtest` | each day runs the strategy with the best 7-day backtest from a fixed grid of 8 | **no-LLM control for L4**: shows whether the LLM adds anything over mechanical selection |
| `chat_baseline` | one plain-language message a day with the data, "give me an hourly schedule"; no tools, no feedback, no DAM | **required baseline**: the same input given directly to a frontier model |
| L0–L3 | tool ladder (direct, data, forecast, optimizer) | architecture comparison |
| **L4 `llm_strategist`** | L3 + `backtest` tool: the agent tests strategies and parameters on the last 7 days, then submits a strategy with optional per-hour overrides | candidate for "best cheap agent": the LLM supervises conventional methods instead of writing bids |
| oracles (RT only; DAM+RT) | perfect foresight LPs | upper bounds |

## 4. Workload and protocol

- Test set: 8 sampled 2025 weeks (second Monday of months 1, 2, 4, 5, 7, 8, 10, 11), 56 days.
  Dev set: 6 sampled 2024 weeks. HB_WEST, 100 MW / 200 MWh, $10/MWh wear.
- Harness v2 is frozen before any 2025 LLM run. Changes after this point are reported as such.
- Cheap models: 3 repeats per configuration (run-to-run variance). Frontier models: 1 repeat
  tonight, more if budget allows after results.
- Primary metric: net profit as % of the RT-only perfect-foresight profit on the same days.
  Also: $/kW-year, API cost per day, profit after API cost, tool calls, override rate,
  invalid replies, wall time per decision.
- Reporting rules (decided 2026-12-02, before any 2025 LLM run):
  - Report the mean over all test days **and** the median of the per-week % of oracle, so one
    week cannot dominate.
  - The Jan 2025 week stays in the test set. 2025-01-15 had a real-time spike to $2,259/MWh
    while the day-ahead maximum was $78, so the week is decided by one day. Every result is
    also reported **excluding 2025-01-15** as a sensitivity check, labeled as such.
  - 2025-01-15 is a case study: what each operator did that day and why (transcripts).

## 5. Runs and budget

Course budget $300; `SPEND_CAP_USD` stops runs at the cap. Tonight's cap is the amount
already spent plus the tonight total below.

| When | Run | Est. cost |
|---|---|---|
| Tonight, before overnight | dev check: 1 dev week, luna + haiku, L0/L3/L4/chat | (measured) |
| Tonight, before overnight | **required baseline**: chat baseline on 8 test weeks, gpt-6.2-sol + claude-sonnet-5.5 (+ luna for reference) | see §6 |
| Tonight, before overnight | **required baseline**: esrpy and the LangGraph prototype on our data (needs approval to download; AlphaSearch: 210 MB + Gurobi license, report as attempted) | $0 |
| Overnight | dev weeks: luna + haiku × L0–L4 × 1 repeat | see §6 |
| Overnight | test weeks: luna + haiku × L0–L4 × 3 repeats | see §6 |
| Overnight | test weeks: sol + sonnet × L0, L3, L4 × 1 repeat | see §6 |
| Thu | full 2025 year: best cheap config, + battery sizes 1/2/4 h for baselines (free) | ~$5 |
| Thu–Fri | live paper trading with the best cheap agent | < $1/day |
| Reserve | repeats for frontier models, hourly-update ablation, blog extras | rest |

## 6. Measured costs and the overnight batch

Dev check (2024-07-08..14, harness v2), API cost per simulated day:

| Operator | gpt-6-luna | claude-haiku-5.5 |
|---|---|---|
| chat baseline | $0.002 | $0.004 |
| L0 | $0.003 | $0.003 |
| L3 | $0.004 | $0.005 |
| L4 | $0.004 | $0.005 |

Frontier models cost roughly 20–25× more per token (pilot, harness v1: gpt-6.2-sol L3
$0.11/day); planned at $0.15/day per operator to be safe.

Infrastructure finding: the course API allows 8 concurrent requests per key. Exceeding it
returned 429 errors that the harness treated as "no bids" (idle) decisions. Fixed: one
shared limit of 6 in-flight requests per process, retries with backoff for 429/5xx, a lock
so only one experiment process runs at a time, and an `api_errors` count per run. Runs that
hit API errors before the fix were deleted and are re-run.

Clean cheap-model runs so far take 220–380 s of wall time per 7-day run (14 decisions,
7–40 s per call). The dev-week L4 runs were hit by the 429 problem and never submitted a
strategy, so L4 has no clean run yet: step 0 checks it before anything is spent on 2025.

Cost accounting (found 2026-12-03): the course router caches repeated prompt prefixes
automatically and reports the billed cost of each call (`usage.cost`); a probe showed a repeated
2.7k-token prompt billed at about 10% of list price on the second call (Luna, Haiku, Sol; Haiku
pays about 25% extra on the first, cache-writing call). The client now uses the billed cost for
the spend cap and records cached tokens and the list-price cost separately. Runs before this
were charged at list price, so the $5.49 spent so far is an overestimate. The leaderboard reports
both billed cost and list-price cost (`api_list_cost_total`, comparable across all runs).
Within a decision, 45–60% of prompt tokens repeat the previous call's prefix, so caching cuts
cost by roughly 5–10% for Haiku, ~20% for Luna, and ~35% for Sol (input is ~2/3 of Sol's cost).

Overnight batch (`BUDGET=75 bash scripts/overnight.sh`): $75 of new spend, one frontier model
(gpt-6.2-sol: best chat-baseline result and about ¼ of Sonnet's cost on the same days; Sonnet
stays in the chat baseline only). Each step has an all-time cap of (spend before the batch) +
(its share below); frontier steps run last, so running out can only cut frontier repeats.

| Step | Runs | Model-days | Est. cost | Usable by end of step | Est. time |
|---|---|---|---|---|---|
| 0. preflight: L4 cheap on dev week; L3/L4 Sol on pilot day | 2 + 2 | 16 | ~$0.5 | $3 | 10 min |
| 1. cheap × L0–L4 × 3 repeats, test weeks | 240 | 1,680 | ~$7 | $20 | 2.5–3.5 h |
| 2. cheap × L0–L4 + chat, dev weeks | 72 | 504 | ~$2 | $24 | 45 min |
| 3. re-do cheap runs with API errors | – | – | ~$1 | $26 | – |
| 4. battery sizes 1/2/4 h, full 2025, baselines | 21 | – | $0 | $26 | ~1 h (CPU only) |
| 5. Sol × L0–L4 × 1 repeat, test weeks (+ re-do) | 40 | 280 | ~$15–30 | $62 | 45–75 min |
| 6. Sol × L3, L4 repeats 2–3, test weeks | 32 | 224 | ~$12–25 | $75 | 30–60 min |
| **Total** | | | **~$40–65** | **$75** | **~6–7.5 h** |

Already spent before the batch: $5.49 (list price). At least $219 of the $300 stays untouched.

Learning over time (analysis, no extra runs). Agents have no memory across decisions: each
decision is a fresh conversation that sees 7 days of prices (up to 14–30 via tools), its own
profit for each earlier day of the run, yesterday's perfect-foresight profit, and the 7-day
track record and backtests of the conventional strategies. It never sees its own earlier
reasoning or bids. Any "learning" is therefore in-context adaptation to that feedback. Test:
the per-day gap to the rolling optimizer by day of the run (1–7), pooled over 240 cheap runs;
the chat baseline (no feedback) is the control for weekday effects. A memory ablation (a
notes field carried between decisions) would be a post-freeze addition, run after the main
results and labeled as such.

## 7. By-hand baseline (Sam, ~1 hour, before using the tool for it)

Task: "What would a 100 MW / 400 MWh battery (4 h) have earned at HB_WEST over the
2025 test weeks with a simple daily charge-low / discharge-high rule?"
Protocol: start a timer; download prices from ERCOT or gridstatus by hand, compute in a
spreadsheet or notebook, stop the timer when you have a number. Record time, the number, and
any mistakes found afterwards. GridBid: change `--durations 4` and run one command.
