# Runbook

Exact commands for every experiment, in order. Everything runs on a laptop (no VM needed).
Finished runs are skipped, so any interrupted command can simply be re-run.

## 0. One-time setup

```bash
uv sync
uv run python scripts/fetch_data.py 2024 2025
uv run pytest -q          # 57 tests, ~30 s
```

Copy `.env.example` to `.env` and fill in the course API values yourself (never commit `.env`,
never paste the key into chat or a prompt):

```
COURSE_API_BASE_URL=...      # from the course API page
COURSE_API_KEY=...           # your own key
COURSE_API_STYLE=openai      # or anthropic, matching the endpoint
COURSE_MODELS=id1,id2,...    # exact model ids the endpoint accepts
SPEND_CAP_USD=1              # raise only after the budget request is approved
```

Every LLM call is priced from `configs/models.yaml` and logged to `results/spend/spend.jsonl`.
When the logged total reaches `SPEND_CAP_USD`, LLM runs stop with `SpendCapExceeded`.

## 1. Free checks (no API)

```bash
uv run python scripts/smoke_test.py                                      # results/smoke/report.md
uv run python scripts/run.py --tag mock --windows dev_weeks --operators llm0 llm1 llm2 llm3 --models mock
uv run python scripts/leaderboard.py --tag mock
```

## 2. Pilot (fits inside the $1 default cap)

One day (2024-07-08), the cheapest and most expensive ladder rungs, every configured model.
Gives real tokens per day and $ per run, which replace the chars/4 estimate in
`docs/model_budget.md`.

```bash
uv run python scripts/run.py --tag pilot --windows pilot --operators llm0 llm3 --models all
uv run python scripts/leaderboard.py --tag pilot
```

Check in `results/runs/pilot/*/summary.json`: `usage_cost_usd`, `usage_fallbacks` (should be 0),
`usage_invalid_replies`. Read a few lines of `transcripts.jsonl` to see the agent's reasoning.

## 3. Dev tuning on 2024 weeks (prompt and tool changes happen here only)

```bash
uv run python scripts/run.py --tag dev --windows dev_weeks --operators llm0 llm1 llm2 llm3 --models <cheap-id> --workers 6
uv run python scripts/leaderboard.py --tag dev
```

Change prompts or tools only after looking at dev results. Never tune on 2025.

## 4. Main results: sampled 2025 test weeks (poster)

```bash
uv run python scripts/run.py --tag main --windows test_weeks --operators llm0 llm1 llm2 llm3 \
    --models <cheap-id> <mid-id> --reps 3 --workers 6
uv run python scripts/leaderboard.py --tag main
```

Figures land in `results/leaderboard/main/`: `pct_of_oracle.png`, `cost_vs_profit.png`.

## 5. Full year (best LLM config vs baselines)

```bash
uv run python scripts/run.py --tag year --windows test_year --operators llm3 --models <best-id> --workers 1
uv run python scripts/leaderboard.py --tag year
```

`cumulative_test_year_*.png` is the season-long profit curve.

## 6. Battery sizes (developer use case; baselines are free)

```bash
uv run python scripts/run.py --tag sizes --windows test_year --operators baselines --durations 1 2 4
uv run python scripts/leaderboard.py --tag sizes
```

## 7. Live paper trading

```bash
uv run python scripts/live.py --name live --start 2026-12-03 --operators rule opt opt_rt
```

Runs every 15 minutes. State lives in `results/live/live/`: `leaderboard.csv`, `status.json`,
per-operator `ledger__*.csv`, and append-only `bids__*.jsonl` with SHA-256 hashes and the wall
clock time of each decision. Safe to stop and restart; decisions are never re-made. To add
an LLM operator, restart with e.g. `--operators rule opt opt_rt llm3 --models <id>`. The
LLM operator starts bidding at its next decision time.

## Spend guidance

| Step | Rough cost |
|---|---|
| Pilot | < $1 |
| Dev weeks, one cheap model, 4 rungs | a few $ |
| Main, 2 models × 4 rungs × 8 weeks × 3 reps | most of the budget; see `docs/model_budget.md` |
| Full year, one config | ~ 338 days × per-day cost from the pilot |

Re-estimate after the pilot before raising `SPEND_CAP_USD`.
