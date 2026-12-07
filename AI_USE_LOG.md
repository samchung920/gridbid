# AI use log (for the blog's required AI-use note)

AI tool: Claude Code (desktop app). Rows marked *(fill in)* need my own account before the blog post.

| Date | What AI (Claude Code) did | What I did / decided | Notes |
|---|---|---|---|
| 2026-12-02 | Summarized course project guidelines; drafted proposal; surveyed related work (web search) | Chose product track, battery-operator topic, energy-only scope, live paper-trading extension | |
| 2026-12-02 | Scaffolded repo; wrote data pipeline, simulator, LP optimizer, baseline operators, design docs | Specified physical constraints, no-hedging assumption, leakage requirements | |
| 2026-12-02 | Wrote LLM operator ladder, spend-capped API client, experiment runner, leaderboard figures, live paper-trading loop; ran smoke test | Chose tool-in-the-loop comparison, live bidder extension; requested model budget | Mock model used for all testing; no course API calls yet |
| 2026-12-02 | Ran the one-day pilot (six models); built harness v2 (shared context, optimizer track record, L4 strategist, chat and backtest-selector baselines); wrote the experiment plan | *(fill in: which models to keep, budget)* | |
| 2026-12-03/04 | Made the API client rate-limit safe; billed from router-reported cost (prompt caching); wrote and ran the overnight batch (ladder × 3 repeats, dev weeks, battery sizes) | *(fill in: approved the $75 batch budget, one frontier model)* | $50.09 spent |
| 2026-12-04/05 | Summary figures; first poster (HTML → PDF) | *(fill in)* | |
| 2026-12-05/06 | Part 2: hindsight headroom bounds, archived weather forecasts and signal tests, ERCOT alert check; burn-in and 12-week learning experiments (designs written down before any run) | *(fill in: decided to test learning from hindsight; approved spend)* | Learning experiments ~$51 |
| 2026-12-06/07 | Added harness section and learning results to the poster; restyled it to the NAPS 2026 poster layout; explained the optimizer, LP and benchmark for the poster session | Asked for the harness section; chose the NAPS style; kept "Samuel Chung" as author; chose to add the benchmark limitation | |
| 2026-12-07 | Repo cleanup: secret scan, commits, README reproduction guide, fresh-clone check, grayscale fixes | Chose repo cleanup before the blog | |

## Where AI misled me, and how I caught it

- **Paraphrased quote on the poster.** A notebook quote was paraphrased ("preserve charge for later
  peaks"); caught on review and replaced with the agent's exact words.
- **Wrong API costs in the README.** The first README draft said the burn-in cost ~$2; the spend log
  showed ~$16. Caught by checking every cost against `results/spend/spend.jsonl`.
- **Unreproducible part 2.** The hand-compiled ERCOT alert list sat in a gitignored folder, so a fresh
  clone could not rerun `alerts_check.py`. Caught by running every figure script in a fresh clone.
- **Figures unreadable in grayscale.** The three model lines looked identical in gray; fixed with
  per-model markers and line styles after a grayscale render.
- **Oversimplified poster text.** The harness box says bids clear "at real 15-min ERCOT prices"; the
  simulator actually settles day-ahead bids at day-ahead prices too. Found when I asked why the
  market is cleared at real-time prices.
- *(fill in: anything else I caught myself, e.g. during the experiments)*

## Cost

- Course model API: **$106.68** for all reported runs (`results/spend/spend.jsonl`).
- Claude Code usage: *(fill in)*.
