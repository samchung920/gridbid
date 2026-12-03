#!/usr/bin/env bash
# Overnight batch (docs/experiment_plan.md §5). Steps run one after another (the course API
# allows 8 concurrent requests; each step uses at most API_CONCURRENCY=6). Finished runs are
# skipped, so re-running this script resumes where it stopped. Runs that hit API errors are
# re-done at the end. The spend cap in .env stops everything when reached.
#
#   CAP=65 bash scripts/overnight.sh       # CAP = total USD (all-time spend.jsonl), not per night
set -u
cd "$(dirname "$0")/.."
CAP="${CAP:?set CAP, e.g. CAP=65}"
export SPEND_CAP_USD="$CAP"
CHEAP="gpt-6-luna claude-haiku-5.5"
FRONTIER="gpt-6.2-sol claude-sonnet-5.5"
LOG=results/overnight.log
run() { echo "=== $(date '+%H:%M') $*" | tee -a "$LOG"; uv run python scripts/run.py "$@" 2>&1 | grep -v -E ' - (DEBUG|INFO) - ' | tee -a "$LOG"; }

# 1. Main result: cheap models, full ladder, 3 repeats, 2025 test weeks
run --tag main --windows test_weeks --operators llm0 llm1 llm2 llm3 llm4 --models $CHEAP --reps 3 --workers 8
# 2. Frontier models: L0, L3, L4, 1 repeat, 2025 test weeks
run --tag main --windows test_weeks --operators llm0 llm3 llm4 --models $FRONTIER --workers 8
# 3. Dev record: cheap models, full ladder, 2024 dev weeks
run --tag dev --windows dev_weeks --operators llm0 llm1 llm2 llm3 llm4 chat --models $CHEAP --workers 8
# 4. Re-do any run that hit API errors
run --tag main --windows test_weeks --operators llm0 llm1 llm2 llm3 llm4 chat --models $CHEAP --reps 3 --workers 8 --redo-errors
run --tag main --windows test_weeks --operators llm0 llm3 llm4 chat --models $FRONTIER --workers 8 --redo-errors
# 5. Free: battery sizes over the full 2025 test year
run --tag sizes --windows test_year --operators baselines --durations 1 2 4 --workers 1

uv run python scripts/leaderboard.py --tag main 2>&1 | grep -v -E ' - (DEBUG|INFO) - ' | tee -a "$LOG"
uv run python scripts/leaderboard.py --tag sizes 2>&1 | grep -v -E ' - (DEBUG|INFO) - ' | tee -a "$LOG"
echo "=== $(date '+%H:%M') overnight done" | tee -a "$LOG"
