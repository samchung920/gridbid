#!/usr/bin/env bash
# Overnight batch (docs/experiment_plan.md §6). Steps run one after another (the course API
# allows 8 concurrent requests; each step uses at most API_CONCURRENCY=6). Finished runs are
# skipped, so re-running this script resumes where it stopped. Runs that hit API errors are
# re-done.
#
# Budget: BUDGET is new spend for this batch. Each step gets an ALL-TIME cap of
# (spent before the batch) + (its share), so an expensive step can only use what is left up
# to its line. The frontier steps run last, so running out can only cut frontier repeats.
#
#   BUDGET=75 bash scripts/overnight.sh                   # everything
#   BUDGET=75 PREFLIGHT_ONLY=1 bash scripts/overnight.sh  # step 0 only
set -u
cd "$(dirname "$0")/.."
BUDGET="${BUDGET:?set BUDGET, e.g. BUDGET=75}"
CHEAP="gpt-6-luna claude-haiku-5.5"
FRONTIER="gpt-6.2-sol"
LOG=results/overnight.log
spent() { uv run python -c "from gridbid.llm.client import spent_so_far; print(f'{spent_so_far():.2f}')" 2>/dev/null; }
BASE="${BASE:-$(spent)}"   # all-time spend when the batch first started (pass BASE=... to resume)
cap() { python3 -c "print(round($BASE + min($1, $BUDGET), 2))"; }
run() {  # run <share of budget usable by the end of this step> <run.py args...>
  local c; c="$(cap "$1")"; shift
  echo "=== $(date '+%H:%M') spent \$$(spent), cap \$$c  $*" | tee -a "$LOG"
  SPEND_CAP_USD="$c" uv run python scripts/run.py "$@" 2>&1 | grep -v -E ' - (DEBUG|INFO) - ' | tee -a "$LOG"
}
board() { uv run python scripts/leaderboard.py --tag "$1" 2>&1 | grep -v -E ' - (DEBUG|INFO) - ' | tee -a "$LOG"; }
echo "=== $(date '+%H:%M') batch start: BASE \$$BASE, BUDGET \$$BUDGET, final all-time cap \$$(cap "$BUDGET")" | tee -a "$LOG"

# 0. Preflight (~$0.5, ~10 min): does L4 submit strategies on a clean 2024 dev week? What does
#    the frontier model cost per day (L3, L4) with harness v2 and router caching?
run 3 --tag preflight --windows 2024-07-08:2024-07-14 --operators llm4 --models $CHEAP --workers 2
run 3 --tag preflight --windows pilot --operators llm3 llm4 --models $FRONTIER --workers 2
board preflight
[ "${PREFLIGHT_ONLY:-0}" = "1" ] && exit 0

# 1. Main result: cheap models, full ladder, 3 repeats, 2025 test weeks (~$8)
run 20 --tag main --windows test_weeks --operators llm0 llm1 llm2 llm3 llm4 --models $CHEAP --reps 3 --workers 8
# 2. Dev record: cheap models, full ladder + chat, 2024 dev weeks (~$2)
run 24 --tag dev --windows dev_weeks --operators llm0 llm1 llm2 llm3 llm4 chat --models $CHEAP --workers 8
# 3. Re-do cheap runs that hit API errors (~$1)
run 26 --tag main --windows test_weeks --operators llm0 llm1 llm2 llm3 llm4 chat --models $CHEAP --reps 3 --workers 8 --redo-errors
# 4. Free: battery sizes 1/2/4 h over the full 2025 test year, baselines only
run 26 --tag sizes --windows test_year --operators baselines --durations 1 2 4 --workers 1
# 5. Frontier model, full ladder, 1 repeat, 2025 test weeks (~$15-30)
run 60 --tag main --windows test_weeks --operators llm0 llm1 llm2 llm3 llm4 --models $FRONTIER --workers 8
run 62 --tag main --windows test_weeks --operators llm0 llm1 llm2 llm3 llm4 chat --models $FRONTIER --workers 8 --redo-errors
# 6. Frontier repeats 2-3 for L3 and L4 (the rungs that matter most), whatever budget is left
run "$BUDGET" --tag main --windows test_weeks --operators llm4 llm3 --models $FRONTIER --reps 3 --workers 8

board main; board dev; board sizes
echo "=== $(date '+%H:%M') overnight done, spent \$$(spent)" | tee -a "$LOG"
