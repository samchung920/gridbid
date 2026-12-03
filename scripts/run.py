"""Run operators over evaluation windows.

Examples
  # all non-LLM baselines over the 2025 test year
  uv run python scripts/run.py --tag baselines --windows test_year --operators baselines

  # pilot: one day, L0 and L3, every configured model (measures tokens and cost)
  uv run python scripts/run.py --tag pilot --windows pilot --operators llm0 llm3 --models all

  # main: ladder on the 8 sampled test weeks, 3 repeats, two models
  uv run python scripts/run.py --tag main --windows test_weeks --operators llm0 llm1 llm2 llm3 \
      --models <luna-id> <haiku-id> --reps 3 --workers 6

  # dry run with the mock model (no API, no cost)
  uv run python scripts/run.py --tag mock --windows dev_weeks --operators llm0 llm3 --models mock

Baselines and both oracles are always added for every window (they are free), so
"% of oracle" is always computed on identical windows. Finished runs are skipped,
so an interrupted command can simply be re-run. The spend cap in .env stops LLM runs.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace

from gridbid.battery import BatterySpec
from gridbid.data.ercot import load_prices
from gridbid.experiments import BASELINES, LLM_LEVELS, ROOT, run_one, windows
from gridbid.llm.client import SpendCapExceeded, load_env, spent_so_far


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--windows", nargs="+", default=["test_weeks"])
    ap.add_argument("--operators", nargs="+", default=["baselines"])
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--location", default="HB_WEST")
    ap.add_argument("--battery", default="configs/battery_100mw_200mwh.yaml")
    ap.add_argument("--durations", nargs="*", type=float, default=[], help="override energy as hours x power, e.g. 1 2 4")
    ap.add_argument("--hourly", action="store_true", help="LLM operators also get hourly RT updates")
    ap.add_argument("--no-dam", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--redo-errors", action="store_true", help="re-run finished runs that had API errors")
    args = ap.parse_args()
    load_env()
    import fcntl  # one experiment process at a time: the course API allows 8 concurrent requests
    lock = open(ROOT / "results" / ".run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another scripts/run.py is running (results/.run.lock); wait for it to finish")

    ops = []
    for o in args.operators:
        ops += BASELINES if o == "baselines" else [o]
    models = args.models
    if models == ["all"]:
        models = [m.strip() for m in os.environ.get("COURSE_MODELS", "").split(",") if m.strip()]
        if not models:
            sys.exit("--models all needs COURSE_MODELS in .env")
    if any(o in LLM_LEVELS for o in ops) and not models:
        sys.exit("LLM operators need --models")

    base = BatterySpec.from_yaml(ROOT / args.battery)
    specs = [base] if not args.durations else [
        replace(base, name=f"{base.power_mw:g}MW_{base.power_mw * h:g}MWh", energy_mwh=base.power_mw * h)
        for h in args.durations]
    wins = [w for name in args.windows for w in windows(name)]
    years = sorted({d.year for _, a, b in wins for d in (a, b)} | {a.year - 1 for _, a, _ in wins if a.month == 1 and a.day <= 8})
    years = [y for y in years if y in (2024, 2025)] or [2024, 2025]
    prices = load_prices(args.location, years)

    jobs = []
    for spec in specs:
        for wname, a, b in wins:
            for kind in dict.fromkeys(ops + BASELINES):
                if kind in LLM_LEVELS:
                    for m in models:
                        for r in range(args.reps):
                            jobs.append((spec, kind, m, wname, a, b, r, args.hourly))
                else:
                    jobs.append((spec, kind, None, wname, a, b, 0, False))
    print(f"{len(jobs)} runs; already spent ${spent_so_far():.4f} of cap ${os.environ.get('SPEND_CAP_USD', '1.0')}", flush=True)

    t0 = time.time()
    stop = False

    def go(job):
        spec, kind, m, wname, a, b, r, hourly = job
        redo = args.overwrite
        if args.redo_errors and kind in LLM_LEVELS:
            from gridbid.experiments import RUNS, run_id
            f = RUNS / args.tag / run_id(kind, m, wname, r, hourly and kind in LLM_LEVELS, spec.name) / "summary.json"
            if f.exists():
                import json
                s = json.loads(f.read_text())
                redo = s.get("usage_api_errors", s.get("usage_fallbacks", 0)) > 0
        return run_one(prices, spec, kind, m, wname, a, b, r, args.tag, hourly=hourly and kind in LLM_LEVELS,
                       dam=not args.no_dam, overwrite=redo)

    # baselines first (fast, sequential), then LLM runs in parallel threads
    llm_jobs = [j for j in jobs if j[1] in LLM_LEVELS]
    for j in [j for j in jobs if j[1] not in LLM_LEVELS]:
        s = go(j)
        print(f"  {s['run_id']}: ${s['net_profit']:,.0f}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(go, j): j for j in llm_jobs}
        for f in as_completed(futs):
            try:
                s = f.result()
                print(f"  {s['run_id']}: ${s['net_profit']:,.0f}  api ${s.get('usage_cost_usd', 0):.4f}  "
                      f"fallbacks {s.get('usage_fallbacks')}  api_errors {s.get('usage_api_errors')}  [{time.time() - t0:.0f}s, total spent ${spent_so_far():.4f}]",
                      flush=True)
            except SpendCapExceeded as exc:
                if not stop:
                    print(f"SPEND CAP REACHED: {exc}. Remaining runs are skipped; re-run after raising the cap.", flush=True)
                stop = True
                for g in futs:
                    g.cancel()
            except Exception:
                print(f"  FAILED {futs[f][1]} {futs[f][2]} {futs[f][3]}:\n{traceback.format_exc()}", flush=True)
    print(f"done in {time.time() - t0:.0f}s; total spent ${spent_so_far():.4f}")


if __name__ == "__main__":
    main()
