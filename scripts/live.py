"""Live paper trading loop.

  uv run python scripts/live.py --name live1 --start 2026-12-03 --operators rule opt opt_rt
  uv run python scripts/live.py --name live1 --start 2026-12-03 --operators rule opt llm3 --models <id> --once

Every --interval seconds (default 900) it refreshes ERCOT prices, makes any decisions that
are due (DAM at 10:00, RT at 14:30 Central, for the next day), and settles intervals whose
prices are published. State lives in results/live/<name>/ (bids are append-only JSONL with
SHA-256 hashes and wall-clock decision times). Safe to stop and restart: cached bids are
reused and decisions are never re-made. Decisions made after their scheduled time (for
example when the laptop was asleep) are flagged with late_by_s; they still only see data
published before the scheduled time.
"""

from __future__ import annotations

import argparse
import time
import traceback
from datetime import date

import pandas as pd

from gridbid.experiments import LLM_LEVELS, make_operator
from gridbid.live import LIVE, tick
from gridbid.llm.client import SpendCapExceeded, load_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="live")
    ap.add_argument("--start", default=None, help="first delivery day (default: tomorrow, Central)")
    ap.add_argument("--operators", nargs="+", default=["rule", "opt", "opt_rt"])
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--location", default="HB_WEST")
    ap.add_argument("--interval", type=int, default=900)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    load_env()
    start = date.fromisoformat(args.start) if args.start else (pd.Timestamp.now(tz="US/Central") + pd.Timedelta(days=1)).date()

    def build():
        ops = []
        for kind in args.operators:
            if kind in LLM_LEVELS:
                for m in args.models:
                    ops.append(make_operator(kind, m, transcript=LIVE / args.name / f"transcripts__{kind}__{m}.jsonl"))
            else:
                ops.append(make_operator(kind))
        return ops

    (LIVE / args.name).mkdir(parents=True, exist_ok=True)
    ops = build()
    while True:
        t = time.time()
        try:
            table = tick(args.name, start, ops, location=args.location)
            print(f"[{pd.Timestamp.now(tz='US/Central'):%m-%d %H:%M} CT] live leaderboard since {start}:")
            print(table.to_string(index=False, float_format=lambda x: f"{x:,.0f}"), flush=True)
        except SpendCapExceeded as exc:
            print(f"spend cap reached ({exc}); stopping LLM operators", flush=True)
            args.operators = [o for o in args.operators if o not in LLM_LEVELS]
            ops = build()
        except Exception:
            print(traceback.format_exc(), flush=True)
        if args.once:
            break
        time.sleep(max(30, args.interval - (time.time() - t)))


if __name__ == "__main__":
    main()
