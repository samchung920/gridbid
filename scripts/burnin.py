"""Burn-in experiment: can an agent learn from a practice week before it is scored?

Design (fixed 2026-12-06, before any burn-in run):
  - Agent: L2 (prices, price stats, bid checker, forecast; NO optimizer), so any gain is the
    agent's own, not the optimizer's.
  - Each run covers 14 days: a 7-day practice week right before a 2025 test week, then the test
    week. Only the test week is scored. Practice days are not test days (no overlap).
  - At the end of the practice week the agent gets a one-off REVIEW with ground truth for every
    complete practice day (published by then, so no leakage): its own profit, the perfect-foresight
    (real-time only) profit, and the hours that perfect-foresight schedule charged and discharged.
    It writes up to 120 words of lessons, which are added to every test-week prompt.
  - Control: the existing L2 runs on the same test weeks (no practice week, no review).
  - 6 normal test weeks, models gpt-6-luna and gpt-6.2-sol, 2 repeats.
Caveat: the test week starts from whatever charge the practice week left (control starts from
the default), and the practice week also fills the agent's 7-day profit history.

  uv run python scripts/burnin.py [--models gpt-6-luna gpt-6.2-sol] [--reps 2] [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta

import numpy as np
import pandas as pd

from gridbid.backtest import asof_prices, complete_days
from gridbid.battery import BatterySpec
from gridbid.data.ercot import load_prices
from gridbid.experiments import ROOT, RUNS, windows
from gridbid.llm.agent import LLMOperator, _hour_table, parse_json_reply
from gridbid.llm.client import load_env, make_client, spent_so_far
from gridbid.operators.baselines import OracleOperator
from gridbid.sim import TZ, Simulator

TAG = "burnin"
SPIKE = {"wk2025-01", "wk2025-05"}


class ReviewedLLMOperator(LLMOperator):
    """L2 agent that gets one ground-truth review before the scored week."""

    def __init__(self, client, level, test_start, transcript_path=None):
        super().__init__(client, level, transcript_path=transcript_path)
        self.test_start = test_start
        self.lessons = None
        self.review_log = None

    def _review(self, obs):
        frame = asof_prices(obs.data)
        days = [d for d in complete_days(frame, 8) if d < self.test_start and str(d) in {str(k) for k in obs.daily_net}]
        rows = []
        for d in days:
            o = Simulator(frame, obs.spec, d, d, dam_enabled=False).run(OracleOperator(use_dam=False))
            lg = o.ledger
            hrs = lg.index.tz_convert(TZ).hour
            ch = sorted(set(hrs[lg["charge_mw"].to_numpy() > 1]))
            dis = sorted(set(hrs[lg["discharge_mw"].to_numpy() > 1]))
            own = {str(k): v for k, v in obs.daily_net.items()}[str(d)]
            label = self.clock.describe(pd.Timestamp(d).tz_localize(TZ)).split(")")[0] + ")"
            rows.append(f"- {label}: your profit ${own:,.0f}; perfect foresight ${o.summary['net_profit']:,.0f}; "
                        f"best schedule charged in hours {ch} and discharged in hours {dis}")
        prompt = "\n".join([
            "WEEKLY REVIEW. Your practice week is over; the next 7 days are the ones that count.",
            "Ground truth for each complete practice day (hours are local hour-of-day):",
            *rows, "",
            "RT prices (hourly averages) for those days ($/MWh):",
            _hour_table(obs.data.rt_prices(pd.Timedelta(days=8)), self.clock, 8), "",
            "Compare what you did with what would have been best. Write the lessons you want to remember "
            "when bidding next week (at most 120 words, concrete). Reply with ONE JSON object: "
            '{"lessons": "..."}'])
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": prompt}]
        text = ""
        for _ in range(2):
            comp = self.client.complete(msgs)
            st = self.stats
            st.calls += 1; st.input_tokens += comp.input_tokens; st.output_tokens += comp.output_tokens
            st.cost_usd += comp.cost_usd; st.seconds += comp.seconds
            text = comp.text
            try:
                self.lessons = str(parse_json_reply(text)["lessons"])[:1200]
                break
            except Exception:  # noqa: BLE001 - one retry, then keep the raw text
                msgs += [{"role": "assistant", "content": text},
                         {"role": "user", "content": 'Reply with ONE JSON object: {"lessons": "..."}'}]
        if self.lessons is None:
            self.lessons = text[:1200]
        self.review_log = {"now": str(obs.now), "kind": "review", "prompt": prompt, "reply": text, "lessons": self.lessons}
        if self.transcript_path is not None:
            with open(self.transcript_path, "a") as f:
                f.write(json.dumps(self.review_log) + "\n")

    def _context(self, obs, labels):
        ctx = super()._context(obs, labels)
        if self.lessons:
            ctx = ctx.replace("\n\nDAM prices, last 7 days", f"\nYour lessons from reviewing the practice week: "
                              f"{self.lessons}\n\nDAM prices, last 7 days", 1)
        return ctx

    def _decide(self, obs):
        if self.lessons is None and obs.delivery_day >= self.test_start and obs.target_hours:
            self._review(obs)
        return super()._decide(obs)


def run(prices, spec, model, wname, start, end, rep):
    rid = f"llm2review__{model}__{spec.name}__{wname}__r{rep}"
    out = RUNS / TAG / rid
    if (out / "summary.json").exists():
        return json.loads((out / "summary.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    tpath = out / "transcripts.jsonl"
    tpath.unlink(missing_ok=True)
    client = make_client(model, max_tokens=16000, tag=TAG)
    op = ReviewedLLMOperator(client, 2, start, transcript_path=tpath)
    sim = Simulator(prices, spec, start - timedelta(days=7), end)
    res = sim.run(op)
    lg = res.ledger
    local = lg.index.tz_convert(TZ).date
    test = (local >= start) & (local <= end)
    s = dict(res.summary)
    s.update({"run_id": rid, "kind": "llm2review", "model": model, "window": wname, "rep": rep,
              "practice_start": str(start - timedelta(days=7)), "start": str(start), "end": str(end),
              "test_net": float(lg.loc[test, "net"].sum()), "practice_net": float(lg.loc[~test, "net"].sum()),
              "test_start_soc": float(lg.loc[test, "soc_start"].iloc[0]), "lessons": op.lessons,
              "battery": spec.name})
    lg.to_parquet(out / "ledger.parquet")
    daily = lg["net"].groupby(local).sum()
    daily.index = daily.index.astype(str)
    daily.to_csv(out / "daily_profit.csv", header=["net"])
    (out / "summary.json").write_text(json.dumps(s, indent=2, default=str))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gpt-6.2-sol", "gpt-6-luna"])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--windows", nargs="+", default=None, help="subset of test week names")
    a = ap.parse_args()
    load_env()
    spec = BatterySpec.from_yaml(ROOT / "configs" / "battery_100mw_200mwh.yaml")
    prices = load_prices("HB_WEST", [2024, 2025])
    wins = [w for w in windows("test_weeks") if w[0] not in SPIKE and (not a.windows or w[0] in a.windows)]
    jobs = [(m, w, s, e, r) for m in a.models for (w, s, e) in wins for r in range(a.reps)]
    print(f"{len(jobs)} runs; spent so far ${spent_so_far():.2f}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run, prices, spec, *j): j for j in jobs}
        for f in as_completed(futs):
            try:
                s = f.result()
                print(f"  {s['run_id']}: test ${s['test_net']:,.0f}  api ${s.get('usage_cost_usd', 0):.3f}  "
                      f"[{time.time() - t0:.0f}s, spent ${spent_so_far():.2f}]", flush=True)
            except Exception:
                print(f"  FAILED {futs[f]}:\n{traceback.format_exc()}", flush=True)
    print(f"done in {time.time() - t0:.0f}s; spent ${spent_so_far():.2f}")


if __name__ == "__main__":
    main()
