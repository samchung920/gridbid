"""Learning curve: does an agent get better as its own experience accumulates?

Design (fixed 2026-12-06, before any run):
  - One continuous 12-week run per agent: 2025-02-03 (Mon) .. 2025-04-27 (Sun), 84 days, HB_WEST,
    100 MW / 200 MWh. The agent starts with no history of its own.
  - Agent: L2 (prices, price stats, bid checker, forecast; NO optimizer).
  - Two arms, same model, same days:
      memory  : every Monday decision (from week 2 on) starts with a REVIEW of the last 7
                complete days: its own profit, the perfect-foresight (RT-only) profit, and the
                hours that schedule charged / discharged (all published by then: no leakage).
                The agent then REWRITES a running notebook (max 250 words) that is added to
                every later prompt. The notebook is the only thing that accumulates.
      control : the same agent with no review and no notebook (the existing L2 behaviour:
                a rolling 7-day window of prices and profits).
  - Models gpt-6-luna and gpt-6.2-sol, 2 repeats per arm.
  - Score: per week, net profit as % of the RT-only perfect-foresight profit for that week.
    Learning shows up as a memory - control gap that grows with weeks of experience.
    Week 1 is identical by design (no review yet), a built-in sanity check.

  uv run python scripts/learning_curve.py [--models ...] [--reps 2] [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

import pandas as pd

from gridbid.backtest import asof_prices, complete_days
from gridbid.battery import BatterySpec
from gridbid.data.ercot import load_prices
from gridbid.experiments import ROOT, RUNS
from gridbid.llm.agent import LLMOperator, _hour_table, parse_json_reply
from gridbid.llm.client import load_env, make_client, spent_so_far
from gridbid.operators.baselines import OracleOperator
from gridbid.sim import TZ, Simulator

TAG = "learning_curve"
START, END = date(2025, 2, 3), date(2025, 4, 27)
NOTE_WORDS = 250


def ground_truth_rows(op: LLMOperator, obs, since: date | None) -> list[str]:
    frame = asof_prices(obs.data)
    own = {str(k): v for k, v in obs.daily_net.items()}
    days = [d for d in complete_days(frame, 8) if str(d) in own and (since is None or d >= since)][-7:]
    rows = []
    for d in days:
        o = Simulator(frame, obs.spec, d, d, dam_enabled=False).run(OracleOperator(use_dam=False))
        lg = o.ledger
        hrs = lg.index.tz_convert(TZ).hour
        ch = sorted(set(hrs[lg["charge_mw"].to_numpy() > 1]))
        dis = sorted(set(hrs[lg["discharge_mw"].to_numpy() > 1]))
        label = op.clock.describe(pd.Timestamp(d).tz_localize(TZ)).split(")")[0] + ")"
        rows.append(f"- {label}: your profit ${own[str(d)]:,.0f}; perfect foresight ${o.summary['net_profit']:,.0f}; "
                    f"best schedule charged in hours {ch} and discharged in hours {dis}")
    return rows


class NotebookLLMOperator(LLMOperator):
    """L2 agent with a weekly ground-truth review and a running notebook (memory arm)."""

    def __init__(self, client, level, memory: bool, transcript_path=None):
        super().__init__(client, level, transcript_path=transcript_path)
        self.memory = memory
        self.notebook: str | None = None
        self.reviewed: set = set()
        self.notebooks: list[dict] = []

    def _complete(self, msgs):
        comp = self.client.complete(msgs)
        st = self.stats
        st.calls += 1; st.input_tokens += comp.input_tokens; st.output_tokens += comp.output_tokens
        st.cost_usd += comp.cost_usd; st.seconds += comp.seconds
        return comp.text

    def _review(self, obs):
        rows = ground_truth_rows(self, obs, None)
        prompt = "\n".join([
            f"WEEKLY REVIEW #{len(self.reviewed) + 1}. A new week starts now.",
            "Ground truth for each complete day of the past week (hours are local hour-of-day):", *rows, "",
            "RT prices (hourly averages) for those days ($/MWh):",
            _hour_table(obs.data.rt_prices(pd.Timedelta(days=8)), self.clock, 8), "",
            "Your current notebook: " + (self.notebook or "(empty: this is your first review)"), "",
            f"Compare what you did with what would have been best. REWRITE your notebook: keep lessons that still "
            f"hold, correct ones that proved wrong, add new ones. At most {NOTE_WORDS} words, concrete rules you "
            'will apply when bidding. Reply with ONE JSON object: {"notebook": "..."}'])
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": prompt}]
        text, note = "", None
        for _ in range(2):
            text = self._complete(msgs)
            try:
                note = str(parse_json_reply(text)["notebook"])
                break
            except Exception:  # noqa: BLE001 - one retry, then keep the previous notebook
                msgs += [{"role": "assistant", "content": text},
                         {"role": "user", "content": 'Reply with ONE JSON object: {"notebook": "..."}'}]
        if note is not None:
            self.notebook = " ".join(note.split()[: int(NOTE_WORDS * 1.2)])
        self.notebooks.append({"day": str(obs.delivery_day), "notebook": self.notebook})
        if self.transcript_path is not None:
            with open(self.transcript_path, "a") as f:
                f.write(json.dumps({"now": str(obs.now), "kind": "review", "prompt": prompt, "reply": text,
                                    "notebook": self.notebook}) + "\n")

    def _context(self, obs, labels):
        ctx = super()._context(obs, labels)
        if self.notebook:
            ctx = ctx.replace("\n\nDAM prices, last 7 days",
                              f"\nYour notebook (your own lessons from {len(self.reviewed)} weekly reviews): "
                              f"{self.notebook}\n\nDAM prices, last 7 days", 1)
        return ctx

    def _decide(self, obs):
        d = obs.delivery_day
        if (self.memory and obs.target_hours and d.weekday() == 0 and d > START and d not in self.reviewed):
            self._review(obs)
            self.reviewed.add(d)
        return super()._decide(obs)


def run(prices, spec, model, arm, rep, client_factory=None):
    rid = f"llm2{arm}__{model}__{spec.name}__{START}_{END}__r{rep}"
    out = RUNS / TAG / rid
    if (out / "summary.json").exists():
        return json.loads((out / "summary.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    tpath = out / "transcripts.jsonl"
    tpath.unlink(missing_ok=True)
    client = (client_factory or (lambda m: make_client(m, max_tokens=16000, tag=TAG)))(model)
    op = NotebookLLMOperator(client, 2, memory=(arm == "memory"), transcript_path=tpath)
    res = Simulator(prices, spec, START, END).run(op)
    lg = res.ledger
    s = dict(res.summary)
    s.update({"run_id": rid, "kind": f"llm2{arm}", "arm": arm, "model": model, "rep": rep, "start": str(START),
              "end": str(END), "battery": spec.name, "n_reviews": len(op.reviewed), "notebooks": op.notebooks})
    lg.to_parquet(out / "ledger.parquet")
    daily = lg["net"].groupby(lg.index.tz_convert(TZ).date).sum()
    daily.index = daily.index.astype(str)
    daily.to_csv(out / "daily_profit.csv", header=["net"])
    (out / "summary.json").write_text(json.dumps(s, indent=2, default=str))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gpt-6.2-sol", "gpt-6-luna"])
    ap.add_argument("--arms", nargs="+", default=["memory", "control"])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    load_env()
    spec = BatterySpec.from_yaml(ROOT / "configs" / "battery_100mw_200mwh.yaml")
    prices = load_prices("HB_WEST", [2024, 2025])
    jobs = [(m, arm, r) for m in a.models for r in range(a.reps) for arm in a.arms]
    print(f"{len(jobs)} runs, {START}..{END}; spent so far ${spent_so_far():.2f}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run, prices, spec, *j): j for j in jobs}
        for f in as_completed(futs):
            try:
                s = f.result()
                print(f"  {s['run_id']}: net ${s['net_profit']:,.0f}  reviews {s['n_reviews']}  "
                      f"api ${s.get('usage_cost_usd', 0):.3f}  [{time.time() - t0:.0f}s, spent ${spent_so_far():.2f}]",
                      flush=True)
            except Exception:
                print(f"  FAILED {futs[f]}:\n{traceback.format_exc()}", flush=True)
    print(f"done in {time.time() - t0:.0f}s; spent ${spent_so_far():.2f}")


if __name__ == "__main__":
    main()
