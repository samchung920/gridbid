"""Required baseline: "give the same input directly to a frontier model".

Mimics a developer pasting the data into a chat window: one plain-language message per day
with the battery, the last 7 days of hourly real-time prices and tomorrow's day-ahead prices,
asking for an hourly charge/discharge schedule. No system prompt, no tools, no feedback, no
bid curves, no day-ahead trading. The schedule is executed as fixed real-time quantities
(self-schedules) for the delivery day; the simulator enforces battery limits as usual.
Dates are masked the same way as for the agents ("Day N").
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from ..market import BidCurve
from ..sim import TZ, Operator, Simulator
from .agent import Clock, Stats, _hour_table
from .client import ChatClient, SpendCapExceeded

PROMPT = """I run a {P:g} MW / {E:g} MWh battery at an ERCOT trading hub. Round-trip efficiency is about {rte:.0%} and wear costs about ${wear:g} per MWh discharged. It currently holds {soc:.0f} MWh.

Here are the last 7 days of hourly real-time prices ($/MWh; rows are days, columns are hour of day):
{rt}

Day-ahead prices for tomorrow ({tomorrow}), which are usually a decent guide to real-time prices:
{dam}

Give me an hourly schedule for tomorrow to make as much money as possible by buying low and selling high in real time. For each hour 0-23, the MW to discharge (positive, selling) or charge (negative, buying), between -{P:g} and {P:g}. Keep stored energy between 0 and {E:g} MWh.

End your answer with the schedule as a JSON list of 24 numbers, like [0, -100, ...]."""


def parse_schedule(text: str) -> list[float]:
    lists = re.findall(r"\[[-\d.,\s]+\]", text)
    for cand in reversed(lists):
        try:
            v = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(v, list) and len(v) == 24:
            return [float(x) for x in v]
    raise ValueError("no list of 24 numbers found")


class ChatBaselineOperator(Operator):
    def __init__(self, client: ChatClient, transcript_path=None):
        self.client = client
        self.name = f"chat_baseline[{client.model}]"
        self.stats = Stats()
        self.transcript_path = transcript_path

    def on_start(self, sim: Simulator):
        self.clock = Clock(sim.start)
        self.spec = sim.spec

    def usage(self) -> dict:
        s = self.stats
        out = {k: getattr(s, k) for k in ("calls", "input_tokens", "output_tokens", "cost_usd", "seconds",
                                          "invalid_replies", "fallbacks", "api_errors")}
        out["empty_replies"] = getattr(self.client, "empty_replies", 0)
        out["api_retries"] = getattr(self.client, "retries", 0)
        out["cached_input_tokens"] = getattr(self.client, "cached_tokens", 0)
        out["list_cost_usd"] = round(getattr(self.client, "list_cost", 0.0), 6)
        return out

    def rt_bids(self, obs):
        s, c = obs.spec, self.clock
        day_hours = [h for h in obs.target_hours if h.tz_convert(TZ).date() == obs.delivery_day]
        if not day_hours:
            return {}
        dam = obs.data.dam_prices(pd.Timedelta(days=2))
        dam_line = " ".join(f"{h.tz_convert(TZ).hour}:{dam.get(h, np.nan):.0f}" for h in day_hours)
        prompt = PROMPT.format(P=s.power_mw, E=s.energy_mwh, rte=s.round_trip_eff, wear=s.degradation_cost_per_mwh,
                               soc=obs.soc_mwh, rt=_hour_table(obs.data.rt_prices(pd.Timedelta(days=7)), c, 7),
                               tomorrow=c.describe(day_hours[0]).split(")")[0] + ")", dam=dam_line)
        messages = [{"role": "user", "content": prompt}]
        log = {"now": str(obs.now), "prompt": prompt}
        sched = None
        for attempt in range(2):
            try:
                comp = self.client.complete(messages)
            except SpendCapExceeded:
                raise
            except Exception as exc:
                self.stats.api_errors += 1
                log["error"] = f"{type(exc).__name__}: {exc}"
                break
            st = self.stats
            st.calls += 1
            st.input_tokens += comp.input_tokens
            st.output_tokens += comp.output_tokens
            st.cost_usd += comp.cost_usd
            st.seconds += comp.seconds
            log.setdefault("replies", []).append(comp.text)
            try:
                sched = parse_schedule(comp.text)
                break
            except ValueError:
                st.invalid_replies += 1
                messages += [{"role": "assistant", "content": comp.text},
                             {"role": "user", "content": "Please end with the JSON list of 24 numbers."}]
        if self.transcript_path is not None:
            with open(self.transcript_path, "a") as f:
                f.write(json.dumps(log) + "\n")
        if sched is None:
            self.stats.fallbacks += 1
            return {}
        out = {}
        for h in day_hours:
            q = float(np.clip(sched[h.tz_convert(TZ).hour], -s.power_mw, s.power_mw))
            if q > 1e-6:
                out[h] = BidCurve.self_schedule(q)
            elif q < -1e-6:
                out[h] = BidCurve.self_schedule(q)
        return out
