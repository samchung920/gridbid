"""LLM battery operators: the tool ladder L0-L3.

  L0 llm_direct     : one prompt with a compact price history; reply with bids.
  L1 llm_data       : + get_prices, price_stats, check_bids tools (no history in the prompt).
  L2 llm_forecast   : + forecast tool (p10/p50/p90 per target hour).
  L3 llm_optimizer  : + run_optimizer tool (LP plan and proposed curves); may submit the
                      proposal as-is or with per-hour overrides.

Protocol: every assistant message must be ONE JSON object, either
  {"tool": "<name>", "args": {...}}                       (L1+)
  {"submit": {"default": <curve>, "hours": {"<label>": <curve>, ...}}, "note": "..."}
  {"submit": "optimizer", "overrides": {"<label>": <curve>}, "note": "..."}   (L3)
where <curve> = {"buy": [[price, mw], ...], "sell": [[price, mw], ...]}.

A plain-JSON protocol (instead of each provider's native tool calling) keeps the three
providers on identical terms behind the course proxy.

Leakage: prompts never contain the year or calendar date. Times are shown as "Day N"
(Day 1 = first simulated delivery day), with weekday, month and hour, which are physical
signals the operator legitimately has. All data comes from the as-of DataView.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..market import MAX_SEGMENTS, PRICE_CAP, PRICE_FLOOR, BidCurve, BidError
from ..operators.baselines import _same_hour_forecast, curves_from_plan
from ..optimize import solve_dispatch
from ..sim import DT_H, TZ, Observation, Operator, Simulator
from .client import ChatClient, SpendCapExceeded

LEVELS = {0: "llm_direct", 1: "llm_data", 2: "llm_forecast", 3: "llm_optimizer"}
MAX_STEPS = 8  # model turns per decision (tool calls + submit attempts)


# ------------------------------------------------------------------------------ labels
class Clock:
    """Masks absolute dates: Day N + weekday + month + local hour."""

    def __init__(self, day1):
        self.day1 = day1

    def day_n(self, ts: pd.Timestamp) -> int:
        return (ts.tz_convert(TZ).date() - self.day1).days + 1

    def label(self, ts: pd.Timestamp) -> str:
        loc = ts.tz_convert(TZ)
        return f"D{self.day_n(ts)} H{loc.hour:02d}"

    def describe(self, ts: pd.Timestamp) -> str:
        loc = ts.tz_convert(TZ)
        return f"Day {self.day_n(ts)} ({loc:%A}, {loc:%B}) {loc:%H:%M}"

    def labels_for(self, hours: list[pd.Timestamp]) -> dict[str, pd.Timestamp]:
        out = {}
        for h in hours:
            lab = self.label(h)
            while lab in out:  # repeated hour on the DST fall-back day
                lab += "b"
            out[lab] = h
        return out


def _fmt_curve(c: BidCurve) -> str:
    b = ",".join(f"{s.mw:g}MW<=${s.price:g}" for s in c.buy) or "-"
    s = ",".join(f"{x.mw:g}MW>=${x.price:g}" for x in c.sell) or "-"
    return f"buy[{b}] sell[{s}]"


def _hour_table(series: pd.Series, clock: Clock, days: int) -> str:
    """Rows = Day N, columns = local hour 0..23, values = rounded $/MWh."""
    if series.empty:
        return "(no data)"
    s = series.copy()
    loc = s.index.tz_convert(TZ)
    df = pd.DataFrame({"day": [clock.day_n(t) for t in s.index], "hour": loc.hour, "v": s.values})
    t = df.groupby(["day", "hour"])["v"].mean().unstack("hour").tail(days)
    lines = ["day | " + " ".join(f"{h:>4d}" for h in range(24))]
    for d, row in t.iterrows():
        lines.append(f"D{d:<3d}| " + " ".join(f"{v:>4.0f}" if pd.notna(v) else "   ." for v in row.reindex(range(24))))
    return "\n".join(lines)


# ------------------------------------------------------------------------------ prompts
RULES = """You operate a grid-scale battery as a price-taking merchant in a simulated ERCOT energy market (energy only, no ancillary services, no hedges). Your goal: maximize total profit = market revenue - wear cost, over the whole run.

BATTERY (the simulator enforces these; requests beyond them are cut back):
- Power: charge and discharge each up to {P:g} MW. Never both at once.
- Energy: stored energy between 0 and {E:g} MWh.
- Efficiency: {ec:.2f} on charging, {ed:.2f} on discharging (round trip {rte:.3f}). Buying 1 MWh stores {ec:.2f} MWh; 1 stored MWh sells as {ed:.2f} MWh.
- Wear cost: ${wear:g} per MWh discharged.

MARKET AND CLOCK (Central time):
- Day-ahead market (DAM), decided at 10:00 the day before: hourly bids for tomorrow, cleared at tomorrow's hourly DAM price (published at 14:00). DAM awards are financial: you are paid award x DAM price, and in real time any difference between what you actually deliver and your award is settled at the real-time price.
- Real-time market (RT), decided at 14:30 the day before (DAM results known): hourly bid curves for hours starting at least 1 hour later through the end of tomorrow. Each 15-minute interval, your curve for that hour clears against the actual 15-minute RT price and the battery dispatches what cleared.
- DAM deliverability: a day's DAM awards may not imply more than about {band:.0f} MWh of net buying or selling swing; excess awards are trimmed.
- Prices are in $/MWh and can be negative (you are paid to charge) or spike into the thousands.

BID CURVES: {{"buy": [[price, mw], ...], "sell": [[price, mw], ...]}}
- sell [p, q]: discharge q MW whenever the price >= p. buy [p, q]: charge q MW whenever the price <= p.
- At most {maxseg} segments per side; total sell MW <= {P:g}; total buy MW <= {P:g}; every buy price must be below every sell price; prices within [{floor:g}, {cap:g}].
- {{"buy": [], "sell": []}} means stay idle. A sell at {floor:g} always clears; a buy at {cap:g} always clears.

REPLY FORMAT: reply with exactly ONE JSON object and nothing else.
To submit bids: {{"submit": {{"default": <curve or null>, "hours": {{"<label>": <curve>, ...}}}}, "note": "<one sentence>"}}
"default" applies to every open hour not listed in "hours". Hour labels look like "D5 H17" (Day 5, the hour starting 17:00).
{tool_section}"""

TOOLS = {
    "get_prices": ('{"tool": "get_prices", "args": {"market": "dam" | "rt", "days": 1-14}}',
                   "hourly price table (rows = days, columns = hour of day) of published prices"),
    "price_stats": ('{"tool": "price_stats", "args": {"market": "dam" | "rt", "days": 1-30}}',
                    "per hour of day: mean, 10th and 90th percentile; plus daily min / max"),
    "check_bids": ('{"tool": "check_bids", "args": {"submit": <same object you would submit>}}',
                   "validates bids and simulates them against a median price forecast: expected MW, state of charge, profit, and hours that would hit battery limits"),
    "forecast": ('{"tool": "forecast", "args": {}}',
                 "p10 / p50 / p90 price forecast for each open hour (uses DAM prices once published)"),
    "run_optimizer": ('{"tool": "run_optimizer", "args": {"forecast": "p50" | "p10" | "p90", "wear_cost": number (optional), "end_soc_frac": 0-1 (optional, default 0.5)}}',
                      "linear-program schedule maximizing profit against the chosen forecast; returns planned MW per hour, state of charge, expected profit, and ready-made bid curves. You may then submit {\"submit\": \"optimizer\", \"overrides\": {\"<label>\": <curve>}, \"note\": ...} to use its curves, optionally replacing some hours"),
}
LEVEL_TOOLS = {0: [], 1: ["get_prices", "price_stats", "check_bids"],
               2: ["get_prices", "price_stats", "check_bids", "forecast"],
               3: ["get_prices", "price_stats", "check_bids", "forecast", "run_optimizer"]}


def system_prompt(spec, level: int) -> str:
    tools = LEVEL_TOOLS[level]
    if tools:
        lines = ["", "TOOLS: instead of submitting, you may call one tool per reply. You get the result and can continue. "
                 f"You have at most {MAX_STEPS} replies per decision; the last one must be a submit.", ""]
        for t in tools:
            sig, desc = TOOLS[t]
            lines.append(f"- {sig}\n  {desc}")
        tool_section = "\n".join(lines)
    else:
        tool_section = "\nNo tools are available: submit directly."
    return RULES.format(P=spec.power_mw, E=spec.energy_mwh, ec=spec.charge_eff, ed=spec.discharge_eff,
                        rte=spec.round_trip_eff, wear=spec.degradation_cost_per_mwh,
                        band=spec.energy_mwh / spec.charge_eff, maxseg=MAX_SEGMENTS,
                        floor=PRICE_FLOOR, cap=PRICE_CAP, tool_section=tool_section)


# ------------------------------------------------------------------------------ parsing
def parse_json_reply(text: str) -> dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    start = t.find("{")
    depth = 0
    for i in range(start, len(t)) if start >= 0 else []:
        if t[i] == "{":
            depth += 1
        elif t[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(t[start:i + 1])
    raise ValueError("no JSON object found in reply")


def curve_from_json(obj) -> BidCurve:
    if obj is None:
        return BidCurve()
    if not isinstance(obj, dict):
        raise BidError("a curve must be an object with 'buy' and 'sell' lists")
    return BidCurve.from_dict(obj)


# ------------------------------------------------------------------------------ operator
@dataclass
class Stats:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    tool_calls: int = 0
    tool_errors: int = 0
    invalid_replies: int = 0
    fallbacks: int = 0  # decisions that ended with no valid submit
    optimizer_submits: int = 0
    override_hours: int = 0
    optimizer_hours: int = 0
    by_tool: dict = field(default_factory=dict)


class LLMOperator(Operator):
    def __init__(self, client: ChatClient, level: int, transcript_path=None, name: str | None = None):
        self.client = client
        self.level = level
        self.name = name or f"{LEVELS[level]}[{client.model}]"
        self.stats = Stats()
        self.transcript_path = transcript_path
        self.prompt_hashes: list[str] = []

    # -- lifecycle -------------------------------------------------------------------
    def on_start(self, sim: Simulator):
        self.clock = Clock(sim.start)
        self.spec = sim.spec
        self.system = system_prompt(sim.spec, self.level)
        self.last_result = None  # one-line feedback about the previous decision

    def usage(self) -> dict:
        s = self.stats
        out = {k: getattr(s, k) for k in ("calls", "input_tokens", "output_tokens", "cost_usd", "seconds",
                                           "tool_calls", "tool_errors", "invalid_replies", "fallbacks",
                                           "optimizer_submits", "override_hours", "optimizer_hours")}
        out["override_rate"] = s.override_hours / s.optimizer_hours if s.optimizer_hours else None
        out["tools_by_name"] = json.dumps(s.by_tool)
        return out

    def dam_bids(self, obs):
        return self._decide(obs)

    def rt_bids(self, obs):
        return self._decide(obs)

    def rt_update(self, obs):
        return self._decide(obs)

    # -- context ---------------------------------------------------------------------
    def _context(self, obs: Observation, labels: dict) -> str:
        c = self.clock
        kind = {"dam": "DAY-AHEAD bids", "rt": "REAL-TIME bid curves", "rt_update": "a REAL-TIME curve update"}[obs.kind]
        lines = [f"NOW: {c.describe(obs.now)}. Decide {kind}.",
                 f"Open hours ({len(labels)}): {', '.join(labels)}",
                 f"Battery: {obs.soc_mwh:.1f} of {obs.spec.energy_mwh:g} MWh stored. Profit so far: ${obs.pnl_to_date:,.0f}."]
        last = obs.data.last_rt_price()
        if last is not None:
            lines.append(f"Latest published 15-minute RT price: ${last:.1f}")
        if obs.kind != "dam":
            dam = obs.data.dam_prices(pd.Timedelta(days=2))
            known = {lab: float(dam[h]) for lab, h in labels.items() if h in dam.index}
            if known:
                lines.append("DAM prices already published for open hours: " +
                             ", ".join(f"{k} ${v:.0f}" for k, v in known.items()))
            aw = {c.label(h): a for h, a in obs.dam_awards.items() if abs(a) > 1e-6}
            if aw:
                lines.append("Your DAM awards (MW, + = sold, settled vs RT): " +
                             ", ".join(f"{k} {v:+.0f}" for k, v in aw.items()))
            else:
                lines.append("Your DAM awards: none.")
            existing = {c.label(h): _fmt_curve(cv) for h, cv in obs.rt_curves.items() if h.minute == 0 and h in labels.values()}
            if existing:
                lines.append(f"Your current RT curves for {len(existing)} open hours will be replaced by this decision "
                             "(hours you leave out keep the default or go idle).")
        if self.last_result:
            lines.append(f"Feedback from your last decision: {self.last_result}")
        if obs.last_error:
            lines.append(f"Simulator message: {obs.last_error}")
        if self.level == 0:
            lines += ["", "DAM prices, last 7 days ($/MWh):", _hour_table(obs.data.dam_prices(pd.Timedelta(days=8)), c, 7),
                      "", "RT prices (hourly averages), last 7 days ($/MWh):",
                      _hour_table(obs.data.rt_prices(pd.Timedelta(days=7)), c, 7)]
        else:
            lines.append("Use tools to look at prices; the prompt does not include price history.")
        return "\n".join(lines)

    # -- tools -----------------------------------------------------------------------
    def _forecast(self, obs: Observation, hours: list[pd.Timestamp]) -> pd.DataFrame:
        """p10/p50/p90 per open hour from as-of data. If the hour's DAM price is published,
        center on it with the empirical (RT - DAM) spread by hour of day."""
        rt = obs.data.rt_prices(pd.Timedelta(days=14))
        dam = obs.data.dam_prices(pd.Timedelta(days=15))
        rt_h = rt.groupby(rt.index.floor("h")).mean()
        rows = []
        if len(rt_h):
            hod = rt_h.index.tz_convert(TZ).hour
            spread = (rt_h - dam.reindex(rt_h.index)).dropna()
            s_hod = spread.index.tz_convert(TZ).hour
        for h in hours:
            hr = h.tz_convert(TZ).hour
            if h in dam.index and len(rt_h):
                sp = spread[s_hod == hr]
                base = float(dam[h])
                q = np.quantile(sp, [0.1, 0.5, 0.9]) if len(sp) >= 3 else np.zeros(3)
                rows.append((base + q[0], base + q[1], base + q[2], "dam+spread"))
            elif len(rt_h):
                v = rt_h[hod == hr]
                q = np.quantile(v, [0.1, 0.5, 0.9]) if len(v) else np.full(3, float(rt_h.mean()))
                rows.append((*q, "same-hour history"))
            else:
                rows.append((0.0, 0.0, 0.0, "none"))
        return pd.DataFrame(rows, index=hours, columns=["p10", "p50", "p90", "basis"])

    def _expand(self, sub, labels: dict, opt_curves=None) -> tuple[dict, int]:
        """Submit object -> {hour: curve}. Returns (bids, override_count)."""
        overrides = 0
        if sub == "optimizer" or (isinstance(sub, dict) and sub.get("_optimizer")):
            if opt_curves is None:
                raise BidError("call run_optimizer before submitting 'optimizer'")
            bids = dict(opt_curves)
            return bids, overrides
        if not isinstance(sub, dict):
            raise BidError("'submit' must be an object with 'default' and 'hours'")
        default = sub.get("default")
        hours = sub.get("hours") or {}
        bids = {}
        if default is not None:
            dc = curve_from_json(default).validate(self.spec.power_mw)
            bids = {h: dc for h in labels.values()}
        for lab, cobj in hours.items():
            if lab not in labels:
                raise BidError(f"unknown or closed hour label {lab!r}")
            bids[labels[lab]] = curve_from_json(cobj).validate(self.spec.power_mw)
        return bids, overrides

    def _project(self, obs: Observation, bids: dict, fc: pd.DataFrame, labels: dict) -> str:
        soc = obs.soc_mwh
        s = obs.spec
        lines, profit, limits = [], 0.0, []
        for lab, h in labels.items():
            c = bids.get(h, BidCurve())
            p = float(fc.loc[h, "p50"])
            req = c.cleared_net_mw(p)
            if req >= 0:
                d = min(req, s.power_mw, soc * s.discharge_eff / 1.0)
                soc -= d / s.discharge_eff
                net = d
            else:
                ch = min(-req, s.power_mw, (s.energy_mwh - soc) / s.charge_eff)
                soc += ch * s.charge_eff
                net = -ch
            if abs(net - req) > 1e-6:
                limits.append(lab)
            profit += net * p - s.degradation_cost_per_mwh * max(net, 0)
            lines.append(f"{lab}: p50 ${p:.0f} -> {net:+.0f} MW, stored {soc:.0f} MWh")
        head = f"Expected profit at p50 prices: ${profit:,.0f}. Hours limited by power/energy: {', '.join(limits) or 'none'}."
        return head + "\n" + "\n".join(lines)

    def _tool(self, name: str, args: dict, obs: Observation, labels: dict, state: dict) -> str:
        if name not in LEVEL_TOOLS[self.level]:
            raise ValueError(f"tool {name!r} is not available")
        c = self.clock
        if name == "get_prices":
            days = int(np.clip(args.get("days", 7), 1, 14))
            m = args.get("market", "dam")
            s = obs.data.dam_prices(pd.Timedelta(days=days + 1)) if m == "dam" else obs.data.rt_prices(pd.Timedelta(days=days))
            return f"{m.upper()} prices ($/MWh), last {days} days:\n" + _hour_table(s, c, days)
        if name == "price_stats":
            days = int(np.clip(args.get("days", 14), 1, 30))
            m = args.get("market", "dam")
            s = obs.data.dam_prices(pd.Timedelta(days=days)) if m == "dam" else obs.data.rt_prices(pd.Timedelta(days=days))
            if s.empty:
                return "no data"
            hod = s.index.tz_convert(TZ).hour
            g = s.groupby(hod)
            t = pd.DataFrame({"mean": g.mean(), "p10": g.quantile(0.1), "p90": g.quantile(0.9)}).round(0)
            daily = s.groupby([c.day_n(x) for x in s.index]).agg(["min", "max"]).round(0)
            return (f"{m.upper()} by hour of day, last {days} days:\n" + t.to_string() +
                    "\nDaily min/max:\n" + daily.tail(days).to_string())
        if name == "forecast":
            fc = self._forecast(obs, list(labels.values()))
            state["forecast"] = fc
            return "Forecast ($/MWh):\n" + "\n".join(
                f"{lab}: p10 {fc.loc[h, 'p10']:.0f}, p50 {fc.loc[h, 'p50']:.0f}, p90 {fc.loc[h, 'p90']:.0f} ({fc.loc[h, 'basis']})"
                for lab, h in labels.items())
        if name == "check_bids":
            bids, _ = self._expand(args.get("submit", args), labels, state.get("opt_curves"))
            fc = state.get("forecast")
            if fc is None:
                fc = self._forecast(obs, list(labels.values()))
            return "Bids are valid.\n" + self._project(obs, bids, fc, labels)
        if name == "run_optimizer":
            fc = self._forecast(obs, list(labels.values()))
            which = args.get("forecast", "p50")
            if which not in ("p10", "p50", "p90"):
                which = "p50"
            f = fc[which].to_numpy()
            wear = float(args.get("wear_cost", self.spec.degradation_cost_per_mwh))
            end = float(np.clip(args.get("end_soc_frac", 0.5), 0, 1))
            lp = solve_dispatch(self.spec, np.repeat(f, 4), obs.soc_mwh, DT_H, wear_cost=wear,
                                terminal_soc_min=end * self.spec.energy_mwh)
            plan = lp.net.reshape(-1, 4).mean(axis=1)
            soc_h = lp.soc.reshape(-1, 4)[:, -1]
            hours = list(labels.values())
            curves = curves_from_plan(plan, f, self.spec, hours)
            if obs.kind == "dam":
                curves = curves_from_plan(plan, f, self.spec, hours, opportunistic=False)
            state["opt_curves"] = curves
            body = "\n".join(f"{lab}: {which} ${f[i]:.0f}, plan {plan[i]:+.0f} MW, stored {soc_h[i]:.0f} MWh, curve {_fmt_curve(curves[h])}"
                             for i, (lab, h) in enumerate(labels.items()))
            return (f"Optimizer plan against {which} forecast (wear ${wear:g}/MWh, end stored >= {end:.0%}). "
                    f"Expected profit ${lp.objective:,.0f}.\n{body}\n"
                    "Submit {\"submit\": \"optimizer\", \"overrides\": {...}} to use these curves.")
        raise ValueError(f"unknown tool {name!r}")

    # -- the decision loop -------------------------------------------------------------
    def _decide(self, obs: Observation) -> dict:
        labels = self.clock.labels_for(obs.target_hours)
        if not labels:
            return {}
        context = self._context(obs, labels)
        self.prompt_hashes.append(hashlib.sha256((self.system + context).encode()).hexdigest()[:16])
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": context}]
        state: dict = {}
        log = {"now": str(obs.now), "kind": obs.kind, "messages": []}
        result = {}
        submitted = False
        for step in range(MAX_STEPS):
            if step == MAX_STEPS - 1:
                messages.append({"role": "user", "content": "This is your last reply for this decision: submit now."})
            try:
                comp = self.client.complete(messages)
            except SpendCapExceeded:
                raise
            except Exception as exc:  # API failure: no bids this decision
                log["messages"].append({"error": f"{type(exc).__name__}: {exc}"})
                break
            st = self.stats
            st.calls += 1
            st.input_tokens += comp.input_tokens
            st.output_tokens += comp.output_tokens
            st.cost_usd += comp.cost_usd
            st.seconds += comp.seconds
            messages.append({"role": "assistant", "content": comp.text})
            log["messages"].append({"reply": comp.text, "in": comp.input_tokens, "out": comp.output_tokens})
            try:
                msg = parse_json_reply(comp.text)
                if not isinstance(msg, dict):
                    raise ValueError("reply must be a JSON object")
                if "submit" in msg:
                    sub = msg["submit"]
                    if sub == "optimizer":
                        if self.level < 3:
                            raise BidError("the optimizer is not available")
                        bids, _ = self._expand("optimizer", labels, state.get("opt_curves"))
                        over = msg.get("overrides") or {}
                        for lab, cobj in over.items():
                            if lab not in labels:
                                raise BidError(f"unknown or closed hour label {lab!r}")
                            bids[labels[lab]] = curve_from_json(cobj).validate(self.spec.power_mw)
                        st.optimizer_submits += 1
                        st.override_hours += len(over)
                        st.optimizer_hours += len(labels)
                    else:
                        bids, _ = self._expand(sub, labels)
                        if self.level == 3 and state.get("opt_curves") is not None:
                            st.optimizer_hours += len(labels)
                            st.override_hours += sum(
                                1 for h in labels.values()
                                if bids.get(h, BidCurve()).to_dict() != state["opt_curves"][h].to_dict())
                    result = bids
                    submitted = True
                    log["note"] = msg.get("note")
                    break
                if "tool" in msg:
                    name = msg["tool"]
                    st.tool_calls += 1
                    st.by_tool[name] = st.by_tool.get(name, 0) + 1
                    try:
                        out = self._tool(name, msg.get("args") or {}, obs, labels, state)
                    except Exception as exc:
                        st.tool_errors += 1
                        out = f"TOOL ERROR: {exc}"
                    messages.append({"role": "user", "content": f"Result of {name}:\n{out}"})
                    continue
                raise ValueError("reply must contain 'submit' or 'tool'")
            except Exception as exc:
                st.invalid_replies += 1
                messages.append({"role": "user", "content": f"INVALID REPLY: {exc}. Reply with one JSON object per the format."})
        if not submitted:
            self.stats.fallbacks += 1
        n_active = sum(1 for c in result.values() if c.buy or c.sell)
        self.last_result = (f"{'submitted' if submitted else 'NO VALID SUBMIT (idle)'} for {obs.kind} at "
                            f"{self.clock.describe(obs.now)}; {n_active}/{len(labels)} hours active.")
        if self.transcript_path is not None:
            log["prompt_hash"] = self.prompt_hashes[-1]
            with open(self.transcript_path, "a") as f:
                f.write(json.dumps(log) + "\n")
        return result
