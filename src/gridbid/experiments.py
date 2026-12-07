"""Experiment plumbing: windows, operator factory, and one-run persistence."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yaml

from .battery import BatterySpec
from .operators.baselines import IdleOperator, OracleOperator, RollingOptimizerOperator, ThresholdOperator
from .sim import Simulator

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs"
BASELINES = ["idle", "rule", "opt_rt", "opt", "select", "oracle_rt", "oracle"]
# Operators that call a model (need --models). "chat" is the plain-chat frontier baseline.
LLM_LEVELS = {"llm0": 0, "llm1": 1, "llm2": 2, "llm3": 3, "llm4": 4, "chat": None}


def second_monday(year: int, month: int) -> date:
    d = date(year, month, 1)
    first_monday = d + timedelta(days=(7 - d.weekday()) % 7)
    return first_monday + timedelta(days=7)


def fourth_monday(year: int, month: int) -> date:
    return second_monday(year, month) + timedelta(days=14)


def windows(name: str) -> list[tuple[str, date, date]]:
    """'test_year' | 'dev_year' | 'test_weeks' | 'dev_weeks' | 'heldout_weeks' | 'dev2_weeks' | 'pilot' | 'YYYY-MM-DD:YYYY-MM-DD'."""
    cfg = yaml.safe_load((ROOT / "configs" / "windows.yaml").read_text())
    if ":" in name:
        a, b = name.split(":")
        return [(name.replace(":", "_"), date.fromisoformat(a), date.fromisoformat(b))]
    if name in ("test_year", "dev_year", "pilot"):
        w = cfg[name]
        return [(name, pd.Timestamp(w["start"]).date(), pd.Timestamp(w["end"]).date())]
    if name in ("test_weeks", "dev_weeks"):
        year = 2025 if name == "test_weeks" else 2024
        months = cfg["test_sample_months" if name == "test_weeks" else "dev_sample_months"]
        out = []
        for m in months:
            s = second_monday(year, m)
            out.append((f"wk{year}-{m:02d}", s, s + timedelta(days=6)))
        return out
    if name in ("heldout_weeks", "dev2_weeks"):
        year = 2025 if name == "heldout_weeks" else 2024
        months = cfg["heldout_months" if name == "heldout_weeks" else "dev2_months"]
        out = []
        for m in months:
            s = fourth_monday(year, m)
            out.append((f"h4wk{year}-{m:02d}", s, s + timedelta(days=6)))
        return out
    raise ValueError(f"unknown window set {name!r}")


def make_operator(kind: str, model: str | None = None, transcript=None):
    if kind == "idle":
        return IdleOperator()
    if kind == "rule":
        return ThresholdOperator()
    if kind == "opt":
        return RollingOptimizerOperator()
    if kind == "opt_rt":
        op = RollingOptimizerOperator(use_dam=False)
        op.name = "rolling_optimizer_rt_only"
        return op
    if kind == "oracle_rt":
        return OracleOperator(use_dam=False)
    if kind == "oracle":
        return OracleOperator(use_dam=True)
    if kind == "select":
        from .backtest import SelectOperator
        return SelectOperator()
    if kind == "chat":
        from .llm.chat import ChatBaselineOperator
        from .llm.client import MockClient, make_client
        from .llm.mock import mock_chat
        client = (MockClient(mock_chat, model=model, max_tokens=4000, tag=kind) if model and model.startswith("mock")
                  else make_client(model, max_tokens=16000, tag=kind))
        return ChatBaselineOperator(client, transcript_path=transcript)
    if kind in LLM_LEVELS:
        from .llm.agent import LLMOperator
        from .llm.client import MockClient, make_client
        from .llm.mock import mock_policy

        level = LLM_LEVELS[kind]
        if model and model.startswith("mock"):
            client = MockClient(mock_policy(level), model=model, max_tokens=4000, tag=kind)
        else:
            client = make_client(model, max_tokens=16000, tag=kind)
        return LLMOperator(client, level, transcript_path=transcript)
    raise ValueError(f"unknown operator {kind!r}")


def run_id(kind, model, window, rep, hourly, spec_name):
    m = (model or "none").replace("/", "_")
    return f"{kind}__{m}__{spec_name}__{window}__r{rep}{'__hourly' if hourly else ''}"


def run_one(prices, spec: BatterySpec, kind, model, window, start, end, rep, tag, hourly=False,
            dam=True, overwrite=False) -> dict:
    rid = run_id(kind, model, window, rep, hourly, spec.name)
    out = RUNS / tag / rid
    if (out / "summary.json").exists() and not overwrite:
        return json.loads((out / "summary.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    tpath = out / "transcripts.jsonl"
    if tpath.exists():
        tpath.unlink()
    op = make_operator(kind, model, transcript=tpath)
    sim = Simulator(prices, spec, start, end, hourly_updates=hourly, dam_enabled=dam)
    res = sim.run(op)
    s = dict(res.summary)
    s.update({"run_id": rid, "kind": kind, "model": model, "window": window, "start": str(start), "end": str(end),
              "rep": rep, "hourly": hourly, "battery": spec.name, "power_mw": spec.power_mw,
              "energy_mwh": spec.energy_mwh, "tag": tag})
    if hasattr(op, "prompt_hashes"):
        s["n_prompts"] = len(op.prompt_hashes)
    res.ledger.to_parquet(out / "ledger.parquet")
    with (out / "decisions.jsonl").open("w") as f:
        for d in res.decisions:
            f.write(json.dumps({**d, "time": str(d["time"])}, default=str) + "\n")
    daily = res.ledger["net"].groupby(res.ledger.index.tz_convert("US/Central").date).sum()
    daily.index = daily.index.astype(str)
    daily.to_csv(out / "daily_profit.csv", header=["net"])
    (out / "summary.json").write_text(json.dumps(s, indent=2, default=str))
    return s
