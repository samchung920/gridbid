"""LLM operators with a scripted mock model: protocol paths, accounting, and leakage."""

from datetime import date

import pytest

from gridbid.battery import BatterySpec
from gridbid.data.synthetic import make_prices
from gridbid.llm.agent import LLMOperator, parse_json_reply, system_prompt
from gridbid.llm.client import MockClient
from gridbid.llm.mock import mock_policy
from gridbid.sim import Simulator, local_ts

from test_sim import scramble_after

SPEC = BatterySpec()
START, END = date(2025, 6, 28), date(2025, 7, 1)


@pytest.fixture(autouse=True)
def no_spend_cap(monkeypatch):
    monkeypatch.setenv("SPEND_CAP_USD", "1000")


def run(level, prices=None, bad_first=False):
    prices = make_prices(date(2025, 6, 18), 14, seed=7) if prices is None else prices
    op = LLMOperator(MockClient(mock_policy(level, bad_first)), level)
    res = Simulator(prices, SPEC, START, END).run(op)
    return op, res


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_levels_run_cleanly(level):
    op, res = run(level)
    s = res.summary
    assert s["operator_errors"] == 0 and s["rejected_bids"] == 0
    assert op.stats.fallbacks == 0 and op.stats.invalid_replies == 0
    assert op.stats.calls >= s["decisions"]
    assert s["usage_calls"] == op.stats.calls
    if level >= 1:
        assert op.stats.tool_calls > 0 and op.stats.tool_errors == 0
    if level == 3:
        assert op.stats.optimizer_submits == s["decisions"]
        assert s["usage_override_rate"] == 0.0
    assert abs(s["net_profit"]) > 0  # it actually traded


def test_invalid_reply_is_retried():
    op, res = run(0, bad_first=True)
    assert op.stats.invalid_replies == res.summary["decisions"]
    assert op.stats.fallbacks == 0


def test_prompts_hide_the_year_and_date():
    prices = make_prices(date(2025, 6, 18), 14, seed=7)
    seen = []

    def spy(messages):
        seen.append(messages[-1]["content"])
        return mock_policy(0)(messages)

    Simulator(prices, SPEC, START, END).run(LLMOperator(MockClient(spy), 0))
    text = system_prompt(SPEC, 3) + "\n".join(seen)
    for leak in ("2025", "2024", "06-2", "07-0", "/2025"):
        assert leak not in text


def test_llm_prompts_unchanged_by_future_data():
    prices = make_prices(date(2025, 6, 18), 14, seed=7)
    T = local_ts(date(2025, 6, 29), 14, 30)
    for level in (0, 3):
        a, _ = run(level, prices)
        b, _ = run(level, scramble_after(prices, T))
        n = sum(1 for _ in range(len(a.prompt_hashes)))
        # decisions at or before T: DAM D-1 10:00 and RT 14:30 for the first three days
        k = 6
        assert n > k
        assert a.prompt_hashes[:k] == b.prompt_hashes[:k]
        assert a.prompt_hashes != b.prompt_hashes  # later prompts do see (scrambled) new data


def test_parse_json_reply_variants():
    assert parse_json_reply('```json\n{"submit": {"default": null}}\n```')["submit"]["default"] is None
    assert parse_json_reply('Sure! {"tool": "forecast", "args": {}} done')["tool"] == "forecast"
    with pytest.raises(ValueError):
        parse_json_reply("no json here")
