"""LLM operators with a scripted mock model: protocol paths, accounting, and leakage."""

from datetime import date

import pytest

from gridbid.battery import BatterySpec
from gridbid.data.synthetic import make_prices
from gridbid.llm.agent import LLMOperator, parse_json_reply, system_prompt
from gridbid.llm.client import MockClient
from gridbid.llm.mock import mock_policy
from gridbid.sim import Simulator, local_ts

from gridbid.backtest import SelectOperator
from gridbid.llm.chat import ChatBaselineOperator, parse_schedule
from gridbid.llm.mock import mock_chat

from test_sim import leak_check, scramble_after, T_CHECK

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


@pytest.mark.parametrize("level", [0, 1, 2, 3, 4])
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
    if level == 4:
        assert op.stats.strategy_submits == s["decisions"]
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
    assert parse_json_reply('{"submit": {"default": null, "hours": {}}, "note": "x"')["note"] == "x"


@pytest.mark.parametrize("level", [1, 3, 4])
def test_every_message_before_T_unchanged_by_future_data(level):
    """Stronger than prompt hashes: every message the model sees (tool outputs, backtests,
    replays, daily feedback) up to time T is identical when unpublished prices are scrambled."""
    prices = make_prices(date(2025, 6, 18), 14, seed=7)
    T = local_ts(date(2025, 6, 29), 14, 30)

    def seen_messages(px):
        seen = []

        def spy(messages):
            seen.append([m["content"] for m in messages])
            return mock_policy(level)(messages)

        op = LLMOperator(MockClient(spy), level)
        res = Simulator(px, SPEC, START, END).run(op)
        per_decision = len(seen) // res.summary["decisions"]
        return seen, per_decision

    a, k = seen_messages(prices)
    b, _ = seen_messages(scramble_after(prices, T))
    n_before = 6 * k  # six decisions happen at or before T
    assert a[:n_before] == b[:n_before]
    assert a != b


def test_select_and_chat_baselines_do_not_leak():
    for factory in (SelectOperator, lambda: ChatBaselineOperator(MockClient(mock_chat))):
        a, b = leak_check(factory, T_CHECK)
        assert len(a) > 3
        assert a == b


def test_chat_baseline_runs_and_parses():
    prices = make_prices(date(2025, 6, 18), 14, seed=7)
    op = ChatBaselineOperator(MockClient(mock_chat))
    res = Simulator(prices, SPEC, START, END).run(op)
    assert res.summary["operator_errors"] == 0 and res.summary["rejected_bids"] == 0
    assert op.stats.fallbacks == 0 and abs(res.summary["net_profit"]) > 0
    assert parse_schedule("blah [1, 2] then " + str([0] * 24)) == [0.0] * 24


def test_rate_limit_errors_are_retried(monkeypatch):
    import gridbid.llm.client as cl

    monkeypatch.setattr(cl.time, "sleep", lambda s: None)

    class Busy(Exception):
        status_code = 429

    class Flaky(MockClient):
        fails = 2

        def _call(self, messages):
            if self.fails:
                self.fails -= 1
                raise Busy("too many concurrent requests")
            return super()._call(messages)

    c = Flaky(lambda m: '{"submit": {"default": null}}')
    assert c.complete([{"role": "user", "content": "hi"}]).text.startswith("{")
    assert c.retries == 2

    class Broken(MockClient):
        def _call(self, messages):
            raise ValueError("bad request")  # not retryable

    with pytest.raises(ValueError):
        Broken(lambda m: "").complete([{"role": "user", "content": "hi"}])


def test_empty_replies_are_rerequested():
    replies = iter(["", "", '{"submit": {"default": null}}'])
    c = MockClient(lambda m: next(replies))
    assert c.complete([{"role": "user", "content": "hi"}]).text.startswith("{")
    assert c.empty_replies == 2


def test_router_billed_cost_and_cache(tmp_path, monkeypatch):
    """When the router reports the billed cost (cache discounts included), it is used for the
    spend cap; the list-price estimate and cached tokens are tracked alongside."""
    from gridbid.llm import client as cl

    monkeypatch.setattr(cl, "SPEND_FILE", tmp_path / "spend.jsonl")

    class Billed(cl.ChatClient):
        def _call(self, messages):
            return "ok", 1_000_000, 0, 0.01, 900_000

    c = Billed("gpt-6-luna")
    comp = c.complete([{"role": "user", "content": "hi"}])
    assert comp.cost_usd == 0.01 and c.cached_tokens == 900_000
    assert abs(c.list_cost - 0.10) < 1e-9
    assert abs(cl.spent_so_far() - 0.01) < 1e-9
