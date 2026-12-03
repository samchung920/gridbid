"""Scripted mock policies that exercise every protocol path without an API."""

from __future__ import annotations

import json

DEFAULT_CURVE = {"buy": [[15, 100]], "sell": [[60, 100]]}


def _tool_results(messages) -> list[str]:
    return [m["content"] for m in messages if m["role"] == "user" and m["content"].startswith("Result of ")]


def mock_policy(level: int, bad_first: bool = False):
    """Returns policy(messages) -> reply. `bad_first` sends one malformed reply first."""

    def policy(messages):
        done = _tool_results(messages)
        replies = [m for m in messages if m["role"] == "assistant"]
        if bad_first and not replies:
            return "I think we should charge at night."  # not JSON: must be rejected and retried
        if level == 0:
            return json.dumps({"submit": {"default": DEFAULT_CURVE, "hours": {}}, "note": "mock L0"})
        if level in (1, 2):
            if not any(r.startswith("Result of get_prices") for r in done):
                return json.dumps({"tool": "get_prices", "args": {"market": "rt", "days": 3}})
            if level == 2 and not any(r.startswith("Result of forecast") for r in done):
                return json.dumps({"tool": "forecast", "args": {}})
            if not any(r.startswith("Result of check_bids") for r in done):
                return json.dumps({"tool": "check_bids", "args": {"submit": {"default": DEFAULT_CURVE}}})
            return json.dumps({"submit": {"default": DEFAULT_CURVE}, "note": f"mock L{level}"})
        if not any(r.startswith("Result of run_optimizer") for r in done):
            return json.dumps({"tool": "run_optimizer", "args": {"forecast": "p50"}})
        if level == 3:
            return json.dumps({"submit": "optimizer", "overrides": {}, "note": "mock L3"})
        if not any(r.startswith("Result of backtest") for r in done):
            return json.dumps({"tool": "backtest", "args": {"strategy": "threshold", "params": {"lo_q": 0.2, "hi_q": 0.8}}})
        return json.dumps({"submit": {"strategy": "threshold", "params": {"lo_q": 0.2, "hi_q": 0.8}},
                           "overrides": {}, "note": "mock L4"})

    return policy


def mock_chat(messages):
    """Plain-chat baseline mock: charge overnight, discharge in the evening peak."""
    sched = [-100 if h in (2, 3) else 90 if h in (19, 20) else 0 for h in range(24)]
    return "Charge overnight when prices are low and sell into the evening peak.\n" + json.dumps(sched)
