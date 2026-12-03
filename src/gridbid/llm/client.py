"""Chat clients for the course model API, with token/cost accounting and a hard spend cap.

The course routes OpenAI, Anthropic, and Google models through one proxy with one key.
Configure it in `.env` (see `.env.example`):

  COURSE_API_BASE_URL, COURSE_API_KEY, COURSE_MODELS, SPEND_CAP_USD
  COURSE_API_STYLE = openai (default) | anthropic

The course API allows 8 concurrent requests per key. All requests in a process share a
semaphore (API_CONCURRENCY, default 6), and rate-limit / server errors are retried with
exponential backoff, so a busy proxy slows runs down instead of turning into idle decisions.
Run one experiment process at a time (scripts/run.py takes a lock).

Every call is appended to results/spend/spend.jsonl. The cap applies to the total in that
file, so it holds across runs and processes; delete or rotate the file to reset it.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
SPEND_FILE = ROOT / "results" / "spend" / "spend.jsonl"
_LOCK = threading.Lock()
_SEM: threading.BoundedSemaphore | None = None
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
MAX_ATTEMPTS = 8
EMPTY_RETRIES = 2


def _semaphore() -> threading.BoundedSemaphore:
    global _SEM
    with _LOCK:
        if _SEM is None:
            _SEM = threading.BoundedSemaphore(int(os.environ.get("API_CONCURRENCY", "6")))
    return _SEM


def _retryable(exc: Exception) -> bool:
    if getattr(exc, "status_code", None) in RETRYABLE_STATUS:
        return True
    return type(exc).__name__ in {"APITimeoutError", "APIConnectionError", "RateLimitError",
                                  "InternalServerError", "ServiceUnavailableError", "OverloadedError"}


def load_env():
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


class SpendCapExceeded(RuntimeError):
    pass


@dataclass
class Price:
    name: str
    input_per_m: float
    output_per_m: float


def price_for(model_id: str) -> Price:
    cfg = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())
    mid = model_id.lower()
    for m in cfg["models"]:
        if all(s in mid for s in m["match"]):
            return Price(m["name"], m["in"], m["out"])
    d = cfg["default"]
    return Price(d["name"], d["in"], d["out"])


def spent_so_far() -> float:
    if not SPEND_FILE.exists():
        return 0.0
    total = 0.0
    for line in SPEND_FILE.read_text().splitlines():
        try:
            total += json.loads(line)["cost_usd"]
        except Exception:
            pass
    return total


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    seconds: float


class ChatClient:
    """Base: subclasses implement `_call(messages, max_tokens) -> (text, in_tok, out_tok)`."""

    def __init__(self, model: str, max_tokens: int = 4000, tag: str = ""):
        self.model = model
        self.max_tokens = max_tokens
        self.price = price_for(model)
        self.tag = tag
        load_env()
        self.cap = float(os.environ.get("SPEND_CAP_USD", "1.0"))
        self.retries = 0
        self.empty_replies = 0
        self.cached_tokens = 0  # prompt tokens the router served from its cache
        self.list_cost = 0.0  # cost at list prices, without cache discounts (for comparison)

    def complete(self, messages: list[dict]) -> Completion:
        """One model reply. Rate-limit/server errors are retried with backoff. An empty reply
        (the router caps some models' output, e.g. 8,192 tokens for Haiku, and long hidden
        reasoning can use all of it) is re-requested up to EMPTY_RETRIES times; every attempt
        is billed and logged."""
        t = time.time()
        tin_all = tout_all = 0
        cost_all = 0.0
        for empty_try in range(EMPTY_RETRIES + 1):
            with _LOCK:
                already = spent_so_far()
            if already >= self.cap:
                raise SpendCapExceeded(f"spent ${already:.4f} >= cap ${self.cap:.2f}")
            for attempt in range(MAX_ATTEMPTS):
                try:
                    with _semaphore():
                        res = self._call(messages)
                    text, tin, tout = res[:3]
                    billed, cached = (res[3], res[4]) if len(res) > 3 else (None, 0)
                    break
                except Exception as exc:
                    if not _retryable(exc) or attempt == MAX_ATTEMPTS - 1:
                        raise
                    self.retries += 1
                    time.sleep(min(60.0, 2.0 ** attempt) * (0.5 + random.random()))
            list_cost = tin / 1e6 * self.price.input_per_m + tout / 1e6 * self.price.output_per_m
            # The router caches repeated prompt prefixes automatically and reports what it bills
            # (`usage.cost`); use that when present, else the list-price estimate.
            cost = float(billed) if billed is not None else list_cost
            self.cached_tokens += int(cached or 0)
            self.list_cost += list_cost
            rec = {"time": time.time(), "model": self.model, "tag": self.tag, "input_tokens": tin,
                   "output_tokens": tout, "cached_tokens": int(cached or 0), "cost_usd": cost,
                   "list_cost_usd": list_cost, "billed": billed is not None,
                   "seconds": time.time() - t, "empty": not text.strip()}
            if cost > 0:
                with _LOCK:
                    SPEND_FILE.parent.mkdir(parents=True, exist_ok=True)
                    with SPEND_FILE.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
            tin_all += tin
            tout_all += tout
            cost_all += cost
            if text.strip():
                break
            self.empty_replies += 1
        return Completion(text, tin_all, tout_all, cost_all, time.time() - t)

    def _call(self, messages):  # pragma: no cover - abstract
        raise NotImplementedError


class OpenAICompatClient(ChatClient):
    """Chat Completions API (what most multi-provider proxies expose)."""

    def __init__(self, model: str, **kw):
        super().__init__(model, **kw)
        from openai import OpenAI

        self.client = OpenAI(base_url=os.environ["COURSE_API_BASE_URL"], api_key=os.environ["COURSE_API_KEY"],
                             timeout=300, max_retries=0)

    def _call(self, messages):
        r = self.client.chat.completions.create(model=self.model, messages=messages, max_completion_tokens=self.max_tokens)
        u = r.usage
        text = r.choices[0].message.content or ""
        extra = getattr(u, "model_extra", None) or {}
        details = getattr(u, "prompt_tokens_details", None)
        cached = extra.get("cached_tokens") or (getattr(details, "cached_tokens", 0) if details else 0) or 0
        billed = extra.get("cost")
        return (text, int(getattr(u, "prompt_tokens", 0) or 0), int(getattr(u, "completion_tokens", 0) or 0),
                float(billed) if isinstance(billed, (int, float)) else None, int(cached))


class AnthropicCompatClient(ChatClient):
    """Anthropic Messages API, in case the proxy exposes that style."""

    def __init__(self, model: str, **kw):
        super().__init__(model, **kw)
        import anthropic

        self.client = anthropic.Anthropic(base_url=os.environ["COURSE_API_BASE_URL"],
                                          api_key=os.environ["COURSE_API_KEY"], max_retries=0, timeout=300)

    def _call(self, messages):
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        msgs = [m for m in messages if m["role"] != "system"]
        r = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=system,
                                        messages=msgs)
        if r.stop_reason == "refusal":
            raise RuntimeError("model refused")
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return text, r.usage.input_tokens, r.usage.output_tokens


class MockClient(ChatClient):
    """Deterministic stand-in for tests: `policy(messages) -> reply text`."""

    def __init__(self, policy, model: str = "mock", **kw):
        super().__init__(model, **kw)
        self.policy = policy
        self.calls = 0

    def _call(self, messages):
        self.calls += 1
        text = self.policy(messages)
        tin = sum(len(m["content"]) for m in messages) // 4
        return text, tin, len(text) // 4


def make_client(model: str, **kw) -> ChatClient:
    load_env()
    if model.startswith("mock"):
        raise ValueError("use MockClient directly for mock models")
    style = os.environ.get("COURSE_API_STYLE", "openai").lower()
    if not os.environ.get("COURSE_API_BASE_URL") or not os.environ.get("COURSE_API_KEY"):
        raise RuntimeError("COURSE_API_BASE_URL / COURSE_API_KEY not set (see .env.example)")
    return (AnthropicCompatClient if style == "anthropic" else OpenAICompatClient)(model, **kw)
