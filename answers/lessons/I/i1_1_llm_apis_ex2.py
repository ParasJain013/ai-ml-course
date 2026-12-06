# %% [markdown]
# # Answer key, I1.1 exercise 2: a combined rate limiter, retry logging, and stream retries before the first delta
# Run: uv run python answers/lessons/I/i1_1_llm_apis_ex2.py   (CPU, ~5 s; no network, no model)

# %%
from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
import respx
import tiktoken

SEED = 0
FAKE = "https://fake.provider.test"
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


def section(name: str) -> None:
    print(f"\n== {name} ==")


# --- the lab's client, trimmed (from labs/I/i1_1_llm_apis.py) -------------------------------------------------------
@dataclass
class Reply:
    text: str
    stop_reason: str
    input_tokens: int
    output_tokens: int


class APIError(Exception):
    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(f"{status} {kind}: {message}")
        self.status, self.kind = status, kind


class RetryableError(APIError):
    def __init__(self, status: int, kind: str, message: str, retry_after: float | None = None,
                 after_output: bool = False) -> None:
        super().__init__(status, kind, message)
        self.retry_after, self.after_output = retry_after, after_output


def make_http() -> httpx.Client:
    return httpx.Client(base_url=FAKE, headers={"x-api-key": "k", "anthropic-version": "2023-06-01"}, timeout=10.0)


def raise_for_api_error(r: httpx.Response) -> None:
    if r.status_code == 200:
        return
    try:
        err = r.json()["error"]
        kind, message = err["type"], err["message"]
    except (ValueError, KeyError, TypeError):
        kind, message = "unknown", r.text[:200]
    if r.status_code in RETRYABLE_STATUS:
        ra = r.headers.get("retry-after")
        raise RetryableError(r.status_code, kind, message, float(ra) if ra else None)
    raise APIError(r.status_code, kind, message)


def chat(http: httpx.Client, prompt: str, max_tokens: int = 50) -> Reply:
    try:
        r = http.post("/v1/messages", json={"model": "m", "max_tokens": max_tokens,
                                            "messages": [{"role": "user", "content": prompt}]})
    except (httpx.TimeoutException, httpx.TransportError) as e:
        raise RetryableError(0, type(e).__name__, str(e)) from e
    raise_for_api_error(r)
    d = r.json()
    return Reply(d["content"][0]["text"], d["stop_reason"], d["usage"]["input_tokens"], d["usage"]["output_tokens"])


def parse_sse(lines: Iterator[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    event, data = "message", []
    for line in lines:
        if line == "":
            if data:
                yield event, json.loads("\n".join(data))
            event, data = "message", []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data:
        yield event, json.loads("\n".join(data))


# --- (b) retries that log every failed attempt ------------------------------------------------------------------------
@dataclass
class AttemptLog:
    attempt: int
    status: int
    kind: str
    wait_s: float


def with_retries(call: Callable[[], Reply], max_attempts: int = 5, base: float = 0.5, cap: float = 8.0,
                 deadline_s: float = 60.0, rand: np.random.Generator | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 log: list[AttemptLog] | None = None) -> Reply:
    """The lab's retry loop, plus: one AttemptLog per failed attempt; never retry once output was shown."""
    rand = rand if rand is not None else np.random.default_rng()
    start, attempt = clock(), 0
    while True:
        try:
            return call()
        except RetryableError as e:
            attempt += 1
            if e.after_output or attempt >= max_attempts:
                if log is not None:
                    log.append(AttemptLog(attempt, e.status, e.kind, float("nan")))
                raise
            wait = float(rand.uniform(0, min(cap, base * 2 ** (attempt - 1))))
            if e.retry_after is not None:
                wait = max(wait, e.retry_after)
            if clock() - start + wait > deadline_s:
                raise
            if log is not None:
                log.append(AttemptLog(attempt, e.status, e.kind, wait))
            sleep(wait)


# --- (c) streaming that is retryable only before the first text delta ------------------------------------------------
def stream(http: httpx.Client, prompt: str, on_text: Callable[[str], None]) -> Reply:
    """Stream one answer. Failures before any text -> RetryableError; after text -> RetryableError(after_output)."""
    text, reason, n_in, n_out = "", "", 0, 0
    try:
        with http.stream("POST", "/v1/messages", json={"model": "m", "max_tokens": 50, "stream": True,
                                                       "messages": [{"role": "user", "content": prompt}]}) as r:
            if r.status_code != 200:
                r.read()
                raise_for_api_error(r)
            for event, data in parse_sse(r.iter_lines()):
                if event == "message_start":
                    n_in = data["message"]["usage"]["input_tokens"]
                elif event == "content_block_delta":
                    text += data["delta"]["text"]
                    on_text(data["delta"]["text"])
                elif event == "message_delta":
                    reason, n_out = data["delta"]["stop_reason"], data["usage"]["output_tokens"]
                elif event == "error":
                    raise RetryableError(200, data["error"]["type"], data["error"]["message"], after_output=bool(text))
    except (httpx.TimeoutException, httpx.TransportError) as e:
        raise RetryableError(0, type(e).__name__, str(e), after_output=bool(text)) from e
    return Reply(text, reason, n_in, n_out)


def sse(*events: tuple[str, dict[str, Any]]) -> bytes:
    """Build an SSE body from (event, data) pairs."""
    return "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events).encode()


START = ("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 9, "output_tokens": 1}}})
OVERLOADED = ("error", {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})


def delta(t: str) -> tuple[str, dict[str, Any]]:
    return "content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": t}}


END = ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}})


# --- (a) one limiter for requests and tokens per minute --------------------------------------------------------------
@dataclass
class TokenBucket:
    capacity: float
    rate: float
    clock: Callable[[], float]
    tokens: float = field(init=False)
    last: float = field(init=False)

    def __post_init__(self) -> None:
        self.tokens, self.last = self.capacity, self.clock()

    def reserve(self, cost: float) -> float:
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now
        self.tokens -= cost
        return max(0.0, -self.tokens / self.rate)


@dataclass
class RateLimiter:
    """Requests per minute and tokens per minute; a request waits for the slower of the two buckets."""

    rpm: float
    tpm: float
    clock: Callable[[], float]
    safety: float = 1.3  # local token estimates undercount (I1.1 lab: 337 reported vs 193 estimated)
    enc: Any = field(default_factory=lambda: tiktoken.get_encoding("o200k_base"))

    def __post_init__(self) -> None:
        self.req = TokenBucket(self.rpm, self.rpm / 60, self.clock)
        self.tok = TokenBucket(self.tpm, self.tpm / 60, self.clock)

    def estimate(self, prompt: str, max_tokens: int) -> int:
        return math.ceil(len(self.enc.encode(prompt)) * self.safety) + max_tokens

    def acquire(self, prompt: str, max_tokens: int) -> float:
        """Reserve one request and its token estimate; return the wait before sending."""
        return max(self.req.reserve(1), self.tok.reserve(self.estimate(prompt, max_tokens)))


# %%
section("(a) a combined rate limiter")
now = [0.0]
lim = RateLimiter(rpm=60, tpm=2_000, clock=lambda: now[0])
prompt = "Summarise this ticket: " + "the printer is on fire " * 20
print(f"estimate per request: {len(lim.enc.encode(prompt))} tiktoken tokens x 1.3 + 100 max_tokens = "
      f"{lim.estimate(prompt, 100)}")
waits = [round(lim.acquire(prompt, 100), 2) for _ in range(10)]
print(f"10 requests at t=0 (60 rpm, 2,000 tpm): waits {waits} s -> the TOKEN bucket binds")
assert waits[:8] == [0.0] * 8 and waits[8] == 4.8
now[0] = 120.0
lim2 = RateLimiter(rpm=3, tpm=1_000_000, clock=lambda: now[0])
waits = [round(lim2.acquire("hi", 10), 2) for _ in range(5)]
print(f"5 tiny requests at once (3 rpm, 1M tpm): waits {waits} s -> the REQUEST bucket binds")
assert waits == [0.0, 0.0, 0.0, 20.0, 40.0]
print("PASS combined limiter waits for the slower bucket")

# %%
section("(b) retry logging")
OK = {"content": [{"type": "text", "text": "fine"}], "stop_reason": "end_turn", "usage": {"input_tokens": 3, "output_tokens": 1}}


def err(status: int, kind: str) -> httpx.Response:
    return httpx.Response(status, json={"type": "error", "error": {"type": kind, "message": "x"}})


with respx.mock(base_url=FAKE) as mock:
    mock.post("/v1/messages").mock(side_effect=[err(529, "overloaded_error"), err(529, "overloaded_error"),
                                                httpx.Response(200, json=OK)])
    log: list[AttemptLog] = []
    sleeps: list[float] = []
    r = with_retries(lambda: chat(make_http(), "hi"), rand=np.random.default_rng(SEED), sleep=sleeps.append,
                     clock=lambda: sum(sleeps), log=log)
for entry in log:
    print(f"attempt {entry.attempt} failed: {entry.status} {entry.kind}, waited {entry.wait_s:.3f} s")
assert len(log) == 2 and r.text == "fine" and [e.status for e in log] == [529, 529]
print(f"PASS 529 -> 529 -> 200 logs two lines and returns {r.text!r}")

# %%
section("(c) streaming retries only before the first delta")
with respx.mock(base_url=FAKE) as mock:  # overloaded before any text, then a good stream
    mock.post("/v1/messages").mock(side_effect=[
        httpx.Response(200, content=sse(START, OVERLOADED), headers={"content-type": "text/event-stream"}),
        httpx.Response(200, content=sse(START, delta("Hel"), delta("lo"), END), headers={"content-type": "text/event-stream"}),
    ])
    shown: list[str] = []
    log, sleeps = [], []
    r = with_retries(lambda: stream(make_http(), "hi", shown.append), rand=np.random.default_rng(SEED),
                     sleep=sleeps.append, clock=lambda: sum(sleeps), log=log)
print(f"error before any text: retried {len(log)} time(s); user saw {shown}; final text {r.text!r}")
assert r.text == "Hello" and shown == ["Hel", "lo"] and len(log) == 1
print("PASS an error before the first delta is retried invisibly")

with respx.mock(base_url=FAKE) as mock:  # text, then overloaded mid-stream
    route = mock.post("/v1/messages").mock(side_effect=[
        httpx.Response(200, content=sse(START, delta("Hel"), OVERLOADED), headers={"content-type": "text/event-stream"}),
        httpx.Response(200, content=sse(START, delta("Hel"), delta("lo"), END), headers={"content-type": "text/event-stream"}),
    ])
    shown, log, sleeps = [], [], []
    try:
        with_retries(lambda: stream(make_http(), "hi", shown.append), rand=np.random.default_rng(SEED),
                     sleep=sleeps.append, clock=lambda: sum(sleeps), log=log)
        outcome = "returned"
    except RetryableError as e:
        outcome = f"raised {e.kind} after output"
print(f"error after text: {outcome}; HTTP calls {route.call_count}; user saw {shown}")
assert outcome.startswith("raised") and route.call_count == 1
print("PASS an error after the first delta is raised, not retried (the caller decides what to show)")
