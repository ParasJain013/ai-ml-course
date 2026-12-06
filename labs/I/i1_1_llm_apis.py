# %% [markdown]
# # I1.1 LLM APIs — lab
# Lesson: lessons/I/i1_1_llm_apis.md
# Run: uv run python labs/I/i1_1_llm_apis.py   (CPU, defaults: ~2 min; downloads SmolLM2-360M-Instruct,
#      ~720 MB, into the Hugging Face cache on first use)
# GPU: no
# Backend: LLM_BACKEND=local (default) starts a fake provider on 127.0.0.1 that speaks the Anthropic Messages
#          API wire format and answers with a small local model, so the lab runs with no key and no cost.
#          LLM_BACKEND=api sends the same requests to the real API (needs ANTHROPIC_API_KEY in .env; the default
#          run costs well under US$0.01 at small-model prices, VERIFY (as of 2026-12)).

# %%
from __future__ import annotations

import json
import os
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import anthropic
import httpx
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import respx
import tiktoken
import torch

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
sys.stdout.reconfigure(encoding="utf-8")

FloatArray = npt.NDArray[np.float64]
SEED = 0
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()


def repo_root() -> Path:
    """Find the course folder (works under `uv run` and in VS Code cells)."""
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run labs from inside the ai-ml-course folder.")


ROOT = repo_root()
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "i1_1"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "I" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


def load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from .env into os.environ (never overwrites a variable already set)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv(ROOT / ".env")

# %%
# GPU_SCALE: the local model is the only compute here; on a Colab/Kaggle T4 swap in the 1.7B instruct model.
GPU_SCALE = False
BACKEND = os.environ.get("LLM_BACKEND", "local")  # "local" or "api"
LOCAL_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct" if GPU_SCALE else "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISIONS = {"HuggingFaceTB/SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951"}
API_URL = "https://api.anthropic.com"  # passed explicitly, so a stray ANTHROPIC_BASE_URL is never used
API_MODEL = os.environ.get("LLM_MODEL", "claude-haiku-5-5")  # the provider's smallest model; VERIFY (as of 2026-12)
API_VERSION = "2023-06-01"  # the `anthropic-version` header; VERIFY (as of 2026-12)
# Illustrative prices in US$ per million tokens (input, output). VERIFY (as of 2026-12) on the pricing page.
PRICES = {"claude-haiku-5-5": (1.00, 5.00), "local": (0.0, 0.0)}
N_CALLS = 10  # measured streaming calls
MAX_TOKENS_SWEEP = [16, 32, 64, 128]
torch.set_num_threads(8)  # fixed, so CPU timings do not depend on the machine's core count
print(f"~ backend {BACKEND}, torch {torch.__version__}, httpx {httpx.__version__}, anthropic {anthropic.__version__}")

# %%
# Worked example by hand: backoff, a token bucket, cost and latency.
section("worked example by hand")
BASE, CAP = 0.5, 8.0
caps = [min(CAP, BASE * 2**k) for k in range(6)]
print(f"backoff caps for retries 1..6 (base {BASE} s, cap {CAP} s): {caps}")
print(f"full jitter waits uniform(0, cap): expected total over 4 retries = {sum(caps[:4]) / 2:.2f} s "
      f"(no jitter: {sum(caps[:4]):.2f} s)")
print("429 with retry-after: 3 on retry 1 -> wait max(jitter, 3) = 3.0 s")


def bucket_schedule(n: int, capacity: float, rate: float) -> list[float]:
    """Waits for n requests arriving together at t = 0, through a token bucket that may go negative."""
    tokens, waits = capacity, []
    for _ in range(n):
        tokens -= 1  # reserve one token; a negative balance is debt that refills at `rate` per second
        waits.append(max(0.0, -tokens / rate))
    return waits


print(f"token bucket, capacity 5, refill 2/s, 8 requests at t=0 -> waits {bucket_schedule(8, 5, 2)}")
p_in, p_out = PRICES["claude-haiku-5-5"]
n_in, n_out = 1_200, 300
cost = n_in * p_in / 1e6 + n_out * p_out / 1e6
print(f"cost of {n_in:,} input + {n_out} output tokens at ${p_in}/M and ${p_out}/M = "
      f"${n_in * p_in / 1e6:.4f} + ${n_out * p_out / 1e6:.4f} = ${cost:.4f}; x 10,000 requests/day = ${cost * 1e4:.2f}/day")
print(f"same request retried once after a 500 that billed nothing: ${cost:.4f}; after a timeout the server "
      f"may have finished and billed: up to ${2 * cost:.4f}")
ttft, tps = 0.4, 50
for n in [50, 300]:
    print(f"latency = TTFT {ttft} s + {n} output tokens / {tps} tok/s = {ttft + n / tps:.1f} s")

# %%
# The local model behind the fake provider: the F2.4 decoding loop with a KV cache, one token at a time.
section("the local model behind the fake provider")
tok = AutoTokenizer.from_pretrained(LOCAL_MODEL, revision=REVISIONS.get(LOCAL_MODEL))
model = AutoModelForCausalLM.from_pretrained(
    LOCAL_MODEL, revision=REVISIONS.get(LOCAL_MODEL), dtype=torch.float32
).to(DEVICE).eval()
EOS_ID = tok.convert_tokens_to_ids("<|im_end|>")
print(f"{LOCAL_MODEL}: {sum(p.numel() for p in model.parameters()):,} parameters, end-of-turn '<|im_end|>' = id {EOS_ID}")


def content_text(content: str | list[dict[str, Any]]) -> str:
    """Flatten a message's content (a string, or a list of text blocks) into one string."""
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content if block.get("type") == "text")


def prompt_ids(system: str | None, messages: list[dict[str, Any]]) -> list[int]:
    """Apply the model's chat template (F3.4) to a system prompt and messages -> token ids."""
    chat = ([{"role": "system", "content": system}] if system else []) + [
        {"role": m["role"], "content": content_text(m["content"])} for m in messages
    ]
    return tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]


@torch.no_grad()
def decode_stream(ids: list[int], max_tokens: int, temperature: float, stop: list[str],
                  gen: torch.Generator) -> Iterator[tuple[str, str | None]]:
    """Yield (text delta, None) per token, then ("", stop_reason). Greedy when temperature == 0."""
    x = torch.tensor([ids], device=DEVICE)  # (1, T)
    out = model(input_ids=x, use_cache=True)
    new: list[int] = []
    shown = ""
    for _ in range(max_tokens):
        logits = out.logits[0, -1].float()  # (V,)
        if temperature == 0:
            nxt = int(logits.argmax())
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            nxt = int(torch.multinomial(probs, 1, generator=gen))
        if nxt == EOS_ID:
            yield "", "end_turn"
            return
        new.append(nxt)
        text = tok.decode(new, skip_special_tokens=True)
        delta, shown = text[len(shown):], text
        yield delta, None
        if any(s and shown.endswith(s) for s in stop):
            yield "", "stop_sequence"
            return
        out = model(input_ids=torch.tensor([[nxt]], device=DEVICE), past_key_values=out.past_key_values, use_cache=True)
    yield "", "max_tokens"


# %%
# A fake provider: a real HTTP server on 127.0.0.1 that speaks the Messages API wire format (VERIFY (as of 2026-12)
# against the provider's API reference). It exists so the client below can be written and measured for free.
section("a fake provider that speaks the Messages API")


class FakeProvider(BaseHTTPRequestHandler):
    lock = threading.Lock()  # one request at a time on the CPU, like one GPU behind a queue
    counter = 0

    def log_message(self, *args: Any) -> None:  # keep the lab output clean
        pass

    def send_json(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def error(self, status: int, kind: str, message: str) -> None:
        self.send_json(status, {"type": "error", "error": {"type": kind, "message": message}})

    def sse(self, event: str, data: dict[str, Any]) -> None:
        self.wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())
        self.wfile.flush()

    def do_POST(self) -> None:  # noqa: N802 (the stdlib's name)
        if self.path != "/v1/messages":
            return self.error(404, "not_found_error", f"unknown path {self.path}")
        if not self.headers.get("x-api-key"):
            return self.error(401, "authentication_error", "missing x-api-key header")
        if not self.headers.get("anthropic-version"):
            return self.error(400, "invalid_request_error", "missing anthropic-version header")
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
            max_tokens, messages = int(req["max_tokens"]), list(req["messages"])
        except (ValueError, KeyError, TypeError) as e:
            return self.error(400, "invalid_request_error", f"bad request body: {e}")
        if max_tokens < 1 or not messages or messages[0]["role"] != "user":
            return self.error(400, "invalid_request_error", "max_tokens >= 1 and a first user message are required")
        with FakeProvider.lock:
            FakeProvider.counter += 1
            msg_id = f"msg_local_{FakeProvider.counter:06d}"
            ids = prompt_ids(req.get("system"), messages)
            gen = torch.Generator().manual_seed(SEED + FakeProvider.counter)  # sampling differs per call
            pieces = decode_stream(ids, max_tokens, float(req.get("temperature", 1.0)),
                                   list(req.get("stop_sequences", [])), gen)
            if not req.get("stream"):
                text, reason, n_out = "", None, 0
                for delta, reason in pieces:
                    text += delta
                    n_out += reason is None  # one yield per generated token
                return self.send_json(200, {
                    "id": msg_id, "type": "message", "role": "assistant", "model": req.get("model", "local"),
                    "content": [{"type": "text", "text": text}], "stop_reason": reason, "stop_sequence": None,
                    "usage": {"input_tokens": len(ids), "output_tokens": n_out + (reason == "end_turn")},
                })
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("cache-control", "no-cache")
            self.end_headers()
            self.sse("message_start", {"type": "message_start", "message": {
                "id": msg_id, "type": "message", "role": "assistant", "model": req.get("model", "local"),
                "content": [], "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": len(ids), "output_tokens": 1}}})
            self.sse("content_block_start", {"type": "content_block_start", "index": 0,
                                             "content_block": {"type": "text", "text": ""}})
            self.sse("ping", {"type": "ping"})
            n_out, reason = 0, None
            for delta, reason in pieces:
                n_out += reason is None
                if delta:  # a token that ends mid-character sends nothing until the character completes
                    self.sse("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                     "delta": {"type": "text_delta", "text": delta}})
            self.sse("content_block_stop", {"type": "content_block_stop", "index": 0})
            self.sse("message_delta", {"type": "message_delta",
                                       "delta": {"stop_reason": reason, "stop_sequence": None},
                                       "usage": {"output_tokens": n_out + (reason == "end_turn")}})
            self.sse("message_stop", {"type": "message_stop"})


if BACKEND == "api":
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("LLM_BACKEND=api needs ANTHROPIC_API_KEY (put it in .env at the repository root).")
    BASE_URL, API_KEY, MODEL = API_URL, os.environ["ANTHROPIC_API_KEY"], API_MODEL
else:
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeProvider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    BASE_URL, API_KEY, MODEL = f"http://127.0.0.1:{server.server_port}", "local-key", "local"
print(f"backend {BACKEND}: POST {'<provider>' if BACKEND == 'api' else 'http://127.0.0.1:<port>'}/v1/messages, model {MODEL}")

# %%
# The client from scratch: one POST, typed errors, a typed reply.
section("from scratch: chat() over raw HTTP")
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}  # 529 = overloaded (provider-specific; VERIFY)


@dataclass
class Reply:
    text: str
    stop_reason: str
    input_tokens: int
    output_tokens: int
    model: str
    ttft_s: float | None = None  # time to first token (streaming only)
    total_s: float = 0.0


class APIError(Exception):
    """A response the client must not retry (400, 401, 403, 404, 413...)."""

    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(f"{status} {kind}: {message}")
        self.status, self.kind = status, kind


class RetryableError(APIError):
    """A 429, a 5xx, a timeout or a garbled body: worth trying again, after a wait."""

    def __init__(self, status: int, kind: str, message: str, retry_after: float | None = None) -> None:
        super().__init__(status, kind, message)
        self.retry_after = retry_after


def make_http(base_url: str, api_key: str, timeout_s: float = 60.0) -> httpx.Client:
    """One pooled HTTP client with the provider's auth headers and a per-attempt timeout."""
    return httpx.Client(
        base_url=base_url,
        headers={"x-api-key": api_key, "anthropic-version": API_VERSION, "content-type": "application/json"},
        timeout=httpx.Timeout(timeout_s, connect=5.0),
    )


def raise_for_api_error(r: httpx.Response) -> None:
    """Turn a non-200 response into APIError or RetryableError (with retry-after, if the server sent one)."""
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


def request_body(messages: list[dict[str, Any]], system: str | None, max_tokens: int,
                 temperature: float | None, model: str, stream: bool = False) -> dict[str, Any]:
    """Build the JSON body; optional fields are left out rather than sent as null."""
    body: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": messages}
    if system:
        body["system"] = system
    if temperature is not None:
        body["temperature"] = temperature
    if stream:
        body["stream"] = True
    return body


def chat(http: httpx.Client, messages: list[dict[str, Any]], system: str | None = None, max_tokens: int = 256,
         temperature: float | None = None, model: str = MODEL) -> Reply:
    """One non-streaming call -> Reply. Network errors and garbled bodies raise RetryableError."""
    t0 = time.perf_counter()
    try:
        r = http.post("/v1/messages", json=request_body(messages, system, max_tokens, temperature, model))
    except (httpx.TimeoutException, httpx.TransportError) as e:
        raise RetryableError(0, type(e).__name__, str(e)) from e
    raise_for_api_error(r)
    try:
        data = r.json()
        text = "".join(b["text"] for b in data["content"] if b["type"] == "text")
        return Reply(text, data["stop_reason"], data["usage"]["input_tokens"], data["usage"]["output_tokens"],
                     data["model"], total_s=time.perf_counter() - t0)
    except (ValueError, KeyError, TypeError) as e:
        raise RetryableError(r.status_code, "malformed_response", f"{e!r}: {r.text[:80]!r}") from e


http = make_http(BASE_URL, API_KEY)
r1 = chat(http, [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
          system="You are a concise assistant.", max_tokens=20, temperature=0.0)
print(f"text {r1.text!r}")
print(f"stop_reason {r1.stop_reason}, usage: input {r1.input_tokens}, output {r1.output_tokens}")
r2 = chat(http, [{"role": "user", "content": "Count from 1 to 50, separated by commas."}], max_tokens=10,
          temperature=0.0)
print(f"max_tokens=10 -> stop_reason {r2.stop_reason}, output {r2.output_tokens} tokens, text {r2.text!r}")
try:
    chat(make_http(BASE_URL, ""), [{"role": "user", "content": "hi"}], max_tokens=5)
except APIError as e:
    print(f"no API key -> {type(e).__name__}: {e}")
try:
    chat(http, [{"role": "assistant", "content": "hi"}], max_tokens=5)
except APIError as e:
    print(f"first message from the assistant -> {type(e).__name__} {e.status} {e.kind}")
print("multi-turn: the API is stateless, so the client resends the whole conversation every time")
history = [{"role": "user", "content": "My name is Ada. Reply with OK."},
           {"role": "assistant", "content": "OK."},
           {"role": "user", "content": "What is my name? One word."}]
r3 = chat(http, history, max_tokens=10, temperature=0.0)
print(f"3 messages -> input {r3.input_tokens} tokens, text {r3.text!r}")

# %%
# Streaming: parse server-sent events line by line into text deltas.
section("from scratch: streaming with server-sent events")


def parse_sse(lines: Iterator[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Group SSE lines into (event, data) pairs: 'event:' and 'data:' lines, a blank line ends an event."""
    event, data = "message", []
    for line in lines:
        if line == "":
            if data:
                yield event, json.loads("\n".join(data))
            event, data = "message", []
        elif line.startswith(":"):
            continue  # a comment / keep-alive line
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data:
        yield event, json.loads("\n".join(data))


SAMPLE = """event: message_start
data: {"type": "message_start", "message": {"usage": {"input_tokens": 12, "output_tokens": 1}}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}}

: keep-alive comment
event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}}

event: message_delta
data: {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}}
"""
events = list(parse_sse(iter(SAMPLE.splitlines())))
print(f"parsed {len(events)} events from the sample: {[e for e, _ in events]}")
print(f"text = {''.join(d['delta']['text'] for e, d in events if e == 'content_block_delta')!r}")


def stream(http: httpx.Client, messages: list[dict[str, Any]], system: str | None = None, max_tokens: int = 256,
           temperature: float | None = None, model: str = MODEL,
           on_text: Callable[[str], None] | None = None) -> Reply:
    """One streaming call: call on_text(delta) as text arrives, return the full Reply with TTFT."""
    t0 = time.perf_counter()
    text, ttft, reason, n_in, n_out, model_name = "", None, "", 0, 0, model
    body = request_body(messages, system, max_tokens, temperature, model, stream=True)
    try:
        with http.stream("POST", "/v1/messages", json=body) as r:
            if r.status_code != 200:
                r.read()
                raise_for_api_error(r)
            for event, data in parse_sse(r.iter_lines()):
                if event == "message_start":
                    n_in, model_name = data["message"]["usage"]["input_tokens"], data["message"]["model"]
                elif event == "content_block_delta" and data["delta"]["type"] == "text_delta":
                    ttft = ttft if ttft is not None else time.perf_counter() - t0
                    text += data["delta"]["text"]
                    if on_text:
                        on_text(data["delta"]["text"])
                elif event == "message_delta":
                    reason, n_out = data["delta"]["stop_reason"], data["usage"]["output_tokens"]
                elif event == "error":  # an error after text has started: the caller has already shown it
                    raise RetryableError(200, data["error"]["type"], data["error"]["message"])
    except (httpx.TimeoutException, httpx.TransportError) as e:
        raise RetryableError(0, type(e).__name__, str(e)) from e
    return Reply(text, reason, n_in, n_out, model_name, ttft, time.perf_counter() - t0)


chunks: list[str] = []
rs = stream(http, [{"role": "user", "content": "Name three primary colours, comma-separated."}], max_tokens=24,
            temperature=0.0, on_text=chunks.append)
print(f"{len(chunks)} text deltas, first 6: {chunks[:6]}")
print(f"joined {rs.text!r}; stop_reason {rs.stop_reason}; usage {rs.input_tokens} in / {rs.output_tokens} out")
print(f"~ time to first token {rs.ttft_s:.2f} s, total {rs.total_s:.2f} s")

# %%
# Retries: exponential backoff with full jitter, retry-after, a cap on attempts and an overall deadline.
section("from scratch: retries with backoff and jitter")


class DeadlineExceeded(Exception):
    """The next wait would pass the caller's overall deadline."""


def with_retries(call: Callable[[], Reply], max_attempts: int = 5, base: float = 0.5, cap: float = 8.0,
                 deadline_s: float = 60.0, rand: np.random.Generator | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 log: list[str] | None = None) -> Reply:
    """Call `call` until it succeeds; retry only RetryableError, waiting uniform(0, min(cap, base * 2^k))."""
    rand = rand if rand is not None else np.random.default_rng()
    start, attempt = clock(), 0
    while True:
        try:
            return call()
        except RetryableError as e:
            attempt += 1
            if attempt >= max_attempts:
                raise
            wait = float(rand.uniform(0, min(cap, base * 2 ** (attempt - 1))))
            if e.retry_after is not None:
                wait = max(wait, e.retry_after)  # the server knows when capacity frees up
            if clock() - start + wait > deadline_s:
                raise DeadlineExceeded(f"giving up after {attempt} attempts: next wait {wait:.2f} s") from e
            if log is not None:
                log.append(f"attempt {attempt} failed ({e.status} {e.kind}); waiting {wait:.2f} s")
            sleep(wait)


# Tests with respx: fake each failure at the HTTP layer, so no test spends money or waits for real.
FAKE = "https://fake.provider.test"
OK_BODY = {"id": "msg_1", "type": "message", "role": "assistant", "model": "m",
           "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn", "stop_sequence": None,
           "usage": {"input_tokens": 5, "output_tokens": 2}}


def run_retry_case(responses: list[Any], max_attempts: int = 5, deadline_s: float = 60.0
                   ) -> tuple[str, list[float], int]:
    """Serve `responses` in order from a mocked endpoint; return (outcome, sleeps, number of HTTP calls)."""
    sleeps: list[float] = []
    with respx.mock(base_url=FAKE, assert_all_called=False) as mock:
        route = mock.post("/v1/messages").mock(side_effect=responses)
        client = make_http(FAKE, "test-key")
        try:
            r = with_retries(lambda: chat(client, [{"role": "user", "content": "hi"}], max_tokens=5),
                             max_attempts=max_attempts, deadline_s=deadline_s, rand=np.random.default_rng(SEED),
                             sleep=sleeps.append, clock=lambda: sum(sleeps))
            outcome = f"ok {r.text!r}"
        except (APIError, DeadlineExceeded) as e:
            outcome = f"raised {type(e).__name__}"
        return outcome, sleeps, route.call_count


def err(status: int, kind: str, headers: dict[str, str] | None = None) -> httpx.Response:
    """A provider-style error response."""
    return httpx.Response(status, json={"type": "error", "error": {"type": kind, "message": "x"}}, headers=headers)


CASES = [
    ("429 with retry-after: 2, then 200", [err(429, "rate_limit_error", {"retry-after": "2"}), httpx.Response(200, json=OK_BODY)],
     "ok 'hi'", 2),
    ("500, 500, then 200", [err(500, "api_error"), err(500, "api_error"), httpx.Response(200, json=OK_BODY)], "ok 'hi'", 3),
    ("read timeout, then 200", [httpx.ReadTimeout("timed out"), httpx.Response(200, json=OK_BODY)], "ok 'hi'", 2),
    ("200 with a malformed body, then 200", [httpx.Response(200, text="{\"content\": [tru"), httpx.Response(200, json=OK_BODY)],
     "ok 'hi'", 2),
    ("400 invalid request: never retried", [err(400, "invalid_request_error"), httpx.Response(200, json=OK_BODY)],
     "raised APIError", 1),
    ("401 bad key: never retried", [err(401, "authentication_error")], "raised APIError", 1),
    ("529 overloaded five times: give up", [err(529, "overloaded_error")] * 6, "raised RetryableError", 5),
]
for name, responses, want_outcome, want_calls in CASES:
    outcome, sleeps, calls = run_retry_case(responses)
    assert outcome == want_outcome and calls == want_calls, (name, outcome, calls)
    print(f"PASS {name:40s} -> {outcome:22s} HTTP calls {calls}, waits {[round(s, 2) for s in sleeps]}")
outcome, sleeps, calls = run_retry_case([err(429, "rate_limit_error", {"retry-after": "30"})] * 3, deadline_s=20)
assert outcome == "raised DeadlineExceeded" and calls == 1
print(f"PASS {'429 retry-after 30 with a 20 s deadline':40s} -> {outcome:22s} HTTP calls {calls}, waits {sleeps}")
log: list[str] = []
outcome, sleeps, calls = run_retry_case([err(503, "api_error")] * 4 + [httpx.Response(200, json=OK_BODY)])
print(f"waits for 4 retries with full jitter: {[round(s, 3) for s in sleeps]} (caps {caps[:4]}), "
      f"total {sum(sleeps):.2f} s")

# %%
# Client-side rate limiting: a token bucket on requests per minute and one on tokens per minute.
section("from scratch: a token-bucket rate limiter")


@dataclass
class TokenBucket:
    """Holds up to `capacity` units and refills `rate` units per second; a negative balance is queued debt."""

    capacity: float
    rate: float
    clock: Callable[[], float] = time.monotonic
    tokens: float = field(init=False)
    last: float = field(init=False)

    def __post_init__(self) -> None:
        self.tokens, self.last = self.capacity, self.clock()

    def reserve(self, cost: float) -> float:
        """Take `cost` units now and return how long the caller must wait before using them."""
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now
        self.tokens -= cost
        return max(0.0, -self.tokens / self.rate)


t_now = [0.0]
req_bucket = TokenBucket(capacity=5, rate=2, clock=lambda: t_now[0])
print(f"requests bucket (capacity 5, 2/s), 8 requests at t=0: waits {[req_bucket.reserve(1) for _ in range(8)]}")
t_now[0] = 10.0
print(f"after 10 s idle the bucket is full again: next wait {req_bucket.reserve(1)}")
# A tokens-per-minute bucket: 10,000 tokens/min. A request reserves its estimated input + max_tokens.
tpm = TokenBucket(capacity=10_000, rate=10_000 / 60, clock=lambda: 0.0)
waits = [tpm.reserve(2_000 + 500) for _ in range(6)]
print(f"tokens bucket (10,000/min), 6 requests of ~2,000 input + 500 max output: waits {[round(w, 1) for w in waits]} s")

# %%
# The official SDK against the same server: it must report the same usage for the same request.
section("with the official SDK: same request, same usage")
sdk = anthropic.Anthropic(api_key=API_KEY, base_url=BASE_URL, max_retries=0, timeout=60.0)
question = [{"role": "user", "content": "What is the capital of France? Answer in one word."}]
# The pinned SDK's messages.create() has no `temperature` argument (VERIFY (as of 2026-12) whether your model still
# accepts one); extra_body adds raw JSON fields to the request, so both clients send the identical body.
msg = sdk.messages.create(model=MODEL, max_tokens=20, system="You are a concise assistant.", messages=question,
                          extra_body={"temperature": 0.0})
mine = chat(http, question, system="You are a concise assistant.", max_tokens=20, temperature=0.0)
print(f"SDK : text {msg.content[0].text!r}, stop_reason {msg.stop_reason}, usage in {msg.usage.input_tokens} out {msg.usage.output_tokens}")
print(f"ours: text {mine.text!r}, stop_reason {mine.stop_reason}, usage in {mine.input_tokens} out {mine.output_tokens}")
assert (msg.usage.input_tokens, msg.usage.output_tokens) == (mine.input_tokens, mine.output_tokens)
print("matches the anthropic SDK: OK")
with sdk.messages.stream(model=MODEL, max_tokens=24, messages=[{"role": "user", "content": "Name three primary colours, comma-separated."}],
                         extra_body={"temperature": 0.0}) as s:
    sdk_text = "".join(s.text_stream)
    final = s.get_final_message()
print(f"SDK stream: {sdk_text!r}, usage {final.usage.input_tokens} in / {final.usage.output_tokens} out "
      f"(ours: {rs.input_tokens} / {rs.output_tokens}); same text: {sdk_text == rs.text}")
print(f"SDK defaults: max_retries {anthropic.DEFAULT_MAX_RETRIES}, timeout {anthropic.DEFAULT_TIMEOUT.read:.0f} s read "
      f"(VERIFY (as of 2026-12))")

# %%
# Measure 10 streaming calls: time to first token, total latency, tokens per second, and a tiktoken estimate.
section("measuring 10 calls: latency and token counts")
enc = tiktoken.get_encoding("o200k_base")
SYSTEM = "You are a helpful assistant. Answer in two short sentences."
QUESTIONS = [
    "What does HTTP status 429 mean?", "Why do databases use indexes?", "What is a Docker image?",
    "Explain what a foreign key is.", "What does idempotent mean for an API?", "What is a race condition?",
    "Why is UTF-8 popular?", "What is the difference between a process and a thread?",
    "What does TLS protect against?", "What is exponential backoff?",
]
rows = []
for q in QUESTIONS[:N_CALLS]:
    r = stream(http, [{"role": "user", "content": q}], system=SYSTEM, max_tokens=48, temperature=0.0)
    est = len(enc.encode(SYSTEM)) + len(enc.encode(q))
    tps = (r.output_tokens - 1) / (r.total_s - r.ttft_s) if r.output_tokens > 1 and r.ttft_s else float("nan")
    rows.append((r.input_tokens, est, r.output_tokens, r.ttft_s, r.total_s, tps, r.stop_reason))
    print(f"in {r.input_tokens:3d} (tiktoken estimate {est:3d})  out {r.output_tokens:3d}  {r.stop_reason:10s} | {q}")
arr = np.array([row[:6] for row in rows], dtype=float)
print(f"input tokens: reported {int(arr[:, 0].sum())}, tiktoken estimate of the text alone {int(arr[:, 1].sum())} "
      f"(ratio {arr[:, 0].sum() / arr[:, 1].sum():.2f}); the difference is the chat template and a different tokenizer")
p_in, p_out = PRICES["claude-haiku-5-5"]  # the local server is free; price its token counts as if it were not
tot_cost = arr[:, 0].sum() * p_in / 1e6 + arr[:, 2].sum() * p_out / 1e6
print(f"these {N_CALLS} calls' tokens ({int(arr[:, 0].sum())} in, {int(arr[:, 2].sum())} out) at the illustrative "
      f"small-model price: ${tot_cost:.5f}")
print(f"~ TTFT median {np.median(arr[:, 3]):.2f} s, total median {np.median(arr[:, 4]):.2f} s, "
      f"output {np.nanmedian(arr[:, 5]):.1f} tokens/s")

# %%
# Latency grows with the answer you ask for: sweep max_tokens on a prompt that never finishes early.
section("latency against max_tokens")
LONG = [{"role": "user", "content": "Write a long story about a lighthouse keeper. Do not stop."}]
stream(http, LONG, max_tokens=8, temperature=0.0)  # warm-up: the first calls after start-up are slower
sweep = []
for mt in MAX_TOKENS_SWEEP:
    reps = [stream(http, LONG, max_tokens=mt, temperature=0.0) for _ in range(2)]  # median of 2 (here: the mean)
    r = reps[0]
    sweep.append((mt, r.output_tokens, float(np.median([x.ttft_s for x in reps])),
                  float(np.median([x.total_s for x in reps]))))
    print(f"max_tokens {mt:3d}: output {r.output_tokens:3d} tokens, stop_reason {r.stop_reason}")
    print(f"~   TTFT {sweep[-1][2]:.2f} s, total {sweep[-1][3]:.2f} s")
sw = np.array(sweep, dtype=float)
slope, intercept = np.polyfit(sw[:, 1], sw[:, 3], 1)
print(f"~ fit: total = {intercept:.2f} s + {slope * 1000:.0f} ms x output tokens; TTFT stays {sw[:, 2].min():.2f}-{sw[:, 2].max():.2f} s")

# %%
# Temperature 0 is not a determinism guarantee: the same prompt in a different batch gets different arithmetic.
section("temperature 0 and determinism")
same = {chat(http, question, max_tokens=20, temperature=0.0).text for _ in range(5)}
print(f"5 identical calls at temperature 0 on this server: {len(same)} distinct output(s)")
PROMPTS = ["The capital of France is", "def fibonacci(n):", "My favourite season is autumn because",
           "To make a cup of tea, first"]
tok.padding_side = "left"
with torch.no_grad():
    batch = tok(PROMPTS, return_tensors="pt", padding=True).to(DEVICE)
    batched = model(**batch).logits[:, -1].float()  # (4, V)
    max_diff, min_gap = 0.0, float("inf")
    for i, p in enumerate(PROMPTS):
        alone = model(**tok([p], return_tensors="pt").to(DEVICE)).logits[0, -1].float()  # (V,)
        max_diff = max(max_diff, float((alone - batched[i]).abs().max()))
        top2 = torch.topk(alone, 2).values
        min_gap = min(min_gap, float(top2[0] - top2[1]))
    print(f"last-position logits, each prompt alone vs in a left-padded batch of 4: max |difference| = {max_diff:.2e}")
    print(f"smallest top-1 minus top-2 logit gap among these prompts: {min_gap:.3f}")
    g_alone = [model.generate(**tok([p], return_tensors="pt").to(DEVICE), max_new_tokens=32, do_sample=False,
                              pad_token_id=tok.pad_token_id)[0, -32:].tolist() for p in PROMPTS]
    g_batch = model.generate(**batch, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)[:, -32:].tolist()
    same_n = sum(a == b for a, b in zip(g_alone, g_batch))
    print(f"greedy 32-token continuations identical alone vs batched: {same_n}/{len(PROMPTS)}")
if BACKEND == "api":
    outs = {chat(http, [{"role": "user", "content": "Write one sentence about the sea."}], max_tokens=40,
                 temperature=0.0).text for _ in range(5)}
    print(f"~ real API, 5 calls at temperature 0: {len(outs)} distinct outputs")

# %%
# Key plot: latency against output length, and what full jitter does to retry waits.
section("key plot")
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=120)
ax = axes[0]
ax.plot(sw[:, 1], sw[:, 3], "o-", label="total latency")
ax.plot(sw[:, 1], sw[:, 2], "s--", label="time to first token")
ax.set_xlabel("output tokens")
ax.set_ylabel("seconds")
ax.set_ylim(bottom=0)
ax.set_title("Total latency grows with output length; TTFT does not")
ax.legend(loc="upper left")
ax = axes[1]
ks = np.arange(1, 7)
ax.step(ks, [min(CAP, BASE * 2 ** (k - 1)) for k in ks], where="mid", color="black", label="cap = min(8, 0.5 x 2^(k-1))")
demo = np.random.default_rng(SEED)
for j, marker in enumerate(["o", "^", "x"]):
    ax.plot(ks, [demo.uniform(0, min(CAP, BASE * 2 ** (k - 1))) for k in ks], marker, linestyle="none",
            label=f"client {j + 1}: uniform(0, cap)")
ax.set_xlabel("retry number k")
ax.set_ylabel("wait before retry (s)")
ax.set_ylim(bottom=0)
ax.set_title("Full jitter spreads clients' retries apart")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(IMG / "i1_1_latency_backoff.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print("saved lessons/I/img/i1_1_latency_backoff.png")

# %%
# Try this (not graded):
# - Point the client at the real API: LLM_BACKEND=api uv run python labs/I/i1_1_llm_apis.py
# - Set the per-attempt timeout to 0.5 s and watch the long-story request become a RetryableError that, retried,
#   pays for the same tokens again.
# - Stream a long answer and print each delta as it arrives (on_text=lambda s: print(s, end="", flush=True)).

# %%
section("done")
if BACKEND != "api":
    server.shutdown()
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
