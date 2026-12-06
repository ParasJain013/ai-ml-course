# %% [markdown]
# # I1.3 Structured output — lab
# Lesson: lessons/I/i1_3_structured_output.md
# Run: uv run python labs/I/i1_3_structured_output.py   (CPU, defaults: ~4 min; SmolLM2-360M-Instruct, ~720 MB,
#      downloads into the Hugging Face cache on first use)
# GPU: no
# Backend: LLM_BACKEND=local (default), api (ANTHROPIC_API_KEY in .env; uses the provider's JSON-schema mode for
#          approach 3), or replay (re-read the responses an earlier run recorded).

# %%
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import httpx
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pydantic
import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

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
OUT = ROOT / "outputs" / "i1_3"  # scratch figures, gitignored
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
# GPU_SCALE: all 50 documents with the 1.7B instruct model on a free T4.
GPU_SCALE = False
BACKEND = os.environ.get("LLM_BACKEND", "local")  # local | api | replay
N_DOCS = 50 if GPU_SCALE or BACKEND == "api" else 8  # the generator always makes 50; the CPU run uses the first 8
MAX_REPAIRS = 2 if GPU_SCALE or BACKEND == "api" else 1  # the syllabus allows two; one keeps the CPU run under 5 min
LOCAL_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct" if GPU_SCALE else "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISIONS = {"HuggingFaceTB/SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951"}
API_MODEL = os.environ.get("LLM_MODEL", "claude-haiku-5-5")  # VERIFY (as of 2026-12)
torch.set_num_threads(8)
print(f"~ backend {BACKEND}, pydantic {pydantic.__version__}, torch {torch.__version__}")

# %%
# The target: a Pydantic model with types and a cross-field validator (the total must equal the line items).
section("the target schema")


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = Field(min_length=1)
    quantity: int = Field(ge=1)
    unit_price: float = Field(ge=0)


class Invoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vendor: str = Field(min_length=1)
    invoice_date: date
    currency: Literal["USD", "EUR", "GBP", "INR"]
    line_items: list[LineItem] = Field(min_length=1)
    total: float = Field(ge=0)

    @model_validator(mode="after")
    def total_matches_items(self) -> Invoice:
        items = sum(li.quantity * li.unit_price for li in self.line_items)
        if abs(items - self.total) > 0.01:
            raise ValueError(f"total {self.total} does not equal the sum of the line items {items:.2f}")
        return self


SCHEMA = Invoice.model_json_schema()
print(f"JSON schema: {len(json.dumps(SCHEMA))} characters; top-level required {SCHEMA['required']}")
print(f"currency enum {SCHEMA['properties']['currency']['enum']}; invoice_date format "
      f"{SCHEMA['properties']['invoice_date']['format']}; line item fields {list(SCHEMA['$defs']['LineItem']['properties'])}")
print("not in the JSON schema: the rule 'total == sum of quantity x unit_price' (only the Python validator knows it)")

# %%
# Data: 50 synthetic invoices and emails with a known right answer; a third of them deliberately messy.
section("data: synthetic invoices and emails")
VENDORS = ["Northwind Supplies", "Acme Paper Co.", "Blue Harbor Logistics", "Kestrel Software Ltd",
           "Patel & Sons Hardware", "Orchid Print Studio", "Granite Cloud Hosting", "Maple Office Furniture"]
ITEMS = [("printer paper (box)", 18, 40), ("toner cartridge", 45, 90), ("desk chair", 120, 260),
         ("cloud hosting (month)", 30, 300), ("support hours", 60, 150), ("shipping", 5, 25),
         ("USB-C cable", 6, 15), ("software licence", 50, 400)]
SYMBOL = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹"}
WORD = {"USD": "dollars", "EUR": "euros", "GBP": "pounds", "INR": "rupees"}
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
       "seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> str:
    """Write 0 <= n < 10,000 in English words."""
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("-" + ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return ONES[n // 100] + " hundred" + (" and " + number_words(n % 100) if n % 100 else "")
    return number_words(n // 1000) + " thousand" + (" " + number_words(n % 1000) if n % 1000 else "")


def make_doc(i: int, g: np.random.Generator) -> tuple[str, dict[str, Any], str]:
    """One document -> (text, the right answer as a dict, the kind of mess in it)."""
    vendor, cur = VENDORS[g.integers(len(VENDORS))], ["USD", "EUR", "GBP", "INR"][g.integers(4)]
    day = date(2026, 1, 5) + timedelta(days=int(g.integers(0, 300)))
    mess = ["clean", "clean", "date_in_words", "two_dates", "total_in_words", "code_not_symbol"][i % 6]
    picks = g.choice(len(ITEMS), size=int(g.integers(1, 3)), replace=False)
    items = []
    for j in picks:
        name, lo, hi = ITEMS[j]
        price = float(g.integers(lo, hi)) if mess == "total_in_words" else round(float(g.uniform(lo, hi)), 2)
        items.append({"description": name, "quantity": int(g.integers(1, 5)), "unit_price": price})
    total = round(sum(it["quantity"] * it["unit_price"] for it in items), 2)
    truth = {"vendor": vendor, "invoice_date": day.isoformat(), "currency": cur, "line_items": items, "total": total}

    def money(x: float) -> str:
        return f"{x:,.2f} {cur}" if mess == "code_not_symbol" else f"{SYMBOL[cur]}{x:,.2f}"

    date_text = f"{day:%B} {day.day}, {day.year}" if mess == "date_in_words" else day.isoformat()
    lines = [f"{it['quantity']} x {it['description']} at {money(it['unit_price'])} each" for it in items]
    total_text = f"{number_words(int(total))} {WORD[cur]}" if mess == "total_in_words" else money(total)
    if i % 2 == 0:  # a formal invoice
        text = f"INVOICE\nFrom: {vendor}\nInvoice date: {date_text}\n"
        if mess == "two_dates":
            text += f"Due date: {(day + timedelta(days=30)).isoformat()}\n"
        text += "\n".join(lines) + f"\nTotal due: {total_text}"
    else:  # a chatty email
        due = f" Payment is due by {(day + timedelta(days=30)).isoformat()}." if mess == "two_dates" else ""
        text = (f"Hi there, this is {vendor}. On {date_text} we delivered " + "; ".join(lines) +
                f". That makes {total_text} in total.{due} Thanks!")
    return text, truth, mess


DOCS = [make_doc(i, rng) for i in range(50)]
EXAMPLE_DOC, EXAMPLE_TRUTH, _ = make_doc(1001, np.random.default_rng(SEED + 1))  # the one-shot example
docs = DOCS[:N_DOCS]
print(f"generated {len(DOCS)} documents, this run uses {len(docs)}; kinds: "
      f"{dict(zip(*np.unique([m for _, _, m in docs], return_counts=True)))}")
for text, truth, mess in docs[:2] + [d for d in docs if d[2] == "total_in_words"][:1]:
    print(f"--- {mess} ---\n{text}\n-> {json.dumps(truth)}")
for truth in [t for _, t, _ in DOCS]:
    Invoice.model_validate(truth)
print("all 50 right answers pass the Invoice model: OK")

# %%
# Worked example by hand: constrained decoding on a toy vocabulary of six tokens.
section("worked example by hand: masking logits")
toy_vocab = ["ex", "top", "Sure", "change_rate", "_up_failed", '"']
toy_logits = np.array([1.0, 0.5, 2.0, 0.2, -0.3, 0.1])
options = ["exchange_rate", "top_up_failed"]


def softmax(z: FloatArray) -> FloatArray:
    """Softmax of a 1-D array of logits, ignoring -inf entries. z (V,) -> (V,)."""
    e = np.exp(z - z[np.isfinite(z)].max())
    return e / e.sum()


print(f"unconstrained: p = {np.round(softmax(toy_logits), 3).tolist()} -> greedy picks {toy_vocab[int(toy_logits.argmax())]!r}")
emitted = ""
for step in (1, 2):
    allowed = np.array([any(o.startswith(emitted + t) for o in options) for t in toy_vocab])
    masked = np.where(allowed, toy_logits, -np.inf)
    pick = int(masked.argmax())
    print(f"step {step}: emitted so far {emitted!r}; allowed {[t for t, a in zip(toy_vocab, allowed) if a]}; "
          f"masked p = {np.round(softmax(masked), 3).tolist()} -> {toy_vocab[pick]!r}")
    emitted += toy_vocab[pick]
print(f'result {{"label": "{emitted}"}} is valid by construction; whether it is RIGHT is still the model\'s job')

# %%
# The LLM backend (copied into every I1 lab; I1.1 builds the HTTP client it condenses).


@dataclass
class Reply:
    content: list[dict[str, Any]]  # blocks: {"type": "text", "text": ...} or {"type": "tool_use", ...}
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0  # input tokens served from the prompt-prefix cache

    @property
    def text(self) -> str:
        return "".join(b["text"] for b in self.content if b["type"] == "text")


class LocalBackend:
    """A small instruct model in-process, with automatic prompt-prefix caching (a provider's prompt cache)."""

    def __init__(self, name: str) -> None:
        self.tok = AutoTokenizer.from_pretrained(name, revision=REVISIONS.get(name))
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=REVISIONS.get(name),
                                                          dtype=torch.float32).to(DEVICE).eval()
        self.eos = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.cache: list[tuple[list[int], Any]] = []  # (prompt ids, KV cache after the prompt), newest last
        self.calls = 0

    @torch.no_grad()
    def prefill(self, system: str | None, messages: list[dict[str, Any]]) -> tuple[Any, list[int], int]:
        """Run the prompt through the model, reusing the longest cached prefix -> (model output, ids, cached)."""
        chat = ([{"role": "system", "content": system}] if system else []) + [
            {"role": m["role"], "content": m["content"]} for m in messages]
        full = self.tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=True,
                                            return_dict=True)["input_ids"]
        best, past = 0, None
        for ids, kv in self.cache:
            n = min(len(ids), len(full) - 1)
            same = np.flatnonzero(np.array(ids[:n]) != np.array(full[:n]))
            lcp = int(same[0]) if len(same) else n
            if lcp > best:
                best, past = lcp, kv
        if best >= 32:
            past = copy.deepcopy(past)
            extra = past.get_seq_length() - best
            if extra > 0:
                past.crop(-extra)  # transformers 5: a negative count removes that many trailing tokens
        else:
            best, past = 0, None
        out = self.model(input_ids=torch.tensor([full[best:]], device=DEVICE), past_key_values=past, use_cache=True)
        self.cache.append((full, copy.deepcopy(out.past_key_values)))
        self.cache = self.cache[-4:]
        self.calls += 1
        return out, full, best

    @torch.no_grad()
    def __call__(self, system: str | None, messages: list[dict[str, Any]], max_tokens: int,
                 temperature: float, stop: list[str]) -> Reply:
        out, full, hit = self.prefill(system, messages)
        gen = torch.Generator().manual_seed(SEED + self.calls)
        new: list[int] = []
        reason = "max_tokens"
        for _ in range(max_tokens):
            logits = out.logits[0, -1].float()  # (V,)
            if temperature == 0:
                nxt = int(logits.argmax())
            else:
                nxt = int(torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=gen))
            if nxt == self.eos:
                reason = "end_turn"
                break
            new.append(nxt)
            if stop and any(self.tok.decode(new).endswith(s) for s in stop):
                reason = "stop_sequence"
                break
            out = self.model(input_ids=torch.tensor([[nxt]], device=DEVICE), past_key_values=out.past_key_values,
                             use_cache=True)
        text = self.tok.decode(new, skip_special_tokens=True)
        return Reply([{"type": "text", "text": text}], reason, len(full), len(new) + (reason == "end_turn"), hit)


class APIBackend:
    """The provider's Messages API over raw HTTP (I1.1), with retries on 429, 5xx and timeouts."""

    def __init__(self, model: str) -> None:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise SystemExit("LLM_BACKEND=api needs ANTHROPIC_API_KEY (put it in .env at the repository root).")
        self.model = model
        self.http = httpx.Client(base_url="https://api.anthropic.com", timeout=httpx.Timeout(60.0, connect=5.0),
                                 headers={"x-api-key": key, "anthropic-version": "2023-06-01"})

    def __call__(self, system: str | None, messages: list[dict[str, Any]], max_tokens: int,
                 temperature: float, stop: list[str], extra: dict[str, Any] | None = None) -> Reply:
        body: dict[str, Any] = {"model": self.model, "max_tokens": max_tokens, "messages": messages,
                                "temperature": temperature, **(extra or {})}
        if system:
            body["system"] = system
        if stop:
            body["stop_sequences"] = stop
        for attempt in range(5):
            try:
                r = self.http.post("/v1/messages", json=body)
            except httpx.TransportError:
                r = None
            if r is not None and r.status_code == 200:
                d = r.json()
                return Reply(d["content"], d["stop_reason"], d["usage"]["input_tokens"],
                             d["usage"]["output_tokens"], d["usage"].get("cache_read_input_tokens") or 0)
            if r is not None and r.status_code not in {408, 409, 429, 500, 502, 503, 504, 529}:
                raise RuntimeError(f"API error {r.status_code}: {r.text[:300]}")
            ra = r.headers.get("retry-after") if r is not None else None
            time.sleep(max(float(ra) if ra else 0.0, float(rng.uniform(0, min(8.0, 0.5 * 2**attempt)))))
        raise RuntimeError("API still failing after 5 attempts")


@dataclass
class Cassette:
    """Every request -> response, keyed by a hash of the request; `replay` reads it back instead of calling."""

    path: Path
    records: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.records[rec["key"]] = rec["reply"]

    @staticmethod
    def key(request: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:24]

    def put(self, key: str, reply: Reply) -> None:
        self.records[key] = reply.__dict__
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "reply": reply.__dict__}) + "\n")


SOURCE = "api" if BACKEND == "api" else "local"
CASSETTE = Cassette(DATA / "llm_cassettes" / f"i1_3_{os.environ.get('LLM_REPLAY_SOURCE', SOURCE)}.jsonl")
CASSETTE.path.parent.mkdir(parents=True, exist_ok=True)
backend = APIBackend(API_MODEL) if BACKEND == "api" else LocalBackend(LOCAL_MODEL) if BACKEND == "local" else None
USAGE: dict[str, dict[str, int]] = {}


def llm(system: str | None, messages: list[dict[str, Any]], max_tokens: int = 64, temperature: float = 0.0,
        stop: list[str] | None = None, mode: str = "plain", tag: str = "") -> Reply:
    """Call the configured backend (or the cassette) and count tokens under `tag`. mode: plain | schema."""
    request = {"model": API_MODEL if SOURCE == "api" else LOCAL_MODEL, "system": system, "messages": messages,
               "max_tokens": max_tokens, "temperature": temperature, "stop": stop or [], "mode": mode}
    k = Cassette.key(request)
    if BACKEND == "replay":
        if k not in CASSETTE.records:
            raise SystemExit(f"replay: no recorded response for request {k}; run once with LLM_BACKEND=local first")
        reply = Reply(**CASSETTE.records[k])
    elif mode == "schema" and BACKEND == "api":  # the provider's native JSON-schema mode; VERIFY (as of 2026-12)
        reply = backend(system, messages, max_tokens, temperature, stop or [],
                        extra={"output_config": {"format": {"type": "json_schema", "schema": provider_schema()}}})
        CASSETTE.put(k, reply)
    elif mode == "schema":
        reply = constrained_invoice(system, messages, max_tokens)
        CASSETTE.put(k, reply)
    else:
        reply = backend(system, messages, max_tokens, temperature, stop or [])
        CASSETTE.put(k, reply)
    u = USAGE.setdefault(tag, {"calls": 0, "input": 0, "output": 0})
    u["calls"] += 1
    u["input"] += reply.input_tokens
    u["output"] += reply.output_tokens
    return reply


print(f"backend {BACKEND}; cassette data/llm_cassettes/{CASSETTE.path.name} holds {len(CASSETTE.records)} recorded responses")

# %%
# The prompt: instructions, the fields, and one worked example as an earlier turn (the I1.2 lesson).
SYSTEM = ("You extract invoice data from documents and reply with one JSON object on a single line, with exactly "
          "these keys: vendor (string), invoice_date (YYYY-MM-DD; the date of the invoice, not a due date), "
          "currency (one of USD, EUR, GBP, INR), line_items (a list of objects with description, quantity as an "
          "integer, unit_price as a number), total (a number). Write numbers without currency symbols or thousands "
          "separators. Reply with the JSON only.")


def messages_for(text: str) -> list[dict[str, Any]]:
    """One-shot prompt: the example document and its JSON as earlier turns, then the real document."""
    return [{"role": "user", "content": f"<document>\n{EXAMPLE_DOC}\n</document>"},
            {"role": "assistant", "content": json.dumps(EXAMPLE_TRUTH)},
            {"role": "user", "content": f"<document>\n{text}\n</document>"}]


# %%
# From scratch: parse, then validate by hand; then check our verdicts against Pydantic's.
section("from scratch: parsing and a hand-written validator")
FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")


def parse_json(text: str) -> dict[str, Any]:
    """Strip code fences and anything outside the outermost braces, then json.loads. Raises ValueError."""
    text = FENCE.sub("", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object found")
    obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("the JSON value is not an object")
    return obj


def check_by_hand(obj: dict[str, Any]) -> list[str]:
    """Return the list of problems with obj as an invoice (empty list = valid)."""
    errs = []
    want = {"vendor", "invoice_date", "currency", "line_items", "total"}
    if set(obj) != want:
        errs.append(f"keys {sorted(set(obj) ^ want)} missing or unexpected")
    if not isinstance(obj.get("vendor"), str) or not obj.get("vendor"):
        errs.append("vendor: a non-empty string is required")
    if not (isinstance(obj.get("invoice_date"), str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", obj["invoice_date"])):
        errs.append("invoice_date: YYYY-MM-DD is required")
    else:
        try:
            date.fromisoformat(obj["invoice_date"])
        except ValueError:
            errs.append("invoice_date: not a real date")
    if obj.get("currency") not in {"USD", "EUR", "GBP", "INR"}:
        errs.append("currency: must be USD, EUR, GBP or INR")
    items = obj.get("line_items")
    good_items = isinstance(items, list) and len(items) > 0
    for k, it in enumerate(items if isinstance(items, list) else []):
        if not isinstance(it, dict) or set(it) != {"description", "quantity", "unit_price"}:
            errs.append(f"line_items.{k}: needs exactly description, quantity, unit_price")
            good_items = False
            continue
        if not isinstance(it["description"], str) or not it["description"]:
            errs.append(f"line_items.{k}.description: a non-empty string is required")
        if isinstance(it["quantity"], bool) or not isinstance(it["quantity"], int) or it["quantity"] < 1:
            errs.append(f"line_items.{k}.quantity: an integer >= 1 is required")
            good_items = False
        if isinstance(it["unit_price"], bool) or not isinstance(it["unit_price"], (int, float)) or it["unit_price"] < 0:
            errs.append(f"line_items.{k}.unit_price: a number >= 0 is required")
            good_items = False
    if not good_items and not isinstance(items, list):
        errs.append("line_items: a non-empty list is required")
    total = obj.get("total")
    if isinstance(total, bool) or not isinstance(total, (int, float)) or total < 0:
        errs.append("total: a number >= 0 is required")
    elif good_items and abs(sum(it["quantity"] * it["unit_price"] for it in items) - total) > 0.01:
        errs.append("total: does not equal the sum of the line items")
    return errs


def pydantic_errors(e: ValidationError) -> str:
    """Pydantic's errors as short lines 'field.path: message' (the text the repair loop sends back)."""
    return "\n".join(f"{'.'.join(map(str, err['loc'])) or '(object)'}: {err['msg']}" for err in e.errors(include_url=False))


tests = [EXAMPLE_TRUTH, {**EXAMPLE_TRUTH, "total": EXAMPLE_TRUTH["total"] + 1},
         {**EXAMPLE_TRUTH, "currency": "usd"}, {**EXAMPLE_TRUTH, "invoice_date": "March 3, 2026"},
         {k: v for k, v in EXAMPLE_TRUTH.items() if k != "vendor"}, {**EXAMPLE_TRUTH, "notes": "x"}]
for obj in tests:
    mine = check_by_hand(obj)
    try:
        Invoice.model_validate(obj)
        theirs = ""
    except ValidationError as e:
        theirs = pydantic_errors(e)
    print(f"by hand: {'valid' if not mine else mine[0]:55s} | pydantic: {'valid' if not theirs else theirs.splitlines()[0]}")
    assert (not mine) == (not theirs)
print("our validator and Pydantic agree on valid / invalid: OK")
print('note: pydantic in its default "lax" mode accepts quantity "2" (a string) and coerces it to 2: '
      f'{Invoice.model_validate({**EXAMPLE_TRUTH, "line_items": [{**EXAMPLE_TRUTH["line_items"][0], "quantity": str(EXAMPLE_TRUTH["line_items"][0]["quantity"])}] + EXAMPLE_TRUTH["line_items"][1:]}).line_items[0].quantity!r}')

# %%
# Scoring: valid-output rate and field-level accuracy against the right answers.


def field_scores(obj: dict[str, Any] | None, truth: dict[str, Any]) -> dict[str, int]:
    """1/0 per field: vendor, invoice_date, currency, total, line_items (all quantities and prices right)."""
    if obj is None:
        return dict.fromkeys(["vendor", "invoice_date", "currency", "total", "line_items"], 0)
    got_items = obj.get("line_items") if isinstance(obj.get("line_items"), list) else []
    pairs = sorted((it.get("quantity"), it.get("unit_price")) for it in got_items if isinstance(it, dict))
    want = sorted((it["quantity"], it["unit_price"]) for it in truth["line_items"])
    return {
        "vendor": int(str(obj.get("vendor", "")).strip().lower() == truth["vendor"].lower()),
        "invoice_date": int(obj.get("invoice_date") == truth["invoice_date"]),
        "currency": int(obj.get("currency") == truth["currency"]),
        "total": int(isinstance(obj.get("total"), (int, float)) and abs(obj["total"] - truth["total"]) <= 0.01),
        "line_items": int(len(pairs) == len(want) and all(
            q == wq and isinstance(p, (int, float)) and abs(p - wp) <= 0.01 for (q, p), (wq, wp) in zip(pairs, want))),
    }


def try_validate(text: str) -> tuple[dict[str, Any] | None, str | None, str]:
    """Parse and validate -> (parsed object or None, error text or None, stage: ok | json | schema)."""
    try:
        obj = parse_json(text)
    except ValueError as e:  # json.JSONDecodeError is a ValueError
        return None, f"not valid JSON: {e}", "json"
    try:
        Invoice.model_validate(obj)
        return obj, None, "ok"
    except ValidationError as e:
        return obj, pydantic_errors(e), "schema"


def report(name: str, rows: list[dict[str, Any]]) -> dict[str, float]:
    """Print and return the valid rate, field accuracies and tokens for one approach."""
    valid = np.mean([r["stage"] == "ok" for r in rows])
    json_ok = np.mean([r["stage"] != "json" for r in rows])
    fields = {k: np.mean([r["fields"][k] for r in rows]) for k in rows[0]["fields"]}
    print(f"{name:26s} valid JSON {json_ok:.2f}  schema-valid {valid:.2f}  " +
          "  ".join(f"{k} {v:.2f}" for k, v in fields.items()))
    return {"valid": float(valid), "json": float(json_ok), "all_fields": float(np.mean(list(fields.values()))), **fields}


# %%
# Approach 1: instructions + json.loads. Approach 2: the same first attempt, then repair with the errors sent back.
section("approaches 1 and 2: parse, then repair and retry")
rows1, rows2 = [], []
t_a = time.perf_counter()
for text, truth, mess in docs:
    msgs = messages_for(text)
    first = llm(SYSTEM, msgs, max_tokens=160, tag="approach 1")
    obj, error, stage = try_validate(first.text)
    rows1.append({"stage": stage, "fields": field_scores(obj, truth), "mess": mess, "error": error, "out": first.text})
    repairs = 0
    while stage != "ok" and repairs < MAX_REPAIRS:
        repairs += 1
        msgs = msgs + [{"role": "assistant", "content": first.text},
                       {"role": "user", "content": f"That JSON is not valid:\n{error}\nReply with the corrected JSON only."}]
        first = llm(SYSTEM, msgs, max_tokens=160, tag="approach 2 repairs")
        obj, error, stage = try_validate(first.text)
    rows2.append({"stage": stage, "fields": field_scores(obj, truth), "mess": mess, "repairs": repairs})
r1 = report("1 instructions + parse", rows1)
r2 = report(f"2 + repair (max {MAX_REPAIRS} retr{'y' if MAX_REPAIRS == 1 else 'ies'})", rows2)
print(f"repairs used: {sum(r['repairs'] for r in rows2)} calls for {sum(r['stage'] != 'ok' for r in rows1)} invalid first "
      f"attempts; fixed {sum(a['stage'] != 'ok' and b['stage'] == 'ok' for a, b in zip(rows1, rows2))}")
for r in rows1:
    if r["stage"] != "ok":
        print(f"example failure ({r['mess']}, {r['stage']}): {r['error'].splitlines()[0][:110]}")
        print(f"    model output: {r['out'][:150]!r}")
        break
print(f"~ approaches 1 and 2 took {time.perf_counter() - t_a:.0f} s")

# %%
# Approach 3 on the local model: constrained decoding from scratch. We write the JSON's structure ourselves and let
# the model choose only the values, masking every token that would break the value's type.
section("approach 3: constrained decoding from scratch")
if BACKEND == "local":
    TOK, MODEL = backend.tok, backend.model
    TOKSTR = [TOK.decode([i]) for i in range(len(TOK))]  # the text of every token id
    BAD = re.compile(r'["\\\x00-\x1f�]')
    CLEAN = np.array([bool(s) and not BAD.search(s) for s in TOKSTR])  # may appear inside a JSON string
    CLOSE = np.array([len(s) >= 1 and s.endswith('"') and not BAD.search(s[:-1]) for s in TOKSTR])  # ends a string
    DIGITS = np.array([bool(re.fullmatch(r"\d+", s)) for s in TOKSTR])
    DOT = np.array([bool(re.fullmatch(r"\d*\.\d*", s)) for s in TOKSTR])  # digits with one decimal point
    ENDNUM = np.array([bool(s) and s[0] in ",}] \n" for s in TOKSTR])  # the model wants to leave the number
    special = set(TOK.all_special_ids)
    for arr in (CLEAN, CLOSE, DIGITS, DOT, ENDNUM):
        arr[list(special)] = False
    print(f"vocabulary {len(TOKSTR):,}: {CLEAN.sum():,} tokens can appear inside a string, {CLOSE.sum():,} can end one, "
          f"{DIGITS.sum():,} are all digits")

    class Decoder:
        """Greedy decoding where every step is either forced text or a choice among allowed tokens."""

        def __init__(self, system: str | None, messages: list[dict[str, Any]]) -> None:
            self.out, full, self.cached = backend.prefill(system, messages)
            self.n_in, self.text, self.n_gen = len(full), "", 0

        def logits(self) -> torch.Tensor:
            return self.out.logits[0, -1].float()

        def feed(self, ids: list[int]) -> None:
            self.out = MODEL(input_ids=torch.tensor([ids], device=DEVICE), past_key_values=self.out.past_key_values,
                             use_cache=True)

        def force(self, s: str) -> None:
            """Append text we write ourselves (structure: braces, keys, quotes)."""
            self.feed(TOK.encode(s, add_special_tokens=False))
            self.text += s

        def pick(self, allowed: np.ndarray) -> int:
            """Greedy choice among allowed token ids (a boolean mask over the vocabulary)."""
            z = self.logits()
            z[torch.from_numpy(~allowed)] = -torch.inf
            return int(z.argmax())

        def take(self, i: int) -> None:
            self.feed([i])
            self.text += TOKSTR[i]
            self.n_gen += 1

        def string(self, limit: int = 24) -> None:
            for _ in range(limit):
                i = self.pick(CLEAN | CLOSE)
                self.take(i)
                if CLOSE[i]:
                    return
            self.force('"')

        def number(self, integer: bool, limit: int = 8) -> None:
            start = len(self.text)
            for _ in range(limit):
                body = self.text[start:]
                allowed = DIGITS.copy() if integer or "." in body else DIGITS | DOT
                if body:
                    allowed |= ENDNUM
                i = self.pick(allowed)
                if ENDNUM[i]:
                    return  # do not emit it: the structure after the number is ours to write
                self.take(i)

        def next_is(self, options: list[str]) -> str:
            """Which single-token option the model prefers next, WITHOUT emitting it (we write the structure)."""
            ids = [TOK.encode(o, add_special_tokens=False) for o in options]
            assert all(len(i) == 1 for i in ids), "options must be single tokens"
            z = self.logits()
            return options[int(np.argmax([float(z[i[0]]) for i in ids]))]

        def choice(self, options: list[str]) -> None:
            chars = set("".join(options))
            cand = [i for i, s in enumerate(TOKSTR) if s and set(s) <= chars]  # only these can ever fit
            emitted = ""
            while emitted not in options:
                allowed = np.zeros(len(TOKSTR), dtype=bool)
                allowed[[i for i in cand if any(o.startswith(emitted + TOKSTR[i]) for o in options)]] = True
                i = self.pick(allowed)
                self.take(i)
                emitted += TOKSTR[i]

        def pattern(self, classes: str) -> None:
            """A fixed-length pattern, one character class per position: 'd' = digit, anything else literal."""
            literal = set(classes) - {"d"}
            cand = [i for i, s in enumerate(TOKSTR) if s and all(c.isdigit() or c in literal for c in s)]
            pos = 0
            while pos < len(classes):
                ok = np.zeros(len(TOKSTR), dtype=bool)
                ok[[i for i in cand if len(TOKSTR[i]) <= len(classes) - pos and all(
                    (c.isdigit() if k == "d" else c == k) for c, k in zip(TOKSTR[i], classes[pos:]))]] = True
                i = self.pick(ok)
                self.take(i)
                pos += len(TOKSTR[i])

    @torch.no_grad()
    def constrained_invoice(system: str | None, messages: list[dict[str, Any]], max_items: int = 4) -> Reply:
        """Generate an Invoice-shaped JSON object whose structure and types are valid by construction."""
        d = Decoder(system, messages)
        d.force('{"vendor": "')
        d.string()
        d.force(', "invoice_date": "')
        d.pattern("dddd-dd-dd")
        d.force('", "currency": "')
        d.choice(["USD", "EUR", "GBP", "INR"])
        d.force('", "line_items": [')
        for k in range(max_items):
            d.force('{"description": "')
            d.string()
            d.force(', "quantity": ')
            d.number(integer=True)
            d.force(', "unit_price": ')
            d.number(integer=False)
            d.force("}")
            if k == max_items - 1 or d.next_is([",", "]"]) == "]":  # the model decides whether another item follows
                break
            d.force(", ")
        d.force('], "total": ')
        d.number(integer=False)
        d.force("}")
        return Reply([{"type": "text", "text": d.text}], "end_turn", d.n_in, d.n_gen, d.cached)

    demo = constrained_invoice(SYSTEM, messages_for(docs[0][0]))
    print(f"document 0, constrained: {demo.text}")
    print(f"model-chosen tokens {demo.output_tokens}; the rest of the text was forced by the decoder")
else:
    def constrained_invoice(system: str | None, messages: list[dict[str, Any]], max_items: int = 4) -> Reply:
        raise SystemExit("constrained decoding runs on the local backend only")


def provider_schema() -> dict[str, Any]:
    """The Invoice JSON schema with additionalProperties false everywhere (what strict schema modes expect)."""
    s = copy.deepcopy(SCHEMA)
    for obj in [s, *s.get("$defs", {}).values()]:
        obj["additionalProperties"] = False
    return s


rows3 = []
t_c = time.perf_counter()
for text, truth, mess in docs:
    rep = llm(SYSTEM, messages_for(text), max_tokens=200, mode="schema", tag="approach 3")
    obj, error, stage = try_validate(rep.text)
    rows3.append({"stage": stage, "fields": field_scores(obj, truth), "mess": mess, "error": error})
r3 = report("3 constrained / schema mode", rows3)
for r in rows3:
    if r["stage"] != "ok":
        print(f"still invalid ({r['mess']}): {r['error'].splitlines()[0][:120]}")
print(f"~ approach 3 took {time.perf_counter() - t_c:.0f} s")

# %%
# Where the errors are: field accuracy by the kind of mess, for approach 2.
section("errors by kind of document")
kinds = sorted({r["mess"] for r in rows2})
for kind in kinds:
    sel = [r for r in rows2 if r["mess"] == kind]
    acc = {k: np.mean([r["fields"][k] for r in sel]) for k in sel[0]["fields"]}
    print(f"{kind:16s} n={len(sel)}  " + "  ".join(f"{k} {v:.2f}" for k, v in acc.items()))
for tag, u in USAGE.items():
    print(f"{tag:18s} calls {u['calls']:3d}  input tokens {u['input']:6,}  output tokens {u['output']:5,}")

# %%
# Key plot: valid-output rate against field accuracy for the three approaches.
section("key plot")
fig, ax = plt.subplots(figsize=(8, 4), dpi=120)
names = ["1 parse", "2 + repair", "3 constrained" if BACKEND != "api" else "3 schema mode"]
x = np.arange(3)
ax.bar(x - 0.2, [r1["valid"], r2["valid"], r3["valid"]], width=0.4, label="schema-valid output", hatch="//")
ax.bar(x + 0.2, [r1["all_fields"], r2["all_fields"], r3["all_fields"]], width=0.4, label="field accuracy (mean of 5)")
ax.set_xticks(x, names)
ax.set_ylim(0, 1.05)
ax.set_ylabel(f"rate over {len(docs)} documents")
ax.set_title("Valid output is not the same as correct output")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(IMG / "i1_3_valid_vs_correct.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print("saved lessons/I/img/i1_3_valid_vs_correct.png")

# %%
# Try this (not graded):
# - Remove the example turns from messages_for() and re-run approach 1: how much of the valid rate was the example?
# - Raise MAX_REPAIRS to 4: does the third and fourth repair ever succeed, and what does it cost in tokens?
# - In constrained_invoice, let the model write the total, then overwrite it with the sum of the line items. Better?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
