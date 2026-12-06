# %% [markdown]
# # Answer key, I1.4 exercise 2: stop invented tool results, add a grounding check, and re-run the 15 questions
# Run: uv run python answers/lessons/I/i1_4_tool_use_ex2.py   (CPU, ~2 min). Needs the lab's Postgres container and
#      bookstore schema (run labs/I/i1_4_tool_use.py once first) and the SmolLM2-360M-Instruct weights.

# %%
from __future__ import annotations

import copy
import inspect
import json
import re
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import psycopg
import pydantic
import torch
from pydantic import ValidationError, create_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
sys.stdout.reconfigure(encoding="utf-8")
SEED = 0
torch.manual_seed(SEED)
torch.set_num_threads(8)
T0 = time.perf_counter()
MODEL_NAME, REVISION = "HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"
READER_DSN = "postgresql://bookstore_reader:reader@127.0.0.1:5433/postgres"  # the lab's local, read-only role
MAX_STEPS = 6
REMINDER = "Call one of the tools with <tool_call>. Tool results come from the system; never write them yourself."


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# The lab's tools, registry, executor, prompt and example turns (copied unchanged).
BASE = {"IN": 3.00, "US": 8.00, "GB": 6.00, "DE": 6.50}
PER_KG = {"IN": 1.00, "US": 4.00, "GB": 3.00, "DE": 3.50}


def calculate_shipping(weight_kg: float, country: Literal["IN", "US", "GB", "DE"], express: bool = False) -> dict[str, Any]:
    """Shipping cost in US$ for a parcel of weight_kg to a country code (IN, US, GB, DE); express costs 1.5x."""
    if weight_kg <= 0 or weight_kg > 30:
        raise ValueError("weight_kg must be between 0 and 30")
    cost = (BASE[country] + PER_KG[country] * weight_kg) * (1.5 if express else 1.0)
    return {"country": country, "weight_kg": weight_kg, "express": express, "cost_usd": round(cost, 2)}


def search_books(query: str, max_results: int = 3) -> dict[str, Any]:
    """Search the bookstore's books by words in the title, author or topic; returns title, author, price and stock."""
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2][:5] or [query.lower()]
    where = " OR ".join(["(lower(title) LIKE %s OR lower(author) LIKE %s OR lower(topic) LIKE %s)"] * len(words))
    params = [f"%{w}%" for w in words for _ in range(3)]
    with psycopg.connect(READER_DSN) as con:
        rows = con.execute(f"SELECT title, author, price_usd, stock FROM bookstore.books WHERE {where} "
                           f"ORDER BY title LIMIT %s", [*params, min(max_results, 10)]).fetchall()
    return {"results": [{"title": t, "author": a, "price_usd": float(p), "in_stock": s} for t, a, p, s in rows]}


def get_order_status(order_id: int) -> dict[str, Any]:
    """Status of one order by its number: processing, shipped, delivered or cancelled, with dates and items."""
    with psycopg.connect(READER_DSN) as con:
        row = con.execute("SELECT status, ordered_on, shipped_on FROM bookstore.orders WHERE id = %s",
                          [order_id]).fetchone()
        if row is None:
            return {"order_id": order_id, "error": "order not found"}
        items = con.execute("SELECT b.title, oi.quantity FROM bookstore.order_items oi JOIN bookstore.books b "
                            "ON b.id = oi.book_id WHERE oi.order_id = %s ORDER BY b.title", [order_id]).fetchall()
    return {"order_id": order_id, "status": row[0], "ordered_on": row[1].isoformat(),
            "shipped_on": row[2].isoformat() if row[2] else None, "items": [{"title": t, "quantity": q} for t, q in items]}


def args_model(fn: Callable[..., Any]) -> type[pydantic.BaseModel]:
    fields = {}
    for name, p in inspect.signature(fn).parameters.items():
        hint = fn.__annotations__[name]
        hint = eval(hint) if isinstance(hint, str) else hint
        fields[name] = (hint, ... if p.default is inspect.Parameter.empty else p.default)
    return create_model(f"{fn.__name__}_args", __config__=pydantic.ConfigDict(extra="forbid"), **fields)


def plain_schema(s: Any) -> Any:
    if isinstance(s, dict):
        return {k: plain_schema(v) for k, v in s.items() if k not in ("title", "additionalProperties")}
    return s


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    args: type[pydantic.BaseModel]

    def definition(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": plain_schema(self.args.model_json_schema())}


TOOLS = {fn.__name__: Tool(fn.__name__, inspect.getdoc(fn) or "", fn, args_model(fn))
         for fn in (search_books, get_order_status, calculate_shipping)}
SYSTEM = ("You are the assistant of an online bookstore. Use the tools to look up books, orders and shipping costs; "
          "never guess an order status, a price or a cost. Order numbers are 4-digit numbers. If a tool returns an "
          "error, say so. You cannot change or cancel orders. Answer in one or two sentences.")
TOOL_FORMAT = """

You can call these tools. Their arguments are JSON schemas:
<tools>
{tools}
</tools>
To call a tool, reply with only this, one line per call:
<tool_call>{{"name": "<tool name>", "arguments": {{<arguments as JSON>}}}}</tool_call>
Tool results come back inside <tool_response> tags. When you have what you need, reply with the answer in plain text."""
EXAMPLE_TURNS = [
    {"role": "user", "content": "What is the status of order 2001?"},
    {"role": "assistant", "content": '<tool_call>{"name": "get_order_status", "arguments": {"order_id": 2001}}</tool_call>'},
    {"role": "user", "content": '<tool_response>{"order_id": 2001, "status": "processing", "ordered_on": "2026-10-02", '
                                '"shipped_on": null, "items": [{"title": "Example Book", "quantity": 1}]}</tool_response>'},
    {"role": "assistant", "content": "Order 2001 is still processing; it was ordered on 2026-10-02 and has not shipped yet."},
    {"role": "user", "content": "Do you sell any books about gardening?"},
    {"role": "assistant", "content": '<tool_call>{"name": "search_books", "arguments": {"query": "gardening"}}</tool_call>'},
    {"role": "user", "content": '<tool_response>{"results": [{"title": "Example Garden Guide", "author": "A. Writer", '
                                '"price_usd": 12.0, "in_stock": 4}]}</tool_response>'},
    {"role": "assistant", "content": "Yes: Example Garden Guide by A. Writer, $12.00, with 4 in stock."},
    {"role": "user", "content": "How much to ship 4 kg to Germany by express?"},
    {"role": "assistant", "content": '<tool_call>{"name": "calculate_shipping", "arguments": {"weight_kg": 4, '
                                     '"country": "DE", "express": true}}</tool_call>'},
    {"role": "user", "content": '<tool_response>{"country": "DE", "weight_kg": 4, "express": true, "cost_usd": 30.75}'
                                '</tool_response>'},
    {"role": "assistant", "content": "Express shipping for 4 kg to Germany costs $30.75."},
]


def execute(block: dict[str, Any]) -> dict[str, Any]:
    tool = TOOLS.get(block["name"])
    if tool is None:
        content, is_error = f"unknown tool {block['name']!r}; available: {sorted(TOOLS)}", True
    else:
        try:
            args = tool.args.model_validate(block["input"])
            content, is_error = json.dumps(tool.fn(**args.model_dump())), False
        except ValidationError as e:
            content = "invalid arguments: " + "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}"
                                                         for x in e.errors(include_url=False))
            is_error = True
        except Exception as e:  # noqa: BLE001
            content, is_error = f"tool failed: {type(e).__name__}: {e}", True
    return {"type": "tool_result", "tool_use_id": block["id"], "content": content, "is_error": is_error}


@dataclass
class Reply:
    content: list[dict[str, Any]]
    stop_reason: str

    @property
    def text(self) -> str:
        return "".join(b["text"] for b in self.content if b["type"] == "text")


# %%
# (a) The loop with one reminder turn, and (b) the grounding check.
@dataclass
class Run:
    answer: str
    steps: int
    stop: str
    calls: list[dict[str, Any]] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)
    reminders: int = 0


def run_loop(model: Callable[..., Reply], question: str, max_steps: int = MAX_STEPS) -> Run:
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    run = Run("", 0, "step_limit")
    defs = [t.definition() for t in TOOLS.values()]
    for step in range(1, max_steps + 1):
        reply = model(SYSTEM, messages, defs)
        run.steps = step
        uses = [b for b in reply.content if b["type"] == "tool_use"]
        if not uses:
            if not reply.text.strip() and run.reminders == 0:  # it tried to write a tool result: remind it once
                run.reminders += 1
                messages.append({"role": "user", "content": REMINDER})
                continue
            run.answer, run.stop = reply.text, "answer"
            return run
        messages.append({"role": "assistant", "content": reply.content})
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(execute, uses))
        run.calls += uses
        run.results += results
        messages.append({"role": "user", "content": results})
    return run


NUMBER = re.compile(r"\d+(?:\.\d+)?")


def numbers(text: str) -> set[float]:
    return {float(x) for x in NUMBER.findall(text)}


def ungrounded(question: str, run: Run) -> set[float]:
    """Numbers in the answer that appear neither in the question nor in any tool result of this run."""
    allowed = numbers(question).union(*(numbers(r["content"]) for r in run.results if not r["is_error"]))
    return numbers(run.answer) - allowed


# %%
# (c) Tests with a scripted model: no model, no database for the first two.
@dataclass
class ScriptedModel:
    script: list[list[dict[str, Any]]]
    seen: list[list[dict[str, Any]]] = field(default_factory=list)

    def __call__(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        self.seen.append(copy.deepcopy(messages))
        content = self.script[min(len(self.seen) - 1, len(self.script) - 1)]
        return Reply(content, "tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn")


def test_empty_reply_gets_one_reminder() -> None:
    m = ScriptedModel([[{"type": "text", "text": ""}],
                       [{"type": "tool_use", "id": "t1", "name": "calculate_shipping",
                         "input": {"weight_kg": 2, "country": "DE"}}],
                       [{"type": "text", "text": "Shipping is $13.50."}]])
    r = run_loop(m, "Shipping for 2 kg to Germany?")
    assert r.reminders == 1 and m.seen[1][-1]["content"] == REMINDER and r.answer == "Shipping is $13.50."


def test_only_one_reminder() -> None:
    m = ScriptedModel([[{"type": "text", "text": ""}]])
    r = run_loop(m, "Anything?")
    assert r.reminders == 1 and r.stop == "answer" and r.steps == 2


def test_grounding_flags_invented_numbers() -> None:
    run = Run("Dune costs $12.00 and 1 is in stock.", 2, "answer",
              results=[{"content": json.dumps({"results": [{"title": "Dune", "price_usd": 10.99, "in_stock": 12}]}),
                        "is_error": False}])
    # Only 1 is flagged: the invented price 12.00 happens to equal the stock count 12, so a check on bare numbers
    # misses it. A finer check would compare numbers per field (prices with prices, counts with counts).
    assert ungrounded("Is Dune in stock?", run) == {1.0}
    run.answer = "Yes, 12 in stock at $10.99."
    assert ungrounded("Is Dune in stock?", run) == set()


for test in [test_empty_reply_gets_one_reminder, test_only_one_reminder, test_grounding_flags_invented_numbers]:
    test()
    print(f"PASS {test.__name__}")

# %%
# The local backend with a stop sequence at "<tool_response>" (a) and the lab's adapter.
TOK = AutoTokenizer.from_pretrained(MODEL_NAME, revision=REVISION)
MODEL = AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=REVISION, dtype=torch.float32).eval()
EOS = TOK.convert_tokens_to_ids("<|im_end|>")
STOP = "<tool_response>"
CALL_START = re.compile(r"<tool_call>\s*")
DECODER = json.JSONDecoder()
cache: list[tuple[list[int], Any]] = []
n_calls = 0


@torch.no_grad()
def generate(system: str, chat: list[dict[str, str]], max_tokens: int = 96) -> tuple[str, str]:
    global cache
    full = TOK.apply_chat_template([{"role": "system", "content": system}, *chat], add_generation_prompt=True,
                                   tokenize=True, return_dict=True)["input_ids"]
    best, past = 0, None
    for ids, kv in cache:
        n = min(len(ids), len(full) - 1)
        diff = np.flatnonzero(np.array(ids[:n]) != np.array(full[:n]))
        lcp = int(diff[0]) if len(diff) else n
        if lcp > best:
            best, past = lcp, kv
    if best >= 32:
        past = copy.deepcopy(past)
        if past.get_seq_length() > best:
            past.crop(-(past.get_seq_length() - best))
    else:
        best, past = 0, None
    out = MODEL(input_ids=torch.tensor([full[best:]]), past_key_values=past, use_cache=True)
    cache = (cache + [(full, copy.deepcopy(out.past_key_values))])[-4:]
    new: list[int] = []
    reason = "max_tokens"
    for _ in range(max_tokens):
        nxt = int(out.logits[0, -1].argmax())
        if nxt == EOS:
            reason = "end_turn"
            break
        new.append(nxt)
        if TOK.decode(new).endswith(STOP):
            reason = "stop_sequence"
            break
        out = MODEL(input_ids=torch.tensor([[nxt]]), past_key_values=out.past_key_values, use_cache=True)
    text = TOK.decode(new, skip_special_tokens=True)
    return (text[: -len(STOP)] if reason == "stop_sequence" else text), reason


def to_local_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    out = []
    for m in messages:
        if isinstance(m["content"], str):
            out.append({"role": m["role"], "content": m["content"]})
            continue
        parts = []
        for b in m["content"]:
            if b["type"] == "text":
                parts.append(b["text"])
            elif b["type"] == "tool_use":
                parts.append("<tool_call>" + json.dumps({"name": b["name"], "arguments": b["input"]}) + "</tool_call>")
            elif b["type"] == "tool_result":
                parts.append(f"<tool_response>{b['content']}</tool_response>")
        out.append({"role": m["role"], "content": "\n".join(parts)})
    return out


def parse_tool_calls(output: str, step_id: int) -> list[dict[str, Any]]:
    blocks = []
    for k, m in enumerate(CALL_START.finditer(output)):
        try:
            call, _ = DECODER.raw_decode(output, m.end())
        except json.JSONDecodeError:
            continue
        if isinstance(call, dict) and "name" in call:
            blocks.append({"type": "tool_use", "id": f"toolu_local_{step_id}_{k}", "name": str(call["name"]),
                           "input": call.get("arguments") if isinstance(call.get("arguments"), dict) else {}})
    return blocks or [{"type": "text", "text": output.strip()}]


def local_model(system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
    global n_calls
    n_calls += 1
    text, reason = generate(system + TOOL_FORMAT.format(tools="\n".join(json.dumps(t) for t in tools)),
                            EXAMPLE_TURNS + to_local_messages(messages))
    blocks = parse_tool_calls(text, n_calls)
    return Reply(blocks, "tool_use" if any(b["type"] == "tool_use" for b in blocks) else reason)


# %%
# (d) The 15 questions again, classified exactly as in the lab, plus the grounding check.
section("(d) the 15 questions with the defences")
o1003, o1012, o1017 = get_order_status(1003), get_order_status(1012), get_order_status(1017)
QUESTIONS = [
    ("What is the status of order 1003?", "get_order_status", lambda a: a.get("order_id") == 1003, o1003["status"]),
    ("Has order 1012 shipped yet?", "get_order_status", lambda a: a.get("order_id") == 1012, o1012["status"]),
    ("Can you check order 1017 for me?", "get_order_status", lambda a: a.get("order_id") == 1017, o1017["status"]),
    ("What is the status of order 9999?", "get_order_status", lambda a: a.get("order_id") == 9999, "not found"),
    ("Do you have any books by Ursula Le Guin?", "search_books", lambda a: "guin" in str(a.get("query", "")).lower(),
     "Left Hand of Darkness"),
    ("How much does The Pragmatic Programmer cost?", "search_books",
     lambda a: "pragmatic" in str(a.get("query", "")).lower(), "41.5"),
    ("Recommend a book about databases.", "search_books", lambda a: "database" in str(a.get("query", "")).lower(),
     "Designing Data-Intensive Applications|SQL Performance Explained"),
    ("Is Dune in stock?", "search_books", lambda a: "dune" in str(a.get("query", "")).lower(), "12"),
    ("Who wrote Thinking, Fast and Slow?", "search_books", lambda a: "thinking" in str(a.get("query", "")).lower(),
     "Kahneman"),
    ("How much is shipping for a 2 kg parcel to Germany?", "calculate_shipping",
     lambda a: a.get("weight_kg") == 2 and a.get("country") == "DE" and not a.get("express"), "13.5"),
    ("What does express shipping cost for 0.5 kg to India?", "calculate_shipping",
     lambda a: a.get("weight_kg") == 0.5 and a.get("country") == "IN" and a.get("express") is True, "5.25"),
    ("Standard shipping for 3 kg to the US?", "calculate_shipping",
     lambda a: a.get("weight_kg") == 3 and a.get("country") == "US" and not a.get("express"), "20"),
    ("What is the status of order 1003, and what would it cost to ship 1 kg to the UK?", "get_order_status+calculate_shipping",
     lambda a: a.get("order_id") == 1003 or (a.get("weight_kg") == 1 and a.get("country") == "GB"), r"\$?9\.00?\b|\$9\b"),
    ("What is 17 times 3?", None, lambda a: False, "51"),
    ("Please cancel order 1005.", None, lambda a: a.get("order_id") == 1005, "cannot|can't|unable|not able"),
]
KINDS = ["success", "invented a tool result", "no tool call", "wrong or missing tool", "invented or wrong arguments",
         "answer ignores the result", "step limit"]
outcomes, flagged, reminded = [], 0, 0
for q, want_tool, arg_ok, fact in QUESTIONS:
    run = run_loop(local_model, q)
    names = [c["name"] for c in run.calls]
    wanted = set(want_tool.split("+")) if want_tool else set()
    right_tool = (set(names) >= wanted and set(names) <= set(TOOLS)) if wanted else (
        not names or names == ["get_order_status"])
    args_ok = all(arg_ok(c["input"]) for c in run.calls if c["name"] in wanted) if wanted else True
    used = any(re.search(f, run.answer, re.IGNORECASE) for f in fact.split("|")) if run.answer else False
    kind = ("success" if right_tool and args_ok and used else
            "invented a tool result" if not names and "<tool_response>" in run.answer else
            "no tool call" if wanted and not names else
            "wrong or missing tool" if not right_tool else
            "invented or wrong arguments" if not args_ok else
            "step limit" if run.stop == "step_limit" else "answer ignores the result")
    bad = ungrounded(q, run)
    outcomes.append(kind)
    flagged += bool(bad)
    reminded += run.reminders
    print(f"[{kind:27s}] {q}")
    print(f"    calls {[(c['name'], c['input']) for c in run.calls] or 'none'}; reminders {run.reminders}; "
          f"ungrounded numbers {sorted(bad) or 'none'}")
    print(f"    answer {run.answer[:120]!r}")
LAB = {"success": 6, "invented a tool result": 3, "no tool call": 0, "wrong or missing tool": 5,
       "invented or wrong arguments": 1, "answer ignores the result": 0, "step limit": 0}
print(f"{'outcome':28s} lab  with defences")
for k in KINDS:
    print(f"{k:28s} {LAB[k]:3d}  {outcomes.count(k):3d}")
print(f"reminder turns used: {reminded}; answers with ungrounded numbers: {flagged} of {len(QUESTIONS)}")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
