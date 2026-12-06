# %% [markdown]
# # I1.4 Tool use (function calling) — lab
# Lesson: lessons/I/i1_4_tool_use.md
# Run: docker compose -f labs/I/docker-compose.yml up -d     (once: Postgres + pgvector on 127.0.0.1:5433)
#      uv run python labs/I/i1_4_tool_use.py   (CPU, defaults: ~3 min; SmolLM2-360M-Instruct, ~720 MB, downloads
#      into the Hugging Face cache on first use)
# GPU: no
# Backend: LLM_BACKEND=local (default), api (ANTHROPIC_API_KEY in .env; the provider's native tool use), or replay.

# %%
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import re
import sys
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import httpx
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import psycopg
import pydantic
import torch
from pydantic import ValidationError, create_model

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
OUT = ROOT / "outputs" / "i1_4"  # scratch figures, gitignored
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
# GPU_SCALE: the 1.7B instruct model on a free T4 (Postgres stays on the laptop or runs in the notebook).
GPU_SCALE = False
BACKEND = os.environ.get("LLM_BACKEND", "local")  # local | api | replay
MAX_STEPS = 6
LOCAL_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct" if GPU_SCALE else "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISIONS = {"HuggingFaceTB/SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951"}
API_MODEL = os.environ.get("LLM_MODEL", "claude-haiku-5-5")  # VERIFY (as of 2026-12)
# Local development database from labs/I/docker-compose.yml; throwaway passwords, bound to 127.0.0.1 only.
ADMIN_DSN = os.environ.get("PG_ADMIN_DSN", "postgresql://postgres:course@127.0.0.1:5433/postgres")
READER_DSN = os.environ.get("PG_READER_DSN", "postgresql://bookstore_reader:reader@127.0.0.1:5433/postgres")
torch.set_num_threads(8)
print(f"~ backend {BACKEND}, pydantic {pydantic.__version__}, psycopg {psycopg.__version__}")

# %%
# Data: a small bookstore in Postgres, and a database role that can only read it.
section("data: the bookstore database")
try:
    admin = psycopg.connect(ADMIN_DSN, autocommit=True, connect_timeout=3)
except psycopg.OperationalError as e:
    raise SystemExit(f"Postgres is not reachable ({e.__class__.__name__}). Start it with:\n"
                     "  docker compose -f labs/I/docker-compose.yml up -d") from e
BOOKS = [  # title, author, topic, price (USD), weight (kg), stock
    ("Dune", "Frank Herbert", "science fiction", 10.99, 0.40, 12),
    ("The Left Hand of Darkness", "Ursula K. Le Guin", "science fiction", 9.49, 0.30, 3),
    ("A Wizard of Earthsea", "Ursula K. Le Guin", "fantasy", 8.99, 0.25, 0),
    ("The Pragmatic Programmer", "Andrew Hunt and David Thomas", "programming", 41.50, 0.80, 7),
    ("Designing Data-Intensive Applications", "Martin Kleppmann", "databases", 45.00, 1.10, 5),
    ("SQL Performance Explained", "Markus Winand", "databases", 29.95, 0.45, 2),
    ("Clean Code", "Robert C. Martin", "programming", 37.20, 0.70, 9),
    ("The Hobbit", "J. R. R. Tolkien", "fantasy", 11.25, 0.35, 15),
    ("Thinking, Fast and Slow", "Daniel Kahneman", "psychology", 14.80, 0.55, 4),
    ("The Art of Statistics", "David Spiegelhalter", "statistics", 16.40, 0.50, 6),
]
with admin.cursor() as cur:
    cur.execute("""
        DROP SCHEMA IF EXISTS bookstore CASCADE;
        CREATE SCHEMA bookstore;
        CREATE TABLE bookstore.customers (id int PRIMARY KEY, name text NOT NULL, country text NOT NULL);
        CREATE TABLE bookstore.books (id int PRIMARY KEY, title text NOT NULL, author text NOT NULL,
            topic text NOT NULL, price_usd numeric(8,2) NOT NULL, weight_kg numeric(5,2) NOT NULL, stock int NOT NULL);
        CREATE TABLE bookstore.orders (id int PRIMARY KEY, customer_id int REFERENCES bookstore.customers,
            status text NOT NULL CHECK (status IN ('processing','shipped','delivered','cancelled')),
            ordered_on date NOT NULL, shipped_on date);
        CREATE TABLE bookstore.order_items (order_id int REFERENCES bookstore.orders, book_id int REFERENCES
            bookstore.books, quantity int NOT NULL CHECK (quantity > 0), PRIMARY KEY (order_id, book_id));
    """)
    names = ["Asha", "Ben", "Chloe", "Dev", "Elena", "Farid", "Grace", "Hiro"]
    countries = ["IN", "US", "GB", "DE"]
    cur.executemany("INSERT INTO bookstore.customers VALUES (%s, %s, %s)",
                    [(i + 1, n, countries[i % 4]) for i, n in enumerate(names)])
    cur.executemany("INSERT INTO bookstore.books VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    [(i + 1, *b) for i, b in enumerate(BOOKS)])
    for oid in range(1001, 1021):
        status = ["processing", "shipped", "delivered", "cancelled"][int(rng.integers(0, 4))]
        ordered = date(2026, 11, 1) + timedelta(days=int(rng.integers(0, 30)))
        shipped = ordered + timedelta(days=int(rng.integers(1, 4))) if status in ("shipped", "delivered") else None
        cur.execute("INSERT INTO bookstore.orders VALUES (%s, %s, %s, %s, %s)",
                    (oid, int(rng.integers(1, 9)), status, ordered, shipped))
        for bid in rng.choice(np.arange(1, 11), size=int(rng.integers(1, 3)), replace=False):
            cur.execute("INSERT INTO bookstore.order_items VALUES (%s, %s, %s)", (oid, int(bid), int(rng.integers(1, 3))))
    # Least privilege: the tools connect as a role that can SELECT from the bookstore and do nothing else.
    cur.execute("""
        DO $$ BEGIN
          IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'bookstore_reader') THEN
            CREATE ROLE bookstore_reader LOGIN PASSWORD 'reader';
          END IF;
        END $$;
        GRANT USAGE ON SCHEMA bookstore TO bookstore_reader;
        GRANT SELECT ON ALL TABLES IN SCHEMA bookstore TO bookstore_reader;
    """)
    cur.execute("SELECT (SELECT count(*) FROM bookstore.customers), (SELECT count(*) FROM bookstore.books), "
                "(SELECT count(*) FROM bookstore.orders), (SELECT count(*) FROM bookstore.order_items)")
    print("rows: customers %d, books %d, orders %d, order items %d" % cur.fetchone())
    cur.execute("SELECT status, count(*) FROM bookstore.orders GROUP BY status ORDER BY status")
    print(f"order status counts: {dict(cur.fetchall())}")
with psycopg.connect(READER_DSN, autocommit=True) as ro:
    try:
        ro.execute("DELETE FROM bookstore.orders WHERE id = 1001")
    except psycopg.errors.InsufficientPrivilege as e:
        print(f"as bookstore_reader: DELETE -> {e.__class__.__name__}: {str(e).splitlines()[0]}")

# %%
# Worked example by hand: a tool's schema, the shipping formula, and what a tool round trip costs.
section("worked example by hand")
BASE = {"IN": 3.00, "US": 8.00, "GB": 6.00, "DE": 6.50}  # US$ per parcel
PER_KG = {"IN": 1.00, "US": 4.00, "GB": 3.00, "DE": 3.50}  # US$ per kg
print(f"standard to DE, 2 kg: {BASE['DE']:.2f} + {PER_KG['DE']:.2f} x 2 = {BASE['DE'] + PER_KG['DE'] * 2:.2f}")
print(f"express to IN, 0.5 kg: ({BASE['IN']:.2f} + {PER_KG['IN']:.2f} x 0.5) x 1.5 = {(BASE['IN'] + PER_KG['IN'] * 0.5) * 1.5:.2f}")
system_t, question_t, call_t, result_t, answer_t = 400, 20, 30, 60, 40
call1 = system_t + question_t
call2 = call1 + call_t + result_t
print(f"round 1: input {system_t} system+tools + {question_t} question = {call1}, output {call_t} (the tool call)")
print(f"round 2: input {call1} + {call_t} + {result_t} (the result) = {call2}, output {answer_t} (the answer)")
print(f"total input {call1 + call2} vs {call1} for a question answered without a tool: x{(call1 + call2) / call1:.2f}; "
      f"each extra round resends everything before it")

# %%
# From scratch: turn a typed Python function into a JSON-schema tool definition; then let Pydantic do it.
section("from scratch: tool definitions from type hints")
PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean"}


def schema_by_hand(fn: Callable[..., Any]) -> dict[str, Any]:
    """Build the JSON schema of fn's arguments from its signature: types, enums, defaults, required."""
    props, required = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        hint = fn.__annotations__[name]
        hint = eval(hint) if isinstance(hint, str) else hint  # annotations are strings under `from __future__`
        if get_origin(hint) is Literal:
            prop = {"enum": list(get_args(hint)), "type": PY_TO_JSON[type(get_args(hint)[0])]}
        else:
            prop = {"type": PY_TO_JSON[hint]}
        if p.default is inspect.Parameter.empty:
            required.append(name)
        else:
            prop["default"] = p.default
        props[name] = prop
    return {"type": "object", "properties": props, "required": required}


def args_model(fn: Callable[..., Any]) -> type[pydantic.BaseModel]:
    """A Pydantic model of fn's arguments (extra keys forbidden), used both for the schema and for validation."""
    fields = {}
    for name, p in inspect.signature(fn).parameters.items():
        hint = fn.__annotations__[name]
        hint = eval(hint) if isinstance(hint, str) else hint
        fields[name] = (hint, ... if p.default is inspect.Parameter.empty else p.default)
    return create_model(f"{fn.__name__}_args", __config__=pydantic.ConfigDict(extra="forbid"), **fields)


def plain_schema(s: Any) -> Any:
    """Drop the 'title' and 'additionalProperties' keys Pydantic adds, so the two schemas can be compared."""
    if isinstance(s, dict):
        return {k: plain_schema(v) for k, v in s.items() if k not in ("title", "additionalProperties")}
    return s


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
    with psycopg.connect(READER_DSN) as con:  # parameterized SQL, read-only role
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


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    args: type[pydantic.BaseModel]

    def definition(self) -> dict[str, Any]:
        """The provider's tool format: name, description, JSON schema of the input."""
        return {"name": self.name, "description": self.description, "input_schema": plain_schema(self.args.model_json_schema())}


TOOLS = {fn.__name__: Tool(fn.__name__, inspect.getdoc(fn) or "", fn, args_model(fn))
         for fn in (search_books, get_order_status, calculate_shipping)}
for t in TOOLS.values():
    mine, theirs = schema_by_hand(t.fn), plain_schema(t.args.model_json_schema())
    assert mine == theirs, (mine, theirs)
print("schemas built by hand match Pydantic's model_json_schema() for all 3 tools: OK")
print(json.dumps(TOOLS["calculate_shipping"].definition(), indent=1))

# %%
# The loop from scratch: ask, validate, execute (in parallel), send results back, repeat; log every step.
section("from scratch: the tool loop")
SYSTEM = ("You are the assistant of an online bookstore. Use the tools to look up books, orders and shipping costs; "
          "never guess an order status, a price or a cost. Order numbers are 4-digit numbers. If a tool returns an "
          "error, say so. You cannot change or cancel orders. Answer in one or two sentences.")


def execute(block: dict[str, Any]) -> dict[str, Any]:
    """Run one tool_use block -> a tool_result block. Bad input and failures become is_error results, not exceptions."""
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
        except Exception as e:  # noqa: BLE001 (a tool's own failure goes back to the model, never up the stack)
            content, is_error = f"tool failed: {type(e).__name__}: {e}", True
    return {"type": "tool_result", "tool_use_id": block["id"], "content": content, "is_error": is_error}


@dataclass
class Run:
    answer: str
    steps: int
    stop: str  # "answer" | "step_limit"
    calls: list[dict[str, Any]] = field(default_factory=list)  # every tool_use block, in order
    results: list[dict[str, Any]] = field(default_factory=list)  # every tool_result block, in order
    log: list[str] = field(default_factory=list)


def run_loop(model: Callable[..., Any], question: str, max_steps: int = MAX_STEPS) -> Run:
    """The request/execute/respond loop until a final answer or max_steps model calls."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    run = Run("", 0, "step_limit")
    defs = [t.definition() for t in TOOLS.values()]
    for step in range(1, max_steps + 1):
        reply = model(SYSTEM, messages, defs)
        run.steps = step
        uses = [b for b in reply.content if b["type"] == "tool_use"]
        run.log.append(f"step {step}: model -> {reply.stop_reason}; " +
                       (", ".join(f"{u['name']}({json.dumps(u['input'])})" for u in uses) or repr(reply.text[:80])))
        if not uses:
            run.answer, run.stop = reply.text, "answer"
            return run
        messages.append({"role": "assistant", "content": reply.content})
        with ThreadPoolExecutor(max_workers=4) as pool:  # several calls in one turn run in parallel
            results = list(pool.map(execute, uses))
        run.calls += uses
        run.results += results
        for u, r in zip(uses, results):
            run.log.append(f"        {u['name']} -> {'ERROR ' if r['is_error'] else ''}{r['content'][:90]}")
        messages.append({"role": "user", "content": results})  # all results of one turn in one user message
    return run


@dataclass
class ScriptedModel:
    """A fake model that returns a fixed list of replies: it tests the loop with no model at all."""

    script: list[list[dict[str, Any]]]
    seen: list[list[dict[str, Any]]] = field(default_factory=list)

    def __call__(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        self.seen.append(copy.deepcopy(messages))
        content = self.script[min(len(self.seen) - 1, len(self.script) - 1)]
        stop = "tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn"
        return Reply(content, stop, 0, 0)


def use(i: int, name: str, **inp: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": inp}


def text(s: str) -> dict[str, Any]:
    return {"type": "text", "text": s}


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


def test_one_call_then_answer() -> None:
    m = ScriptedModel([[use(1, "get_order_status", order_id=1003)], [text("It is on its way.")]])
    r = run_loop(m, "Where is order 1003?")
    assert r.stop == "answer" and r.steps == 2 and r.answer == "It is on its way."
    sent = m.seen[1][-1]["content"][0]  # what the model saw in round 2
    assert sent["tool_use_id"] == "toolu_1" and json.loads(sent["content"])["order_id"] == 1003


def test_invalid_arguments_go_back_as_an_error() -> None:
    m = ScriptedModel([[use(1, "get_order_status", order_id="the last one")],
                       [use(2, "get_order_status", order_id=1003)], [text("Shipped.")]])
    r = run_loop(m, "Where is my order?")
    assert r.results[0]["is_error"] and "valid integer" in r.results[0]["content"]
    assert not r.results[1]["is_error"] and r.stop == "answer"


def test_unknown_tool_and_tool_failure() -> None:
    m = ScriptedModel([[use(1, "cancel_order", order_id=1003), use(2, "calculate_shipping", weight_kg=-1, country="IN")],
                       [text("Sorry.")]])
    r = run_loop(m, "Cancel 1003 and price a parcel")
    assert "unknown tool" in r.results[0]["content"] and "weight_kg must be" in r.results[1]["content"]


def test_parallel_calls_keep_their_ids() -> None:
    m = ScriptedModel([[use(7, "get_order_status", order_id=1001), use(8, "calculate_shipping", weight_kg=1.0, country="GB")],
                       [text("Done.")]])
    r = run_loop(m, "Status of 1001 and shipping 1 kg to GB")
    ids = [b["tool_use_id"] for b in m.seen[1][-1]["content"]]
    assert ids == ["toolu_7", "toolu_8"] and json.loads(r.results[1]["content"])["cost_usd"] == 9.0


def test_step_limit() -> None:
    m = ScriptedModel([[use(1, "search_books", query="dune")]])  # never answers
    r = run_loop(m, "Loop forever", max_steps=3)
    assert r.stop == "step_limit" and r.steps == 3 and len(r.calls) == 3


for test in [test_one_call_then_answer, test_invalid_arguments_go_back_as_an_error, test_unknown_tool_and_tool_failure,
             test_parallel_calls_keep_their_ids, test_step_limit]:
    test()
    print(f"PASS {test.__name__}")
demo = run_loop(ScriptedModel([[use(1, "get_order_status", order_id=1003), use(2, "calculate_shipping", weight_kg=2.0, country="DE")],
                               [text("Order 1003 is ... and shipping is $13.50.")]]), "demo")
print("a scripted run's log:")
print("\n".join(demo.log))

# %%
# The LLM backend (copied into every I1 lab), now with tools: the API takes them natively; the local model gets them
# as text in its system prompt and answers with <tool_call> tags that the adapter parses back into tool_use blocks.
section("the backends: native tools and a prompt-format adapter")
TOOL_FORMAT = """

You can call these tools. Their arguments are JSON schemas:
<tools>
{tools}
</tools>
To call a tool, reply with only this, one line per call:
<tool_call>{{"name": "<tool name>", "arguments": {{<arguments as JSON>}}}}</tool_call>
Tool results come back inside <tool_response> tags. When you have what you need, reply with the answer in plain text."""
EXAMPLE_TURNS = [  # one worked exchange per tool, as earlier turns (the I1.2 lesson): a call, a result, an answer.
    # The ids, titles and numbers are made up and not in the database, so a copied answer is easy to spot.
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
CALL_START = re.compile(r"<tool_call>\s*")
DECODER = json.JSONDecoder()


def to_local_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Render content blocks as text in the local model's format."""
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
    """Text with <tool_call>{...}</tool_call> tags -> content blocks (tool_use blocks, or the text itself).
    After each tag, read the first complete JSON object and ignore whatever follows it."""
    blocks = []
    for k, m in enumerate(CALL_START.finditer(output)):
        try:
            call, _ = DECODER.raw_decode(output, m.end())
        except json.JSONDecodeError:
            continue  # a garbled call is treated as text below
        if isinstance(call, dict) and "name" in call:
            blocks.append({"type": "tool_use", "id": f"toolu_local_{step_id}_{k}", "name": str(call["name"]),
                           "input": call.get("arguments") if isinstance(call.get("arguments"), dict) else {}})
    return blocks or [{"type": "text", "text": output.strip()}]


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
    def __call__(self, system: str | None, messages: list[dict[str, Any]], max_tokens: int,
                 temperature: float, stop: list[str]) -> Reply:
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
        return Reply([{"type": "text", "text": text}], reason, len(full), len(new) + (reason == "end_turn"), best)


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
CASSETTE = Cassette(DATA / "llm_cassettes" / f"i1_4_{os.environ.get('LLM_REPLAY_SOURCE', SOURCE)}.jsonl")
CASSETTE.path.parent.mkdir(parents=True, exist_ok=True)
backend = APIBackend(API_MODEL) if BACKEND == "api" else LocalBackend(LOCAL_MODEL) if BACKEND == "local" else None
USAGE = {"calls": 0, "input": 0, "output": 0, "cached": 0}


def llm_with_tools(system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                   max_tokens: int = 96) -> Reply:
    """One model turn with tools available, through the configured backend or the cassette."""
    request = {"model": API_MODEL if SOURCE == "api" else LOCAL_MODEL, "system": system, "messages": messages,
               "tools": tools, "max_tokens": max_tokens, "temperature": 0.0}
    k = Cassette.key(request)
    if BACKEND == "replay":
        if k not in CASSETTE.records:
            raise SystemExit(f"replay: no recorded response for request {k}; run once with LLM_BACKEND=local first")
        reply = Reply(**CASSETTE.records[k])
    elif BACKEND == "api":
        reply = backend(system, messages, max_tokens, 0.0, [], extra={"tools": tools})
        CASSETTE.put(k, reply)
    else:
        tool_text = "\n".join(json.dumps(t) for t in tools)
        raw = backend(system + TOOL_FORMAT.format(tools=tool_text), EXAMPLE_TURNS + to_local_messages(messages),
                      max_tokens, 0.0, [])
        blocks = parse_tool_calls(raw.text, backend.calls)
        stop = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else raw.stop_reason
        reply = Reply(blocks, stop, raw.input_tokens, raw.output_tokens, raw.cached_tokens)
        CASSETTE.put(k, reply)
    USAGE["calls"] += 1
    USAGE["input"] += reply.input_tokens
    USAGE["output"] += reply.output_tokens
    USAGE["cached"] += reply.cached_tokens
    return reply


print(f"backend {BACKEND}; cassette data/llm_cassettes/{CASSETTE.path.name} holds {len(CASSETTE.records)} recorded responses")
print(f"parse check: {parse_tool_calls('<tool_call>{\"name\": \"search_books\", \"arguments\": {\"query\": \"dune\"}}</tool_call>', 0)}")

# %%
# 15 questions on the real model, each with the tool it should call, an argument check and the fact the answer
# must contain (looked up in the database, so the check is exact).
section("15 questions on the model")
o1003, o1012, o1017 = get_order_status(1003), get_order_status(1012), get_order_status(1017)
QUESTIONS = [  # question, expected tool (None = no tool needed), argument check, fact the answer must contain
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
print(f"order 1003: {o1003['status']}, 1012: {o1012['status']}, 1017: {o1017['status']}")
t_q = time.perf_counter()
outcomes = []
for q, want_tool, arg_ok, fact in QUESTIONS:
    run = run_loop(llm_with_tools, q)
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
    outcomes.append(kind)
    print(f"[{kind:27s}] {q}")
    print(f"    calls {[(c['name'], c['input']) for c in run.calls] or 'none'}; {run.steps} model call(s)")
    print(f"    answer {run.answer[:150]!r}")
print(f"~ 15 questions took {time.perf_counter() - t_q:.0f} s")
counts = {k: outcomes.count(k) for k in ["success", "invented a tool result", "no tool call", "wrong or missing tool",
                                          "invented or wrong arguments", "answer ignores the result", "step limit"]}
print(f"outcomes: {counts}")
print(f"model calls {USAGE['calls']}, input tokens {USAGE['input']:,} ({USAGE['cached']:,} from the prefix cache), "
      f"output tokens {USAGE['output']:,}")

# %%
# Key plot: where the 15 runs ended.
section("key plot")
fig, ax = plt.subplots(figsize=(8, 3.6), dpi=120)
labels = list(counts)
ax.barh(labels[::-1], [counts[k] for k in labels][::-1], hatch="//")
for y, v in enumerate([counts[k] for k in labels][::-1]):
    ax.text(v + 0.1, y, str(v), va="center")
ax.set_xlabel(f"questions (of {len(QUESTIONS)})")
ax.set_xlim(0, len(QUESTIONS))
ax.set_title(f"A 360M model drives the loop badly: the loop must assume mistakes" if BACKEND != "api" else
             f"{API_MODEL} on 15 bookstore questions")
fig.tight_layout()
fig.savefig(IMG / "i1_4_tool_outcomes.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print("saved lessons/I/img/i1_4_tool_outcomes.png")

# %%
# Try this (not graded):
# - Remove EXAMPLE_TURNS from llm_with_tools and re-run: how many runs still produce a parseable <tool_call>?
# - Give get_order_status a vague description ("Gets data.") and watch which questions start failing.
# - Add a write tool (cancel_order) behind a confirmation step, with the database role still read-only: what fails?

# %%
section("done")
admin.close()
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
