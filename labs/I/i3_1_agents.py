# %% [markdown]
# # I3.1 Agents: the tool loop, planning, memory, and when a workflow is better — lab
# Lesson: lessons/I/i3_1_agents.md
# Run: docker compose -f labs/I/docker-compose.yml up -d     (once: Postgres 18 + pgvector on 127.0.0.1:5433)
#      uv run python labs/I/i3_1_agents.py   (CPU, defaults: ~4 min on the first run; ~30 s on later runs, which reuse
#      every recorded model reply. SmolLM2-360M-Instruct, ~720 MB, and all-MiniLM-L6-v2, ~90 MB, download on first use)
# GPU: no
# Backend: LLM_BACKEND=local (default), api (ANTHROPIC_API_KEY in .env; the provider's native tool use), or replay.
#      Replies are recorded in data/llm_cassettes/i3_1_<source>.jsonl; LLM_FRESH=1 ignores the recorded ones.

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
import psycopg
import pydantic
import torch
from pgvector.psycopg import register_vector
from pydantic import ValidationError, create_model

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from sentence_transformers import SentenceTransformer  # noqa: E402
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
OUT = ROOT / "outputs" / "i3_1"  # scratch figures and trajectory logs, gitignored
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
# GPU_SCALE: the 1.7B instruct model on a free T4, all 15 planning tasks and 5 runs per approach (Postgres stays on
# the laptop or runs in the notebook).
GPU_SCALE = False
BACKEND = os.environ.get("LLM_BACKEND", "local")  # local | api | replay
FRESH = os.environ.get("LLM_FRESH") == "1"
LOCAL_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct" if GPU_SCALE else "HuggingFaceTB/SmolLM2-360M-Instruct"
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"  # VERIFY (as of 2026-12)
REVISIONS = {"HuggingFaceTB/SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951",
             "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"}
API_MODEL = os.environ.get("LLM_MODEL", "claude-haiku-5-5")  # VERIFY (as of 2026-12)
# Illustrative prices in US$ per million tokens (input, output), as in I1.1. VERIFY (as of 2026-12) on the pricing
# page. The local model is free; its token counts are priced as if it were the API model.
P_IN, P_OUT = 1.00, 5.00
MAX_STEPS, MAX_TOKENS, MAX_COST_USD, TIMEOUT_S = 6, 20_000, 0.02, 120.0  # the agent's default budget
N_PLAN_TASKS = 15 if GPU_SCALE else 5  # planning comparison: tasks run in both modes
N_RUNS = 5 if GPU_SCALE else 3  # workflow vs agent: runs per question at temperature 0.7
# Local development database from labs/I/docker-compose.yml; throwaway passwords, bound to 127.0.0.1 only.
ADMIN_DSN = os.environ.get("PG_ADMIN_DSN", "postgresql://postgres:course@127.0.0.1:5433/postgres")
READER_DSN = os.environ.get("PG_READER_DSN", "postgresql://bookstore_reader:reader@127.0.0.1:5433/postgres")
MEMORY_DSN = os.environ.get("PG_MEMORY_DSN", "postgresql://agent_memory:memory@127.0.0.1:5433/postgres")
torch.set_num_threads(min(8, os.cpu_count() or 4))
print(f"~ backend {BACKEND}, pydantic {pydantic.__version__}, psycopg {psycopg.__version__}")

# %%
# Data: the I1.4 bookstore (same seed, same rows), a read-only role for the tools, and a memory table in pgvector
# with its own role that can read and insert memories and touch nothing else.
section("data: the bookstore and the memory table")
try:
    admin = psycopg.connect(ADMIN_DSN, autocommit=True, connect_timeout=3)
except psycopg.OperationalError as e:
    raise SystemExit(f"Postgres is not reachable ({e.__class__.__name__}). Start it with:\n"
                     "  docker compose -f labs/I/docker-compose.yml up -d") from e
BOOKS = [  # title, author, topic, price (USD), weight (kg), stock; from labs/I/i1_4_tool_use.py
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
with admin.cursor() as cur:  # the I1.4 schema, built the same way so order numbers and statuses match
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
    cur.execute("""
        DO $$ BEGIN
          IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'bookstore_reader') THEN
            CREATE ROLE bookstore_reader LOGIN PASSWORD 'reader';
          END IF;
          IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'agent_memory') THEN
            CREATE ROLE agent_memory LOGIN PASSWORD 'memory';
          END IF;
        END $$;
        GRANT USAGE ON SCHEMA bookstore TO bookstore_reader;
        GRANT SELECT ON ALL TABLES IN SCHEMA bookstore TO bookstore_reader;
        CREATE EXTENSION IF NOT EXISTS vector;
        DROP SCHEMA IF EXISTS agent CASCADE;
        CREATE SCHEMA agent;
        CREATE TABLE agent.memories (id bigserial PRIMARY KEY, user_id text NOT NULL, fact text NOT NULL,
            embedding vector(384) NOT NULL, created_at timestamptz NOT NULL DEFAULT now());
        CREATE INDEX ON agent.memories (user_id);
        GRANT USAGE ON SCHEMA agent TO agent_memory;
        GRANT SELECT, INSERT ON agent.memories TO agent_memory;
        GRANT USAGE ON SEQUENCE agent.memories_id_seq TO agent_memory;
    """)
    cur.execute("SELECT (SELECT count(*) FROM bookstore.customers), (SELECT count(*) FROM bookstore.books), "
                "(SELECT count(*) FROM bookstore.orders), (SELECT count(*) FROM bookstore.order_items)")
    print("rows: customers %d, books %d, orders %d, order items %d" % cur.fetchone())
with psycopg.connect(MEMORY_DSN, autocommit=True) as mem_con:
    try:
        mem_con.execute("DELETE FROM agent.memories")
    except psycopg.errors.InsufficientPrivilege as e:
        print(f"as agent_memory: DELETE -> {e.__class__.__name__}: {str(e).splitlines()[0]}")
    try:
        mem_con.execute("SELECT count(*) FROM bookstore.orders")
    except psycopg.errors.InsufficientPrivilege as e:
        print(f"as agent_memory: SELECT bookstore.orders -> {e.__class__.__name__}: {str(e).splitlines()[0]}")

# %%
# Worked example by hand: what a run costs, which budget fires first, what trimming keeps, and why a workflow is
# more reliable when its steps are known.
section("worked example by hand")
inputs, outputs = [1020, 1110, 1230], [30, 40, 50]  # three model calls of one run
total = 0
for k, (i, o) in enumerate(zip(inputs, outputs), start=1):
    total += i + o
    print(f"call {k}: in {i} + out {o} = {i + o}; running total {total} tokens")
cost = (sum(inputs) * P_IN + sum(outputs) * P_OUT) / 1e6
print(f"cost = {sum(inputs)} x {P_IN:.2f}/1e6 + {sum(outputs)} x {P_OUT:.2f}/1e6 = ${cost:.6f}")
print(f"token budget 3000: first exceeded after call 3 ({total} > 3000); the check runs after each call, "
      f"so a run overshoots by at most one call")
sizes = [40, 60, 30, 90, 50]  # tokens per message, oldest first; budget 150, keep the newest that fit
kept, used = [], 0
for s in reversed(sizes):
    if used + s > 150:
        break
    kept.insert(0, s)
    used += s
print(f"trim {sizes} to 150 tokens: keep {kept} ({used} tokens), drop the oldest {len(sizes) - len(kept)}")
p_wf, p_ag = 0.95 * 0.90, 0.90 * 0.95 * 0.90
print(f"workflow: classify 0.95 x answer 0.90 = {p_wf:.4f}; agent: tool 0.90 x args 0.95 x answer 0.90 = {p_ag:.4f}")
print(f"all 3 runs right: workflow {p_wf ** 3:.4f}, agent {p_ag ** 3:.4f}")

# %%
# Tools, copied from labs/I/i1_4_tool_use.py: typed functions, a Pydantic model of each function's arguments, and
# execute(), which turns bad input and failures into is_error results.
BASE = {"IN": 3.00, "US": 8.00, "GB": 6.00, "DE": 6.50}  # US$ per parcel
PER_KG = {"IN": 1.00, "US": 4.00, "GB": 3.00, "DE": 3.50}  # US$ per kg


def args_model(fn: Callable[..., Any]) -> type[pydantic.BaseModel]:
    """A Pydantic model of fn's arguments (extra keys forbidden), used both for the schema and for validation."""
    fields = {}
    for name, p in inspect.signature(fn).parameters.items():
        hint = fn.__annotations__[name]
        hint = eval(hint) if isinstance(hint, str) else hint
        fields[name] = (hint, ... if p.default is inspect.Parameter.empty else p.default)
    return create_model(f"{fn.__name__}_args", __config__=pydantic.ConfigDict(extra="forbid"), **fields)


def plain_schema(s: Any) -> Any:
    """Drop the 'title' and 'additionalProperties' keys Pydantic adds."""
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


def make_tool(fn: Callable[..., Any], name: str | None = None) -> Tool:
    return Tool(name or fn.__name__, inspect.getdoc(fn) or "", fn, args_model(fn))


TOOLS = {t.name: t for t in map(make_tool, (search_books, get_order_status, calculate_shipping))}


def execute(block: dict[str, Any], tools: dict[str, Tool]) -> dict[str, Any]:
    """Run one tool_use block -> a tool_result block. Bad input and failures become is_error results, not exceptions."""
    tool = tools.get(block["name"])
    if tool is None:
        content, is_error = f"unknown tool {block['name']!r}; available: {sorted(tools)}", True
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


# %%
# From scratch: the agent. A system prompt with goal, tools and rules; four budgets, each ending the run with its own
# reason; tool errors and repeated calls returned to the model; and a trajectory of every event, written as JSON lines.
section("from scratch: an agent with budgets and a trajectory")
SYSTEM = """GOAL: You are the assistant of an online bookstore. Answer the customer's question correctly and briefly.
TOOLS: search_books (books, prices, stock), get_order_status (an order's status, dates and items), calculate_shipping
(the cost of a parcel). Their exact arguments are attached.
RULES:
1. Never guess an order status, a price, a stock level or a shipping cost: look it up with a tool.
2. You cannot change or cancel orders; say so if asked.
3. If a tool returns an error, fix the arguments and try again once, or tell the customer what went wrong.
4. Stop as soon as you can answer. Answer in one or two sentences."""


@dataclass
class Reply:
    content: list[dict[str, Any]]  # blocks: {"type": "text", "text": ...} or {"type": "tool_use", ...}
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0  # input tokens served from the prompt-prefix cache
    seconds: float = 0.0  # wall-clock time of the call when it was made (kept when the reply is replayed)

    @property
    def text(self) -> str:
        return "".join(b["text"] for b in self.content if b["type"] == "text")


@dataclass
class Budget:
    max_steps: int = MAX_STEPS  # model calls
    max_tokens: int = MAX_TOKENS  # input + output tokens over the whole run
    max_cost_usd: float = MAX_COST_USD
    timeout_s: float = TIMEOUT_S  # wall clock, model calls and tools together


def price(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * P_IN + output_tokens * P_OUT) / 1e6


@dataclass
class Trajectory:
    task: str
    answer: str = ""
    stop: str = "running"  # answer | empty_reply | step_limit | token_budget | cost_budget | timeout
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0  # sum of the model calls' recorded seconds plus tool time
    events: list[dict[str, Any]] = field(default_factory=list)

    def tool_calls(self) -> list[dict[str, Any]]:
        return [e for e in self.events if e["type"] == "tool_call"]

    def write(self, path: Path, run_id: str) -> None:
        """Append every event as one JSON line, tagged with the run id."""
        with path.open("a", encoding="utf-8") as f:
            for e in self.events:
                f.write(json.dumps({"run": run_id, **e}, default=str) + "\n")


ModelFn = Callable[[str, list[dict[str, Any]], list[dict[str, Any]], float, int], Reply]


class Agent:
    """The I1.4 loop with a goal-and-rules system prompt, budgets, error recovery and a trajectory log."""

    def __init__(self, model: ModelFn, tools: dict[str, Tool], system: str = SYSTEM, budget: Budget | None = None,
                 temperature: float = 0.0, clock: Callable[[], float] = time.perf_counter) -> None:
        self.model, self.tools, self.system = model, tools, system
        self.budget, self.temperature, self.clock = budget or Budget(), temperature, clock

    def run(self, task: str, *, seed: int = 0, extra_system: str = "",
            history: list[dict[str, Any]] | None = None) -> Trajectory:
        b, tr, t_start = self.budget, Trajectory(task), self.clock()
        messages: list[dict[str, Any]] = [*(history or []), {"role": "user", "content": task}]
        defs = [t.definition() for t in self.tools.values()]
        seen: dict[tuple[str, str], str] = {}  # (tool, arguments) -> result, to catch repeated calls

        def finish(reason: str) -> Trajectory:
            tr.stop = reason
            tr.events.append({"type": "end", "reason": reason, "steps": tr.steps, "input_tokens": tr.input_tokens,
                              "output_tokens": tr.output_tokens, "cost_usd": round(tr.cost_usd, 6)})
            return tr

        while True:
            if tr.steps >= b.max_steps:
                return finish("step_limit")
            if self.clock() - t_start > b.timeout_s:
                return finish("timeout")
            reply = self.model(self.system + extra_system, messages, defs, self.temperature, seed + tr.steps)
            tr.steps += 1
            tr.input_tokens += reply.input_tokens
            tr.output_tokens += reply.output_tokens
            tr.cost_usd += price(reply.input_tokens, reply.output_tokens)
            tr.seconds += reply.seconds
            uses = [blk for blk in reply.content if blk["type"] == "tool_use"]
            tr.events.append({"type": "model_call", "step": tr.steps, "input_tokens": reply.input_tokens,
                              "output_tokens": reply.output_tokens, "stop_reason": reply.stop_reason,
                              "text": reply.text, "tool_uses": len(uses), "t": round(self.clock() - t_start, 3)})
            if not uses:
                tr.answer = reply.text
                return finish("answer" if reply.text.strip() else "empty_reply")
            if tr.input_tokens + tr.output_tokens > b.max_tokens:
                return finish("token_budget")
            if tr.cost_usd > b.max_cost_usd:
                return finish("cost_budget")
            messages.append({"role": "assistant", "content": reply.content})
            results = []
            for u in uses:
                t_tool = time.perf_counter()
                sig = (u["name"], json.dumps(u["input"], sort_keys=True))
                tr.events.append({"type": "tool_call", "step": tr.steps, "id": u["id"], "name": u["name"],
                                  "input": u["input"]})
                if sig in seen:  # the same call again: answer from the log and nudge, instead of running it twice
                    r = {"type": "tool_result", "tool_use_id": u["id"], "is_error": True,
                         "content": f"repeated call: you already called {u['name']} with these arguments and got "
                                    f"{seen[sig][:200]}. Use that result or call a different tool."}
                else:
                    r = execute(u, self.tools)
                    seen[sig] = r["content"]
                tr.seconds += time.perf_counter() - t_tool
                tr.events.append({"type": "tool_result", "step": tr.steps, "id": u["id"], "is_error": r["is_error"],
                                  "content": r["content"][:500]})
                results.append(r)
            messages.append({"role": "user", "content": results})


@dataclass
class ScriptedModel:
    """A fake model that returns a fixed list of (blocks, input tokens, output tokens); it records what it was sent."""

    script: list[tuple[list[dict[str, Any]], int, int]]
    seen: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                 temperature: float, seed: int) -> Reply:
        self.seen.append({"system": system, "messages": copy.deepcopy(messages)})
        content, n_in, n_out = self.script[min(len(self.seen) - 1, len(self.script) - 1)]
        stop = "tool_use" if any(blk["type"] == "tool_use" for blk in content) else "end_turn"
        return Reply(content, stop, n_in, n_out)


class FakeClock:
    """A clock that moves forward by `tick` seconds every time it is read: timeouts tested without waiting."""

    def __init__(self, tick: float) -> None:
        self.now, self.tick = 0.0, tick

    def __call__(self) -> float:
        self.now += self.tick
        return self.now


def use(i: int, name: str, **inp: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": inp}


def text(s: str) -> dict[str, Any]:
    return {"type": "text", "text": s}


def test_answer_after_one_tool() -> None:
    m = ScriptedModel([([use(1, "get_order_status", order_id=1003)], 500, 20), ([text("Delivered.")], 600, 10)])
    tr = Agent(m, TOOLS).run("Where is order 1003?")
    assert (tr.stop, tr.steps, tr.answer, tr.input_tokens, tr.output_tokens) == ("answer", 2, "Delivered.", 1100, 30)
    assert [e["type"] for e in tr.events] == ["model_call", "tool_call", "tool_result", "model_call", "end"]
    assert "GOAL:" in m.seen[0]["system"] and "RULES:" in m.seen[0]["system"]


def test_each_budget_has_its_own_reason() -> None:
    loop = [([use(1, "search_books", query="dune")], 900, 30), ([use(2, "search_books", query="hobbit")], 900, 30)]
    assert Agent(ScriptedModel(loop), TOOLS, budget=Budget(max_steps=3)).run("x").stop == "step_limit"
    tr = Agent(ScriptedModel(loop), TOOLS, budget=Budget(max_tokens=1500)).run("x")
    assert (tr.stop, tr.steps) == ("token_budget", 2), (tr.stop, tr.steps)  # 930 after call 1, 1860 after call 2
    tr = Agent(ScriptedModel(loop), TOOLS, budget=Budget(max_cost_usd=0.002)).run("x")
    assert (tr.stop, tr.steps) == ("cost_budget", 2)  # $0.00105 after call 1, $0.0021 after call 2
    tr = Agent(ScriptedModel(loop), TOOLS, budget=Budget(timeout_s=25), clock=FakeClock(10.0)).run("x")
    assert tr.stop == "timeout", tr.stop


def test_errors_go_back_and_the_agent_recovers() -> None:
    m = ScriptedModel([([use(1, "get_order_status", order_id="my last order")], 500, 20),
                       ([use(2, "get_order_status", order_id=1003)], 600, 20), ([text("Delivered.")], 700, 10)])
    tr = Agent(m, TOOLS).run("Where is my order?")
    results = [e for e in tr.events if e["type"] == "tool_result"]
    assert results[0]["is_error"] and "valid integer" in results[0]["content"] and not results[1]["is_error"]
    assert tr.stop == "answer"


def test_repeated_call_is_not_run_twice() -> None:
    m = ScriptedModel([([use(1, "get_order_status", order_id=1003)], 500, 20),
                       ([use(2, "get_order_status", order_id=1003)], 600, 20), ([text("Delivered.")], 700, 10)])
    tr = Agent(m, TOOLS).run("Where is order 1003?")
    second = [e for e in tr.events if e["type"] == "tool_result"][1]
    assert second["is_error"] and second["content"].startswith("repeated call")


def test_trajectory_is_written_as_json_lines() -> None:
    path = OUT / "test_trajectory.jsonl"
    path.unlink(missing_ok=True)
    tr = Agent(ScriptedModel([([use(1, "calculate_shipping", weight_kg=2, country="DE")], 500, 20),
                              ([text("$13.50")], 600, 10)]), TOOLS).run("Ship 2 kg to DE?")
    tr.write(path, "test-1")
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 5 and all(x["run"] == "test-1" for x in lines)
    assert json.loads(lines[2]["content"])["cost_usd"] == 13.5 and lines[-1]["reason"] == "answer"


for test in [test_answer_after_one_tool, test_each_budget_has_its_own_reason, test_errors_go_back_and_the_agent_recovers,
             test_repeated_call_is_not_run_twice, test_trajectory_is_written_as_json_lines]:
    test()
    print(f"PASS {test.__name__}")
print("a trajectory, one JSON line per event:")
for line in (OUT / "test_trajectory.jsonl").read_text(encoding="utf-8").splitlines():
    print("  " + re.sub(r', "t": [0-9.]+', "", line)[:150])

# %%
# The LLM backend, copied from labs/I/i1_4_tool_use.py, with three changes: a seed per call (so repeated runs at
# temperature > 0 differ and are still reproducible), the reply's wall-clock seconds, and a stop at "<tool_response>"
# for the local model (I1.4's exercise 2): it can no longer write a tool result itself.
section("the backend")
TOOL_FORMAT = """

You can call these tools. Their arguments are JSON schemas:
<tools>
{tools}
</tools>
To call a tool, reply with only this, one line per call:
<tool_call>{{"name": "<tool name>", "arguments": {{<arguments as JSON>}}}}</tool_call>
Tool results come back inside <tool_response> tags. When you have what you need, reply with the answer in plain text."""
EXAMPLE_TURNS = [  # one worked exchange per tool, as earlier turns (I1.2), with made-up ids, titles and numbers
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
REMEMBER_TURNS = [  # added only when the remember tool is offered (made-up facts, as above)
    {"role": "user", "content": "For future orders: I'm vegetarian and I live in Spain."},
    {"role": "assistant", "content": '<tool_call>{"name": "remember", "arguments": {"fact": "Is vegetarian and lives '
                                     'in Spain."}}</tool_call>'},
    {"role": "user", "content": '<tool_response>{"saved": "Is vegetarian and lives in Spain."}</tool_response>'},
    {"role": "assistant", "content": "Saved: you are vegetarian and live in Spain."},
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
        for blk in m["content"]:
            if blk["type"] == "text":
                parts.append(blk["text"])
            elif blk["type"] == "tool_use":
                parts.append("<tool_call>" + json.dumps({"name": blk["name"], "arguments": blk["input"]}) + "</tool_call>")
            elif blk["type"] == "tool_result":
                parts.append(f"<tool_response>{blk['content']}</tool_response>")
        out.append({"role": m["role"], "content": "\n".join(parts)})
    return out


def parse_tool_calls(output: str, step_id: int) -> list[dict[str, Any]]:
    """Text with <tool_call>{...}</tool_call> tags -> tool_use blocks, or the text itself if there are none."""
    blocks = []
    for k, m in enumerate(CALL_START.finditer(output)):
        try:
            call, _ = DECODER.raw_decode(output, m.end())
        except json.JSONDecodeError:
            continue  # a garbled call is treated as text below
        if isinstance(call, dict) and "name" in call:
            blocks.append({"type": "tool_use", "id": f"toolu_local_{step_id}_{k}", "name": str(call["name"]),
                           "input": call.get("arguments") if isinstance(call.get("arguments"), dict) else {}})
    return blocks or [{"type": "text", "text": output.replace("<tool_response>", "").strip()}]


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
                 temperature: float, stop: list[str], seed: int = 0) -> Reply:
        t_call = time.perf_counter()
        chat = ([{"role": "system", "content": system}] if system else []) + [
            {"role": m["role"], "content": m["content"]} for m in messages]
        full = self.tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=True,
                                            return_dict=True)["input_ids"]
        best, past = 0, None
        for ids, kv in self.cache:
            n = min(len(ids), len(full) - 1)
            diff = np.flatnonzero(np.array(ids[:n]) != np.array(full[:n]))
            lcp = int(diff[0]) if len(diff) else n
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
        gen = torch.Generator().manual_seed(seed)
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
        text_out = self.tok.decode(new, skip_special_tokens=True)
        return Reply([{"type": "text", "text": text_out}], reason, len(full), len(new) + (reason == "end_turn"), best,
                     round(time.perf_counter() - t_call, 3))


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
        t_call = time.perf_counter()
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
                return Reply(d["content"], d["stop_reason"], d["usage"]["input_tokens"], d["usage"]["output_tokens"],
                             d["usage"].get("cache_read_input_tokens") or 0, round(time.perf_counter() - t_call, 3))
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


SOURCE = os.environ.get("LLM_REPLAY_SOURCE", "api" if BACKEND == "api" else "local")
CASSETTE = Cassette(DATA / "llm_cassettes" / f"i3_1_{SOURCE}.jsonl")
CASSETTE.path.parent.mkdir(parents=True, exist_ok=True)
_backend: LocalBackend | APIBackend | None = None
TOK = AutoTokenizer.from_pretrained(LOCAL_MODEL, revision=REVISIONS.get(LOCAL_MODEL))  # token counts for trimming
USAGE = {"calls": 0, "recorded": 0, "input": 0, "output": 0, "cached": 0}


def backend() -> LocalBackend | APIBackend:
    """Load the model on first use, so a run served entirely from the cassette never loads it."""
    global _backend
    if _backend is None:
        _backend = APIBackend(API_MODEL) if BACKEND == "api" else LocalBackend(LOCAL_MODEL)
    return _backend


def llm(system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0, seed: int = 0, max_tokens: int = 96) -> Reply:
    """One model turn (with tools if given), through the cassette or the configured backend."""
    tools = tools or []
    request = {"model": API_MODEL if SOURCE == "api" else LOCAL_MODEL, "system": system, "messages": messages,
               "tools": tools, "max_tokens": max_tokens, "temperature": temperature,
               "seed": seed if temperature > 0 else 0}
    k = Cassette.key(request)
    if k in CASSETTE.records and (BACKEND == "replay" or not FRESH):
        reply = Reply(**CASSETTE.records[k])
        USAGE["recorded"] += 1
    elif BACKEND == "replay":
        raise SystemExit(f"replay: no recorded response for request {k}; run once with LLM_BACKEND=local first")
    elif BACKEND == "api":
        extra = {"tools": tools} if tools else {}
        reply = backend()(system, messages, max_tokens, temperature, [], extra=extra)
        CASSETTE.put(k, reply)
    else:
        if tools:
            tool_text = "\n".join(json.dumps(t) for t in tools)
            shots = EXAMPLE_TURNS + (REMEMBER_TURNS if any(t["name"] == "remember" for t in tools) else [])
            raw = backend()(system + TOOL_FORMAT.format(tools=tool_text), shots + to_local_messages(messages),
                            max_tokens, temperature, ["<tool_response>"], seed)
            blocks = parse_tool_calls(raw.text, USAGE["calls"])
            stop = "tool_use" if any(blk["type"] == "tool_use" for blk in blocks) else raw.stop_reason
            reply = Reply(blocks, stop, raw.input_tokens, raw.output_tokens, raw.cached_tokens, raw.seconds)
        else:
            reply = backend()(system, to_local_messages(messages), max_tokens, temperature, [], seed)
        CASSETTE.put(k, reply)
    USAGE["calls"] += 1
    USAGE["input"] += reply.input_tokens
    USAGE["output"] += reply.output_tokens
    USAGE["cached"] += reply.cached_tokens
    return reply


def model_fn(system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], temperature: float,
             seed: int) -> Reply:
    return llm(system, messages, tools, temperature, seed)


print(f"~ backend {BACKEND}; cassette data/llm_cassettes/{CASSETTE.path.name} holds {len(CASSETTE.records)} recorded replies")
t_demo = time.perf_counter()
demo = Agent(model_fn, TOOLS).run("What is the status of order 1003?")
demo.write(OUT / "trajectories.jsonl", "demo")
print(f"demo run: stop {demo.stop}, {demo.steps} model calls, {demo.input_tokens:,} input + {demo.output_tokens} "
      f"output tokens, ${demo.cost_usd:.5f} at API prices")
print(f"  calls {[(c['name'], c['input']) for c in demo.tool_calls()]}; answer {demo.answer[:120]!r}")
print(f"~ demo run {time.perf_counter() - t_demo:.1f} s (model calls when recorded: {demo.seconds:.1f} s)")

# %%
# Planning: act directly, or first ask for a short plan and then follow it. The tasks need one to three tool calls;
# each has the tools it must call and the facts its answer must contain (looked up in the database).
section("planning: act directly or plan first")
o1003, o1012 = get_order_status(1003), get_order_status(1012)
PLAN_TASKS = [  # task, tools that must be called, regexes the answer must all match; the first 5 are the default
    ("Do you have The Hobbit, and how much does it cost?", {"search_books"}, [r"11\.25"]),
    ("Is Dune in stock, and what does standard shipping cost for one copy (0.4 kg) to Germany?",
     {"search_books", "calculate_shipping"}, [r"\b12\b|in stock", r"7\.9"]),
    ("What is the status of order 1017?", {"get_order_status"}, [get_order_status(1017)["status"]]),
    ("What is the status of order 1003, and what would it cost to ship 1 kg to the UK?",
     {"get_order_status", "calculate_shipping"}, [o1003["status"], r"\b9(\.00?)?\b"]),
    ("How much is express shipping for 2 kg to the US?", {"calculate_shipping"}, [r"\b24(\.00?)?\b"]),
    ("Which books by Ursula Le Guin are in stock right now?", {"search_books"}, [r"Left Hand of Darkness"]),
    ("What is in order 1012, and has it shipped?", {"get_order_status"},
     [o1012["items"][0]["title"].split(":")[0], o1012["status"]]),
    ("Compare the prices of Clean Code and The Pragmatic Programmer.", {"search_books"}, [r"37\.2", r"41\.5"]),
    ("Recommend a statistics book and tell me its price.", {"search_books"}, [r"16\.4"]),
    ("What would standard shipping for 0.5 kg to India cost?", {"calculate_shipping"}, [r"3\.5"]),
    ("Is A Wizard of Earthsea available?", {"search_books"}, [r"not|out of stock|\b0\b|no "]),
    ("Who wrote Designing Data-Intensive Applications, and what does it cost?", {"search_books"},
     [r"Kleppmann", r"45"]),
    ("Check order 9999 for me.", {"get_order_status"}, [r"not found|no order|doesn.t exist|could not|couldn.t"]),
    ("What does express shipping for 3 kg to Germany cost?", {"calculate_shipping"}, [r"25\.5"]),
    ("When was order 1012 shipped, and what would it cost to send 0.5 kg more to India?",
     {"get_order_status", "calculate_shipping"}, [o1012["shipped_on"] or "never", r"3\.5"]),
]
assert len(PLAN_TASKS) == 15
PLAN_SYSTEM = """You plan the work of a bookstore assistant. The tools are: search_books(query), get_order_status(order_id),
calculate_shipping(weight_kg, country, express). Write a plan of at most 3 numbered lines, each naming one tool and its
arguments taken from the question. Do not answer the question and do not call any tool."""


def success(tr: Trajectory, must_call: set[str], facts: list[str]) -> bool:
    called = {c["name"] for c in tr.tool_calls()}
    return tr.stop == "answer" and must_call <= called and all(re.search(f, tr.answer, re.IGNORECASE) for f in facts)


def run_planned(agent: Agent, task: str) -> tuple[Trajectory, str]:
    """Plan-then-act: one call writes the plan, the agent then runs with the plan in its system prompt."""
    plan = llm(PLAN_SYSTEM, [{"role": "user", "content": task}], max_tokens=60)
    tr = agent.run(task, extra_system="\n\nYOUR PLAN (follow it, then answer):\n" + plan.text.strip())
    tr.steps += 1
    tr.input_tokens += plan.input_tokens
    tr.output_tokens += plan.output_tokens
    tr.cost_usd += price(plan.input_tokens, plan.output_tokens)
    tr.seconds += plan.seconds
    return tr, plan.text.strip()


agent = Agent(model_fn, TOOLS)
plan_rows = []
for i, (task, must_call, facts) in enumerate(PLAN_TASKS[:N_PLAN_TASKS]):
    direct = agent.run(task)
    planned, plan_text = run_planned(agent, task)
    direct.write(OUT / "trajectories.jsonl", f"plan-direct-{i}")
    planned.write(OUT / "trajectories.jsonl", f"plan-planned-{i}")
    ok_d, ok_p = success(direct, must_call, facts), success(planned, must_call, facts)
    plan_rows.append((ok_d, ok_p, direct, planned))
    print(f"task {i + 1}: {task}")
    print(f"  direct  {'PASS' if ok_d else 'fail'}: calls {[(c['name'], c['input']) for c in direct.tool_calls()]}, "
          f"{direct.steps} calls, {direct.input_tokens + direct.output_tokens:,} tokens")
    print(f"          answer {direct.answer[:110]!r}")
    print(f"  plan    {plan_text[:120]!r}")
    print(f"  planned {'PASS' if ok_p else 'fail'}: calls {[(c['name'], c['input']) for c in planned.tool_calls()]}, "
          f"{planned.steps} calls, {planned.input_tokens + planned.output_tokens:,} tokens")
    print(f"          answer {planned.answer[:110]!r}")
n_t = len(plan_rows)
for label, j in [("direct", 0), ("plan first", 1)]:
    wins = sum(r[j] for r in plan_rows)
    toks = np.mean([r[2 + j].input_tokens + r[2 + j].output_tokens for r in plan_rows])
    print(f"{label:10s}: {wins}/{n_t} tasks pass, mean {toks:,.0f} tokens per task, "
          f"${np.mean([r[2 + j].cost_usd for r in plan_rows]):.5f} per task at API prices")

# %%
# Short-term memory: a 14-message conversation with facts early on, then a question that needs them. Trim old turns
# to a token budget, or replace them with a running summary, and count what each loses.
section("short-term memory: trim or summarize")
CONV = [
    ("user", "Hi! I'm Chloe and I live in the UK."),
    ("assistant", "Hello Chloe! How can I help you today?"),
    ("user", "I ordered something last month; the order number is 1012."),
    ("assistant", "Thanks, I have noted order 1012. What would you like to know about it?"),
    ("user", "First a different question: I want a good book about databases for someone who knows basic SQL."),
    ("assistant", "Two good choices: Designing Data-Intensive Applications by Martin Kleppmann explains how databases, "
                  "replication and stream processing work, and SQL Performance Explained by Markus Winand is a short, "
                  "practical guide to indexes and how queries are executed."),
    ("user", "Which of those is better if I mostly care about indexes and query speed?"),
    ("assistant", "SQL Performance Explained: it is about indexing from start to finish, with execution plans for "
                  "several databases, while Kleppmann's book is broader and spends more time on distributed systems."),
    ("user", "And something lighter for a holiday, maybe fantasy?"),
    ("assistant", "The Hobbit by J. R. R. Tolkien is a classic and quick to read; A Wizard of Earthsea by Ursula K. Le "
                  "Guin is shorter and quieter, about a young wizard learning the cost of power."),
    ("user", "By the way, I always prefer express shipping."),
    ("assistant", "Noted: you prefer express shipping."),
    ("user", "My book club mentioned Thinking, Fast and Slow. Is it worth reading?"),
    ("assistant", "Yes, if you like psychology: Daniel Kahneman describes two modes of thinking, fast and intuitive "
                  "versus slow and deliberate, and the biases that come from the fast one. It is long but readable."),
]
FINAL_Q = "Before I go: what is my name, what was my order number, which country do I live in, and how do I like my parcels shipped?"
FACTS = {"name": r"Chloe", "order": r"1012", "country": r"\bUK\b|United Kingdom|Britain", "shipping": r"express"}
MEM_SYSTEM = "You are the assistant of an online bookstore. Answer from the conversation; if you do not know, say so."
history = [{"role": r, "content": c} for r, c in CONV]


def n_tokens(messages: list[dict[str, Any]]) -> int:
    """Tokens of a message list in the local model's tokenizer, plus 4 per message for the chat template's markers."""
    return sum(len(TOK.encode(m["content"])) + 4 for m in messages)


def trim(messages: list[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    """Keep the newest whole (user, assistant) pairs that fit in `budget` tokens; drop the oldest first."""
    kept: list[dict[str, Any]] = []
    for i in range(len(messages) - 2, -1, -2):  # walk back one pair at a time
        pair = messages[i:i + 2]
        if n_tokens(kept) + n_tokens(pair) > budget:
            break
        kept = pair + kept
    return kept


def facts_in(s: str) -> list[str]:
    return [k for k, f in FACTS.items() if re.search(f, s, re.IGNORECASE)]


BUDGET = 200
trimmed = trim(history, BUDGET)
dropped = history[:len(history) - len(trimmed)]
print(f"full conversation: {len(history)} messages, {n_tokens(history)} tokens; facts present: {facts_in(json.dumps(history))}")
print(f"trimmed to {BUDGET} tokens: {len(trimmed)} messages, {n_tokens(trimmed)} tokens; "
      f"facts present: {facts_in(json.dumps(trimmed))}")
SUMMARY_SYSTEM = "You write short, exact summaries of conversations for a bookstore's support system."
transcript = "\n".join(f"{m['role']}: {m['content']}" for m in dropped)
summary = llm(SUMMARY_SYSTEM, [{"role": "user", "content": f"<conversation>\n{transcript}\n</conversation>\n"
                                "Summarize the conversation above in at most 50 words. Keep every name, order "
                                "number, country and preference exactly as written."}], max_tokens=80)
print(f"summary of the {len(dropped)} dropped messages ({summary.output_tokens} tokens): {summary.text.strip()!r}")
print(f"facts in the summary: {facts_in(summary.text)}")
contexts = {
    "full": (MEM_SYSTEM, history),
    "trimmed": (MEM_SYSTEM, trimmed),
    "summary": (MEM_SYSTEM + "\n\nSummary of the earlier conversation: " + summary.text.strip(), trimmed),
}
for label, (system, msgs) in contexts.items():
    r = llm(system, [*msgs, {"role": "user", "content": FINAL_Q}], max_tokens=60)
    print(f"{label:8s}: {r.input_tokens:4d} input tokens; answer {r.text.strip()[:130]!r}")
    print(f"          facts in the answer: {facts_in(r.text)}")

# %%
# Long-term memory: facts saved with a `remember` tool into pgvector and retrieved by similarity at the start of the
# next session. The user id comes from the session (the login), never from the model.
section("long-term memory in pgvector")
st = SentenceTransformer(EMBEDDER, revision=REVISIONS.get(EMBEDDER), device=DEVICE)


def embed(s: str) -> FloatArray:
    return st.encode([s], normalize_embeddings=True)[0].astype(np.float64)  # (384,)


def make_remember(user_id: str) -> Tool:
    """A remember tool bound to one user: the model supplies only the fact."""

    def remember(fact: str) -> dict[str, Any]:
        """Save one lasting fact or preference about the customer, in one short sentence, for future conversations."""
        if not 3 <= len(fact) <= 300:
            raise ValueError("fact must be 3 to 300 characters")
        with psycopg.connect(MEMORY_DSN, autocommit=True) as con:  # insert-and-select role, nothing else
            register_vector(con)
            con.execute("INSERT INTO agent.memories (user_id, fact, embedding) VALUES (%s, %s, %s)",
                        [user_id, fact, embed(fact).astype(np.float32)])
        return {"saved": fact}

    return make_tool(remember)


def recall(user_id: str, query: str, k: int = 3, min_similarity: float = 0.2) -> list[tuple[str, float]]:
    """The user's k stored facts most similar to the query (cosine similarity >= min_similarity)."""
    with psycopg.connect(MEMORY_DSN) as con:
        register_vector(con)
        rows = con.execute("SELECT fact, 1 - (embedding <=> %s) AS sim FROM agent.memories WHERE user_id = %s "
                           "ORDER BY embedding <=> %s LIMIT %s",
                           [embed(query).astype(np.float32), user_id, embed(query).astype(np.float32), k]).fetchall()
    return [(f, float(s)) for f, s in rows if s >= min_similarity]


def memory_prompt(user_id: str, first_message: str) -> str:
    facts = recall(user_id, first_message)
    return ("\n\nFACTS ABOUT THIS CUSTOMER FROM EARLIER SESSIONS:\n" + "\n".join(f"- {f}" for f, _ in facts)) if facts else ""


MEMORY_RULE = "\n5. When the customer tells you a lasting fact or preference about themselves, save it with remember."


def test_memory_carries_over_and_stays_per_user() -> None:
    s1 = ScriptedModel([([use(1, "remember", fact="Lives in Germany and always wants express shipping.")], 500, 20),
                        ([text("Saved.")], 600, 5)])
    Agent(s1, {**TOOLS, "remember": make_remember("test-user-1")}, SYSTEM + MEMORY_RULE).run("Remember: DE, express.")
    q = "How much would shipping 2 kg cost me?"
    s2 = ScriptedModel([([text("ok")], 500, 5)])
    Agent(s2, TOOLS).run(q, extra_system=memory_prompt("test-user-1", q))
    assert "express shipping" in s2.seen[0]["system"], s2.seen[0]["system"][-200:]
    s3 = ScriptedModel([([text("ok")], 500, 5)])
    Agent(s3, TOOLS).run(q, extra_system=memory_prompt("test-user-2", q))
    assert "EARLIER SESSIONS" not in s3.seen[0]["system"]  # another user's facts never leak in


test_memory_carries_over_and_stays_per_user()
print("PASS test_memory_carries_over_and_stays_per_user")
for f, s in recall("test-user-1", "How much would shipping 2 kg cost me?"):
    print(f"  recalled for test-user-1 (cosine {s:.3f}): {f!r}")
mem_agent = Agent(model_fn, {**TOOLS, "remember": make_remember("chloe")}, SYSTEM + MEMORY_RULE)
s1 = mem_agent.run("Please remember for next time: I live in Germany and I always want express shipping.")
s1.write(OUT / "trajectories.jsonl", "memory-session-1")
print(f"session 1 (real model): stop {s1.stop}, calls {[(c['name'], c['input']) for c in s1.tool_calls()]}; "
      f"answer {s1.answer[:100]!r}")
print(f"  memories saved for 'chloe': {len(recall('chloe', 'shipping preference country'))}")
# Session 2 runs for test-user-1, whose fact the scripted session saved, so it tests the second half on its own:
# given a recalled fact, does the model use it?
q2 = "How much would it cost to ship a 2 kg parcel to me?"
extra = memory_prompt("test-user-1", q2)
print(f"session 2 (test-user-1) system prompt gets: {extra.strip()!r}")
s2 = Agent(model_fn, TOOLS).run(q2, extra_system=extra)
s2.write(OUT / "trajectories.jsonl", "memory-session-2")
print(f"session 2 (real model): calls {[(c['name'], c['input']) for c in s2.tool_calls()]}; answer {s2.answer[:100]!r}")
print(f"expected: express to DE, 2 kg = (6.50 + 3.50 x 2) x 1.5 = {calculate_shipping(2, 'DE', True)['cost_usd']:.2f}")

# %%
# Workflow versus agent on one task family: a logged-in customer asks about one of their orders. The workflow
# extracts the order number with a regex, classifies the question with one short model call, runs the one right
# query and writes the answer from those facts; the agent gets the tools and decides. 3 runs each at temperature 0.7.
section("workflow versus agent")
ORDER_QS = [  # question, regexes the answer must match
    ("Where is my order 1003?", [o1003["status"]]),
    ("What books are in my order 1012?", [o1012["items"][0]["title"].split(":")[0]]),
    ("When did my order 1012 ship?", [o1012["shipped_on"] or "not"]),
    ("Can you cancel my order 1017?", [r"cannot|can't|can not|unable|not able"]),
]
CLASSIFY_SYSTEM = ("Classify the customer's question about an order. Reply with exactly one word: status, items, "
                   "shipped_date, cancel or other.")
CLASSIFY_SHOTS = [  # few-shot examples as earlier turns (I1.2), with made-up order numbers
    {"role": "user", "content": "Has my order 2001 arrived yet?"}, {"role": "assistant", "content": "status"},
    {"role": "user", "content": "What did I buy in order 2002?"}, {"role": "assistant", "content": "items"},
    {"role": "user", "content": "On which day was order 2003 sent out?"}, {"role": "assistant", "content": "shipped_date"},
    {"role": "user", "content": "Please cancel order 2004."}, {"role": "assistant", "content": "cancel"},
    {"role": "user", "content": "Do you sell gift cards?"}, {"role": "assistant", "content": "other"},
]
LABELS = ["status", "items", "shipped_date", "cancel", "other"]
WF_ANSWER_SYSTEM = "You are a bookstore assistant. Answer the customer's question in one sentence using only these facts."
FIELDS = {"status": ["status"], "items": ["items"], "shipped_date": ["status", "shipped_on"]}
CANCEL_REPLY = "I'm sorry, I cannot cancel orders here; please contact support, who can check whether it is still possible."


@dataclass
class WorkflowRun:
    answer: str
    label: str
    calls: int
    tokens: int
    cost_usd: float
    seconds: float


def workflow(question: str, temperature: float, seed: int) -> WorkflowRun:
    """Regex for the id, one model call to classify, one fixed query, one model call to write the answer."""
    m = re.search(r"\b\d{4}\b", question)
    c = llm(CLASSIFY_SYSTEM, [*CLASSIFY_SHOTS, {"role": "user", "content": question}], temperature=temperature,
            seed=seed, max_tokens=6)
    first = re.split(r"[^a-z_]+", c.text.strip().lower() + " ")[0]  # the first word must be a label, else "other"
    label = first if first in LABELS else "other"
    calls, toks, cost, secs = 1, c.input_tokens + c.output_tokens, price(c.input_tokens, c.output_tokens), c.seconds
    if label == "cancel":
        return WorkflowRun(CANCEL_REPLY, label, calls, toks, cost, secs)
    if m is None or label == "other":
        return WorkflowRun("Could you tell me your 4-digit order number and what you would like to know?", label,
                           calls, toks, cost, secs)
    order = get_order_status(int(m.group()))
    facts = {"order_id": order["order_id"], **{f: order.get(f) for f in FIELDS[label]}} if "error" not in order else order
    a = llm(WF_ANSWER_SYSTEM, [{"role": "user", "content": f"Facts: {json.dumps(facts)}\nQuestion: {question}"}],
            temperature=temperature, seed=seed, max_tokens=60)
    return WorkflowRun(a.text.strip(), label, calls + 1, toks + a.input_tokens + a.output_tokens,
                       cost + price(a.input_tokens, a.output_tokens), secs + a.seconds)


hot_agent = Agent(model_fn, TOOLS, temperature=0.7)
results: dict[str, list[list[float]]] = {"workflow": [], "agent": []}  # per run: [success rate, tokens, cost, seconds]
for run in range(N_RUNS):
    per = {"workflow": [], "agent": []}
    for j, (q, facts) in enumerate(ORDER_QS):
        seed = 100 * run + 10 * j
        wf = workflow(q, 0.7, seed)
        ok_wf = all(re.search(f, wf.answer, re.IGNORECASE) for f in facts)
        tr = hot_agent.run(q, seed=seed)
        tr.write(OUT / "trajectories.jsonl", f"wf-vs-agent-{run}-{j}")
        ok_ag = tr.stop == "answer" and all(re.search(f, tr.answer, re.IGNORECASE) for f in facts)
        per["workflow"].append((ok_wf, wf.tokens, wf.cost_usd, wf.seconds))
        per["agent"].append((ok_ag, tr.input_tokens + tr.output_tokens, tr.cost_usd, tr.seconds))
        if run == 0:
            print(f"{q}")
            print(f"  workflow {'PASS' if ok_wf else 'fail'} [{wf.label}] {wf.answer[:100]!r}")
            print(f"  agent    {'PASS' if ok_ag else 'fail'} {[(c['name'], c['input']) for c in tr.tool_calls()]} "
                  f"{tr.answer[:80]!r}")
    for name in per:
        arr = np.array(per[name], dtype=np.float64)  # (questions, 4)
        results[name].append([arr[:, 0].mean(), arr[:, 1].sum(), arr[:, 2].sum(), arr[:, 3].sum()])
for name, rows in results.items():
    a = np.array(rows)  # (runs, 4)
    print(f"{name:8s}: success per run {[f'{x:.2f}' for x in a[:, 0]]} -> mean {a[:, 0].mean():.2f} "
          f"(sd {a[:, 0].std(ddof=1):.2f}); tokens per run {a[:, 1].mean():,.0f}; ${a[:, 2].mean():.5f} per run")
    print(f"~ {name:8s}: model seconds per run {a[:, 3].mean():.1f} (sd {a[:, 3].std(ddof=1):.1f})")
print(f"~ model calls {USAGE['calls']} ({USAGE['recorded']} from the cassette), input tokens {USAGE['input']:,} "
      f"({USAGE['cached']:,} from the prefix cache), output tokens {USAGE['output']:,}")

# %%
# Key plot: workflow versus agent, success and tokens per run, one dot per run.
section("key plot")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=120)
for ax, col, ylabel in [(axes[0], 0, "success rate per run"), (axes[1], 1, "tokens per run (4 questions)")]:
    for x, (name, marker) in enumerate([("workflow", "o"), ("agent", "s")]):
        vals = np.array(results[name])[:, col]
        ax.bar(x, vals.mean(), width=0.6, alpha=0.35, hatch="//" if x else "")
        ax.scatter(np.full(len(vals), x) + np.linspace(-0.12, 0.12, len(vals)), vals, marker=marker, color="black",
                   zorder=3, label=f"{name} (one marker per run)")
    ax.set_xticks([0, 1], ["workflow", "agent"])
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.05 if col == 0 else None)
axes[0].legend(loc="lower left", fontsize=7)
fig.suptitle("Order questions: the workflow is cheaper, and as accurate or better, when the steps are known")
fig.tight_layout()
fig.savefig(IMG / "i3_1_workflow_vs_agent.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print("saved lessons/I/img/i3_1_workflow_vs_agent.png")

# %%
# Try this (not graded):
# - Set Budget(max_steps=2) for the planning tasks: which tasks now end with step_limit, and is any answer wrong
#   rather than missing?
# - Raise BUDGET in the memory cell until the trimmed context keeps all four facts: how many tokens does that cost
#   on every later turn?
# - Give the workflow a fifth label ("refund") without changing its code path: what does it answer?

# %%
section("done")
admin.close()
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
