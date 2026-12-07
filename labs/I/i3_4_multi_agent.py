# %% [markdown]
# # I3.4 Multi-agent patterns and orchestration — lab
# Lesson: lessons/I/i3_4_multi_agent.md
# Run: docker compose -f labs/I/docker-compose.yml up -d     (once: Postgres 18 + pgvector on 127.0.0.1:5433)
#      uv run python labs/I/i2_3_rag_pipeline.py   (once, earlier: it loads the PostgreSQL docs into rag.chunks)
#      uv run python labs/I/i3_4_multi_agent.py   (CPU, defaults: ~3 min on the first run, ~15 s on later runs, which
#      reuse the recorded model replies; SmolLM2-360M-Instruct, ~720 MB, downloads on first use)
# GPU: no
# Backend: LLM_BACKEND=local (default), api (ANTHROPIC_API_KEY in .env), or replay; replies are recorded in
#      data/llm_cassettes/i3_4_<source>.jsonl and LLM_FRESH=1 ignores them.

# %%
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import re
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
OUT = ROOT / "outputs" / "i3_4"  # scratch figures, gitignored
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
# GPU_SCALE: the 1.7B instruct model on a free T4 and all 8 comparison questions (Postgres stays on the laptop).
GPU_SCALE = False
BACKEND = os.environ.get("LLM_BACKEND", "local")  # local | api | replay
FRESH = os.environ.get("LLM_FRESH") == "1"
LOCAL_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct" if GPU_SCALE else "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISIONS = {"HuggingFaceTB/SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951"}
API_MODEL = os.environ.get("LLM_MODEL", "claude-haiku-5-5")  # VERIFY (as of 2026-12)
P_IN, P_OUT = 1.00, 5.00  # illustrative US$ per million tokens, as in I1.1; VERIFY (as of 2026-12)
N_QUESTIONS = 8 if GPU_SCALE else 4
MAX_ROUNDS = 2  # evaluator-optimizer: at most 2 critique-and-revise rounds
K_SINGLE, K_WORKER = 4, 3  # passages retrieved for the single agent, and for each worker
ADMIN_DSN = os.environ.get("PG_ADMIN_DSN", "postgresql://postgres:course@127.0.0.1:5433/postgres")
torch.set_num_threads(min(8, os.cpu_count() or 4))
print(f"~ backend {BACKEND}, torch {torch.__version__}")

# %%
# Data: the PostgreSQL docs from I2.3, and eight "compare X and Y" questions. Each has a checklist of facts that a good
# answer states, written from the docs' own sentences (checked by hand against rag.chunks), so quality is scored
# without a model.
section("data: comparison questions and their checklists")
try:
    conn = psycopg.connect(ADMIN_DSN, autocommit=True, connect_timeout=3)
except psycopg.OperationalError as e:
    raise SystemExit(f"Postgres is not reachable ({e.__class__.__name__}). Start it with:\n"
                     "  docker compose -f labs/I/docker-compose.yml up -d") from e
if conn.execute("SELECT to_regclass('rag.chunks')").fetchone()[0] is None:
    raise SystemExit("rag.chunks does not exist yet. Run: uv run python labs/I/i2_3_rag_pipeline.py")
QUESTIONS = [  # question, [(fact, regex)], the page that states the facts
    ("Compare the json and jsonb data types.", [
        ("json stores an exact copy of the input text", r"exact copy|stores? (the )?(input )?text|as text|reparse"),
        ("jsonb is stored in a decomposed binary format", r"binary|decomposed"),
        ("jsonb is slower to input but faster to process", r"faster to process|faster|slower to input|no reparsing"),
        ("jsonb supports indexing", r"index")], "datatype-json"),
    ("Compare GIN and GiST indexes for full-text search.", [
        ("GIN is the preferred text search index type", r"preferred"),
        ("GIN is an inverted index with an entry per word", r"inverted|each word|lexeme"),
        ("GiST is lossy and can return false matches", r"lossy|false match"),
        ("GiST matches are rechecked against the table row", r"recheck|check the (actual )?table row")], "textsearch-indexes"),
    ("Compare stored and virtual generated columns.", [
        ("a stored column is computed when it is written", r"(computed|calculated).{0,25}(writ|insert|updat)|on write"),
        ("a stored column occupies storage", r"occup\w* (storage|space)|stored on disk|takes (up )?(storage|space)"),
        ("a virtual column is computed when it is read", r"(computed|calculated).{0,25}\bread|on read"),
        ("a virtual column occupies no storage", r"no storage|not stored|occup\w* no|without storage")],
     "ddl-generated-columns"),
    ("Compare standard VACUUM with VACUUM FULL.", [
        ("VACUUM FULL can reclaim more disk space", r"reclaim more|more (disk )?space"),
        ("VACUUM FULL runs much more slowly", r"slow"),
        ("standard VACUUM can run alongside normal database operations", r"parallel with|concurrent|alongside|while"),
        ("VACUUM FULL takes an exclusive lock on the table", r"exclusive lock|ACCESS EXCLUSIVE|locks? the table")],
     "routine-vacuuming"),
    ("Compare the numeric and double precision types.", [
        ("numeric is exact", r"\bexact\b|arbitrary precision|user-specified precision"),
        ("double precision is inexact", r"inexact|approximate|rounding"),
        ("double precision has about 15 decimal digits of precision", r"15 (decimal )?digits"),
        ("numeric is slower", r"slow")], "datatype-numeric"),
    ("Compare the Read Committed and Serializable isolation levels.", [
        ("Read Committed is the default", r"default"),
        ("a Read Committed query sees data committed before it began", r"committed before (the|each|it)"),
        ("Serializable emulates serial execution", r"serial(ly)? (transaction )?execution|one after another|as if"),
        ("Serializable transactions must be ready to retry", r"retry|serializ\w* failure")], "transaction-iso"),
    ("Compare timestamp without time zone and timestamp with time zone.", [
        ("timestamptz is stored internally as UTC", r"UTC"),
        ("timestamptz output is converted to the current time zone", r"convert"),
        ("a time zone in input for timestamp without time zone is ignored", r"ignor")], "datatype-datetime"),
    ("Compare B-tree and hash indexes.", [
        ("B-tree is the default index type", r"default"),
        ("B-tree fits the most common situations", r"most common|range|sort"),
        ("hash indexes store a 32-bit hash code", r"32-bit|hash code"),
        ("hash indexes handle only simple equality", r"equality")], "indexes-types"),
]
QUESTIONS = QUESTIONS[:N_QUESTIONS]
OR_QUERY = "to_tsquery('simple', replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | '))"  # I2.2


@dataclass
class Passage:
    slug: str
    heading: str
    text: str


def retrieve(query: str, k: int) -> list[Passage]:
    """Full-text search over rag.chunks (the half of P7's hybrid search that needs no embedder), top k."""
    rows = conn.execute(f"SELECT d.slug, c.heading_path, c.text FROM rag.chunks c JOIN rag.documents d ON "
                        f"d.id = c.document_id, {OR_QUERY} q WHERE c.tsv @@ q ORDER BY ts_rank(c.tsv, q) DESC, c.id "
                        f"LIMIT %(k)s", {"q": query, "k": k}).fetchall()
    return [Passage(s, h, " ".join(t.split())[:500]) for s, h, t in rows]


for q, facts, slug in QUESTIONS:
    got = [p.slug for p in retrieve(q, K_SINGLE)]
    print(f"{q} ({len(facts)} facts, page {slug}); single-agent retrieval: {got}")

# %%
# Worked example by hand: latency and tokens of orchestrator-workers against one call, and errors that compound.
section("worked example by hand")
lat = {"decompose": 1.0, "worker": 3.0, "merge": 2.0, "single": 3.0}  # seconds per call, made up but typical
n_w = 3
print(f"single agent: 1 call = {lat['single']:.1f} s")
print(f"orchestrator, workers in sequence: {lat['decompose']:.1f} + {n_w} x {lat['worker']:.1f} + {lat['merge']:.1f} = "
      f"{lat['decompose'] + n_w * lat['worker'] + lat['merge']:.1f} s")
print(f"orchestrator, workers in parallel: {lat['decompose']:.1f} + max({lat['worker']:.1f}, ...) + {lat['merge']:.1f} = "
      f"{lat['decompose'] + lat['worker'] + lat['merge']:.1f} s")
tok = {"single": 1500, "decompose": 200, "worker": 1000, "merge": 900}
total = tok["decompose"] + n_w * tok["worker"] + tok["merge"]
print(f"tokens: single {tok['single']}; orchestrator {tok['decompose']} + {n_w} x {tok['worker']} + {tok['merge']} = "
      f"{total} (x{total / tok['single']:.2f})")
s_w = 0.9
print(f"every one of {n_w} workers right at {s_w}: {s_w:.1f}^{n_w} = {s_w ** n_w:.3f}; with the decompose and merge "
      f"steps also at {s_w}: {s_w ** (n_w + 2):.3f}")
c_crit, c_rev, p_stop = 300, 1200, 0.5
per_round = c_crit + (1 - p_stop) * c_rev  # the critic always runs; the revision only if it does not say OK
print(f"evaluator-optimizer, at most 2 rounds, critic {c_crit} + revise {c_rev} tokens, critic says OK with p = "
      f"{p_stop}: per round {c_crit} + {1 - p_stop} x {c_rev} = {per_round:.0f}; round 2 runs with p {1 - p_stop}: "
      f"expected extra = {per_round:.0f} x (1 + {1 - p_stop}) = {per_round * (2 - p_stop):.0f} tokens "
      f"(at most {2 * (c_crit + c_rev)})")

# %%
# From scratch with asyncio: an orchestrator that fans out to workers and gathers their results. With a fake model
# that sleeps, parallel workers take the time of the slowest one, not the sum; a semaphore caps how many run at
# once (the API's rate limit, or your budget).
section("from scratch: fan-out and gather with asyncio")


async def fake_call(name: str, seconds: float, log: list[str]) -> str:
    log.append(f"start {name}")
    await asyncio.sleep(seconds)
    log.append(f"end {name}")
    return f"answer from {name}"


async def orchestrate(subs: list[str], seconds: float, limit: int | None) -> tuple[list[str], float, list[str]]:
    log: list[str] = []
    sem = asyncio.Semaphore(limit or len(subs))

    async def worker(s: str) -> str:
        async with sem:
            return await fake_call(s, seconds, log)

    t = time.perf_counter()
    answers = await asyncio.gather(*(worker(s) for s in subs))  # results come back in the order of subs
    return answers, time.perf_counter() - t, log


subs = ["worker A", "worker B", "worker C"]
seq_t = 0.0
for s_ in subs:
    t_ = time.perf_counter()
    asyncio.run(fake_call(s_, 0.2, []))
    seq_t += time.perf_counter() - t_
answers, par_t, log = asyncio.run(orchestrate(subs, 0.2, None))
_, lim_t, log2 = asyncio.run(orchestrate(subs, 0.2, 2))
print(f"gather keeps order: {answers}")
print(f"start/end order with no limit: {log}")
print(f"start/end order with Semaphore(2): {log2}")
assert seq_t / par_t > 2.0 and lim_t / par_t > 1.5, (seq_t, par_t, lim_t)
print("3 workers of 0.2 s: parallel takes about the time of one; Semaphore(2) about two; sequential about three: OK")
print(f"~ sequential {seq_t:.2f} s, parallel {par_t:.2f} s, Semaphore(2) {lim_t:.2f} s")

# %%
# The model backend (copied from labs/I/i3_1_agents.py, without tools). One local model can run one call at a time,
# so the local backend holds a lock: asyncio still overlaps retrieval, but model calls run one after another. With the
# API, the same code overlaps the calls; the lab reports both wall clocks from the recorded seconds.
section("the backend")


@dataclass
class Reply:
    content: list[dict[str, Any]]
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    seconds: float = 0.0

    @property
    def text(self) -> str:
        return "".join(b["text"] for b in self.content if b["type"] == "text")


class LocalBackend:
    """A small instruct model in-process, with automatic prompt-prefix caching; one call at a time."""

    def __init__(self, name: str) -> None:
        self.tok = AutoTokenizer.from_pretrained(name, revision=REVISIONS.get(name))
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=REVISIONS.get(name),
                                                          dtype=torch.float32).to(DEVICE).eval()
        self.eos = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.cache: list[tuple[list[int], Any]] = []
        self.lock = threading.Lock()

    @torch.no_grad()
    def __call__(self, system: str, messages: list[dict[str, Any]], max_tokens: int) -> Reply:
        with self.lock:
            t_call = time.perf_counter()
            chat = [{"role": "system", "content": system}, *messages]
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
                    past.crop(-extra)
            else:
                best, past = 0, None
            out = self.model(input_ids=torch.tensor([full[best:]], device=DEVICE), past_key_values=past, use_cache=True)
            self.cache = [*self.cache, (full, copy.deepcopy(out.past_key_values))][-4:]
            new: list[int] = []
            reason = "max_tokens"
            for _ in range(max_tokens):
                nxt = int(out.logits[0, -1].argmax())  # greedy (temperature 0)
                if nxt == self.eos:
                    reason = "end_turn"
                    break
                new.append(nxt)
                out = self.model(input_ids=torch.tensor([[nxt]], device=DEVICE), past_key_values=out.past_key_values,
                                 use_cache=True)
            return Reply([{"type": "text", "text": self.tok.decode(new, skip_special_tokens=True)}], reason, len(full),
                         len(new) + (reason == "end_turn"), best, round(time.perf_counter() - t_call, 3))


class APIBackend:
    """The provider's Messages API over raw HTTP (I1.1), with retries on 429, 5xx and timeouts."""

    def __init__(self, model: str) -> None:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise SystemExit("LLM_BACKEND=api needs ANTHROPIC_API_KEY (put it in .env at the repository root).")
        self.model = model
        self.http = httpx.Client(base_url="https://api.anthropic.com", timeout=httpx.Timeout(60.0, connect=5.0),
                                 headers={"x-api-key": key, "anthropic-version": "2023-06-01"})

    def __call__(self, system: str, messages: list[dict[str, Any]], max_tokens: int) -> Reply:
        t_call = time.perf_counter()
        body = {"model": self.model, "max_tokens": max_tokens, "messages": messages, "temperature": 0.0, "system": system}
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


SOURCE = os.environ.get("LLM_REPLAY_SOURCE", "api" if BACKEND == "api" else "local")
CASSETTE_PATH = DATA / "llm_cassettes" / f"i3_4_{SOURCE}.jsonl"
CASSETTE_PATH.parent.mkdir(parents=True, exist_ok=True)
RECORDS = {r["key"]: r["reply"] for r in map(json.loads, CASSETTE_PATH.read_text(encoding="utf-8").splitlines())} \
    if CASSETTE_PATH.exists() else {}
CASSETTE_LOCK = threading.Lock()
_backend: Any = None
USAGE = {"calls": 0, "recorded": 0}


def llm(system: str, user: str, max_tokens: int) -> Reply:
    """One model call (no tools), through the cassette or the configured backend. Thread-safe."""
    global _backend
    messages = [{"role": "user", "content": user}]
    request = {"model": API_MODEL if SOURCE == "api" else LOCAL_MODEL, "system": system, "messages": messages,
               "max_tokens": max_tokens}
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:24]
    with CASSETTE_LOCK:
        USAGE["calls"] += 1
        if key in RECORDS and (BACKEND == "replay" or not FRESH):
            USAGE["recorded"] += 1
            return Reply(**RECORDS[key])
        if BACKEND == "replay":
            raise SystemExit(f"replay: no recorded response for request {key}; run once with LLM_BACKEND=local first")
        if _backend is None:
            _backend = APIBackend(API_MODEL) if BACKEND == "api" else LocalBackend(LOCAL_MODEL)
    reply = _backend(system, messages, max_tokens)
    with CASSETTE_LOCK:
        RECORDS[key] = reply.__dict__
        with CASSETTE_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "reply": reply.__dict__}) + "\n")
    return reply


async def allm(system: str, user: str, max_tokens: int) -> Reply:
    """The same call from async code: it runs in a worker thread, so the event loop keeps going meanwhile."""
    return await asyncio.to_thread(llm, system, user, max_tokens)


print(f"~ backend {BACKEND}; cassette data/llm_cassettes/{CASSETTE_PATH.name} holds {len(RECORDS)} recorded replies")

# %%
# Three ways to answer "compare X and Y": one RAG call; orchestrator-workers (decompose, workers answer the parts in
# parallel with their own retrieval, merge); and evaluator-optimizer (a critic call, then a revision, at most 2 rounds).
section("single agent, orchestrator-workers, evaluator-optimizer")
ANSWER_SYSTEM = ("You answer questions about PostgreSQL 18 using only the sources given. Cite the source slug in "
                 "brackets after each claim, like [sql-vacuum]. Answer in at most 4 sentences.")
DECOMPOSE_SYSTEM = ("Split a comparison question into exactly two short questions, one about each thing being "
                    "compared. Write one question per line and nothing else.")
MERGE_SYSTEM = ("Combine the findings into one comparison of at most 4 sentences. Keep the [slug] citations exactly "
                "as they appear and add no facts that are not in the findings.")
CRITIC_SYSTEM = ("You review an answer against its sources. List at most 3 specific problems: comparison points the "
                 "sources support but the answer misses, or claims the sources do not support. If there are none, "
                 "reply with exactly OK.")


def sources_text(ps: list[Passage]) -> str:
    return "\n".join(f"[{p.slug}] {p.heading}: {p.text}" for p in ps)


@dataclass
class Result:
    answer: str
    passages: list[Passage]
    calls: list[Reply] = field(default_factory=list)
    wall_parallel: float = 0.0  # seconds if independent calls overlapped (the API case), from recorded times
    notes: list[str] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return sum(c.input_tokens + c.output_tokens for c in self.calls)

    @property
    def cost(self) -> float:
        return sum(c.input_tokens * P_IN + c.output_tokens * P_OUT for c in self.calls) / 1e6

    @property
    def wall_sequential(self) -> float:
        return sum(c.seconds for c in self.calls)


def coverage(answer: str, facts: list[tuple[str, str]]) -> float:
    return float(np.mean([bool(re.search(rx, answer, re.IGNORECASE)) for _, rx in facts]))


def citations_ok(r: Result) -> bool:
    """At least one [slug] citation, and every cited slug was among the passages actually retrieved."""
    cited = set(re.findall(r"\[([a-z0-9-]+)\]", r.answer))
    return bool(cited) and cited <= {p.slug for p in r.passages}


def single_agent(q: str) -> Result:
    ps = retrieve(q, K_SINGLE)
    a = llm(ANSWER_SYSTEM, f"Sources:\n{sources_text(ps)}\n\nQuestion: {q}", 100)
    return Result(a.text.strip(), ps, [a], a.seconds)


async def orchestrator_workers(q: str) -> Result:
    d = await allm(DECOMPOSE_SYSTEM, q, 40)
    parts = [re.sub(r"^\s*(\d+[.)]|-)\s*", "", x).strip() for x in d.text.splitlines() if x.strip()][:3]
    notes = [] if len(parts) >= 2 else ["decompose gave fewer than 2 parts; fell back to the whole question"]
    parts = parts if len(parts) >= 2 else [q]

    async def worker(sub: str) -> tuple[Reply, list[Passage]]:
        ps = await asyncio.to_thread(retrieve, sub, K_WORKER)  # each worker has its own retrieval and context
        return await allm(ANSWER_SYSTEM, f"Sources:\n{sources_text(ps)}\n\nQuestion: {sub}", 60), ps

    done = await asyncio.gather(*(worker(p) for p in parts))
    findings = "\n".join(f"- {sub}: {r.text.strip()}" for sub, (r, _) in zip(parts, done))
    m = await allm(MERGE_SYSTEM, f"Question: {q}\nFindings:\n{findings}", 100)
    passages = [p for _, ps in done for p in ps]
    wall_par = d.seconds + max(r.seconds for r, _ in done) + m.seconds
    return Result(m.text.strip(), passages, [d, *(r for r, _ in done), m], wall_par, notes + [f"parts {parts}"])


def evaluator_optimizer(q: str, first: Result) -> tuple[Result, int]:
    """Critique and revise the single agent's answer, at most MAX_ROUNDS times; stop when the critic says OK."""
    answer, calls, rounds = first.answer, list(first.calls), 0
    src = sources_text(first.passages)
    for _ in range(MAX_ROUNDS):
        c = llm(CRITIC_SYSTEM, f"Sources:\n{src}\n\nQuestion: {q}\nAnswer: {answer}", 50)
        calls.append(c)
        if c.text.strip().upper().startswith("OK"):
            break
        rounds += 1
        r = llm(ANSWER_SYSTEM, f"Sources:\n{src}\n\nQuestion: {q}\nDraft answer: {answer}\nProblems: {c.text.strip()}\n"
                               "Rewrite the answer fixing these problems.", 100)
        calls.append(r)
        answer = r.text.strip()
    res = Result(answer, first.passages, calls)
    res.wall_parallel = res.wall_sequential  # every call depends on the one before: nothing can overlap
    return res, rounds


rows: list[dict[str, Any]] = []
for q, facts, slug in QUESTIONS:
    single = single_agent(q)
    orch = asyncio.run(orchestrator_workers(q))
    evo, rounds = evaluator_optimizer(q, single)
    print(q)
    for name, r in [("single", single), ("orchestrator", orch), ("eval-optimizer", evo)]:
        cov = coverage(r.answer, facts)
        rows.append({"q": q, "method": name, "coverage": cov, "citations_ok": citations_ok(r), "tokens": r.tokens,
                     "cost": r.cost, "calls": len(r.calls), "wall_seq": r.wall_sequential, "wall_par": r.wall_parallel})
        extra = f", {rounds} revision round(s)" if name == "eval-optimizer" else ""
        print(f"  {name:14s}: coverage {cov:.2f}, citations ok {citations_ok(r)}, {len(r.calls)} calls, "
              f"{r.tokens:,} tokens{extra}")
        print(f"                  {r.answer[:150]!r}")
        if name == "orchestrator":
            print(f"                  {'; '.join(r.notes)[:150]}")
print(f"{'method':14s} coverage  citations  calls  tokens  cost$ (API prices)")
summary = {}
for name in ["single", "orchestrator", "eval-optimizer"]:
    rs = [r for r in rows if r["method"] == name]
    summary[name] = {k: float(np.mean([r[k] for r in rs])) for k in ["coverage", "citations_ok", "calls", "tokens",
                                                                       "cost", "wall_seq", "wall_par"]}
    s = summary[name]
    print(f"{name:14s} {s['coverage']:.2f}      {s['citations_ok']:.2f}       {s['calls']:.1f}   {s['tokens']:6,.0f}  "
          f"{s['cost']:.5f}")
for name, s in summary.items():
    print(f"~ {name:14s}: mean model seconds {s['wall_seq']:.1f} one call at a time, {s['wall_par']:.1f} if "
          f"independent calls overlapped")
print(f"~ model calls {USAGE['calls']} ({USAGE['recorded']} from the cassette)")

# %%
# Key plot: answer quality (fact coverage) against tokens, one marker per question and method.
section("key plot")
fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
for name, marker in [("single", "o"), ("orchestrator", "s"), ("eval-optimizer", "^")]:
    rs = [r for r in rows if r["method"] == name]
    ax.scatter([r["tokens"] for r in rs], [r["coverage"] for r in rs], marker=marker, alpha=0.6, label=name)
    ax.scatter([summary[name]["tokens"]], [summary[name]["coverage"]], marker=marker, s=160, edgecolor="black",
               facecolor="none")
ax.set_xlabel("tokens per question (input + output)")
ax.set_ylabel("fact coverage (share of checklist facts stated)")
ax.set_ylim(-0.05, 1.05)
ax.legend(loc="best", fontsize=8, title="large outline = mean", title_fontsize=7)
ax.set_title("More agents, more tokens: quality must rise to pay for them")
fig.tight_layout()
fig.savefig(IMG / "i3_4_quality_vs_tokens.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print("saved lessons/I/img/i3_4_quality_vs_tokens.png")

# %%
# Try this (not graded):
# - Give the orchestrator a fixed decomposition (split on " and ") instead of a model call: does coverage change?
# - Raise MAX_ROUNDS to 4: does the critic ever say OK, and what happens to tokens?
# - Give each worker K_WORKER = 6 passages: does more context per worker help or drown the small model?

# %%
section("done")
conn.close()
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
