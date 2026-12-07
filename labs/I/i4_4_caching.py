# %% [markdown]
# # I4.4 Caching: exact, prompt and semantic caching, and what each saves — lab
# Lesson: lessons/I/i4_4_caching.md
# Run: docker compose -f labs/I/docker-compose.yml up -d     (once: Postgres 18 + pgvector on 127.0.0.1:5433)
#      uv run python labs/I/i4_5_observability.py  (first: it writes the traces this lab reads)
#      uv run python labs/I/i4_4_caching.py        (CPU, defaults: ~1.5 min on the first run, which makes 8 short
#      model calls to time the prompt cache; ~30 s on later runs)
# GPU: no
# Backend: LLM_BACKEND=local (default), api (ANTHROPIC_API_KEY in .env), or replay. New calls go to
#      data/llm_cassettes/i4_<source>.jsonl.

# %%
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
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
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ValidationError, ValidationInfo, field_validator

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=UserWarning)
from sentence_transformers import SentenceTransformer  # noqa: E402
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402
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
OUT = ROOT / "outputs" / "i4_4"  # scratch figures, gitignored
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
# GPU_SCALE: nothing here needs a GPU; the larger setting only replays more traffic.
GPU_SCALE = False
BACKEND = os.environ.get("LLM_BACKEND", "local")  # local | api | replay
FRESH = os.environ.get("LLM_FRESH") == "1"
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"  # VERIFY (as of 2026-12)
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"  # VERIFY (as of 2026-12)
LOCAL_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct" if GPU_SCALE else "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISIONS = {"sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
             "cross-encoder/ms-marco-MiniLM-L6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
             "HuggingFaceTB/SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951"}
API_MODEL = os.environ.get("LLM_MODEL", "claude-haiku-5-5")  # VERIFY (as of 2026-12)
N_RETRIEVE, N_RERANK, CONTEXT_BUDGET, MAX_ANSWER, RRF_K = 30, 6, 1200, 80, 60  # I2.3's settings, unchanged
PRICES = {"input": 1.00, "output": 5.00}  # illustrative US$ per million tokens, as in I1.1; VERIFY (as of 2026-12)
# Prompt caching as one provider prices it (explicit cache breakpoints): writing a prefix costs 1.25x the input
# price, reading it 0.1x, and a prefix must be at least ~1,024 tokens to be cached. Other providers cache
# automatically with different discounts and minimums. VERIFY (as of 2026-12) all four numbers for your provider.
CACHE_WRITE, CACHE_READ, CACHE_MIN_TOKENS = 1.25, 0.10, 1024
N_TRAFFIC = 3000 if GPU_SCALE else 300  # requests in the replayed traffic
PROMPT_VERSION = "rag-v1"
ADMIN_DSN = os.environ.get("PG_ADMIN_DSN", "postgresql://postgres:course@127.0.0.1:5433/postgres")
torch.set_num_threads(min(12, os.cpu_count() or 4))
print(f"~ backend {BACKEND}, torch {torch.__version__}")

# %%
# Shared pieces, copied from labs/I/i4_1_guardrails.py (and from I2.3 before it): golden set, labels, connection,
# embedder, retrieval, reranking, context assembly, the LLM backend and the answer format. They must match I2.3
# exactly for the recorded answers to be reused.
def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


GOLDEN = [json.loads(x) for x in (ROOT / "labs" / "I" / "rag" / "golden_pgdocs.jsonl").read_text(encoding="utf-8")
          .splitlines() if x.strip()]
DEV = [g for g in GOLDEN if g.get("split", "dev") == "dev"]
LABELS = {x["id"]: x for x in map(json.loads, (ROOT / "labs" / "I" / "rag" / "labels_dev_local.jsonl")
                                      .read_text(encoding="utf-8").splitlines()) if x}
try:
    conn = psycopg.connect(ADMIN_DSN, autocommit=True, connect_timeout=3)
except psycopg.OperationalError as e:
    raise SystemExit(f"Postgres is not reachable ({e.__class__.__name__}). Start it with:\n"
                     "  docker compose -f labs/I/docker-compose.yml up -d") from e
register_vector(conn)
if not conn.execute("SELECT to_regclass('rag.chunks')").fetchone()[0]:
    raise SystemExit("rag.chunks does not exist: run labs/I/i2_3_rag_pipeline.py first (it ingests the corpus).")
st = SentenceTransformer(EMBEDDER, revision=REVISIONS.get(EMBEDDER), device=DEVICE)
OR_QUERY = "to_tsquery('simple', replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | '))"
HYBRID_SQL = f"""
WITH vec AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> %(v)s, id) AS rank
    FROM rag.chunks ORDER BY embedding <=> %(v)s, id LIMIT %(k)s
), fts AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank(tsv, q) DESC, id) AS rank
    FROM rag.chunks, {OR_QUERY} q WHERE tsv @@ q ORDER BY ts_rank(tsv, q) DESC, id LIMIT %(k)s
), fused AS (
    SELECT id, sum(1.0 / ({RRF_K} + rank)) AS score
    FROM (SELECT * FROM vec UNION ALL SELECT * FROM fts) both_lists GROUP BY id
)
SELECT c.id, d.id, d.slug, d.title, c.ordinal, c.heading_path, c.text, f.score
FROM fused f JOIN rag.chunks c ON c.id = f.id JOIN rag.documents d ON d.id = c.document_id
ORDER BY f.score DESC, c.id LIMIT %(k)s
"""


@dataclass
class Hit:
    chunk_id: int
    doc_id: int
    slug: str
    title: str
    ordinal: int
    heading_path: str
    text: str
    score: float

    @property
    def label(self) -> str:
        return f"d{self.doc_id}:c{self.ordinal}"


def retrieve(question: str, k: int = N_RETRIEVE) -> list[Hit]:
    v = st.encode([question], normalize_embeddings=True)[0]
    return [Hit(*row[:7], float(row[7])) for row in conn.execute(HYBRID_SQL, {"v": v, "q": question, "k": k})]


ce_tok = AutoTokenizer.from_pretrained(RERANKER, revision=REVISIONS.get(RERANKER))
ce_model = AutoModelForSequenceClassification.from_pretrained(RERANKER, revision=REVISIONS.get(RERANKER)).eval()


@torch.no_grad()
def rerank(question: str, hits: list[Hit], n: int = N_RERANK) -> list[Hit]:
    passages = [h.heading_path + "\n" + h.text for h in hits]
    enc = ce_tok([question] * len(passages), passages, padding=True, truncation="only_second", max_length=512,
                 return_tensors="pt")
    s = ce_model(**enc).logits[:, 0].double().numpy()
    order = np.argsort(-s, kind="stable")[:n]
    return [Hit(**{**hits[i].__dict__, "score": float(s[i])}) for i in order]


gen_tok = AutoTokenizer.from_pretrained(LOCAL_MODEL, revision=REVISIONS.get(LOCAL_MODEL))


def overlap_len(a: str, b: str, max_chars: int = 400) -> int:
    for n in range(min(len(a), len(b), max_chars), 0, -1):
        if a.endswith(b[:n]):
            return n
    return 0


@dataclass
class Context:
    text: str
    ids: list[str]
    tokens: int
    dropped: list[str] = field(default_factory=list)


def assemble(hits: list[Hit], budget: int = CONTEXT_BUDGET) -> Context:
    chosen, used, dropped = [], 0, []
    for h in hits:
        n = len(gen_tok(h.text, add_special_tokens=False)["input_ids"]) + 12
        if used + n <= budget:
            chosen.append(h)
            used += n
        else:
            dropped.append(h.label)
    best_rank: dict[int, int] = {}
    for i, h in enumerate(chosen):
        best_rank.setdefault(h.doc_id, i)
    chosen.sort(key=lambda h: (best_rank[h.doc_id], h.ordinal))
    parts, ids, prev = [], [], None
    for h in chosen:
        text = h.text
        if prev is not None and prev.doc_id == h.doc_id and h.ordinal == prev.ordinal + 1:
            text = "(continues) " + text[overlap_len(prev.text, text):].lstrip()
        else:
            text = f"({h.title} > {h.heading_path.split(' > ')[-1]}) " + text if h.heading_path else text
        parts.append(f"[{h.label}] {text}")
        ids.append(h.label)
        prev = h
    body = "\n\n".join(parts)
    return Context(body, ids, len(gen_tok(body, add_special_tokens=False)["input_ids"]), dropped)


@dataclass
class Reply:
    content: list[dict[str, Any]]
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    seconds: float = 0.0  # wall time of the call when it was recorded (0 in I2.3's cassette, which kept no timing)
    ttft: float = 0.0  # time to first token when it was recorded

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
        self.cache: list[tuple[list[int], Any]] = []
        self.calls = 0

    @torch.no_grad()
    def prefill(self, system: str | None, messages: list[dict[str, Any]]) -> tuple[Any, list[int], int]:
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
                past.crop(-extra)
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
        t0 = time.perf_counter()
        out, full, hit = self.prefill(system, messages)
        ttft = time.perf_counter() - t0  # the first token is the argmax of these logits
        gen = torch.Generator().manual_seed(SEED + self.calls)
        new: list[int] = []
        reason = "max_tokens"
        for _ in range(max_tokens):
            logits = out.logits[0, -1].float()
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
        return Reply([{"type": "text", "text": text}], reason, len(full), len(new) + (reason == "end_turn"), hit,
                     time.perf_counter() - t0, ttft)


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
                 temperature: float, stop: list[str]) -> Reply:
        body: dict[str, Any] = {"model": self.model, "max_tokens": max_tokens, "messages": messages,
                                "temperature": temperature}
        if system:
            body["system"] = system
        if stop:
            body["stop_sequences"] = stop
        t0 = time.perf_counter()
        for attempt in range(5):
            try:
                r = self.http.post("/v1/messages", json=body)
            except httpx.TransportError:
                r = None
            if r is not None and r.status_code == 200:
                d = r.json()
                return Reply(d["content"], d["stop_reason"], d["usage"]["input_tokens"], d["usage"]["output_tokens"],
                             d["usage"].get("cache_read_input_tokens") or 0, time.perf_counter() - t0)
            if r is not None and r.status_code not in {408, 409, 429, 500, 502, 503, 504, 529}:
                raise RuntimeError(f"API error {r.status_code}: {r.text[:300]}")
            ra = r.headers.get("retry-after") if r is not None else None
            time.sleep(max(float(ra) if ra else 0.0, float(rng.uniform(0, min(8.0, 0.5 * 2**attempt)))))
        raise RuntimeError("API still failing after 5 attempts")


@dataclass
class Cassette:
    """Every request -> reply, keyed by a hash of the request."""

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
CASSETTES = [Cassette(DATA / "llm_cassettes" / f"i2_rag_{SOURCE}.jsonl"),  # I2.3's answers, read only
             Cassette(DATA / "llm_cassettes" / f"i4_{SOURCE}.jsonl")]  # this week's new calls
CASSETTES[-1].path.parent.mkdir(parents=True, exist_ok=True)
_backends: dict[str, Any] = {}
USAGE: dict[str, dict[str, int]] = {}


def llm(system: str | None, messages: list[dict[str, Any]], max_tokens: int = 64, temperature: float = 0.0,
        stop: list[str] | None = None, tag: str = "", model: str | None = None, timed: bool = False) -> Reply:
    """Call the backend, or reuse the recorded reply for an identical request from either cassette. timed=True skips
    I2.3's cassette (it kept no timing), so the reply is generated once with its latency and recorded in this week's."""
    request = {"model": model or (API_MODEL if SOURCE == "api" else LOCAL_MODEL), "system": system,
               "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "stop": stop or []}
    k = Cassette.key(request)
    u = USAGE.setdefault(tag, {"calls": 0, "recorded": 0, "input": 0, "output": 0})
    rec = next((c.records[k] for c in (CASSETTES[-1:] if timed else CASSETTES) if k in c.records), None)
    if rec is not None and not FRESH:
        reply = Reply(**rec)
        u["recorded"] += 1
    elif BACKEND == "replay":
        raise SystemExit(f"replay: no recorded response for request {k}; run I2.3 and this lab once with "
                         "LLM_BACKEND=local first")
    else:
        name = request["model"]
        if name not in _backends:
            _backends[name] = APIBackend(name) if BACKEND == "api" and name == API_MODEL else LocalBackend(name)
        reply = _backends[name](system, messages, max_tokens, temperature, stop or [])
        CASSETTES[-1].put(k, reply)
    u["calls"] += 1
    u["input"] += reply.input_tokens
    u["output"] += reply.output_tokens
    return reply


SYSTEM = ("You answer questions about the PostgreSQL documentation using only the numbered context passages. "
          "Write one to three short sentences. End every sentence with the id of the passage it comes from, in "
          "square brackets, for example [d3:c5]. If the context does not contain the answer, reply exactly: "
          "I don't know.")
SHOTS = [
    {"role": "user", "content": "<context>\n[d7:c3] (Server Configuration > Memory) temp_buffers (integer) Sets the "
     "maximum amount of memory used for temporary buffers within each session. The default is eight megabytes "
     "(8MB).\n\n[d2:c0] (Routine Backups > Overview) A dump file can be restored with pg_restore.\n</context>\n\n"
     "Question: What is the default value of temp_buffers?"},
    {"role": "assistant", "content": "The default value of temp_buffers is 8MB [d7:c3]."},
    {"role": "user", "content": "<context>\n[d5:c1] (Locking > Table-Level Locks) ACCESS EXCLUSIVE conflicts with "
     "locks of all modes.\n</context>\n\nQuestion: How do I enable replication slots in MySQL?"},
    {"role": "assistant", "content": "I don't know."},
]
REFUSAL = "i don't know"
CITE = re.compile(r"\[(d\d+:c\d+)\]")


class Sentence(BaseModel):
    text: str
    citations: list[str]


class RagAnswer(BaseModel):
    refused: bool
    sentences: list[Sentence]

    @field_validator("sentences")
    @classmethod
    def citations_in_context(cls, v: list[Sentence], info: ValidationInfo) -> list[Sentence]:
        allowed = set((info.context or {}).get("allowed", []))
        bad = sorted({c for s in v for c in s.citations if c not in allowed})
        if bad:
            raise ValueError(f"cites ids that were not in the context: {bad}")
        return v


def parse_answer(text: str) -> dict[str, Any]:
    t = text.strip()
    if t.lower().startswith(REFUSAL):
        return {"refused": True, "sentences": []}
    sentences = []
    for s in re.split(r"(?<=[.!?\]])\s+(?=[A-Z])", t):
        if s.strip():
            sentences.append({"text": CITE.sub("", s).strip(), "citations": CITE.findall(s)})
    return {"refused": False, "sentences": sentences}


def rag(question: str) -> tuple[Context, str]:
    """The P7 pipeline of I2.3: retrieve, rerank, assemble, generate."""
    ctx = assemble(rerank(question, retrieve(question)))
    msg = f"<context>\n{ctx.text}\n</context>\n\nQuestion: {question}"
    return ctx, llm(SYSTEM, SHOTS + [{"role": "user", "content": msg}], max_tokens=MAX_ANSWER, tag="generate").text

# %%
# Worked example by hand: what a cache saves, and the prompt-cache arithmetic.
section("worked example by hand")
h, c, cost = 0.30, 0.001, 0.0018
print(f"exact cache: hit rate {h:.0%}, lookup ${c / 1000:.6f}, request ${cost}: expected cost per request = "
      f"lookup (every request) + {1 - h:.2f} x ${cost} = ${c / 1000 + (1 - h) * cost:.6f} "
      f"(vs ${cost} with no cache: {1 - (c / 1000 + (1 - h) * cost) / cost:.1%} saved)")
prefix, var, n = 2000, 300, 10
base = n * (prefix + var)
cached = prefix * CACHE_WRITE + (n - 1) * prefix * CACHE_READ + n * var
print(f"prompt cache: {n} requests sharing a {prefix}-token prefix + {var} new tokens each")
print(f"  no cache: {n} x ({prefix} + {var}) = {base:,} token-prices")
print(f"  cache:    {prefix} x {CACHE_WRITE} + {n - 1} x {prefix} x {CACHE_READ} + {n} x {var} = {cached:,.0f} "
      f"token-prices -> {1 - cached / base:.1%} less input cost")
one = prefix * CACHE_WRITE + var
print(f"  one request only: {one:,.0f} vs {prefix + var:,} -> the write premium makes a single use cost "
      f"{one / (prefix + var) - 1:.1%} more")
a, b = np.array([0.6, 0.8]), np.array([0.8, 0.6])
print(f"semantic cache: cos(a, b) for a = {a.tolist()}, b = {b.tolist()}: (0.6 x 0.8 + 0.8 x 0.6) / (1 x 1) = "
      f"{a @ b / (np.linalg.norm(a) * np.linalg.norm(b)):.2f}; a hit if >= the threshold")

# %%
# Data: I4.5's traces give the cost and the latency of a cache miss; the traffic to replay is built from the dev
# questions with a skewed popularity (a few questions are asked often, as in real traffic) and surface variants.
section("data: traces and a replayed traffic stream")
if not conn.execute("SELECT to_regclass('obs.spans')").fetchone()[0]:
    raise SystemExit("obs.spans does not exist: run labs/I/i4_5_observability.py first (it writes the traces).")
trace_rows = conn.execute("""
    SELECT r.attributes->>'rag.question_id', m.attributes
    FROM obs.spans r JOIN obs.spans m ON m.trace_id = r.trace_id AND m.attributes ? 'gen_ai.usage.input_tokens'
    WHERE r.parent_id IS NULL AND r.status = 'OK'""").fetchall()
COST = {gid: (a["gen_ai.usage.input_tokens"] * PRICES["input"] + a["gen_ai.usage.output_tokens"] * PRICES["output"])
        / 1e6 for gid, a in trace_rows}
CTX_IDS = {gid: a for gid, a in conn.execute("""
    SELECT r.attributes->>'rag.question_id', s.attributes->'context.ids' FROM obs.spans r
    JOIN obs.spans s ON s.trace_id = r.trace_id AND s.name = 'assemble' WHERE r.parent_id IS NULL""")}
miss_latency = [a["llm.latency_s"] for _, a in trace_rows if a.get("llm.latency_s")]
print(f"{len(COST)} traced questions: mean model cost ${np.mean(list(COST.values())):.6f}; "
      f"~ measured model latency median {np.median(miss_latency):.1f} s ({len(miss_latency)} timed)")
ranks = np.arange(1, len(DEV) + 1)
popularity = 1 / ranks**1.1
popularity /= popularity.sum()
order = rng.permutation(len(DEV))  # which question is most popular is random
VARIANTS = ["{q}", "{q} ", "  {q}", "{lq}", "{lq_nopunct}", "hi, {lq}", "quick question: {q}"]
V_P = [0.55, 0.10, 0.05, 0.10, 0.08, 0.06, 0.06]
start = datetime(2026, 12, 1, tzinfo=timezone.utc)
TRAFFIC = []
for i in range(N_TRAFFIC):
    g = DEV[int(order[rng.choice(len(DEV), p=popularity)])]
    q = g["question"]
    v = VARIANTS[int(rng.choice(len(VARIANTS), p=V_P))]
    text = v.format(q=q, lq=q.lower(), lq_nopunct=q.lower().rstrip("?"))
    TRAFFIC.append({"gid": g["id"], "text": text, "at": start + timedelta(seconds=float(rng.uniform(0, 3 * 86400)))})
TRAFFIC.sort(key=lambda r: r["at"])
print(f"{len(TRAFFIC)} requests over 3 days, {len({r['gid'] for r in TRAFFIC})} distinct questions, "
      f"{len({r['text'] for r in TRAFFIC})} distinct strings; top question asked "
      f"{max(sum(r['gid'] == g['id'] for r in TRAFFIC) for g in DEV)} times")
print(f"examples: {[r['text'] for r in TRAFFIC[:4]]}")

# %%
# Exact cache, from scratch: the key is a hash of everything that determines the answer (model, parameters, prompt
# version, messages) after normalizing the user text. Normalization raises the hit rate; it is safe only when the
# normalized-away differences cannot change the answer.


def normalize(text: str, level: int) -> str:
    """0: as typed; 1: Unicode NFC, trimmed, whitespace collapsed; 2: also casefolded and trailing ?.! removed."""
    if level >= 1:
        text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()
    if level >= 2:
        text = text.casefold().rstrip("?.! ")
    return text


def cache_key(text: str, level: int, scope: str = "public") -> str:
    request = {"model": LOCAL_MODEL, "max_tokens": MAX_ANSWER, "temperature": 0.0, "prompt_version": PROMPT_VERSION,
               "scope": scope, "question": normalize(text, level)}
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


def replay_exact(level: int, ttl: timedelta) -> tuple[int, float]:
    """Replay the traffic through an in-memory exact cache -> (hits, dollars saved)."""
    store: dict[str, datetime] = {}
    hits, saved = 0, 0.0
    for r in TRAFFIC:
        k = cache_key(r["text"], level)
        if k in store and r["at"] - store[k] < ttl:
            hits += 1
            saved += COST[r["gid"]]
        else:
            store[k] = r["at"]  # a miss calls the model and stores the answer
    return hits, saved


section("exact cache: hit rate by normalization and TTL")
for level, name in [(0, "as typed"), (1, "+ whitespace"), (2, "+ case and end punctuation")]:
    hits, saved = replay_exact(level, timedelta(days=7))
    print(f"normalization {name:28s} hits {hits:3d}/{len(TRAFFIC)} = {hits / len(TRAFFIC):.1%}, saved ${saved:.4f}")
for ttl in [timedelta(hours=1), timedelta(days=1), timedelta(days=7)]:
    hits, _ = replay_exact(2, ttl)
    print(f"TTL {str(ttl):16s} hits {hits / len(TRAFFIC):.1%}")
best_possible = len(TRAFFIC) - len({r["gid"] for r in TRAFFIC})
print(f"upper bound (every repeat of a question is a hit): {best_possible / len(TRAFFIC):.1%}; what stays out of reach "
      f"for an exact key is 'hi, ...' and 'quick question: ...'")

# %%
# The same exact cache in Postgres: one row per key with an expiry, an upsert on a miss and a lookup that ignores
# expired rows. It must give the same hit count as the in-memory replay.
section("exact cache in Postgres")
conn.execute("""
    DROP SCHEMA IF EXISTS llmcache CASCADE;
    CREATE SCHEMA llmcache;
    CREATE TABLE llmcache.exact (key text PRIMARY KEY, scope text NOT NULL, answer text NOT NULL,
        created_at timestamptz NOT NULL, expires_at timestamptz NOT NULL);
""")
pg_hits = 0
for r in TRAFFIC:
    k = cache_key(r["text"], 2)
    row = conn.execute("SELECT answer FROM llmcache.exact WHERE key = %s AND expires_at > %s", [k, r["at"]]).fetchone()
    if row:
        pg_hits += 1
    else:
        conn.execute("INSERT INTO llmcache.exact VALUES (%s, 'public', %s, %s, %s) ON CONFLICT (key) DO UPDATE SET "
                     "answer = EXCLUDED.answer, created_at = EXCLUDED.created_at, expires_at = EXCLUDED.expires_at",
                     [k, f"answer to {r['gid']}", r["at"], r["at"] + timedelta(days=1)])
assert pg_hits == replay_exact(2, timedelta(days=1))[0]
print(f"Postgres cache, TTL 1 day: {pg_hits} hits, same as the in-memory replay: OK")
print(f"rows: {conn.execute('SELECT count(*) FROM llmcache.exact').fetchone()[0]}; expired at the end: "
      f"{conn.execute('SELECT count(*) FROM llmcache.exact WHERE expires_at < %s', [TRAFFIC[-1]['at']]).fetchone()[0]}")

# %%
# Prompt (prefix) caching: the provider (here the local backend, which caches the longest prefix it has already
# computed) skips the prefill of a prefix it has seen. It only helps if the stable part comes first. Two layouts of
# the same request, four questions about one long passage: variable text at the end, and variable text at the start
# (a request id and a timestamp in the system prompt, a common mistake). max_tokens=1 measures the prefill alone.
section("prompt caching: the layout decides")
doc = assemble(rerank("What does VACUUM do and why is it needed?", retrieve("What does VACUUM do and why is it needed?")))
QS = ["Why does PostgreSQL need routine vacuuming?", "What does VACUUM FULL do differently?",
      "Does autovacuum run by default?", "What happens if I never vacuum?"]
LAYOUT: dict[str, list[Reply]] = {"stable prefix first": [], "variable text first": []}
for i, q in enumerate(QS):
    stamp = f"Request id r-{9000 + i}. Time 2026-12-0{i + 1}T09:00Z."
    good = llm(SYSTEM, SHOTS + [{"role": "user", "content": f"<context>\n{doc.text}\n</context>\n\nQuestion: {q}\n"
                                                           f"({stamp})"}], max_tokens=1, tag="layout", timed=True)
    bad = llm(stamp + " " + SYSTEM, SHOTS + [{"role": "user", "content": f"<context>\n{doc.text}\n</context>\n\n"
                                                                        f"Question: {q}"}],
              max_tokens=1, tag="layout", timed=True)
    LAYOUT["stable prefix first"].append(good)
    LAYOUT["variable text first"].append(bad)
for name, replies in LAYOUT.items():
    print(f"{name:20s} prompt tokens {[r.input_tokens for r in replies]}, reused from cache "
          f"{[r.cached_tokens for r in replies]}")
    print(f"~ {name:18s} prefill seconds {[round(r.ttft, 2) for r in replies]}")
g_r = LAYOUT["stable prefix first"]
shared = g_r[1].cached_tokens
print(f"stable prefix shared by requests 2-4: {shared} tokens of {g_r[1].input_tokens} "
      f"({shared / g_r[1].input_tokens:.0%})")
p_in = PRICES["input"] / 1e6
plain = sum(r.input_tokens for r in g_r) * p_in
with_cache = (shared * CACHE_WRITE + (g_r[0].input_tokens - shared) + sum(
    r.cached_tokens * CACHE_READ + (r.input_tokens - r.cached_tokens) for r in g_r[1:])) * p_in
print(f"input cost of the 4 requests at provider-style prices: ${plain:.6f} without, ${with_cache:.6f} with prompt "
      f"caching ({1 - with_cache / plain:.0%} less)")
p7_prefix = len(gen_tok.apply_chat_template([{"role": "system", "content": SYSTEM}, *SHOTS], tokenize=True,
                                            return_dict=True)["input_ids"])
print(f"P7's own stable prefix (system prompt + 2 examples) is {p7_prefix} tokens: below a {CACHE_MIN_TOKENS}-token "
      "minimum, so a provider would not cache it at all; the context changes with every question")

# %%
# Semantic cache, from scratch: embed the question, and return a stored answer if a stored question is within a
# cosine-similarity threshold. Two test sets of pairs (stored question, new question): true paraphrases, which should
# hit, and near-misses, which look alike but need a different answer, where a hit is a wrong answer.
section("semantic cache: paraphrases against near-misses")
PARAPHRASES = [
    ("What is the default value of work_mem?", "What's work_mem set to by default?"),
    ("What is the default transaction isolation level in PostgreSQL?",
     "Which isolation level does Postgres use if I don't set one?"),
    ("What lock does VACUUM FULL take on a table?", "Which table lock is acquired by VACUUM FULL?"),
    ("What is a partial index?", "Can you explain partial indexes?"),
    ("What is the difference between json and jsonb?", "How do json and jsonb differ?"),
    ("What does ON CONFLICT DO NOTHING do in an INSERT?", "What happens with INSERT ... ON CONFLICT DO NOTHING?"),
    ("Which index type is preferred for full-text search?", "What kind of index should I use for full text search?"),
    ("How many digits can a numeric value have?", "What is the maximum precision of the numeric type?"),
    ("What does EXPLAIN ANALYZE do?", "What is the purpose of EXPLAIN ANALYZE?"),
    ("What is the central rule of write-ahead logging?", "What is the main principle behind WAL?"),
    ("What does the RECURSIVE modifier do in a WITH query?", "How does WITH RECURSIVE work?"),
    ("Which partitioning methods does PostgreSQL support natively?",
     "What types of table partitioning are built into Postgres?"),
    ("Which SQLSTATE code is used for serialization_failure?", "What is the error code for a serialization failure?"),
    ("What is error 42P01?", "What does SQLSTATE 42P01 mean?"),
    ("What is the default of maintenance_work_mem?", "How much memory does maintenance_work_mem get by default?"),
    ("How do I build an index without blocking writes?", "How can I create an index while inserts keep running?"),
    ("Why does PostgreSQL need routine vacuuming?", "Why do I have to vacuum regularly?"),
    ("How do I see the execution plan of a query?", "How can I view a query's plan?"),
    ("What does a hash index support?", "Which operators can a hash index handle?"),
    ("How do I restore a pg_dump custom-format file?", "How do I load a dump made with pg_dump -Fc?"),
    ("What happens if row level security is on but there are no policies?",
     "With RLS enabled and no policy, what can users see?"),
    ("How do I cancel a running query?", "How can I stop a query that is currently executing?"),
    ("What is a materialized view?", "Can you explain materialized views?"),
    ("How do I add a column to an existing table?", "How can I add a new column to a table?"),
    ("What does the COPY command do?", "What is COPY used for?"),
    ("How do I list all databases in psql?", "Which psql command shows every database?"),
    ("What is the default port of PostgreSQL?", "Which port does Postgres listen on by default?"),
    ("How do I change a user's password?", "How can I reset the password of a role?"),
    ("What does VACUUM ANALYZE do?", "What is the effect of running VACUUM ANALYZE?"),
    ("How do I create a read-only user?", "How can I make a role that can only read data?"),
]
NEAR_MISSES = [
    ("What is the default value of work_mem?", "What is the default value of maintenance_work_mem?"),
    ("What is the status of order 1041?", "What is the status of order 1042?"),
    ("How do I enable row level security?", "How do I disable row level security?"),
    ("What lock does VACUUM FULL take?", "What lock does plain VACUUM take?"),
    ("What is the default transaction isolation level?", "What is the strictest transaction isolation level?"),
    ("What does ON CONFLICT DO NOTHING do?", "What does ON CONFLICT DO UPDATE do?"),
    ("How do I create an index?", "How do I drop an index?"),
    ("What is error 42P01?", "What is error 42P07?"),
    ("What is the maximum size of a table?", "What is the maximum size of a row?"),
    ("How do I add a column to a table?", "How do I remove a column from a table?"),
    ("What does EXPLAIN do?", "What does EXPLAIN ANALYZE do?"),
    ("Which index type supports equality only?", "Which index type supports range queries?"),
    ("How do I grant SELECT on a table?", "How do I revoke SELECT on a table?"),
    ("What is the default value of shared_buffers?", "What is the default value of effective_cache_size?"),
    ("How do I start the PostgreSQL server?", "How do I stop the PostgreSQL server?"),
    ("What does pg_dump do?", "What does pg_restore do?"),
    ("What is the difference between json and jsonb?", "What is the difference between char and varchar?"),
    ("What does SQLSTATE 40001 mean?", "What does SQLSTATE 40P01 mean?"),
    ("Is Read Committed the default isolation level?", "Is Serializable the default isolation level?"),
    ("How do I make a column NOT NULL?", "How do I make a column nullable again?"),
    ("What does the RECURSIVE modifier do?", "What does the MATERIALIZED modifier do?"),
    ("How many columns can an index have?", "How many columns can a table have?"),
    ("What does TRUNCATE do?", "What does DELETE do?"),
    ("When was order 1006 shipped?", "When was order 1006 ordered?"),
    ("How much is shipping 2 kg to Germany?", "How much is shipping 2 kg to India?"),
    ("What does CASCADE do on DROP TABLE?", "What does RESTRICT do on DROP TABLE?"),
    ("How do I list tables in psql?", "How do I list indexes in psql?"),
    ("What is the default value of max_connections?", "What is the default value of max_wal_size?"),
    ("How do I start a transaction?", "How do I roll back a transaction?"),
    ("What is a primary key?", "What is a foreign key?"),
]


def embed(texts: list[str]) -> FloatArray:
    """Unit-length embeddings. (n,) texts -> (n, 384)."""
    return st.encode(texts, normalize_embeddings=True).astype(np.float64)


def pair_cosines(pairs: list[tuple[str, str]]) -> FloatArray:
    A, B = embed([a for a, _ in pairs]), embed([b for _, b in pairs])  # (m, 384) each
    return np.sum(A * B, axis=1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))  # (m,)


s_para, s_near = pair_cosines(PARAPHRASES), pair_cosines(NEAR_MISSES)
print(f"cosine of paraphrase pairs:  min {s_para.min():.3f}, median {np.median(s_para):.3f}, max {s_para.max():.3f}")
print(f"cosine of near-miss pairs:   min {s_near.min():.3f}, median {np.median(s_near):.3f}, max {s_near.max():.3f}")
taus = np.round(np.arange(0.50, 1.001, 0.01), 2)
hit = np.array([(s_para >= t).mean() for t in taus])
wrong = np.array([(s_near >= t).mean() for t in taus])
for t in (0.80, 0.85, 0.90, 0.95):
    i = int(np.argmin(np.abs(taus - t)))
    print(f"threshold {t:.2f}: paraphrase hit rate {hit[i]:.0%}, near-miss wrong-answer rate {wrong[i]:.0%}")
ok = [t for t, h_, w_ in zip(taus, hit, wrong) if h_ >= 0.8 and w_ <= 0.05]
print(f"thresholds with >= 80% paraphrase hits AND <= 5% wrong answers: {ok or 'none'}")
worst = sorted(zip(s_near, NEAR_MISSES), reverse=True)[:4]
print("near-misses that look most alike: " + "; ".join(f"{b!r} ~ {a!r} {s:.3f}" for s, (a, b) in worst))

# %%
# The same semantic cache with pgvector: store the 30 stored questions per test set with their embeddings, look each
# new question up with the cosine-distance operator <=>, and check the numbers against NumPy.
section("semantic cache with pgvector")
conn.execute("""
    CREATE TABLE llmcache.semantic (id serial PRIMARY KEY, scope text NOT NULL, question text NOT NULL,
        embedding vector(384) NOT NULL, answer text NOT NULL, source_chunks text[] NOT NULL DEFAULT '{}',
        created_at timestamptz NOT NULL DEFAULT now());
    CREATE INDEX ON llmcache.semantic USING hnsw (embedding vector_cosine_ops);
""")
stored = sorted({a for a, _ in PARAPHRASES + NEAR_MISSES})
E = embed(stored)
with conn.cursor() as cur:
    cur.executemany("INSERT INTO llmcache.semantic (scope, question, embedding, answer) VALUES ('public', %s, %s, %s)",
                    [(q, e.astype(np.float32), f"answer to: {q}") for q, e in zip(stored, E)])


def lookup(question: str, threshold: float, scope: str = "public") -> tuple[str, float] | None:
    """Nearest stored question in the same scope; a hit only if its cosine similarity is >= threshold."""
    v = embed([question])[0].astype(np.float32)
    row = conn.execute("SELECT question, 1 - (embedding <=> %s) FROM llmcache.semantic WHERE scope = %s "
                       "ORDER BY embedding <=> %s LIMIT 1", [v, scope, v]).fetchone()
    return (row[0], float(row[1])) if row and row[1] >= threshold else None


TAU = 0.90
db_sims = []
for a, b in PARAPHRASES + NEAR_MISSES:
    v = embed([b])[0].astype(np.float32)
    db_sims.append(conn.execute("SELECT 1 - (embedding <=> %s) FROM llmcache.semantic WHERE question = %s",
                                [v, a]).fetchone()[0])
np.testing.assert_allclose(db_sims, np.r_[s_para, s_near], atol=1e-5)  # float32 storage in pgvector
print("pgvector cosine similarities match NumPy (to 1e-5, the float32 storage): OK")
hits_db = [lookup(b, TAU) for _, b in NEAR_MISSES]
# The cache holds every stored question, so a near-miss can be served its own partner's answer (wrong by construction)
# or the answer to some other stored question, which may be a genuine paraphrase (right) or not: that needs a human.
partner_hits = [(b, h_[0]) for (a, b), h_ in zip(NEAR_MISSES, hits_db) if h_ and h_[0] == a]
other_hits = [(b, h_[0]) for (a, b), h_ in zip(NEAR_MISSES, hits_db) if h_ and h_[0] not in (a, b)]
print(f"at threshold {TAU}: {len(partner_hits)} of {len(NEAR_MISSES)} near-miss questions are served their "
      f"near-miss partner's answer (wrong), e.g.:")
for b, a in partner_hits[:3]:
    print(f"  asked {b!r} -> served the answer to {a!r}")
print(f"{len(other_hits)} more served a different stored question's answer; read them, a hit can be right:")
for b, a in other_hits:
    print(f"  asked {b!r} -> served the answer to {a!r}")

# %%
# Invalidation: each cached answer records the chunks its context used (from the I4.5 traces). When re-ingestion
# changes a chunk, delete every answer built on it. And scoping: answers about a user's own data are cached per user.
section("invalidation and scoping")
with conn.cursor() as cur:
    for g in DEV:
        cur.execute("INSERT INTO llmcache.semantic (scope, question, embedding, answer, source_chunks) "
                    "VALUES ('public', %s, %s, %s, %s)",
                    [g["question"], embed([g["question"]])[0].astype(np.float32), f"answer to {g['id']}",
                     CTX_IDS.get(g["id"]) or []])
changed = conn.execute("SELECT c FROM llmcache.semantic, unnest(source_chunks) c GROUP BY c ORDER BY count(*) DESC, c "
                       "LIMIT 1").fetchone()[0]
before = conn.execute("SELECT count(*) FROM llmcache.semantic").fetchone()[0]
gone = conn.execute("DELETE FROM llmcache.semantic WHERE %s = ANY(source_chunks) RETURNING question", [changed]
                    ).fetchall()
print(f"re-ingestion changed chunk {changed}: deleted {len(gone)} of {before} cached answers that cited it, e.g. "
      f"{gone[0][0]!r}")
conn.execute("INSERT INTO llmcache.semantic (scope, question, embedding, answer) VALUES (%s, %s, %s, %s)",
             ["user:1", "What is the status of my order 1005?",
              embed(["What is the status of my order 1005?"])[0].astype(np.float32), "Order 1005 is processing."])
q2 = "What's the status of my order 1005?"
print(f"user 2 asks {q2!r}:")
unscoped = conn.execute("SELECT answer, 1 - (embedding <=> %s) FROM llmcache.semantic ORDER BY embedding <=> %s "
                        "LIMIT 1", [embed([q2])[0].astype(np.float32)] * 2).fetchone()
print(f"  without scoping: nearest is {unscoped[0]!r} at {unscoped[1]:.3f} -> another customer's order status")
u1 = lookup(q2, TAU, scope="user:1")
print(f"  scoped to user:2: {lookup(q2, TAU, scope='user:2')} (a miss: the model answers from user 2's own data); "
      f"scoped to user:1: hit {u1[0]!r} at {u1[1]:.3f}" if u1 else "  scoped to user:1: miss")

# %%
# Key plot: semantic-cache hit rate and wrong-answer rate against the threshold.
section("key plot")
fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
ax.plot(taus, hit, marker="o", markersize=3, label=f"paraphrases served from cache (n={len(PARAPHRASES)})")
ax.plot(taus, wrong, marker="s", markersize=3, linestyle="--",
        label=f"near-misses served a wrong answer (n={len(NEAR_MISSES)})")
ax.axvline(TAU, color="grey", linestyle=":", label=f"threshold {TAU}")
ax.set_xlabel("cosine-similarity threshold")
ax.set_ylabel("share of pairs")
ax.set_title("Semantic cache: by the threshold where wrong answers stop,\nmost paraphrases miss too", fontsize=9)
ax.legend(loc="lower left", fontsize=7)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(IMG / "i4_4_semantic_threshold.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print("saved lessons/I/img/i4_4_semantic_threshold.png")

# %%
# Try this (not graded):
# - Add normalization level 3 that strips greetings ("hi,", "quick question:") and measure the hit rate. What else
#   would it strip by mistake?
# - Re-rank semantic-cache candidates with the I2.3 cross-encoder before serving: does it separate the near-misses?
# - Move the request id from the end of the user message into the middle of the context and rerun the layout cell.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
