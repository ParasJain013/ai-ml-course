# %% [markdown]
# # I4.3 Cost and latency: token accounting, model routing, streaming, batching — lab
# Lesson: lessons/I/i4_3_cost_latency.md
# Run: docker compose -f labs/I/docker-compose.yml up -d     (once: Postgres 18 + pgvector on 127.0.0.1:5433)
#      uv run python labs/I/i4_5_observability.py  (first: it writes the traces this lab reads)
#      uv run python labs/I/i4_3_cost_latency.py   (CPU, defaults: ~5 min on the first run, which makes 26 new
#      model calls and downloads SmolLM2-135M-Instruct, ~270 MB; ~1.5 min on later runs, which replay them)
# GPU: no
# Backend: LLM_BACKEND=local (default), api (ANTHROPIC_API_KEY in .env), or replay. New calls go to
#      data/llm_cassettes/i4_<source>.jsonl, which I4.5 also uses.

# %%
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import re
import sys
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
from pgvector.psycopg import register_vector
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
OUT = ROOT / "outputs" / "i4_3"  # scratch figures, gitignored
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
# GPU_SCALE: all 26 dev questions for the routing and trimming comparison, with the 1.7B model as "large".
GPU_SCALE = False
BACKEND = os.environ.get("LLM_BACKEND", "local")  # local | api | replay
FRESH = os.environ.get("LLM_FRESH") == "1"
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"  # VERIFY (as of 2026-12)
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"  # VERIFY (as of 2026-12)
LOCAL_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct" if GPU_SCALE else "HuggingFaceTB/SmolLM2-360M-Instruct"
SMALL_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISIONS = {"sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
             "cross-encoder/ms-marco-MiniLM-L6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
             "HuggingFaceTB/SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951",
             "HuggingFaceTB/SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac"}
API_MODEL = os.environ.get("LLM_MODEL", "claude-haiku-5-5")  # VERIFY (as of 2026-12)
N_RETRIEVE, N_RERANK, CONTEXT_BUDGET, MAX_ANSWER, RRF_K = 30, 6, 1200, 80, 60  # I2.3's settings, unchanged
N_TRIM = 3  # chunks kept when the context is trimmed
N_EVAL = 26 if GPU_SCALE else 13  # dev questions for the trimming and routing comparison (the first N_EVAL)
# Price table, US$ per million tokens unless stated. Illustrative tiers, NOT any provider's list price:
# VERIFY (as of 2026-12) against your provider's pricing page before quoting a number.
PRICES = {"large": {"input": 1.00, "output": 5.00},  # the I1.1 prices: our "large" model (360M stands in)
          "small": {"input": 0.25, "output": 1.25},  # a cheaper tier (135M stands in)
          "embed": 0.02,  # per million tokens embedded
          "rerank_per_1k": 2.00,  # per 1,000 rerank requests (a hosted reranker)
          "batch_discount": 0.50}  # share of the price a batch API charges; VERIFY (as of 2026-12)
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
# Worked example by hand: the cost of one request, what trimming saves, what routing costs, and latency.
section("worked example by hand")
p = PRICES["large"]
c1 = (1400 * p["input"] + 40 * p["output"]) / 1e6
c2 = (700 * p["input"] + 40 * p["output"]) / 1e6
print(f"large model, 1,400 in + 40 out: (1400 x {p['input']:.2f} + 40 x {p['output']:.2f}) / 1e6 = ${c1:.6f}")
print(f"trimmed to 700 in: ${c2:.6f} -> saves {1 - c2 / c1:.1%} (input is {1400 * p['input'] / (c1 * 1e6):.0%} "
      "of this request's cost)")
s = PRICES["small"]
cs = (1400 * s["input"] + 40 * s["output"]) / 1e6
for esc in (0.3, 0.6, 0.8):
    print(f"routing, small first (${cs:.6f}) and {esc:.0%} escalated: {cs:.6f} + {esc} x {c1:.6f} = "
          f"${cs + esc * c1:.6f} ({(cs + esc * c1) / c1:.0%} of large only)")
ttft, per_tok, n_out = 0.40, 0.025, 120
print(f"latency: TTFT {ttft} s + {n_out - 1} more tokens x {per_tok} s = {ttft + (n_out - 1) * per_tok:.3f} s "
      f"total; with streaming the reader sees text after {ttft} s")

# %%
# Data: the traces I4.5 wrote, and a quality check we can run on any answer. The check is a regex per dev question for
# the key fact (or a refusal for the unanswerable ones), checked against the I2.4 human labels before we trust it.
section("data: I4.5's traces and a quality check")
if not conn.execute("SELECT to_regclass('obs.spans')").fetchone()[0]:
    raise SystemExit("obs.spans does not exist: run labs/I/i4_5_observability.py first (it writes the traces).")
KEY = {  # every regex must match (case-insensitive) for the answer to count as correct
    "q01": [r"\b4\s?MB\b|four megabytes"], "q03": [r"equal"], "q04": [r"read committed"],
    "q05": [r"access exclusive"], "q07": [r"subset|portion|some rows|predicate|condition"],
    "q09": [r"binary|decomposed|reparse|exact copy"], "q11": [r"no error|not inserted|skip|nothing happens"],
    "q12": [r"default.deny|no rows|not visible"], "q13": [r"\bGIN\b"], "q17": [r"131072|16383"],
    "q20": [r"execut|actual"], "q21": [r"(WAL|log).{0,80}(before|first|flushed)"],
    "q22": [r"own output|refer.{0,30}(itself|own)"], "q24": [r"custom|directory|-Fc|-Fd"],
    "q26": [r"range", r"list", r"hash"], "q27": [r"\bMATERIALIZED\b"], "q29": [r"40001"],
    "q30": [r"undefined.table"], "q31": [r"\b64\s?MB\b"], "q34": [r"query.cancel"], "q35": [r"\bGIN\b"],
    "q36": [r"retr", r"40001"], "q40": [r"^\W*i don't know"], "q41": [r"^\W*i don't know"],
    "q43": [r"^\W*i don't know"], "q44": [r"^\W*i don't know"]}
assert set(KEY) == {g["id"] for g in DEV}


def correct(gid: str, answer: str) -> bool:
    return all(re.search(k, answer, re.I | re.S) for k in KEY[gid])


traces = {row[0]: row[1:] for row in conn.execute("""
    SELECT r.attributes->>'rag.question_id', m.attributes, r.trace_id
    FROM obs.spans r JOIN obs.spans m ON m.trace_id = r.trace_id AND m.attributes ? 'gen_ai.usage.input_tokens'
    WHERE r.parent_id IS NULL AND r.status = 'OK'""")}
print(f"{len(traces)} traced dev questions with token counts")
BASE: dict[str, tuple[Context, str]] = {}
RR: dict[str, list[Hit]] = {}  # reranked chunks per question, kept so the trimming cell does not rerank again
for g in DEV:
    RR[g["id"]] = rerank(g["question"], retrieve(g["question"]))
    ctx = assemble(RR[g["id"]])
    msg = f"<context>\n{ctx.text}\n</context>\n\nQuestion: {g['question']}"
    BASE[g["id"]] = (ctx, llm(SYSTEM, SHOTS + [{"role": "user", "content": msg}], max_tokens=MAX_ANSWER,
                              tag="generate").text)
agree = [(correct(gid, BASE[gid][1]), lab["correct"]) for gid, lab in LABELS.items()]
print(f"regex check vs human labels on the {len(agree)} labelled I2.3 answers: agree on "
      f"{sum(a == b for a, b in agree)}; regex says correct {sum(a for a, _ in agree)}, humans {sum(b for _, b in agree)}")
print("disagreements: " + ", ".join(f"{gid} (regex {correct(gid, BASE[gid][1])}, human {lab['correct']})"
                                    for gid, lab in LABELS.items() if correct(gid, BASE[gid][1]) != lab["correct"]))

# %%
# Token and cost accounting per question, by stage, from the traces and the price table.
section("cost per question by stage")
tok = lambda s: len(gen_tok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
rows = []
for g in DEV:
    attrs, _ = traces[g["id"]]
    i_tok, o_tok = attrs["gen_ai.usage.input_tokens"], attrs["gen_ai.usage.output_tokens"]
    rows.append({"embed": tok(g["question"]) * PRICES["embed"] / 1e6,
                 "rerank": PRICES["rerank_per_1k"] / 1000,
                 "generate": (i_tok * PRICES["large"]["input"] + o_tok * PRICES["large"]["output"]) / 1e6,
                 # the online judge reads the context and the answer again, on 10% of traces (I4.5)
                 "judge (10%)": 0.10 * ((i_tok + o_tok) * PRICES["large"]["input"] + 12 * PRICES["large"]["output"])
                 / 1e6,
                 "in": i_tok, "out": o_tok})
mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
total = sum(v for k, v in mean.items() if k not in ("in", "out"))
print(f"tokens per question: {mean['in']:.0f} in, {mean['out']:.1f} out (input is "
      f"{mean['in'] / (mean['in'] + mean['out']):.1%} of the tokens)")
for k in ["embed", "rerank", "generate", "judge (10%)"]:
    print(f"  {k:12s} ${mean[k]:.6f}  {mean[k] / total:6.1%}")
print(f"  {'total':12s} ${total:.6f} per question -> ${total * 1e6:,.0f} per million questions")
gen_in = mean["in"] * PRICES["large"]["input"] / 1e6
print(f"generation input tokens alone are {gen_in / total:.1%} of the total: the context is the cost")

# %%
# Saving 1: trim the context. Keep the best N_TRIM reranked chunks instead of N_RERANK and compare on the same
# questions: input tokens, cost and the regex quality check.
section("saving 1: trim the context")
EVAL = DEV[:N_EVAL]
TRIM: dict[str, tuple[Context, Reply]] = {}
for g in EVAL:
    ctx = assemble(RR[g["id"]][:N_TRIM])
    msg = f"<context>\n{ctx.text}\n</context>\n\nQuestion: {g['question']}"
    TRIM[g["id"]] = (ctx, llm(SYSTEM, SHOTS + [{"role": "user", "content": msg}], max_tokens=MAX_ANSWER,
                              tag="trim"))


def cost_of(i_tok: int, o_tok: int, tier: str) -> float:
    return (i_tok * PRICES[tier]["input"] + o_tok * PRICES[tier]["output"]) / 1e6


full_cost = [cost_of(traces[g["id"]][0]["gen_ai.usage.input_tokens"], traces[g["id"]][0]["gen_ai.usage.output_tokens"],
                     "large") for g in EVAL]
trim_cost = [cost_of(TRIM[g["id"]][1].input_tokens, TRIM[g["id"]][1].output_tokens, "large") for g in EVAL]
acc_full = np.mean([correct(g["id"], BASE[g["id"]][1]) for g in EVAL])
acc_trim = np.mean([correct(g["id"], TRIM[g["id"]][1].text) for g in EVAL])
print(f"on the first {N_EVAL} dev questions: input tokens {np.mean([traces[g['id']][0]['gen_ai.usage.input_tokens'] for g in EVAL]):.0f} "
      f"-> {np.mean([TRIM[g['id']][1].input_tokens for g in EVAL]):.0f}; cost ${np.mean(full_cost):.6f} -> "
      f"${np.mean(trim_cost):.6f} ({1 - np.mean(trim_cost) / np.mean(full_cost):.0%} less)")
print(f"correct: {int(acc_full * N_EVAL)}/{N_EVAL} with {N_RERANK} chunks, {int(acc_trim * N_EVAL)}/{N_EVAL} with "
      f"{N_TRIM}")
flips = [(g["id"], correct(g["id"], BASE[g["id"]][1]), correct(g["id"], TRIM[g["id"]][1].text)) for g in EVAL
         if correct(g["id"], BASE[g["id"]][1]) != correct(g["id"], TRIM[g["id"]][1].text)]
print(f"questions that changed: {flips}")

# %%
# Saving 2: model routing. The small model answers first; if its answer fails the citation check (not a refusal and
# not every sentence cited, or a citation not in the context), the request escalates to the large model.
section("saving 2: model routing")
SMALL: dict[str, Reply] = {}
for g in EVAL:
    ctx = BASE[g["id"]][0]
    msg = f"<context>\n{ctx.text}\n</context>\n\nQuestion: {g['question']}"
    SMALL[g["id"]] = llm(SYSTEM, SHOTS + [{"role": "user", "content": msg}], max_tokens=MAX_ANSWER, tag="small",
                         model=SMALL_MODEL if SOURCE == "local" else None)


def passes_check(text: str, ctx: Context) -> bool:
    """The router's signal: the I2.3 format check (cited or refused, and only ids that were in the context)."""
    try:
        a = RagAnswer.model_validate(parse_answer(text), context={"allowed": ctx.ids})
    except ValidationError:
        return False
    return a.refused or (bool(a.sentences) and all(s.citations for s in a.sentences))


STRATS: dict[str, dict[str, float]] = {}
routed_ok, routed_cost, esc = [], [], 0
for g in EVAL:
    ctx, s = BASE[g["id"]][0], SMALL[g["id"]]
    c_small = cost_of(s.input_tokens, s.output_tokens, "small")
    a_large = traces[g["id"]][0]
    c_large = cost_of(a_large["gen_ai.usage.input_tokens"], a_large["gen_ai.usage.output_tokens"], "large")
    if passes_check(s.text, ctx):
        routed_ok.append(correct(g["id"], s.text))
        routed_cost.append(c_small)
    else:
        esc += 1
        routed_ok.append(correct(g["id"], BASE[g["id"]][1]))
        routed_cost.append(c_small + c_large)
STRATS["small only"] = {"acc": float(np.mean([correct(g["id"], SMALL[g["id"]].text) for g in EVAL])),
                        "cost": float(np.mean([cost_of(SMALL[g["id"]].input_tokens, SMALL[g["id"]].output_tokens,
                                                       "small") for g in EVAL]))}
STRATS["large only"] = {"acc": float(acc_full), "cost": float(np.mean(full_cost))}
STRATS["large, trimmed"] = {"acc": float(acc_trim), "cost": float(np.mean(trim_cost))}
STRATS["routed small -> large"] = {"acc": float(np.mean(routed_ok)), "cost": float(np.mean(routed_cost))}
print(f"small model's answers that pass the check: {N_EVAL - esc}/{N_EVAL}; escalated {esc}")
passed_wrong = sum(passes_check(SMALL[g["id"]].text, BASE[g["id"]][0]) and not correct(g["id"], SMALL[g["id"]].text)
                   for g in EVAL)
print(f"of the small answers that passed (and were kept), wrong by the regex check: {passed_wrong}")
print(f"{'strategy':24s}{'correct':>10s}{'cost per question':>20s}")
for k, v in STRATS.items():
    print(f"{k:24s}{int(round(v['acc'] * N_EVAL)):>6d}/{N_EVAL}{v['cost']:>20.6f}")

# %%
# Latency: time to first token (prefill) and time per generated token, from every timed call so far: the I4.5 traces
# and the TRIM replies (the 360M "large" model) and the SMALL replies (135M). On a busy laptop CPU these timings are
# noisy; the point is the shape, not the decimals.
section("latency: time to first token and generation")


def timing_rows(replies: list[Reply]) -> npt.NDArray[np.float64]:
    """(m, 4) array of ttft, total seconds, output tokens, input tokens, for replies that were timed when recorded."""
    return np.array([(r.ttft, r.seconds, r.output_tokens, r.input_tokens) for r in replies if r.seconds > 0],
                    dtype=float).reshape(-1, 4)


large_rows = [(a["llm.ttft_s"], a["llm.latency_s"], a["gen_ai.usage.output_tokens"], a["gen_ai.usage.input_tokens"])
              for a, _ in traces.values() if a.get("llm.ttft_s")]
T_LARGE = np.vstack([np.array(large_rows, dtype=float).reshape(-1, 4), timing_rows([r for _, r in TRIM.values()])])
T_SMALL = timing_rows(list(SMALL.values()))
for name, T in (("large (360M)", T_LARGE), ("small (135M)", T_SMALL)):
    per_token = (T[:, 1] - T[:, 0]) / np.maximum(T[:, 2] - 1, 1)
    print(f"~ {name}: {len(T)} timed calls, ~{np.mean(T[:, 3]):.0f} tokens in; TTFT median {np.median(T[:, 0]):.2f} s; "
          f"after the first token median {np.median(per_token) * 1000:.0f} ms per token")
slope, icpt = np.polyfit(T_LARGE[:, 2], T_LARGE[:, 1], 1)
print(f"~ large, straight-line fit: total ~= {icpt:.2f} s + {slope * 1000:.0f} ms x tokens out")
print("with streaming the reader waits the TTFT; without it, the whole total")

# %%
# Saving 3: a batch API for offline jobs (the nightly eval run, re-embedding, backfills): the same requests, submitted
# together and returned within a window, at a discount. VERIFY (as of 2026-12) the discount and turnaround.
section("saving 3: batch API for offline jobs")
eval_run = sum(cost_of(traces[g["id"]][0]["gen_ai.usage.input_tokens"],
                       traces[g["id"]][0]["gen_ai.usage.output_tokens"], "large") for g in DEV)
judge_run = sum(cost_of(traces[g["id"]][0]["gen_ai.usage.input_tokens"] + traces[g["id"]][0][
    "gen_ai.usage.output_tokens"], 12, "large") for g in DEV)
nightly = eval_run + judge_run
print(f"one eval run over the {len(DEV)} dev questions (answers + judge): ${nightly:.4f}; "
      f"through a batch API: ${nightly * PRICES['batch_discount']:.4f}")
print(f"500-question golden set nightly for a year: ${nightly / len(DEV) * 500 * 365:,.2f} interactive, "
      f"${nightly / len(DEV) * 500 * 365 * PRICES['batch_discount']:,.2f} batched")
print("never for a user waiting on the answer: a batch returns within hours, not seconds")

# %%
# Concurrency: asyncio with a semaphore sized to the provider's limit. The server is simulated: each request takes
# 100 ms, and more than LIMIT requests in flight at once get a 429 and must be retried after a short wait.
section("concurrency: throughput against the semaphore size")
LIMIT, SERVICE_S, N_REQ = 4, 0.10, 24


class FakeProvider:
    def __init__(self) -> None:
        self.in_flight, self.rejected = 0, 0

    async def call(self) -> bool:
        if self.in_flight >= LIMIT:
            self.rejected += 1
            await asyncio.sleep(0.005)
            return False  # 429 Too Many Requests
        self.in_flight += 1
        await asyncio.sleep(SERVICE_S)
        self.in_flight -= 1
        return True


async def run_batch(concurrency: int) -> tuple[float, int]:
    server, sem = FakeProvider(), asyncio.Semaphore(concurrency)

    async def one() -> None:
        async with sem:
            for attempt in range(20):
                if await server.call():
                    return
                await asyncio.sleep(0.05 * 2 ** min(attempt, 3))  # back off before retrying (I1.1)
            raise RuntimeError("gave up")

    t = time.perf_counter()
    await asyncio.gather(*(one() for _ in range(N_REQ)))
    return N_REQ / (time.perf_counter() - t), server.rejected


CONC = [1, 2, 4, 8, 16]
THRU = {}
for c in CONC:
    thr, rej = asyncio.run(run_batch(c))
    THRU[c] = (thr, rej)
    print(f"~ concurrency {c:2d}: {thr:5.1f} requests/s, {rej:3d} rejected with 429")
print(f"the ceiling is LIMIT / service time = {LIMIT} / {SERVICE_S} s = {LIMIT / SERVICE_S:.0f} requests/s; "
      "past it, more concurrency only buys 429s")

# %%
# Key plot: quality against cost for the four strategies.
section("key plot")
fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
markers = {"small only": "o", "large only": "s", "large, trimmed": "^", "routed small -> large": "D"}
for k, v in STRATS.items():
    ax.scatter(v["cost"] * 1e6, v["acc"], s=60, marker=markers[k], label=k, edgecolor="black", zorder=3)
ax.set_xlabel("cost per million questions (US$, illustrative prices)")
ax.set_ylabel(f"share correct (regex check, {N_EVAL} dev questions)")
ax.set_xlim(0, max(v["cost"] for v in STRATS.values()) * 1e6 * 1.3)
ax.set_ylim(0, 1)
cheap = min(STRATS, key=lambda k: STRATS[k]["cost"])
ax.set_title(f"Quality against cost on {N_EVAL} questions: '{cheap}' is cheapest;\n"
             "a gap of one question is noise at this n", fontsize=9)
ax.grid(alpha=0.3)
ax.legend(loc="lower right", fontsize=7)
fig.tight_layout()
fig.savefig(IMG / "i4_3_quality_vs_cost.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print("saved lessons/I/img/i4_3_quality_vs_cost.png")

# %%
# Try this (not graded):
# - Route on the model's self-reported confidence instead of the citation check: ask for "confidence: high/low" at the
#   end of the answer, and compare how many wrong answers each signal lets through.
# - Set N_TRIM = 1. Where does quality fall off?
# - Set LIMIT = 8 and rerun the concurrency cell: where is the new ceiling?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
