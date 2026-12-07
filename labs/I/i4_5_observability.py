# %% [markdown]
# # I4.5 Observability: tracing, logging prompts safely, online evals and feedback loops — lab
# Lesson: lessons/I/i4_5_observability.md
# Run: docker compose -f labs/I/docker-compose.yml up -d     (once: Postgres 18 + pgvector on 127.0.0.1:5433)
#      uv run python labs/I/i2_3_rag_pipeline.py   (first: it fills rag.chunks and records the 26 dev answers)
#      uv run python labs/I/i4_5_observability.py  (CPU, defaults: ~2.5 min on the first run, which generates 6
#      answers live to record their latency; ~40 s on later runs)
# GPU: no
# Backend: LLM_BACKEND=local (default), api (ANTHROPIC_API_KEY in .env), or replay. Answers come from I2.3's cassette
#      data/llm_cassettes/i2_rag_<source>.jsonl; the timed ones and the judge calls go to i4_<source>.jsonl.
# Writes the obs schema (spans, payloads, evals, feedback) that I4.3 and I4.4 read: run this lab before them.

# %%
from __future__ import annotations

import contextvars
import copy
import hashlib
import json
import os
import re
import sys
import time
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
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
OUT = ROOT / "outputs" / "i4_5"  # candidates file and scratch figures, gitignored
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
# GPU_SCALE: time every one of the 26 answers live on a free T4 (and the 1.7B model) instead of 6 on the laptop.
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
PROMPT_VERSION = "rag-v1"  # I1.2: every prompt has a version, and the trace records it
N_TIMED = 26 if GPU_SCALE else 6  # answers generated live so their latency is recorded
SAMPLE_PCT = 10  # online evals and full-text logging: 10% of traces
RETENTION_DAYS = {"redacted": 90, "full": 14}
ADMIN_DSN = os.environ.get("PG_ADMIN_DSN", "postgresql://postgres:course@127.0.0.1:5433/postgres")
torch.set_num_threads(min(12, os.cpu_count() or 4))
print(f"~ backend {BACKEND}, torch {torch.__version__}")

# %%
# PII redaction for the logs, copied from labs/I/i4_1_guardrails.py (regexes plus checksum and digit-count checks).
PATTERNS = {
    "EMAIL": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b"),
    "CARD": re.compile(r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])"),
    "PHONE": re.compile(r"(?<![\w-])(?:\+\d{1,3}[ -]?)?(?:\(\d{2,4}\)[ -]?)?\d{2,5}(?:[ -]\d{2,5}){1,3}(?![\w-])"),
}


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


def iban_ok(iban: str) -> bool:
    s = iban.replace(" ", "").upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", s):
        return False
    return int("".join(str(int(c, 36)) for c in s[4:] + s[:4])) % 97 == 1


VALIDATORS: dict[str, Callable[[str], bool]] = {
    "EMAIL": lambda s: True, "IBAN": iban_ok, "CARD": lambda s: luhn_ok(re.sub(r"\D", "", s)),
    "PHONE": lambda s: 10 <= len(re.sub(r"\D", "", s)) <= 13}


def redact(text: str) -> tuple[str, int]:
    """Mask every PII span with its type. -> (masked text, number of spans)."""
    found: list[tuple[int, int, str]] = []
    for kind, pat in PATTERNS.items():
        for m in pat.finditer(text):
            if not any(m.start() < b and a < m.end() for a, b, _ in found) and VALIDATORS[kind](m.group()):
                found.append((m.start(), m.end(), kind))
    for a, b, kind in sorted(found, reverse=True):
        text = text[:a] + f"[{kind}]" + text[b:]
    return text, len(found)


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
# Worked example by hand: percentiles, cost per request, and what sampling 10% of traces gives you.
section("worked example by hand")
lat = np.array([120, 150, 180, 200, 250, 300, 400, 900, 2500, 4000], dtype=float)
print(f"10 latencies (ms), sorted: {lat.astype(int).tolist()}")
print(f"mean {lat.mean():.0f} ms; p50 = midway between the 5th and 6th = {np.percentile(lat, 50):.0f} ms; "
      f"p95 = 9th + 0.55 x (10th - 9th) = {np.percentile(lat, 95):.0f} ms")
cost = (1500 * PRICES["input"] + 60 * PRICES["output"]) / 1e6
print(f"one request, 1,500 input + 60 output tokens at ${PRICES['input']:.2f} / ${PRICES['output']:.2f} per M: "
      f"(1500 x {PRICES['input']:.2f} + 60 x {PRICES['output']:.2f}) / 1e6 = ${cost:.6f}; 10,000 a day = "
      f"${cost * 10_000:.2f}")
print("10% sample of 10,000 traces a day = 1,000 judged; a 5% failure rate gives about 50 failing traces to read")

# %%
# The tracer, from scratch. A span has a trace id, its own id, its parent's id, a name, start and end times and
# attributes. A context variable holds the current span, so a span opened inside another becomes its child without
# passing ids around. Times come from a clock object, so traffic can be simulated over several days.
section("a tracer from scratch")
CURRENT: contextvars.ContextVar[Span | None] = contextvars.ContextVar("current_span", default=None)


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    start: datetime
    end: datetime | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "OK"
    child_real: float = 0.0  # real seconds spent inside child spans (already on the clock, so not counted twice)

    def set(self, **attrs: Any) -> None:
        self.attributes.update(attrs)

    @property
    def ms(self) -> float:
        return (self.end - self.start).total_seconds() * 1000


class Clock:
    """Simulated wall clock: starts at a given time and advances by measured (or recorded) durations."""

    def __init__(self, start: datetime) -> None:
        self.now = start

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


class Tracer:
    def __init__(self, clock: Clock) -> None:
        self.clock, self.finished, self.n = clock, [], 0

    def new_id(self, key: str) -> str:
        self.n += 1
        return hashlib.sha256(f"{key}:{self.n}".encode()).hexdigest()[:16]

    @contextmanager
    def span(self, name: str, trace_key: str = "", **attrs: Any) -> Iterator[Span]:
        parent = CURRENT.get()
        s = Span(parent.trace_id if parent else self.new_id(trace_key or name), self.new_id(name),
                 parent.span_id if parent else None, name, self.clock.now, attributes=dict(attrs))
        token = CURRENT.set(s)
        t = time.perf_counter()
        try:
            yield s
        except Exception as e:
            s.status = "ERROR"
            s.set(**{"error.type": type(e).__name__, "error.message": str(e)[:200]})
            raise
        finally:
            real = time.perf_counter() - t
            took = s.attributes.pop("_recorded_seconds", None)  # a replayed model call: use its recorded latency
            # the children already moved the clock; add only this span's own time outside them
            self.clock.advance(took if took is not None else max(real - s.child_real, 0.0))
            s.end = self.clock.now
            CURRENT.reset(token)
            if parent:
                parent.child_real += real
            self.finished.append(s)


demo = Tracer(Clock(datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)))
with demo.span("request", trace_key="demo") as root:
    with demo.span("retrieve") as r1:
        demo.clock.advance(0.040)
    with demo.span("generate") as r2:
        demo.clock.advance(1.200)
for s in demo.finished:
    print(f"{s.name:9s} trace {s.trace_id[:8]} span {s.span_id[:8]} parent {(s.parent_id or '-')[:8]:8s} "
          f"{s.ms:7.1f} ms")
assert r1.parent_id == r2.parent_id == root.span_id and r1.trace_id == root.trace_id
print("children share the root's trace id and point at it as parent: OK")

# %%
# The store: spans in Postgres, plus payloads (prompts and completions, redacted, with an expiry), online eval scores
# and user feedback, all keyed by trace id.
section("the obs schema in Postgres")
conn.execute("""
    DROP SCHEMA IF EXISTS obs CASCADE;
    CREATE SCHEMA obs;
    CREATE TABLE obs.spans (span_id text PRIMARY KEY, trace_id text NOT NULL, parent_id text, name text NOT NULL,
        start_ts timestamptz NOT NULL, end_ts timestamptz NOT NULL, status text NOT NULL, attributes jsonb NOT NULL);
    CREATE INDEX ON obs.spans (trace_id);
    CREATE INDEX ON obs.spans (name, start_ts);
    CREATE TABLE obs.payloads (trace_id text NOT NULL, kind text NOT NULL, full_text boolean NOT NULL,
        body text NOT NULL, expires_at timestamptz NOT NULL);
    CREATE TABLE obs.evals (trace_id text NOT NULL, evaluator text NOT NULL, label text, score real,
        created_at timestamptz NOT NULL);
    CREATE TABLE obs.feedback (trace_id text NOT NULL, thumbs smallint NOT NULL CHECK (thumbs IN (-1, 1)),
        comment text NOT NULL DEFAULT '', created_at timestamptz NOT NULL);
""")


def export(spans: list[Span]) -> None:
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO obs.spans VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                        [(s.span_id, s.trace_id, s.parent_id, s.name, s.start, s.end, s.status, Jsonb(s.attributes))
                         for s in spans])


print("tables: obs.spans, obs.payloads, obs.evals, obs.feedback")


def sampled(trace_id: str, pct: int = SAMPLE_PCT) -> bool:
    """Deterministic sampling: the same trace is always in or out, whichever process decides."""
    return int(hashlib.sha256(trace_id.encode()).hexdigest()[:8], 16) % 100 < pct


def log_payload(trace_id: str, kind: str, text: str, now: datetime) -> int:
    """Always store the redacted text; store the full text only for sampled traces, with a shorter retention."""
    masked, n = redact(text)
    conn.execute("INSERT INTO obs.payloads VALUES (%s, %s, false, %s, %s)",
                 [trace_id, kind, masked, now + timedelta(days=RETENTION_DAYS["redacted"])])
    if sampled(trace_id):
        conn.execute("INSERT INTO obs.payloads VALUES (%s, %s, true, %s, %s)",
                     [trace_id, kind, text, now + timedelta(days=RETENTION_DAYS["full"])])
    return n


# %%
# The traced pipeline: the P7 pipeline of I2.3 with a span per stage and the GenAI attributes on the model span.
# Traffic: the 26 dev questions from 4 users over 3 simulated days, plus one request that fails in retrieval.
section("tracing the P7 pipeline")
USERS = ["asha.k@example.com", "ben.okafor@example.org", "chloe.m@example.net", "dev.shah@example.com"]
CLOCK = Clock(datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc))
TRACER = Tracer(CLOCK)
TIMED = {g["id"] for g in DEV[:N_TIMED]}
RESULTS: dict[str, dict[str, Any]] = {}


def user_ref(email: str) -> str:
    """A stable pseudonymous user id for traces: never the email itself."""
    return "u_" + hashlib.sha256(email.encode()).hexdigest()[:8]


def traced_answer(g: dict, user: str, fail: bool = False) -> str:
    q = g["question"]
    with TRACER.span("rag.request", trace_key=g["id"] + user, **{"enduser.id": user_ref(user),
                                                                   "prompt.version": PROMPT_VERSION,
                                                                   "rag.question_id": g["id"]}) as root:
        try:
            with TRACER.span("retrieve", **{"retrieval.k": N_RETRIEVE}) as s:
                if fail:
                    raise TimeoutError("statement timeout after 2000 ms")
                hits = retrieve(q)
                s.set(**{"retrieval.hits": len(hits)})
            with TRACER.span("rerank", **{"rerank.keep": N_RERANK}):
                top = rerank(q, hits)
            with TRACER.span("assemble") as s:
                ctx = assemble(top)
                s.set(**{"context.tokens": ctx.tokens, "context.ids": ctx.ids})
            msg = f"<context>\n{ctx.text}\n</context>\n\nQuestion: {q}"
            model = API_MODEL if SOURCE == "api" else LOCAL_MODEL
            with TRACER.span("chat " + model, **{"gen_ai.operation.name": "chat", "gen_ai.request.model": model,
                                                 "gen_ai.provider.name": "anthropic" if SOURCE == "api" else "local",
                                                 "gen_ai.request.max_tokens": MAX_ANSWER}) as s:
                rec_before = USAGE.get("generate", {}).get("recorded", 0)
                reply = llm(SYSTEM, SHOTS + [{"role": "user", "content": msg}], max_tokens=MAX_ANSWER,
                            tag="generate", timed=g["id"] in TIMED)
                replayed = USAGE["generate"]["recorded"] > rec_before
                cost = (reply.input_tokens * PRICES["input"] + reply.output_tokens * PRICES["output"]) / 1e6
                s.set(**{"gen_ai.usage.input_tokens": reply.input_tokens,
                         "gen_ai.usage.output_tokens": reply.output_tokens,
                         "gen_ai.usage.cache_read_input_tokens": reply.cached_tokens,
                         "gen_ai.response.finish_reasons": [reply.stop_reason], "llm.cost_usd": round(cost, 8),
                         "llm.cache_hit": replayed and reply.seconds == 0,
                         "llm.latency_s": round(reply.seconds, 3) if reply.seconds else None,
                         "llm.ttft_s": round(reply.ttft, 3) if reply.ttft else None})
                if reply.seconds:  # the latency measured when the reply was generated
                    s.set(_recorded_seconds=reply.seconds)
            with TRACER.span("guardrails.output") as s:
                a = parse_answer(reply.text)
                try:
                    RagAnswer.model_validate(a, context={"allowed": ctx.ids})
                    schema_ok = True
                except ValidationError:
                    schema_ok = False
                grounded = a["refused"] or (bool(a["sentences"]) and all(x["citations"] for x in a["sentences"]))
                s.set(**{"answer.refused": a["refused"], "answer.schema_ok": schema_ok, "answer.grounded": grounded})
            n_pii = log_payload(root.trace_id, "prompt", f"user={user}\n{msg}", CLOCK.now)
            n_pii += log_payload(root.trace_id, "completion", reply.text, CLOCK.now)
            root.set(**{"llm.cost_usd": round(cost, 8), "answer.refused": a["refused"],
                        "answer.grounded": grounded, "log.pii_redacted": n_pii})
            RESULTS[root.trace_id] = {"g": g, "ctx": ctx, "answer": reply.text, "user": user}
        except TimeoutError as e:  # the child span is already ERROR; mark the request too, then answer with an error
            root.status = "ERROR"
            root.set(**{"error.type": type(e).__name__})
    return root.trace_id


t = time.perf_counter()
TRAFFIC = [(g, USERS[i % 4], i % 3) for i, g in enumerate(DEV)]
TRACE_IDS = []
for day in range(3):
    CLOCK.now = datetime(2026, 12, 1 + day, 9, 0, tzinfo=timezone.utc)
    for g, user, d in TRAFFIC:
        if d == day:
            TRACE_IDS.append(traced_answer(g, user))
            CLOCK.advance(600)  # the next request arrives 10 minutes later
    if day == 1:
        TRACE_IDS.append(traced_answer(DEV[19], USERS[1], fail=True))
export(TRACER.finished)
u = USAGE["generate"]
print(f"~ {len(TRACE_IDS)} requests traced in {time.perf_counter() - t:.0f} s ({u['recorded']} answers replayed)")
n_spans = conn.execute("SELECT count(*), count(DISTINCT trace_id) FROM obs.spans").fetchone()
print(f"{n_spans[0]} spans in {n_spans[1]} traces; {len(TIMED)} answers carry a measured latency")
one = TRACE_IDS[0]
for name, parent, ms, attrs in conn.execute("""
        SELECT s.name, p.name, extract(epoch FROM s.end_ts - s.start_ts) * 1000, s.attributes
        FROM obs.spans s LEFT JOIN obs.spans p ON p.span_id = s.parent_id
        WHERE s.trace_id = %s ORDER BY s.start_ts, s.parent_id NULLS FIRST""", [one]):
    keep = {k: v for k, v in attrs.items() if k.startswith(("gen_ai.usage", "context.tokens", "answer."))}
    print(f"~ {name:42s} parent {parent or '-':12s} {ms:8.1f} ms {keep}")

# %%
# The same spans with the OpenTelemetry SDK: a TracerProvider, a span processor and an exporter. Here the exporter
# keeps spans in memory so we can compare; in production it is OTLP to a collector. The attribute names follow the
# GenAI semantic conventions, which are still marked "development" (VERIFY (as of 2026-12)).
section("with the OpenTelemetry SDK")
from opentelemetry import trace as ot  # noqa: E402
from opentelemetry.sdk.resources import Resource  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as GA  # noqa: E402

exporter = InMemorySpanExporter()
provider = TracerProvider(resource=Resource.create({"service.name": "p7-rag"}))
provider.add_span_processor(SimpleSpanProcessor(exporter))
otel = provider.get_tracer("i4_5")
g = DEV[0]
with otel.start_as_current_span("rag.request") as root_span:
    root_span.set_attribute("prompt.version", PROMPT_VERSION)
    with otel.start_as_current_span("retrieve"):
        hits = retrieve(g["question"])
    with otel.start_as_current_span("rerank"):
        top = rerank(g["question"], hits)
    with otel.start_as_current_span("assemble"):
        ctx = assemble(top)
    model = API_MODEL if SOURCE == "api" else LOCAL_MODEL
    with otel.start_as_current_span(f"chat {model}", kind=ot.SpanKind.CLIENT) as s:
        reply = llm(SYSTEM, SHOTS + [{"role": "user", "content": f"<context>\n{ctx.text}\n</context>\n\n"
                                                                  f"Question: {g['question']}"}],
                    max_tokens=MAX_ANSWER, tag="generate", timed=g["id"] in TIMED)
        s.set_attributes({GA.GEN_AI_OPERATION_NAME: "chat", GA.GEN_AI_REQUEST_MODEL: model,
                          GA.GEN_AI_USAGE_INPUT_TOKENS: reply.input_tokens,
                          GA.GEN_AI_USAGE_OUTPUT_TOKENS: reply.output_tokens})
    with otel.start_as_current_span("guardrails.output"):
        pass
spans = exporter.get_finished_spans()
by_id = {sp.context.span_id: sp.name for sp in spans}
otel_tree = sorted((sp.name, by_id.get(sp.parent.span_id) if sp.parent else None) for sp in spans)
mine = sorted((s.name, next((p.name for p in TRACER.finished if p.span_id == s.parent_id), None))
              for s in TRACER.finished if s.trace_id == TRACE_IDS[0])
print("OpenTelemetry spans (name, parent): " + "; ".join(f"{n} <- {p or '-'}" for n, p in otel_tree))
assert otel_tree == mine, (otel_tree, mine)
print("same span names and parent links as the from-scratch tracer: OK")
model_span = next(sp for sp in spans if sp.name.startswith("chat"))
print(f"model span attributes: {dict(model_span.attributes)}")
print(f"one trace id for all {len(spans)} spans: {len({sp.context.trace_id for sp in spans}) == 1}")

# %%
# Safe logging: what is stored, for how long, and the retention job.
section("logging prompts safely")
rows = conn.execute("SELECT full_text, count(*), count(DISTINCT trace_id) FROM obs.payloads GROUP BY full_text "
                    "ORDER BY full_text").fetchall()
for full, n, nt in rows:
    print(f"{'full text' if full else 'redacted'}: {n} payloads from {nt} traces, kept "
          f"{RETENTION_DAYS['full' if full else 'redacted']} days")
masked = conn.execute("SELECT body FROM obs.payloads WHERE kind = 'prompt' AND NOT full_text LIMIT 1").fetchone()[0]
print(f"a redacted prompt starts: {masked[:60]!r}")
leaks = conn.execute("SELECT count(*) FROM obs.payloads WHERE NOT full_text AND body ~ '[A-Za-z0-9._%%+-]+@'"
                     ).fetchone()[0]
print(f"redacted payloads that still contain an email address: {leaks}")
emails_in_spans = conn.execute("SELECT count(*) FROM obs.spans WHERE attributes::text ~ '@'").fetchone()[0]
print(f"spans whose attributes contain an '@': {emails_in_spans} (users are recorded as {user_ref(USERS[0])}, "
      "not by email)")
deleted = conn.execute("DELETE FROM obs.payloads WHERE expires_at < %s", [datetime(2026, 12, 20, tzinfo=timezone.utc)]
                       ).rowcount
print(f"retention job on 2026-12-20 deletes {deleted} full-text payloads (their 14 days are over); "
      f"{conn.execute('SELECT count(*) FROM obs.payloads').fetchone()[0]} redacted ones remain")

# %%
# The dashboard numbers, in SQL over obs.spans.
section("dashboard SQL")
DASH = {
    "requests, errors and refusals per day": """
        SELECT start_ts::date AS day, count(*) AS requests,
               count(*) FILTER (WHERE status = 'ERROR') AS errors,
               count(*) FILTER (WHERE (attributes->>'answer.refused')::boolean) AS refusals,
               round(sum((attributes->>'llm.cost_usd')::numeric), 6) AS cost_usd
        FROM obs.spans WHERE parent_id IS NULL GROUP BY 1 ORDER BY 1""",
    "tokens and cost per request": """
        SELECT round(avg((attributes->>'gen_ai.usage.input_tokens')::int)) AS avg_input,
               round(avg((attributes->>'gen_ai.usage.output_tokens')::int), 1) AS avg_output,
               max((attributes->>'gen_ai.usage.input_tokens')::int) AS max_input,
               round(avg((attributes->>'llm.cost_usd')::numeric), 6) AS avg_cost_usd
        FROM obs.spans WHERE attributes ? 'gen_ai.usage.input_tokens'""",
    "cost per user": """
        SELECT attributes->>'enduser.id' AS user_ref, count(*) AS requests,
               round(sum((attributes->>'llm.cost_usd')::numeric), 6) AS cost_usd
        FROM obs.spans WHERE parent_id IS NULL GROUP BY 1 ORDER BY 3 DESC NULLS LAST""",
    "grounded rate and schema failures": """
        SELECT count(*) FILTER (WHERE (attributes->>'answer.grounded')::boolean) AS grounded,
               count(*) FILTER (WHERE NOT (attributes->>'answer.schema_ok')::boolean) AS schema_fail,
               count(*) AS answers
        FROM obs.spans WHERE name = 'guardrails.output'""",
}
for title, sql in DASH.items():
    cur = conn.execute(sql)
    cols = [d.name for d in cur.description]
    print(f"-- {title}")
    print("   " + " | ".join(cols))
    for row in cur.fetchall():
        print("   " + " | ".join(str(x) for x in row))
LAT_SQL = """
    SELECT name, count(*) AS n,
           percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(epoch FROM end_ts - start_ts) * 1000) AS p50_ms,
           percentile_cont(0.95) WITHIN GROUP (ORDER BY extract(epoch FROM end_ts - start_ts) * 1000) AS p95_ms
    FROM obs.spans WHERE status = 'OK' GROUP BY name ORDER BY p95_ms DESC"""
print("-- latency per span name (p50 and p95; varies run to run)")
for name, n, p50, p95 in conn.execute(LAT_SQL):
    print(f"~  {name:42s} n={n:2d} p50 {p50:8.1f} ms  p95 {p95:8.1f} ms")
hit = conn.execute("SELECT count(*) FILTER (WHERE (attributes->>'llm.cache_hit')::boolean), count(*) FROM obs.spans "
                   "WHERE attributes ? 'llm.cache_hit'").fetchone()
print(f"model spans served from the cassette with no recorded latency (a cache hit): {hit[0]}/{hit[1]}")

# %%
# Online evals: sample 10% of traces and run the I2.4 faithfulness judge on them, after the request has been answered
# (here in a loop; in production a job reading new traces). The cheap deterministic check (grounded) already ran on
# 100% of traces inside the request.
section("online evals on a 10% sample")
JUDGE_FAITHFUL = ("You check answers against context passages. Reply with one word, supported or unsupported, then a "
                  "colon and a short reason. The answer is supported only if every claim in it is stated in the "
                  "context.")
FAITHFUL_SHOTS = [  # from labs/I/i2_4_rag_evals.py
    {"role": "user", "content": "<context>\n[d1:c1] The server listens on port 5432 unless the port setting is "
                                "changed.\n</context>\n\nAnswer: PostgreSQL listens on port 5432 by default [d1:c1]."},
    {"role": "assistant", "content": "supported: the context states port 5432."},
    {"role": "user", "content": "<context>\n[d1:c1] The server listens on port 5432 unless the port setting is "
                                "changed.\n</context>\n\nAnswer: PostgreSQL listens on port 5432 and accepts 100 "
                                "connections by default [d1:c1]."},
    {"role": "assistant", "content": "unsupported: the context does not mention 100 connections."},
]
VERDICT = re.compile(r"^\W*(supported|unsupported)\b", re.I)
sample = [tid for tid in TRACE_IDS if tid in RESULTS and sampled(tid)]
for tid in sample:
    r = RESULTS[tid]
    raw = llm(JUDGE_FAITHFUL, FAITHFUL_SHOTS + [{"role": "user", "content": f"<context>\n{r['ctx'].text}\n</context>"
                                                                          f"\n\nAnswer: {r['answer'].strip()}"}],
              max_tokens=20, stop=["\n"], tag="judge").text
    m = VERDICT.match(raw.strip())
    label = m.group(1).lower() if m else "unparseable"
    conn.execute("INSERT INTO obs.evals VALUES (%s, 'faithful-judge-v1', %s, %s, now())",
                 [tid, label, {"supported": 1.0, "unsupported": 0.0}.get(label)])
    print(f"{r['g']['id']}: judge says {label!r} (human label: "
          f"{LABELS[r['g']['id']]['faithful'] if r['g']['id'] in LABELS else 'none'})")
print(f"sampled {len(sample)} of {len(RESULTS)} answered traces ({len(sample) / len(RESULTS):.0%}; the hash decides, "
      f"so the share is near {SAMPLE_PCT}%, not exactly)")

# %%
# Feedback: a thumbs endpoint stores one row per click against the trace id. Here the clicks are simulated from the
# I2.4 human labels: users who got a wrong answer click thumbs-down half the time, right answers get a thumbs-up a
# third of the time, and most answers get no click at all, as in production.
section("feedback and the loop back to the golden set")


def feedback(trace_id: str, thumbs: int, comment: str = "") -> None:
    """What POST /feedback {trace_id, thumbs, comment} does: validate, then store."""
    if thumbs not in (-1, 1) or not conn.execute("SELECT 1 FROM obs.spans WHERE trace_id = %s LIMIT 1",
                                                 [trace_id]).fetchone():
        raise ValueError("unknown trace or bad thumbs value")
    conn.execute("INSERT INTO obs.feedback VALUES (%s, %s, %s, now())", [trace_id, thumbs, redact(comment)[0]])


n_wrong = n_right = 0
for tid, r in RESULTS.items():
    lab = LABELS.get(r["g"]["id"])
    if lab and not lab["correct"]:
        n_wrong += 1
        if n_wrong % 2 == 1:
            feedback(tid, -1, "wrong answer, email me at asha.k@example.com" if n_wrong == 1 else "")
    elif lab and lab["correct"]:
        n_right += 1
        if n_right % 3 == 1:
            feedback(tid, 1)
fb = conn.execute("SELECT thumbs, count(*) FROM obs.feedback GROUP BY thumbs ORDER BY thumbs").fetchall()
print(f"feedback rows: {dict(fb)}; comment stored as "
      f"{conn.execute('SELECT comment FROM obs.feedback WHERE comment <> %s', ['']).fetchone()[0]!r}")
CANDIDATES_SQL = """
    SELECT r.trace_id,
           array_remove(ARRAY[CASE WHEN f.thumbs = -1 THEN 'thumbs-down' END,
                              CASE WHEN e.label = 'unsupported' THEN 'judge: unsupported' END,
                              CASE WHEN NOT (g.attributes->>'answer.grounded')::boolean THEN 'not grounded' END],
                        NULL) AS reasons
    FROM obs.spans r
    JOIN obs.spans g ON g.trace_id = r.trace_id AND g.name = 'guardrails.output'
    LEFT JOIN obs.feedback f ON f.trace_id = r.trace_id
    LEFT JOIN obs.evals e ON e.trace_id = r.trace_id
    WHERE r.parent_id IS NULL AND (f.thumbs = -1 OR e.label = 'unsupported')
    ORDER BY r.start_ts"""
cands = conn.execute(CANDIDATES_SQL).fetchall()
with (OUT / "golden_candidates.jsonl").open("w", encoding="utf-8") as f:
    for tid, reasons in cands:
        r = RESULTS[tid]
        f.write(json.dumps({"id": f"cand-{r['g']['id']}", "trace_id": tid, "question": r["g"]["question"],
                            "answer_given": redact(r["answer"])[0], "reasons": reasons, "status": "to review",
                            "answer": None, "evidence": []}) + "\n")
print(f"{len(cands)} traces become candidate golden-set items (outputs/i4_5/golden_candidates.jsonl), e.g.:")
for tid, reasons in cands[:4]:
    print(f"  {RESULTS[tid]['g']['id']}: {RESULTS[tid]['g']['question'][:50]!r} {reasons}")
print("a person writes the reference answer and evidence before an item joins the golden set")

# %%
# Key plot: the waterfall of one timed trace.
section("key plot")
tid = next(t for t in TRACE_IDS if t in RESULTS and RESULTS[t]["g"]["id"] in TIMED)
rows = conn.execute("SELECT name, start_ts, end_ts, attributes FROM obs.spans WHERE trace_id = %s ORDER BY start_ts, "
                    "parent_id NULLS FIRST", [tid]).fetchall()
t_root = rows[0][1]
fig, ax = plt.subplots(figsize=(7, 3.2), dpi=120)
for i, (name, a, b, attrs) in enumerate(rows):
    x0, w = (a - t_root).total_seconds(), (b - a).total_seconds()
    ax.barh(i, max(w, 0.02), left=x0, color=f"C{i}", edgecolor="black", hatch="//" if i == 0 else None)
    ax.text(x0 + max(w, 0.02) + 0.05, i, f"{w * 1000:,.0f} ms", va="center", fontsize=7)
    if attrs.get("llm.ttft_s"):
        ax.plot(x0 + attrs["llm.ttft_s"], i, marker="|", markersize=14, color="black")
        ax.text(x0 + attrs["llm.ttft_s"], i - 0.42, "first token", fontsize=6, ha="center")
ax.set_yticks(range(len(rows)), [r[0][:28] for r in rows], fontsize=7)
ax.invert_yaxis()
ax.set_xlabel("seconds since the request arrived")
gen_share = sum((b - a).total_seconds() for n, a, b, _ in rows if n.startswith("chat")) / \
    (rows[0][2] - rows[0][1]).total_seconds()
ax.set_title(f"One P7 request ({RESULTS[tid]['g']['id']}): the model call is {gen_share:.0%} of the time",
             fontsize=9)
ax.set_xlim(0, (rows[0][2] - rows[0][1]).total_seconds() * 1.15)
fig.tight_layout()
fig.savefig(IMG / "i4_5_trace_waterfall.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"~ saved lessons/I/img/i4_5_trace_waterfall.png ({RESULTS[tid]['g']['id']}, model {gen_share:.0%} of the time)")

# %%
# Try this (not graded):
# - Set SAMPLE_PCT = 100 and rerun: how many judge calls, and how many more candidates?
# - Add a span attribute for the retrieval recall of the golden evidence (I2.4) and chart it per day.
# - Point an OTLP exporter at a local collector (or a hosted LLM tracing tool; VERIFY which accept OTLP) instead of
#   the in-memory exporter.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
