# %% [markdown]
# # I2.3 exercise 2 — context budget and chunk order (solution)
# Run after labs/I/i2_3_rag_pipeline.py (it fills rag.chunks):
#   uv run python answers/lessons/I/i2_3_rag_pipeline_ex2.py   (CPU: ~4 min the first time, the 360M model writes 26
#   answers into its own cassette data/llm_cassettes/i2_3_ex2_local.jsonl; ~1 min after that)
# The pipeline code below is copied from labs/I/i2_3_rag_pipeline.py.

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
import torch
from pgvector.psycopg import register_vector
from sklearn.metrics import cohen_kappa_score, ndcg_score
from pydantic import BaseModel, ValidationError, ValidationInfo, field_validator

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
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
OUT = ROOT / "outputs" / "i2_ex2"  # scratch figures, gitignored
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
# GPU_SCALE: the 1.7B instruct model writes the answers and judges them on a free T4 (Postgres stays on the
# laptop). The settings below are I2.3's: the cassette only matches requests built exactly as I2.3 built them.
GPU_SCALE = False
BACKEND = os.environ.get("LLM_BACKEND", "local")  # local | api | replay
FRESH = os.environ.get("LLM_FRESH") == "1"
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"  # VERIFY (as of 2026-12)
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"  # trained on MS MARCO passage ranking; VERIFY (as of 2026-12)
LOCAL_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct" if GPU_SCALE else "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISIONS = {"sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
             "cross-encoder/ms-marco-MiniLM-L6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
             "HuggingFaceTB/SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951"}
API_MODEL = os.environ.get("LLM_MODEL", "claude-haiku-5-5")  # VERIFY (as of 2026-12)
DIM, WINDOW, OVERLAP = 384, 256, 50
N_RETRIEVE, N_RERANK = 30, 6  # hybrid retrieval returns 30 candidates; the cross-encoder keeps the best 6
CONTEXT_BUDGET = 1200  # tokens of context, counted with the generator's tokenizer
MAX_ANSWER = 80
RRF_K = 60
ADMIN_DSN = os.environ.get("PG_ADMIN_DSN", "postgresql://postgres:course@127.0.0.1:5433/postgres")
torch.set_num_threads(min(12, os.cpu_count() or 4))
print(f"~ backend {BACKEND}, torch {torch.__version__}")

# %%
# Shared pieces, copied from labs/I/i2_3_rag_pipeline.py: golden set, connection, embedder, the four stages,
# the LLM backend and the answer format. They must match I2.3 exactly for the recorded answers to be reused.
def norm(s: str) -> str:
    """Collapse whitespace, so evidence matches across line breaks."""
    return re.sub(r"\s+", " ", s).strip()


GOLDEN_PATH = Path(os.environ.get("RAG_GOLDEN", ROOT / "labs" / "I" / "rag" / "golden_pgdocs.jsonl"))
GOLDEN = [json.loads(line) for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
DEV = [g for g in GOLDEN if g.get("split", "dev") == "dev"]

try:
    conn = psycopg.connect(ADMIN_DSN, autocommit=True, connect_timeout=3)
except psycopg.OperationalError as e:
    raise SystemExit(f"Postgres is not reachable ({e.__class__.__name__}). Start it with:\n"
                     "  docker compose -f labs/I/docker-compose.yml up -d") from e
conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
register_vector(conn)
st = SentenceTransformer(EMBEDDER, revision=REVISIONS.get(EMBEDDER), device=DEVICE)


# %%
OR_QUERY = "to_tsquery('simple', replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | '))"  # I2.2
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
    score: float  # the stage's score: RRF after retrieval, cross-encoder logit after reranking

    @property
    def label(self) -> str:
        return f"d{self.doc_id}:c{self.ordinal}"


def retrieve(question: str, k: int = N_RETRIEVE) -> list[Hit]:
    """Hybrid search: the top-k chunks by reciprocal rank fusion of vector and full-text rankings."""
    v = st.encode([question], normalize_embeddings=True)[0]
    return [Hit(*row[:7], float(row[7])) for row in conn.execute(HYBRID_SQL, {"v": v, "q": question, "k": k})]


def is_relevant(h: Hit, ev: dict[str, str]) -> bool:
    return h.slug == ev["doc"] and norm(ev["text"]) in norm(h.text)


def recall(hits: list[Hit], g: dict, k: int) -> float:
    """Share of the question's evidence strings found in the top-k hits."""
    return float(np.mean([any(is_relevant(h, e) for h in hits[:k]) for e in g["evidence"]]))


ce_tok = AutoTokenizer.from_pretrained(RERANKER, revision=REVISIONS.get(RERANKER))
ce_model = AutoModelForSequenceClassification.from_pretrained(RERANKER, revision=REVISIONS.get(RERANKER)).eval()


@torch.no_grad()
def cross_scores(question: str, passages: list[str], batch: int = 16) -> FloatArray:
    """Read (question, passage) together through one encoder; the [CLS] head gives a relevance logit. -> (n,)"""
    out = []
    for i in range(0, len(passages), batch):
        enc = ce_tok([question] * len(passages[i:i + batch]), passages[i:i + batch], padding=True,
                     truncation="only_second", max_length=512, return_tensors="pt")
        out.append(ce_model(**enc).logits[:, 0].double().numpy())  # (b,) one logit per pair
    return np.concatenate(out)


def rerank(question: str, hits: list[Hit], n: int = N_RERANK) -> list[Hit]:
    """Re-score the candidates with the cross-encoder and keep the best n."""
    s = cross_scores(question, [h.heading_path + "\n" + h.text for h in hits])
    order = np.argsort(-s, kind="stable")[:n]
    return [Hit(**{**hits[i].__dict__, "score": float(s[i])}) for i in order]


gen_tok = AutoTokenizer.from_pretrained(LOCAL_MODEL, revision=REVISIONS.get(LOCAL_MODEL))


def overlap_len(a: str, b: str, max_chars: int = 400) -> int:
    """Length of the longest suffix of a that is a prefix of b (the text two overlapping windows share)."""
    for n in range(min(len(a), len(b), max_chars), 0, -1):
        if a.endswith(b[:n]):
            return n
    return 0


@dataclass
class Context:
    text: str
    ids: list[str]  # the labels in the context, in order
    tokens: int
    dropped: list[str] = field(default_factory=list)  # reranked chunks that did not fit the budget


def assemble(hits: list[Hit], budget: int = CONTEXT_BUDGET) -> Context:
    """Greedy by rerank score within the budget; then group by document (best document first), reading order inside,
    trimming the text an adjacent window already showed."""
    chosen, used, dropped = [], 0, []
    for h in hits:
        n = len(gen_tok(h.text, add_special_tokens=False)["input_ids"]) + 12  # + the label line
        if used + n <= budget:
            chosen.append(h)
            used += n
        else:
            dropped.append(h.label)
    best_rank = {}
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


# %%
@dataclass
class Reply:
    content: list[dict[str, Any]]
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0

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
        out, full, hit = self.prefill(system, messages)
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
                 temperature: float, stop: list[str]) -> Reply:
        body: dict[str, Any] = {"model": self.model, "max_tokens": max_tokens, "messages": messages,
                                "temperature": temperature}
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
CASSETTE = Cassette(DATA / "llm_cassettes" / f"i2_rag_{os.environ.get('LLM_REPLAY_SOURCE', SOURCE)}.jsonl")
CASSETTE.path.parent.mkdir(parents=True, exist_ok=True)
_backends: dict[str, Any] = {}
USAGE: dict[str, dict[str, int]] = {}


def llm(system: str | None, messages: list[dict[str, Any]], max_tokens: int = 64, temperature: float = 0.0,
        stop: list[str] | None = None, tag: str = "", model: str | None = None) -> Reply:
    """Call the backend (or `model`, a second local model), or reuse the recorded reply for an identical request."""
    request = {"model": model or (API_MODEL if SOURCE == "api" else LOCAL_MODEL), "system": system, "messages": messages,
               "max_tokens": max_tokens, "temperature": temperature, "stop": stop or []}
    k = Cassette.key(request)
    u = USAGE.setdefault(tag, {"calls": 0, "recorded": 0, "input": 0, "output": 0})
    if k in CASSETTE.records and not FRESH:
        reply = Reply(**CASSETTE.records[k])
        u["recorded"] += 1
    elif BACKEND == "replay":
        raise SystemExit(f"replay: no recorded response for request {k}; run once with LLM_BACKEND=local first")
    else:
        name = request["model"]
        if name not in _backends:
            _backends[name] = APIBackend(name) if BACKEND == "api" and name == API_MODEL else LocalBackend(name)
        reply = _backends[name](system, messages, max_tokens, temperature, stop or [])
        CASSETTE.put(k, reply)
    u["calls"] += 1
    u["input"] += reply.input_tokens
    u["output"] += reply.output_tokens
    return reply


print(f"backend {BACKEND}; cassette data/llm_cassettes/{CASSETTE.path.name}")

# %%
SYSTEM = ("You answer questions about the PostgreSQL documentation using only the numbered context passages. "
          "Write one to three short sentences. End every sentence with the id of the passage it comes from, in "
          "square brackets, for example [d3:c5]. If the context does not contain the answer, reply exactly: "
          "I don't know.")
# Two worked examples (few-shot, I1.2): one cited answer, one refusal. Without them the 360M model wrote no citation
# and no refusal on any of the 26 questions; with them it imitates the format, which is not the same as obeying it.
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
        """Every cited id must be one of the ids that were in the context (passed as validation context)."""
        allowed = set((info.context or {}).get("allowed", []))
        bad = sorted({c for s in v for c in s.citations if c not in allowed})
        if bad:
            raise ValueError(f"cites ids that were not in the context: {bad}")
        return v


def parse_answer(text: str) -> dict[str, Any]:
    """Split the model's text into sentences and their [dX:cY] citations (format, not truth)."""
    t = text.strip()
    if t.lower().startswith(REFUSAL):
        return {"refused": True, "sentences": []}
    sentences = []
    for s in re.split(r"(?<=[.!?\]])\s+(?=[A-Z])", t):
        if s.strip():
            sentences.append({"text": CITE.sub("", s).strip(), "citations": CITE.findall(s)})
    return {"refused": False, "sentences": sentences}



# %%
# (a) Context recall: does at least one chunk holding an evidence string survive assembly, at each budget?
section("(a) context recall by budget")
LAB_CASSETTE = CASSETTE  # the lab's recordings: the reading-order answers are already there
EX_CASSETTE = Cassette(DATA / "llm_cassettes" / f"i2_3_ex2_{SOURCE}.jsonl")  # new answers go here, not into the lab's
answerable = [g for g in DEV if g["evidence"]]
TOP = {g["id"]: rerank(g["question"], retrieve(g["question"]))[:N_RERANK] for g in DEV}
lab_ids = {}
print(f"{'budget':>6s} {'context recall':>15s} {'mean tokens':>12s} {'mean chunks':>12s}")
for budget in (300, 600, 1200, 2400):
    hit, toks, n = [], [], []
    for g in answerable:
        ctx = assemble(TOP[g["id"]], budget=budget)
        kept = [h for h in TOP[g["id"]] if h.label in ctx.ids]
        hit.append(any(is_relevant(h, e) for h in kept for e in g["evidence"]))
        toks.append(ctx.tokens)
        n.append(len(ctx.ids))
        if budget == CONTEXT_BUDGET:
            lab_ids[g["id"]] = ctx.ids
    print(f"{budget:6d} {np.mean(hit):15.3f} {np.mean(toks):12.0f} {np.mean(n):12.1f}")
print("(6 reranked chunks are the most any budget can hold; at 2400 all 6 fit)")


# %%
# (b) Same budget, chunks in reverse order (worst document first, last chunk first).
section("(b) answers with the chunks in reverse order")


def assemble_reversed(hits: list[Hit], budget: int = CONTEXT_BUDGET) -> Context:
    """assemble(), then the kept chunks in the opposite order (each chunk keeps its own heading label)."""
    ctx = assemble(hits, budget)
    by_label = {h.label: h for h in hits}
    parts = []
    for label in reversed(ctx.ids):
        h = by_label[label]
        text = f"({h.title} > {h.heading_path.split(' > ')[-1]}) " + h.text if h.heading_path else h.text
        parts.append(f"[{label}] {text}")
    body = "\n\n".join(parts)
    return Context(body, list(reversed(ctx.ids)), len(gen_tok(body, add_special_tokens=False)["input_ids"]),
                   ctx.dropped)


def outcome(raw: str, ctx: Context) -> str:
    try:
        a = RagAnswer.model_validate(parse_answer(raw), context={"allowed": ctx.ids})
    except ValidationError:
        return "rejected"
    if a.refused:
        return "refused"
    return "cited" if all(s.citations for s in a.sentences) else "uncited"


counts = {"reading order (lab)": {}, "reversed": {}}
t = time.perf_counter()
for name, fn, cassette in (("reading order (lab)", assemble, LAB_CASSETTE),
                           ("reversed", assemble_reversed, EX_CASSETTE)):
    CASSETTE = cassette  # llm() reads the global
    for g in DEV:
        ctx = fn(TOP[g["id"]])
        msg = f"<context>\n{ctx.text}\n</context>\n\nQuestion: {g['question']}"
        raw = llm(SYSTEM, SHOTS + [{"role": "user", "content": msg}], max_tokens=MAX_ANSWER, tag=name).text
        counts[name][g["id"]] = outcome(raw, ctx)
print(f"~ 52 answers in {time.perf_counter() - t:.0f} s ({sum(u['recorded'] for u in USAGE.values())} reused)")
print(f"{'order':22s}" + "".join(f"{o:>9s}" for o in ("refused", "cited", "uncited", "rejected")))
for name, c in counts.items():
    print(f"{name:22s}" + "".join(f"{sum(v == o for v in c.values()):9d}" for o in ("refused", "cited", "uncited",
                                                                                     "rejected")))
changed = [gid for gid in counts["reversed"] if counts["reversed"][gid] != counts["reading order (lab)"][gid]]
print(f"questions whose outcome changed: {len(changed)} of {len(DEV)} {changed}")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
