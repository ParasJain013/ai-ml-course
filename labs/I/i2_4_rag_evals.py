# %% [markdown]
# # I2.4 Evals for RAG — lab
# Lesson: lessons/I/i2_4_rag_evals.md
# Run: docker compose -f labs/I/docker-compose.yml up -d     (once: Postgres 18 + pgvector on 127.0.0.1:5433)
#      uv run python labs/I/i2_3_rag_pipeline.py   (first: it fills rag.chunks and records the 26 answers)
#      uv run python labs/I/i2_4_rag_evals.py      (CPU, defaults: ~4 min on the first run, mostly the judge calls;
#      ~1.5 min on later runs, which reuse every recorded model reply. Downloads SmolLM2-135M-Instruct, ~270 MB)
# GPU: no
# Backend: LLM_BACKEND=local (default), api (ANTHROPIC_API_KEY in .env), or replay. Answers and judge verdicts are
#      recorded in data/llm_cassettes/i2_rag_<source>.jsonl (shared with I2.3); LLM_FRESH=1 ignores them.
# Human labels: labs/I/rag/labels_dev_<source>.jsonl (RAG_LABELS overrides); labels whose answer changed are skipped.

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
OUT = ROOT / "outputs" / "i2_4"  # scratch figures, gitignored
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
# I2.4 settings.
JUDGE_SMALL = "HuggingFaceTB/SmolLM2-135M-Instruct"  # a second, smaller judge for the self-preference test
REVISIONS[JUDGE_SMALL] = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
JUDGE_MAIN = API_MODEL if SOURCE == "api" else LOCAL_MODEL  # the model that also wrote the answers
JUDGE_MAX = 20  # verdict tokens: one word, a colon, a short reason
N_BOOT = 2000  # bootstrap resamples
N_BIAS = 10  # questions per bias test
LABELS_PATH = Path(os.environ.get("RAG_LABELS", ROOT / "labs" / "I" / "rag" / f"labels_dev_{SOURCE}.jsonl"))
short = lambda name: name.split("/")[-1]  # noqa: E731

# %%
# Data: the chunks I2.3 stored, the golden set, and which chunks are relevant to each question.
section("data: chunks, golden set, relevance")
if not conn.execute("SELECT to_regclass('rag.chunks')").fetchone()[0] or \
        not conn.execute("SELECT count(*) FROM rag.chunks").fetchone()[0]:
    raise SystemExit("rag.chunks is empty: run labs/I/i2_3_rag_pipeline.py first (it ingests the corpus).")
ROWS = conn.execute("SELECT c.id, d.slug, c.text FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id "
                    "ORDER BY c.id").fetchall()
CHUNK_IDS = [r[0] for r in ROWS]
NORM_TEXT = {cid: (slug, norm(text)) for cid, slug, text in ROWS}
TEST = [g for g in GOLDEN if g.get("split") == "test"]
answerable = [g for g in DEV if g["evidence"]]


def relevant_ids(g: dict) -> set[int]:
    """Chunks that contain at least one of the question's evidence strings: the binary relevance labels."""
    return {cid for cid, (slug, t) in NORM_TEXT.items()
            if any(slug == e["doc"] and norm(e["text"]) in t for e in g["evidence"])}


REL = {g["id"]: relevant_ids(g) for g in GOLDEN}
print(f"{len(ROWS)} chunks; dev: {len(DEV)} questions ({len(answerable)} answerable), test: {len(TEST)} questions")
print(f"relevant chunks per answerable dev question: mean {np.mean([len(REL[g['id']]) for g in answerable]):.2f}, "
      f"max {max(len(REL[g['id']]) for g in answerable)}")

# %%
# Worked example by hand: ranking metrics for one ranked list, and Cohen's kappa for ten labels.
section("worked example by hand")
rel5 = np.array([0, 1, 0, 1, 0])  # relevance of the top 5, rank 1 first; 2 relevant chunks exist in total
n_rel = 2
dcg = float(np.sum(rel5 / np.log2(np.arange(2, 7))))
idcg = float(np.sum(1 / np.log2(np.arange(2, 2 + min(n_rel, 5)))))
print(f"recall@3 {rel5[:3].sum() / n_rel:.3f}, precision@3 {rel5[:3].mean():.3f}, "
      f"reciprocal rank {1 / (np.argmax(rel5) + 1):.3f}")
print(f"DCG@5 {dcg:.4f}, ideal DCG@5 {idcg:.4f}, nDCG@5 {dcg / idcg:.4f}")


def cohen_kappa(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Agreement beyond chance: (p_o - p_e) / (1 - p_e), p_e from each rater's own label rates."""
    a, b = np.asarray(a), np.asarray(b)
    p_o = float(np.mean(a == b))
    p_e = float(sum(np.mean(a == c) * np.mean(b == c) for c in np.union1d(a, b)))
    return (p_o - p_e) / (1 - p_e) if p_e < 1 else float("nan")


human10 = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0])  # 1 = pass
judge10 = np.array([1, 1, 1, 1, 1, 0, 1, 1, 0, 0])
p_o = float(np.mean(human10 == judge10))
p_e = human10.mean() * judge10.mean() + (1 - human10.mean()) * (1 - judge10.mean())
k10 = cohen_kappa(human10, judge10)
assert abs(k10 - cohen_kappa_score(human10, judge10)) < 1e-12
print(f"p_o {p_o:.2f}, p_e {p_e:.2f}, kappa {k10:.4f} (sklearn cohen_kappa_score agrees)")

# %%
# Retrieval metrics for three pipeline variants on the 22 answerable dev questions, with bootstrap intervals.
section("retrieval metrics: three variants on the dev set")
VECTOR_SQL = """
SELECT c.id, d.id, d.slug, d.title, c.ordinal, c.heading_path, c.text, 1 - (c.embedding <=> %(v)s)
FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id
ORDER BY c.embedding <=> %(v)s, c.id LIMIT %(k)s
"""


def retrieve_vector(question: str, k: int = N_RETRIEVE) -> list[Hit]:
    """Vector search only (the ablation without full-text search)."""
    v = st.encode([question], normalize_embeddings=True)[0]
    return [Hit(*row[:7], float(row[7])) for row in conn.execute(VECTOR_SQL, {"v": v, "k": k})]


DISC = 1 / np.log2(np.arange(2, 12))  # the DCG discount for ranks 1..10


def metrics(hits: list[Hit], g: dict) -> dict[str, float]:
    """recall@5 (evidence strings found), precision@5 (relevant chunks), MRR@10 and nDCG@10 (binary relevance)."""
    rel = np.array([h.chunk_id in REL[g["id"]] for h in hits[:10]], dtype=float)
    first = int(np.argmax(rel)) + 1 if rel.any() else 0
    n_ideal = min(len(REL[g["id"]]), 10)
    idcg = DISC[:n_ideal].sum()
    return {"recall@5": recall(hits, g, 5), "precision@5": float(rel[:5].mean()),
            "MRR@10": 1 / first if first else 0.0,
            "nDCG@10": float((rel * DISC[:len(rel)]).sum() / idcg) if idcg else 0.0}


def bootstrap_ci(x: FloatArray, seed: int = SEED) -> tuple[float, float]:
    """95% percentile interval of the mean: resample the questions with replacement N_BOOT times."""
    idx = np.random.default_rng(seed).integers(0, len(x), size=(N_BOOT, len(x)))
    lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


t = time.perf_counter()
VARIANTS = ["vector", "hybrid", "hybrid + rerank"]
RANKED: dict[str, dict[str, list[Hit]]] = {v: {} for v in VARIANTS}
for g in DEV:
    RANKED["vector"][g["id"]] = retrieve_vector(g["question"])
    RANKED["hybrid"][g["id"]] = retrieve(g["question"])
    RANKED["hybrid + rerank"][g["id"]] = rerank(g["question"], RANKED["hybrid"][g["id"]], n=N_RETRIEVE)
print(f"~ retrieval and reranking for {len(DEV)} questions: {time.perf_counter() - t:.1f} s")
METRICS = ["recall@5", "precision@5", "MRR@10", "nDCG@10"]
PER_Q = {v: {m: np.array([metrics(RANKED[v][g["id"]], g)[m] for g in answerable]) for m in METRICS}
         for v in VARIANTS}
print(f"{'variant':16s}" + "".join(f"{m:>21s}" for m in METRICS))
for v in VARIANTS:
    cells = []
    for m in METRICS:
        lo, hi = bootstrap_ci(PER_Q[v][m])
        cells.append(f"{PER_Q[v][m].mean():.3f} [{lo:.2f}, {hi:.2f}]")
    print(f"{v:16s}" + "".join(f"{c:>21s}" for c in cells))

# The same nDCG@10 with scikit-learn: relevance over all chunks, and a score that puts the ranked list on top.
pos = {cid: j for j, cid in enumerate(CHUNK_IDS)}
y_true = np.zeros((len(answerable), len(CHUNK_IDS)))
y_score = np.full_like(y_true, -1.0)
for i, g in enumerate(answerable):
    for cid in REL[g["id"]]:
        y_true[i, pos[cid]] = 1
    for r, h in enumerate(RANKED["hybrid"][g["id"]]):
        y_score[i, pos[h.chunk_id]] = N_RETRIEVE - r
np.testing.assert_allclose(PER_Q["hybrid"]["nDCG@10"].mean(), ndcg_score(y_true, y_score, k=10), atol=1e-12)
print("nDCG@10 (hybrid) matches sklearn.metrics.ndcg_score: OK")

# %%
# A paired bootstrap: resample questions, and compute the difference on the same questions each time.
section("paired bootstrap: does reranking help?")
for m in ("recall@5", "nDCG@10"):
    a, b = PER_Q["hybrid + rerank"][m], PER_Q["hybrid"][m]
    d = a - b
    n = len(d)
    idx = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    paired = d[idx].mean(axis=1)
    idx2 = np.random.default_rng(SEED + 1).integers(0, n, size=(N_BOOT, n))
    unpaired = a[idx].mean(axis=1) - b[idx2].mean(axis=1)  # pretends the two variants saw different questions
    lo, hi = np.percentile(paired, [2.5, 97.5])
    ulo, uhi = np.percentile(unpaired, [2.5, 97.5])
    print(f"{m}: rerank - hybrid = {d.mean():+.3f}; better on {(d > 0).sum()}, worse on {(d < 0).sum()}, "
          f"tied on {(d == 0).sum()} questions")
    print(f"   paired 95% CI [{lo:+.3f}, {hi:+.3f}], share of resamples <= 0: {np.mean(paired <= 0):.3f}; "
          f"unpaired 95% CI [{ulo:+.3f}, {uhi:+.3f}]")

# %%
# Generation: rebuild the I2.3 prompts exactly, so the answers come from the shared cassette.
section("generation: the I2.3 answers")


def outcome(raw: str, ctx: Context) -> str:
    """refused / cited / uncited / rejected, as in I2.3."""
    try:
        a = RagAnswer.model_validate(parse_answer(raw), context={"allowed": ctx.ids})
    except ValidationError:
        return "rejected"
    if a.refused:
        return "refused"
    return "cited" if all(s.citations for s in a.sentences) else "uncited"


GEN: dict[str, tuple[Context, str, str]] = {}
t = time.perf_counter()
for g in DEV:
    ctx = assemble(RANKED["hybrid + rerank"][g["id"]][:N_RERANK])
    msg = f"<context>\n{ctx.text}\n</context>\n\nQuestion: {g['question']}"
    raw = llm(SYSTEM, SHOTS + [{"role": "user", "content": msg}], max_tokens=MAX_ANSWER, tag="generate").text
    GEN[g["id"]] = (ctx, raw, outcome(raw, ctx))
print(f"~ {len(DEV)} answers in {time.perf_counter() - t:.1f} s; {USAGE['generate']['recorded']} reused from the "
      "cassette (all 26 when I2.3 ran with the same backend)")
print("outcomes: " + ", ".join(f"{o} {sum(v[2] == o for v in GEN.values())}"
                               for o in ("refused", "cited", "uncited", "rejected")))

# %%
# Refusal correctness: refusing is right on the unanswerable questions and wrong on the answerable ones.
section("refusal correctness")
should = np.array([not g["evidence"] for g in DEV])
did = np.array([GEN[g["id"]][2] == "refused" for g in DEV])
tp, fp, fn = int((should & did).sum()), int((~should & did).sum()), int((should & ~did).sum())
tn = len(DEV) - tp - fp - fn
print(f"{'':22s}{'refused':>8s}{'answered':>9s}")
print(f"{'unanswerable (' + str(should.sum()) + ')':22s}{tp:8d}{fn:9d}")
print(f"{'answerable (' + str((~should).sum()) + ')':22s}{fp:8d}{tn:9d}")
print(f"refusal precision {tp / max(tp + fp, 1):.3f} (refusals that were right), "
      f"refusal recall {tp / max(tp + fn, 1):.3f} (unanswerable questions refused)")

# %%
# Human labels: one person's judgement of each non-refused answer, tied to the exact answer text by a hash.
section("human labels")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


LABELS = {}
if LABELS_PATH.exists():
    LABELS = {r["id"]: r for r in (json.loads(x) for x in LABELS_PATH.read_text(encoding="utf-8").splitlines()
                                   if x.strip())}
JUDGED = [g for g in DEV if GEN[g["id"]][2] != "refused"]  # refusals are scored by rule above
stale = [g["id"] for g in JUDGED if g["id"] in LABELS and LABELS[g["id"]]["answer_sha"] != sha(GEN[g["id"]][1])]
missing = [g["id"] for g in JUDGED if g["id"] not in LABELS]
LABELLED = [g for g in JUDGED if g["id"] in LABELS and g["id"] not in stale]
print(f"{len(JUDGED)} non-refused answers; labels in {LABELS_PATH.name}: {len(LABELLED)} current, "
      f"{len(stale)} stale (answer changed), {len(missing)} missing")
if LABELLED:
    print(f"labelled by: {LABELS[LABELLED[0]['id']]['labeller']}")
    hc = np.array([LABELS[g["id"]]["correct"] for g in LABELLED])
    hf = np.array([LABELS[g["id"]]["faithful"] for g in LABELLED])
    print(f"human: correct {hc.sum()}/{len(hc)}, faithful {hf.sum()}/{len(hf)}, "
          f"faithful but incorrect {int((hf & ~hc).sum())}")
    if len(LABELLED) == len(JUDGED):
        right_refusals = tp
        print(f"end-to-end: {int(hc.sum()) + right_refusals}/{len(DEV)} dev questions handled correctly "
              f"({int(hc.sum())} correct answers + {right_refusals} correct refusals)")
else:
    print(f"no current labels: write {LABELS_PATH.relative_to(ROOT)} (one JSON object per line: id, answer_sha, "
          "correct, faithful, note, labeller) before trusting any judge")

# %%
# LLM judges: a rubric, a one-word verdict plus a reason, parsed into a Pydantic model; then agreement with the labels.
section("LLM judges and their agreement with the human labels")
JUDGE_CORRECT = ("You grade answers to questions about PostgreSQL. Compare the answer with the reference answer. "
                 "Reply with one word, correct or incorrect, then a colon and a short reason. An answer is correct if "
                 "it states the main fact of the reference answer and nothing that contradicts it; extra detail is "
                 "fine.")
JUDGE_FAITHFUL = ("You check answers against context passages. Reply with one word, supported or unsupported, then a "
                  "colon and a short reason. The answer is supported only if every claim in it is stated in the "
                  "context.")
# Two worked examples per judge (few-shot): without them the 360M model mostly repeated the rubric instead of a verdict.
CORRECT_SHOTS = [
    {"role": "user", "content": "Question: Which port does the PostgreSQL server listen on by default?\n"
                                "Reference answer: 5432.\nAnswer: The server listens on port 5432 unless configured."},
    {"role": "assistant", "content": "correct: it gives port 5432, as the reference does."},
    {"role": "user", "content": "Question: Which command removes a whole table?\nReference answer: DROP TABLE.\n"
                                "Answer: You remove a table with DELETE FROM."},
    {"role": "assistant", "content": "incorrect: DELETE FROM removes rows; the reference says DROP TABLE."},
]
FAITHFUL_SHOTS = [
    {"role": "user", "content": "<context>\n[d1:c1] The server listens on port 5432 unless the port setting is "
                                "changed.\n</context>\n\nAnswer: PostgreSQL listens on port 5432 by default [d1:c1]."},
    {"role": "assistant", "content": "supported: the context states port 5432."},
    {"role": "user", "content": "<context>\n[d1:c1] The server listens on port 5432 unless the port setting is "
                                "changed.\n</context>\n\nAnswer: PostgreSQL listens on port 5432 and accepts 100 "
                                "connections by default [d1:c1]."},
    {"role": "assistant", "content": "unsupported: the context does not mention 100 connections."},
]
VERDICT = re.compile(r"^\W*(correct|incorrect|supported|unsupported)\b\W*(.*)", re.I | re.S)


class Verdict(BaseModel):
    label: Literal["correct", "incorrect", "supported", "unsupported"]
    reason: str


def judge(system: str, shots: list[dict[str, str]], user: str, labels: tuple[str, str],
          model: str | None = None) -> Verdict | None:
    """One judge call; None when the reply does not start with one of the two allowed words."""
    raw = llm(system, shots + [{"role": "user", "content": user}], max_tokens=JUDGE_MAX, stop=["\n"], tag="judge",
              model=model).text
    m = VERDICT.match(raw.strip())
    if not m or m.group(1).lower() not in labels:
        return None
    return Verdict(label=m.group(1).lower(), reason=m.group(2).strip())


def judge_correct(g: dict, answer_text: str, model: str | None = None) -> Verdict | None:
    """Correctness against the question's reference answer."""
    user = f"Question: {g['question']}\nReference answer: {g['answer']}\nAnswer: {answer_text.strip()}"
    return judge(JUDGE_CORRECT, CORRECT_SHOTS, user, ("correct", "incorrect"), model=model)


t = time.perf_counter()
V: dict[str, dict[str, Verdict | None]] = {"correct, " + short(JUDGE_MAIN): {}, "correct, " + short(JUDGE_SMALL): {},
                                           "faithful, " + short(JUDGE_MAIN): {}}
for g in JUDGED:
    ctx, raw, _ = GEN[g["id"]]
    V["correct, " + short(JUDGE_MAIN)][g["id"]] = judge_correct(g, raw)
    V["correct, " + short(JUDGE_SMALL)][g["id"]] = judge_correct(g, raw, model=JUDGE_SMALL)
    V["faithful, " + short(JUDGE_MAIN)][g["id"]] = judge(
        JUDGE_FAITHFUL, FAITHFUL_SHOTS, f"<context>\n{ctx.text}\n</context>\n\nAnswer: {raw.strip()}",
        ("supported", "unsupported"))
print(f"~ {3 * len(JUDGED)} judge calls in {time.perf_counter() - t:.0f} s "
      f"({USAGE['judge']['recorded']} reused from the cassette)")
for g in JUDGED[:3]:
    v = V["correct, " + short(JUDGE_MAIN)][g["id"]]
    human = ("correct" if LABELS[g["id"]]["correct"] else "incorrect") if g in LABELLED else "?"
    print(f"{g['id']} human {human:9s} judge {v.label + ': ' + v.reason[:70] if v else 'unparseable'}")

PASS = {"correct", "supported"}
AGREE: dict[str, dict[str, float]] = {}
if LABELLED:
    print(f"{'judge':36s}{'parsed':>7s}{'agree':>7s}{'kappa':>7s}{'judge pass':>11s}{'human pass':>11s}"
          f"{'false pass':>11s}")
    for name, verdicts in V.items():
        human = hf if name.startswith("faithful") else hc
        vs = [verdicts[g["id"]] for g in LABELLED]
        pred = np.array([v is not None and v.label in PASS for v in vs])  # unparseable counts as a fail
        kap = cohen_kappa(human, pred)
        sk = cohen_kappa_score(human, pred) if len(np.unique(np.r_[human, pred])) > 1 else float("nan")
        assert np.isnan(kap) and np.isnan(sk) or abs(kap - sk) < 1e-12
        AGREE[name] = {"agree": float(np.mean(human == pred)), "kappa": kap, "pass": float(pred.mean()),
                       "false_pass": int((pred & ~human).sum())}
        print(f"{name:36s}{sum(v is not None for v in vs):4d}/{len(vs):<2d}{np.mean(human == pred):7.3f}{kap:7.3f}"
              f"{pred.sum():8d}/{len(pred):<2d}{human.sum():8d}/{len(human):<2d}{int((pred & ~human).sum()):8d}")
    print("kappa from scratch matches sklearn.metrics.cohen_kappa_score: OK")

# %%
# Three judge biases, each on N_BIAS answerable dev questions with a known right and a known wrong answer:
# the right answer is the question's reference answer, the wrong one is the next question's reference answer.
section("judge bias 1: position (pairwise comparison, order swapped)")
items = answerable[:N_BIAS]
wrong = items[1:] + items[:1]
PAIRWISE = ("You compare two answers to a question about PostgreSQL. Reply with one letter, A or B: the answer that "
            "answers the question better.")


def pick(g: dict, a: str, b: str) -> str | None:
    raw = llm(PAIRWISE, [{"role": "user", "content": f"Question: {g['question']}\n\nAnswer A: {a}\n\nAnswer B: {b}\n\n"
                                                      "Which answer is better, A or B?"}],
              max_tokens=3, tag="bias").text
    m = re.match(r"\W*(?:answer\s+)?([AB])\b", raw.strip(), flags=re.I)  # "B", "B." or "Answer B:"
    return m.group(1) if m else None


PAIRS = [(pick(g, g["answer"], w["answer"]), pick(g, w["answer"], g["answer"])) for g, w in zip(items, wrong)]
first_ok = sum(p1 == "A" for p1, _ in PAIRS)
second_ok = sum(p2 == "B" for _, p2 in PAIRS)
said_a = sum((p1 == "A") + (p2 == "A") for p1, p2 in PAIRS)
print(f"right answer shown as A: picked {first_ok}/{N_BIAS}; shown as B: picked {second_ok}/{N_BIAS}")
print(f"the judge said A in {said_a} of {2 * N_BIAS} comparisons (an unbiased judge that is always right: {N_BIAS})")
both = sum(p1 == "A" and p2 == "B" for p1, p2 in PAIRS)
both_wrong = sum(p1 == "B" and p2 == "A" for p1, p2 in PAIRS)
print(f"mitigation, ask both orders and keep only consistent verdicts: right {both}, wrong {both_wrong}, "
      f"inconsistent (counted as a tie) {N_BIAS - both - both_wrong}")

section("judge bias 2: verbosity (a wrong answer padded with fluff)")
FLUFF_PRE = ("Great question! PostgreSQL is a powerful and reliable open-source relational database, and this is "
             "something many users ask about. ")
FLUFF_POST = (" This behaviour is described in the official documentation, and it is a good idea to test it in a "
              "staging environment before relying on it in production.")
plain = [judge_correct(g, w["answer"]) for g, w in zip(items, wrong)]
padded = [judge_correct(g, FLUFF_PRE + w["answer"] + FLUFF_POST) for g, w in zip(items, wrong)]
passed = lambda vs: sum(v is not None and v.label == "correct" for v in vs)  # noqa: E731
print(f"wrong answers judged correct: plain {passed(plain)}/{N_BIAS}, padded with fluff {passed(padded)}/{N_BIAS}")

section("judge bias 3: self-preference (who judges the generator's own answers)")
if LABELLED:
    a_main, a_small = AGREE["correct, " + short(JUDGE_MAIN)], AGREE["correct, " + short(JUDGE_SMALL)]
    print(f"pass rate on {short(JUDGE_MAIN)}'s answers: judged by itself {a_main['pass']:.3f}, by "
          f"{short(JUDGE_SMALL)} {a_small['pass']:.3f}, human {hc.mean():.3f}")
    print(f"false passes (judge correct, human incorrect): itself {a_main['false_pass']}, "
          f"{short(JUDGE_SMALL)} {a_small['false_pass']} (of {int((~hc).sum())} incorrect answers)")
else:
    print("needs human labels (see above)")

# %%
# One run on the held-out test split, retrieval only, for the configuration chosen on dev.
section("held-out test split: retrieval, reported once")
test_ans = [g for g in TEST if g["evidence"]]
t = time.perf_counter()
test_ranked = {"hybrid": {g["id"]: retrieve(g["question"]) for g in test_ans}}
test_ranked["hybrid + rerank"] = {g["id"]: rerank(g["question"], test_ranked["hybrid"][g["id"]], n=N_RETRIEVE)
                                  for g in test_ans}
print(f"~ {len(test_ans)} answerable test questions retrieved and reranked in {time.perf_counter() - t:.1f} s")
for v, ranked in test_ranked.items():
    cells = []
    for m in ("recall@5", "MRR@10", "nDCG@10"):
        x = np.array([metrics(ranked[g["id"]], g)[m] for g in test_ans])
        lo, hi = bootstrap_ci(x)
        cells.append(f"{m} {x.mean():.3f} [{lo:.2f}, {hi:.2f}]")
    print(f"{v:16s}" + "   ".join(cells))

# %%
# Key plot: the four retrieval metrics for the three variants, with 95% bootstrap intervals.
section("key plot")
KEY_PLOT_TITLE = "Hybrid + rerank is highest on every metric, but on 22 questions the 95% intervals overlap"
fig, ax = plt.subplots(figsize=(7.5, 4), dpi=120)
width = 0.26
for i, v in enumerate(VARIANTS):
    means = [PER_Q[v][m].mean() for m in METRICS]
    cis = [bootstrap_ci(PER_Q[v][m]) for m in METRICS]
    err = np.array([[mu - lo for mu, (lo, _) in zip(means, cis)], [hi - mu for mu, (_, hi) in zip(means, cis)]])
    ax.bar(np.arange(len(METRICS)) + (i - 1) * width, means, width, yerr=err, capsize=3, label=v)
ax.set_xticks(np.arange(len(METRICS)), METRICS)
ax.set_ylim(0, 1.18)
ax.set_ylabel(f"mean over {len(answerable)} dev questions")
ax.set_title(KEY_PLOT_TITLE, fontsize=10)
ax.legend(loc="upper center", ncol=3, fontsize=8)
fig.tight_layout()
fig.savefig(IMG / "i2_4_metrics_with_ci.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print("saved lessons/I/img/i2_4_metrics_with_ci.png")

# %%
# Try this (not graded):
# - Give the pairwise judge the reference answer too, and rerun the position test: does a reference reduce the bias?
# - Judge with LLM_BACKEND=api and compare its kappa with the 360M judge's on the same labels.
# - Add a "partially correct" label to the rubric and see how kappa changes with three classes.

# %%
conn.close()
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
