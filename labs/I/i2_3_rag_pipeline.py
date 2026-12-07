# %% [markdown]
# # I2.3 The RAG pipeline — lab
# Lesson: lessons/I/i2_3_rag_pipeline.md
# Run: docker compose -f labs/I/docker-compose.yml up -d     (once: Postgres 18 + pgvector on 127.0.0.1:5433)
#      uv run python labs/I/i2_3_rag_pipeline.py   (CPU, defaults: ~4 min on the first run, mostly the 360M model
#      writing 26 answers; ~1 min on later runs, which reuse the recorded answers. Downloads
#      cross-encoder/ms-marco-MiniLM-L6-v2, ~90 MB, on first use)
# GPU: no
# Backend: LLM_BACKEND=local (default), api (ANTHROPIC_API_KEY in .env), or replay. Recorded answers live in
#      data/llm_cassettes/i2_rag_<source>.jsonl and are shared with I2.4; LLM_FRESH=1 ignores them.

# %%
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import statistics
import sys
import time
import warnings
from dataclasses import dataclass, field
from html.parser import HTMLParser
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
from sentence_transformers import CrossEncoder, SentenceTransformer  # noqa: E402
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
OUT = ROOT / "outputs" / "i2_3"  # scratch figures, gitignored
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
# GPU_SCALE: the 1.7B instruct model writes the answers on a free T4 (Postgres stays on the laptop).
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
# Data: corpus, golden set, chunks (copied from labs/I/i2_2_postgres_pgvector.py) and an idempotent ingest, so this lab
# works whether or not I2.2 ran first.
section("data: corpus, golden set and the chunks table")
PG_DOCS = "https://www.postgresql.org/docs/18/"
PAGES = [  # 34 pages, ~88k words
    "app-pgdump", "backup-dump", "datatype-datetime", "datatype-json", "datatype-numeric", "ddl-constraints",
    "ddl-generated-columns", "ddl-partitioning", "ddl-rowsecurity", "errcodes-appendix", "explicit-locking",
    "indexes-index-only-scans", "indexes-multicolumn", "indexes-partial", "indexes-types", "mvcc-intro",
    "planner-stats", "queries-with", "role-attributes", "routine-vacuuming", "runtime-config-resource",
    "sql-createindex", "sql-delete", "sql-explain", "sql-insert", "sql-update", "sql-vacuum", "textsearch-controls",
    "textsearch-indexes", "textsearch-intro", "textsearch-tables", "transaction-iso", "tutorial-window", "wal-intro",
]


class DocText(HTMLParser):
    """Turn a postgresql.org documentation page into text: '#' headings, paragraphs, code blocks, table rows."""

    BLOCK = {"p", "pre", "li", "dt", "dd", "div", "table", "blockquote"}
    SKIP = {"navheader", "navfooter", "toc", "id_link", "indexterm"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.inside, self.skip, self.pre = False, 0, False
        self.stack: list[tuple[str, bool]] = []
        self.blocks: list[str] = []
        self.buf: list[str] = []
        self.heading: int | None = None
        self.cells: list[str] | None = None

    def flush(self) -> None:
        text = "".join(self.buf)
        self.buf = []
        text = text.strip("\n") if self.pre else re.sub(r"\s+", " ", text).strip()
        if text:
            self.blocks.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if a.get("id") == "docContent":
            self.inside = True
            return
        if not self.inside or tag in {"br", "hr", "img", "col", "meta", "link", "input"}:
            return
        starts_skip = bool(set((a.get("class") or "").split()) & self.SKIP)
        self.stack.append((tag, starts_skip))
        self.skip += starts_skip
        if self.skip:
            return
        if tag in {"h1", "h2", "h3", "h4"}:
            self.flush()
            self.heading = int(tag[1])
        elif tag == "pre":
            self.flush()
            self.pre = True
        elif tag == "tr":
            self.flush()
            self.cells = []
        elif tag in {"td", "th"} and self.cells is not None:
            self.buf = []
        elif tag in self.BLOCK:
            self.flush()

    def handle_endtag(self, tag: str) -> None:
        if not self.inside or not self.stack:
            return
        while self.stack:
            t, started_skip = self.stack.pop()
            self.skip -= started_skip
            if t == tag:
                break
        if self.skip:
            return
        if tag in {"h1", "h2", "h3", "h4"} and self.heading:
            text = re.sub(r"\s+", " ", "".join(self.buf)).strip()
            text = re.sub(r"^[A-Z]?[\d.]+\s+", "", text)
            self.buf = []
            if text:
                self.blocks.append("#" * max(1, self.heading - 1) + " " + text)
            self.heading = None
        elif tag == "pre":
            self.flush()
            self.pre = False
        elif tag in {"td", "th"} and self.cells is not None:
            self.cells.append(re.sub(r"\s+", " ", "".join(self.buf)).strip())
            self.buf = []
        elif tag == "tr" and self.cells is not None:
            if row := " | ".join(c for c in self.cells if c):
                self.blocks.append(row)
            self.cells = None
        elif tag in self.BLOCK:
            self.flush()

    def handle_data(self, data: str) -> None:
        if self.inside and not self.skip:
            self.buf.append(data.replace("\xa0", " "))


def html_to_text(raw: str) -> str:
    """Convert one documentation page; drops the site's 'Submit correction' footer."""
    parser = DocText()
    parser.feed(raw)
    parser.flush()
    return "\n\n".join(parser.blocks).split("\n\n# Submit correction")[0]


@dataclass
class Doc:
    slug: str
    title: str
    source: str
    text: str


def load_corpus() -> list[Doc]:
    """RAG_CORPUS_DIR if set (your P7 corpus), else download and convert the PostgreSQL pages once."""
    if custom := os.environ.get("RAG_CORPUS_DIR"):
        files = sorted(p for p in Path(custom).iterdir() if p.suffix in {".md", ".txt"})
        docs = [(p.stem, str(p), p.read_text(encoding="utf-8")) for p in files]
    else:
        folder = DATA / "pg_docs_18"
        folder.mkdir(parents=True, exist_ok=True)
        docs = []
        with httpx.Client(timeout=30, headers={"User-Agent": "ai-ml-course-lab"}) as http:
            for slug in PAGES:
                path = folder / f"{slug}.md"
                if not path.exists():
                    r = http.get(PG_DOCS + slug + ".html")
                    r.raise_for_status()
                    path.write_text(html_to_text(r.text), encoding="utf-8")
                    time.sleep(0.3)
                docs.append((slug, PG_DOCS + slug + ".html", path.read_text(encoding="utf-8")))
    return [Doc(s, (t.lstrip().splitlines() or [s])[0].lstrip("# ").strip() or s, src, t) for s, src, t in docs]


def norm(s: str) -> str:
    """Collapse whitespace, so evidence matches across line breaks."""
    return re.sub(r"\s+", " ", s).strip()


DOCS = load_corpus()
GOLDEN_PATH = Path(os.environ.get("RAG_GOLDEN", ROOT / "labs" / "I" / "rag" / "golden_pgdocs.jsonl"))
GOLDEN = [json.loads(line) for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
DEV = [g for g in GOLDEN if g.get("split", "dev") == "dev"]


@dataclass
class Chunk:
    doc: str
    ordinal: int
    text: str
    heading_path: str


emb_tok = AutoTokenizer.from_pretrained(EMBEDDER, revision=REVISIONS.get(EMBEDDER))


def sections(doc: Doc) -> list[tuple[str, str, int]]:
    """Split a document on '#' headings -> (heading path, body text, char offset of the body)."""
    out, path, pos = [], [doc.title], 0
    for m in re.finditer(r"^(#+) (.+)$|\Z", doc.text, flags=re.M):
        body = doc.text[pos:m.start()].strip()
        if body:
            out.append((" > ".join(path), body, pos))
        if m.group(1):
            level = len(m.group(1))
            path = path[:level - 1] + [m.group(2).strip()] if level > 1 else [m.group(2).strip()]
        pos = m.end()
    return out


def fixed_chunks(doc: Doc, window: int = WINDOW - 2, overlap: int = OVERLAP) -> list[Chunk]:
    """Slide a window of `window` tokens with `overlap` shared tokens; cut the text by character offsets."""
    offs = emb_tok(doc.text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    secs = sections(doc)
    chunks, start = [], 0
    while start < len(offs):
        end = min(start + window, len(offs))
        a, b = offs[start][0], offs[end - 1][1]
        path = next((p for p, _, s in reversed(secs) if s <= a), doc.title)
        chunks.append(Chunk(doc.slug, len(chunks), doc.text[a:b], path))
        if end == len(offs):
            break
        start += window - overlap
    return chunks


try:
    conn = psycopg.connect(ADMIN_DSN, autocommit=True, connect_timeout=3)
except psycopg.OperationalError as e:
    raise SystemExit(f"Postgres is not reachable ({e.__class__.__name__}). Start it with:\n"
                     "  docker compose -f labs/I/docker-compose.yml up -d") from e
conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
register_vector(conn)
conn.execute(f"""
    CREATE SCHEMA IF NOT EXISTS rag;
    CREATE TABLE IF NOT EXISTS rag.documents (id serial PRIMARY KEY, slug text UNIQUE NOT NULL, title text NOT NULL,
        source text NOT NULL, content_hash text NOT NULL);
    CREATE TABLE IF NOT EXISTS rag.chunks (id bigserial PRIMARY KEY,
        document_id int NOT NULL REFERENCES rag.documents ON DELETE CASCADE, ordinal int NOT NULL,
        heading_path text NOT NULL, text text NOT NULL, embedding vector({DIM}) NOT NULL,
        tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', heading_path || ' ' || text)) STORED,
        UNIQUE (document_id, ordinal));
    CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON rag.chunks USING gin (tsv);
""")
st = SentenceTransformer(EMBEDDER, revision=REVISIONS.get(EMBEDDER), device=DEVICE)


def ingest(docs: list[Doc]) -> tuple[int, int]:
    """Upsert documents whose content, chunker or embedder changed (the hash covers all three). -> (docs, chunks)."""
    n_docs = n_chunks = 0
    for d in docs:
        h = hashlib.sha256(f"{EMBEDDER}|{WINDOW}|{OVERLAP}|{d.text}".encode()).hexdigest()
        with conn.transaction():
            row = conn.execute("SELECT id, content_hash FROM rag.documents WHERE slug = %s", (d.slug,)).fetchone()
            if row and row[1] == h:
                continue
            chunks = fixed_chunks(d)
            E = st.encode([c.text for c in chunks], batch_size=32, normalize_embeddings=True)
            if row:
                doc_id = row[0]
                conn.execute("UPDATE rag.documents SET content_hash = %s WHERE id = %s", (h, doc_id))
                conn.execute("DELETE FROM rag.chunks WHERE document_id = %s", (doc_id,))
            else:
                doc_id = conn.execute("INSERT INTO rag.documents (slug, title, source, content_hash) "
                                      "VALUES (%s, %s, %s, %s) RETURNING id", (d.slug, d.title, d.source, h)).fetchone()[0]
            with conn.cursor() as cur:
                cur.executemany("INSERT INTO rag.chunks (document_id, ordinal, heading_path, text, embedding) "
                                "VALUES (%s, %s, %s, %s, %s)",
                                [(doc_id, c.ordinal, c.heading_path, c.text, E[i]) for i, c in enumerate(chunks)])
            n_docs += 1
            n_chunks += len(chunks)
    return n_docs, n_chunks


t = time.perf_counter()
written = ingest(DOCS)
print(f"~ ingest wrote {written[0]} documents / {written[1]} chunks in {time.perf_counter() - t:.1f} s "
      "(0 / 0 when I2.2 or an earlier run already stored them)")
n_chunks = conn.execute("SELECT count(*) FROM rag.chunks").fetchone()[0]
print(f"{len(DOCS)} documents, {n_chunks} chunks in rag.chunks; {len(DEV)} dev questions "
      f"({sum(not g['evidence'] for g in DEV)} unanswerable)")


# %%
# Worked example by hand: a token budget, deduplication of overlapping windows, and the citation check.
section("worked example by hand")
budget, cand = 600, [("d4:c2", 0.91, 250), ("d4:c3", 0.88, 250), ("d9:c0", 0.40, 180), ("d1:c7", 0.12, 230)]
used, kept = 0, []
for cid, score, n in cand:
    cost = n - (50 if kept and kept[-1][0].split(":")[0] == cid.split(":")[0] else 0)  # the 50 shared tokens
    if used + cost <= budget:
        kept.append((cid, cost))
        used += cost
    print(f"{cid} score {score:.2f}: needs {cost} tokens -> {'kept' if kept and kept[-1][0] == cid else 'skipped'},"
          f" total {used}/{budget}")
answer_ids, context_ids = {"d4:c3", "d9:c0", "d2:c5"}, {c for c, _ in kept}
print(f"cited {sorted(answer_ids)}; in context {sorted(context_ids)}; invalid {sorted(answer_ids - context_ids)}")


# %%
# Stage 1: hybrid retrieval (the I2.2 query: vector and full-text lists fused with RRF), 30 candidates.
section("stage 1: hybrid retrieval")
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


g0 = DEV[0]
hits0 = retrieve(g0["question"])
print(f"{g0['question']!r}: {len(hits0)} candidates; top 3:")
for h in hits0[:3]:
    print(f"  [{h.label}] rrf {h.score:.4f} {h.slug}: {norm(h.text)[:70]!r}")


# %%
# Stage 2: rerank with a cross-encoder, from scratch and with sentence-transformers.
section("stage 2: rerank with a cross-encoder")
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


ce_lib = CrossEncoder(RERANKER, revision=REVISIONS.get(RERANKER), device=DEVICE)
pairs = [(g0["question"], h.heading_path + "\n" + h.text) for h in hits0]
mine = cross_scores(g0["question"], [p for _, p in pairs])
theirs = np.asarray(ce_lib.predict(pairs, batch_size=16), dtype=np.float64)
np.testing.assert_allclose(mine, theirs, rtol=1e-4, atol=1e-4)  # float32 inside; padding differs per batch
print(f"cross-encoder logits for {len(pairs)} pairs match sentence-transformers' CrossEncoder.predict(): OK")
top0 = rerank(g0["question"], hits0)
print("after reranking: " + ", ".join(f"[{h.label}] {h.score:.2f}" for h in top0[:3]))

# Why not rerank the whole corpus? Time it on 100 chunks and scale up.
sample = [r[0] for r in conn.execute("SELECT text FROM rag.chunks ORDER BY id LIMIT 100")]
t = time.perf_counter()
cross_scores(g0["question"], sample)
per_pair = (time.perf_counter() - t) / len(sample)
t = time.perf_counter()
for _ in range(20):
    conn.execute("SELECT id FROM rag.chunks ORDER BY embedding <=> %s LIMIT 30",
                 (st.encode([g0["question"]], normalize_embeddings=True)[0],)).fetchall()
vec_ms = (time.perf_counter() - t) / 20 * 1000
print(f"~ cross-encoder: {per_pair * 1000:.1f} ms per pair -> {per_pair * n_chunks:.1f} s to score all "
      f"{n_chunks} chunks for one question, {per_pair * N_RETRIEVE:.2f} s for {N_RETRIEVE} candidates; "
      f"embedding + exact vector search: {vec_ms:.1f} ms")

# Retrieval quality before and after reranking, on every answerable dev question.
answerable = [g for g in DEV if g["evidence"]]
RETRIEVED: dict[str, list[Hit]] = {}
RERANKED_ALL: dict[str, list[Hit]] = {}
STAGE_SECONDS: dict[str, dict[str, float]] = {}  # per question, so stage 4 can report latency per stage
for g in DEV:
    t = time.perf_counter()
    RETRIEVED[g["id"]] = retrieve(g["question"])
    t1 = time.perf_counter()
    RERANKED_ALL[g["id"]] = rerank(g["question"], RETRIEVED[g["id"]], n=N_RETRIEVE)
    STAGE_SECONDS[g["id"]] = {"retrieve": t1 - t, "rerank": time.perf_counter() - t1}
print(f"~ reranking {len(DEV)} x {N_RETRIEVE} candidates took "
      f"{sum(v['rerank'] for v in STAGE_SECONDS.values()):.1f} s")
KS = list(range(1, 11))
rec_hybrid = [np.mean([recall(RETRIEVED[g["id"]], g, k) for g in answerable]) for k in KS]
rec_rerank = [np.mean([recall(RERANKED_ALL[g["id"]], g, k) for g in answerable]) for k in KS]
for k in (1, 3, 5, 10):
    print(f"recall@{k:<2d}: hybrid {rec_hybrid[k - 1]:.3f} -> hybrid + rerank {rec_rerank[k - 1]:.3f}")
print(f"recall@{N_RETRIEVE} (the ceiling reranking cannot exceed): "
      f"{np.mean([recall(RETRIEVED[g['id']], g, N_RETRIEVE) for g in answerable]):.3f}")

# %%
# Stage 3: context assembly under a token budget, with labels, deduplication and reading order.
section("stage 3: context assembly")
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


ctx0 = assemble(top0)
print(f"{len(top0)} reranked chunks -> context of {ctx0.tokens} tokens (budget {CONTEXT_BUDGET}), ids {ctx0.ids}, "
      f"dropped {ctx0.dropped}")
print(ctx0.text[:400].replace("\n", " | ") + " ...")

# %%
# The LLM backend (copied from labs/I/i1_3_structured_output.py; I1.1 builds the HTTP client it condenses). A cassette
# records every request -> reply; local and api reuse a recorded reply (an exact cache), replay requires one.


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
_backend: Any = None
USAGE: dict[str, dict[str, int]] = {}


def llm(system: str | None, messages: list[dict[str, Any]], max_tokens: int = 64, temperature: float = 0.0,
        stop: list[str] | None = None, tag: str = "") -> Reply:
    """Call the configured backend, or reuse the recorded reply for an identical request; count tokens under tag."""
    global _backend
    request = {"model": API_MODEL if SOURCE == "api" else LOCAL_MODEL, "system": system, "messages": messages,
               "max_tokens": max_tokens, "temperature": temperature, "stop": stop or []}
    k = Cassette.key(request)
    u = USAGE.setdefault(tag, {"calls": 0, "recorded": 0, "input": 0, "output": 0})
    if k in CASSETTE.records and not FRESH:
        reply = Reply(**CASSETTE.records[k])
        u["recorded"] += 1
    elif BACKEND == "replay":
        raise SystemExit(f"replay: no recorded response for request {k}; run once with LLM_BACKEND=local first")
    else:
        if _backend is None:
            _backend = APIBackend(API_MODEL) if BACKEND == "api" else LocalBackend(LOCAL_MODEL)
        reply = _backend(system, messages, max_tokens, temperature, stop or [])
        CASSETTE.put(k, reply)
    u["calls"] += 1
    u["input"] += reply.input_tokens
    u["output"] += reply.output_tokens
    return reply


print(f"backend {BACKEND}; cassette data/llm_cassettes/{CASSETTE.path.name}")

# %%
# Stage 4: generation that answers only from the context, cites ids, and says "I don't know"; then parse and check.
section("stage 4: generate, parse, check citations")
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


@dataclass
class Result:
    gid: str
    question: str
    context: Context
    raw: str
    answer: RagAnswer | None
    error: str | None
    seconds: dict[str, float]


def answer(g: dict) -> Result:
    """The whole pipeline for one question, one function per stage, timed per stage."""
    if g["id"] in RERANKED_ALL:  # stages 1-2 already ran for every dev question above; reuse them and their times
        top, sec = RERANKED_ALL[g["id"]][:N_RERANK], dict(STAGE_SECONDS[g["id"]])
    else:
        t = time.perf_counter()
        hits = retrieve(g["question"])
        t1 = time.perf_counter()
        top = rerank(g["question"], hits)
        sec = {"retrieve": t1 - t, "rerank": time.perf_counter() - t1}
    ctx = assemble(top)
    t = time.perf_counter()
    msg = f"<context>\n{ctx.text}\n</context>\n\nQuestion: {g['question']}"
    raw = llm(SYSTEM, SHOTS + [{"role": "user", "content": msg}], max_tokens=MAX_ANSWER, tag="generate").text
    sec["generate"] = time.perf_counter() - t
    try:
        ans, err = RagAnswer.model_validate(parse_answer(raw), context={"allowed": ctx.ids}), None
    except ValidationError as e:
        ans, err = None, e.errors()[0]["msg"].removeprefix("Value error, ")
    return Result(g["id"], g["question"], ctx, raw, ans, err, sec)


t = time.perf_counter()
RESULTS = [answer(g) for g in DEV]
print(f"~ {len(DEV)} questions answered in {time.perf_counter() - t:.0f} s "
      f"({USAGE['generate']['recorded']} replies reused from the cassette)")


def outcome(r: Result) -> str:
    if r.answer is None:
        return "rejected"
    if r.answer.refused:
        return "refused"
    return "cited" if all(s.citations for s in r.answer.sentences) else "uncited"


for r in RESULTS[:2]:
    print(f"Q {r.question}")
    print(f"  context {r.context.ids}")
    print(f"  A {r.raw.strip()[:240]!r}")
    print(f"  -> {outcome(r)}" + (f": {r.error}" if r.error else ""))
print("every dev question (u = unanswerable by design):")
for r, g in zip(RESULTS, DEV):
    print(f"  {r.gid} {'u' if not g['evidence'] else ' '} {outcome(r):8s} {norm(r.raw)[:80]!r}")
unans = [r for r, g in zip(RESULTS, DEV) if not g["evidence"]]
ans_q = [r for r, g in zip(RESULTS, DEV) if g["evidence"]]
refused = lambda r: bool(r.answer and r.answer.refused)  # noqa: E731
print(f"unanswerable questions refused: {sum(map(refused, unans))}/{len(unans)}; answerable questions refused: "
      f"{sum(map(refused, ans_q))}/{len(ans_q)}")
non_ref = [r for r in RESULTS if not refused(r)]
print("outcomes of the answers that were not refusals: " + ", ".join(
    f"{o} {sum(outcome(r) == o for r in non_ref)}" for o in ("cited", "uncited", "rejected")) + f" (of {len(non_ref)})")
for stage in ("retrieve", "rerank", "generate"):
    vals = [r.seconds[stage] for r in RESULTS]
    print(f"~ {stage:8s} p50 {statistics.median(vals):.2f} s, max {max(vals):.2f} s")
u = USAGE["generate"]
print(f"~ generation tokens: input {u['input']:,}, output {u['output']:,} over {u['calls']} calls")

# %%
# Key plot: recall@k of the candidates before and after the cross-encoder reranks them.
section("key plot")
fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
ax.plot(KS, rec_hybrid, "o-", label="hybrid retrieval (RRF order)")
ax.plot(KS, rec_rerank, "s--", label="hybrid + cross-encoder rerank")
ax.axhline(np.mean([recall(RETRIEVED[g["id"]], g, N_RETRIEVE) for g in answerable]), color="gray", ls=":",
           label=f"ceiling: recall@{N_RETRIEVE} of the candidates")
ax.axvline(N_RERANK, color="C2", ls="-.", lw=1, label=f"chunks kept for the context ({N_RERANK})")
ax.set_xlabel("k (chunks kept)")
ax.set_ylabel(f"recall@k on {len(answerable)} dev questions")
ax.set_ylim(0, 1.02)
ax.set_title("Reranking moves the right chunk up; it cannot add a missing one")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(IMG / "i2_3_recall_rerank.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print("saved lessons/I/img/i2_3_recall_rerank.png")

# %%
# Try this (not graded):
# - Put the best chunk last instead of first (reverse the document order) and compare the answers ("lost in the
#   middle" says position matters; on 6 short chunks the effect may be small, so look before you conclude).
# - Lower CONTEXT_BUDGET to 400 and count how many answers lose their supporting chunk to the budget.
# - Add a query-rewriting step: ask the model to restate the question with likely PostgreSQL terms, retrieve with
#   both, and fuse the lists with RRF.

# %%
conn.close()
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
