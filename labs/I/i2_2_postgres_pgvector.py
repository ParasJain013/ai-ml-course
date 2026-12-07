# %% [markdown]
# # I2.2 Postgres + pgvector — lab
# Lesson: lessons/I/i2_2_postgres_pgvector.md
# Run: docker compose -f labs/I/docker-compose.yml up -d     (once: Postgres 18 + pgvector on 127.0.0.1:5433)
#      uv run python labs/I/i2_2_postgres_pgvector.py   (CPU, defaults: ~2 min; the corpus and all-MiniLM-L6-v2 are
#      downloaded by I2.1, or here on the first run)
# GPU: no
# Your P7 corpus: RAG_CORPUS_DIR and RAG_GOLDEN, as in I2.1.

# %%
from __future__ import annotations

import json
import math
import os
import re
import statistics
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import hashlib

import httpx
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import psycopg
import torch
from pgvector.psycopg import register_vector

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from sentence_transformers import SentenceTransformer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
sys.stdout.reconfigure(encoding="utf-8")

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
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
OUT = ROOT / "outputs" / "i2_2"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "I" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: the database stays on the laptop; on a GPU you would embed a bigger corpus (the whole manual) and load the
# vectors here, where index build time and recall against exact search start to matter more.
GPU_SCALE = False
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"  # 384 dimensions; VERIFY (as of 2026-12)
REVISIONS = {"sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"}
DIM = 384
WINDOW, OVERLAP = 256, 50  # the I2.1 winner: fixed windows, in the embedder's tokens with [CLS] and [SEP]
K = 5
N_QUERY_SENTENCES = 200  # held-out sentences used as queries for the index benchmark
RRF_K = 60
BATCH = 32
# Local development database from labs/I/docker-compose.yml; a throwaway password, bound to 127.0.0.1 only.
ADMIN_DSN = os.environ.get("PG_ADMIN_DSN", "postgresql://postgres:course@127.0.0.1:5433/postgres")
torch.set_num_threads(min(12, os.cpu_count() or 4))

# %%
# Data: the corpus and golden set (copied from labs/I/i2_1_embeddings_semantic_search.py), cut into fixed windows.
section("data: corpus, golden set and chunks")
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
DEV = [g for g in GOLDEN if g.get("split", "dev") == "dev" and g["evidence"]]


@dataclass
class Chunk:
    doc: str
    ordinal: int
    text: str
    heading_path: str


tok = AutoTokenizer.from_pretrained(EMBEDDER, revision=REVISIONS.get(EMBEDDER))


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
    offs = tok(doc.text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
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


CHUNKS = [c for d in DOCS for c in fixed_chunks(d)]
st = SentenceTransformer(EMBEDDER, revision=REVISIONS.get(EMBEDDER), device=DEVICE)
t = time.perf_counter()
E = st.encode([c.text for c in CHUNKS], batch_size=BATCH, normalize_embeddings=True, convert_to_numpy=True)  # (n, 384)
Q = st.encode([g["question"] for g in DEV], batch_size=BATCH, normalize_embeddings=True, convert_to_numpy=True)
print(f"{len(DOCS)} documents -> {len(CHUNKS)} chunks (fixed {WINDOW}/{OVERLAP}); embeddings {E.shape} {E.dtype}; "
      f"{len(DEV)} answerable dev questions")
print(f"~ embedding the chunks took {time.perf_counter() - t:.1f} s")


def relevant_ids(ev: dict[str, str], ids: dict[tuple[str, int], int]) -> set[int]:
    """Database ids of the chunks that contain an evidence string whole."""
    t = norm(ev["text"])
    return {ids[(c.doc, c.ordinal)] for c in CHUNKS if c.doc == ev["doc"] and t in norm(c.text)}


# %%
# Worked example by hand: BM25 on three tiny documents, and reciprocal rank fusion of two short lists.
section("worked example by hand")
toy = ["vacuum full locks the table", "vacuum reclaims space", "the planner uses statistics"]
toy_tokens = [d.split() for d in toy]
avgdl = sum(len(d) for d in toy_tokens) / len(toy_tokens)
k1, b = 1.2, 0.75


def idf(term: str, docs: list[list[str]]) -> float:
    """BM25's inverse document frequency, log(1 + (N - n + 0.5) / (n + 0.5)), always > 0."""
    n_t = sum(term in d for d in docs)
    return math.log(1 + (len(docs) - n_t + 0.5) / (n_t + 0.5))


for term in ["vacuum", "locks"]:
    print(f"idf({term!r}) = ln(1 + ({len(toy)} - {sum(term in d for d in toy_tokens)} + 0.5) / "
          f"({sum(term in d for d in toy_tokens)} + 0.5)) = {idf(term, toy_tokens):.4f}")
print(f"avgdl = ({' + '.join(str(len(d)) for d in toy_tokens)}) / 3 = {avgdl:.4f}")
for i, d in enumerate(toy_tokens):
    score = 0.0
    for term in ["vacuum", "locks"]:
        f = d.count(term)
        score += idf(term, toy_tokens) * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avgdl))
    print(f"doc {i} ({len(d)} words): BM25('vacuum locks') = {score:.4f}")
vec_list, fts_list = ["c7", "c2", "c9"], ["c2", "c5", "c7"]
fused = {c: sum(1 / (RRF_K + lst.index(c) + 1) for lst in (vec_list, fts_list) if c in lst)
         for c in set(vec_list) | set(fts_list)}
for c, s in sorted(fused.items(), key=lambda x: -x[1]):
    parts = " + ".join(f"1/(60+{lst.index(c) + 1})" for lst in (vec_list, fts_list) if c in lst)
    print(f"RRF {c}: {parts} = {s:.5f}")

# %%
# The schema and idempotent ingestion in batches.
section("schema and ingestion")
try:
    conn = psycopg.connect(ADMIN_DSN, autocommit=True, connect_timeout=3)
except psycopg.OperationalError as e:
    raise SystemExit(f"Postgres is not reachable ({e.__class__.__name__}). Start it with:\n"
                     "  docker compose -f labs/I/docker-compose.yml up -d") from e
conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
register_vector(conn)  # numpy arrays <-> the vector type
print("~ " + conn.execute("SELECT 'Postgres ' || current_setting('server_version') || ', pgvector ' || extversion "
                          "FROM pg_extension WHERE extname = 'vector'").fetchone()[0])
conn.execute("DROP SCHEMA IF EXISTS rag CASCADE")  # a clean start each run, so the numbers below are reproducible
conn.execute(f"""
    CREATE SCHEMA rag;
    CREATE TABLE rag.documents (
        id           serial PRIMARY KEY,
        slug         text UNIQUE NOT NULL,
        title        text NOT NULL,
        source       text NOT NULL,
        content_hash text NOT NULL
    );
    CREATE TABLE rag.chunks (
        id           bigserial PRIMARY KEY,
        document_id  int NOT NULL REFERENCES rag.documents ON DELETE CASCADE,
        ordinal      int NOT NULL,
        heading_path text NOT NULL,
        text         text NOT NULL,
        embedding    vector({DIM}) NOT NULL,
        tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', heading_path || ' ' || text)) STORED,
        UNIQUE (document_id, ordinal)
    );
    CREATE INDEX chunks_tsv_gin ON rag.chunks USING gin (tsv);
""")


def ingest(docs: list[Doc], chunks: list[Chunk], E: FloatArray) -> tuple[int, int]:
    """Upsert documents; re-chunk only those whose text changed. One transaction per document. -> (docs, chunks)."""
    by_doc: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        by_doc.setdefault(c.doc, []).append(i)
    n_docs = n_chunks = 0
    for d in docs:
        # the hash covers everything that decides the stored rows: the embedder, the chunker settings and the text
        h = hashlib.sha256(f"{EMBEDDER}|{WINDOW}|{OVERLAP}|{d.text}".encode()).hexdigest()
        with conn.transaction():
            row = conn.execute("SELECT id, content_hash FROM rag.documents WHERE slug = %s", (d.slug,)).fetchone()
            if row and row[1] == h:
                continue  # unchanged: nothing to do, so a second run inserts nothing
            if row:
                doc_id = row[0]
                conn.execute("UPDATE rag.documents SET content_hash = %s, title = %s WHERE id = %s", (h, d.title, doc_id))
                conn.execute("DELETE FROM rag.chunks WHERE document_id = %s", (doc_id,))
            else:
                doc_id = conn.execute("INSERT INTO rag.documents (slug, title, source, content_hash) "
                                      "VALUES (%s, %s, %s, %s) RETURNING id", (d.slug, d.title, d.source, h)).fetchone()[0]
            with conn.cursor() as cur:
                cur.executemany("INSERT INTO rag.chunks (document_id, ordinal, heading_path, text, embedding) "
                                "VALUES (%s, %s, %s, %s, %s)",
                                [(doc_id, chunks[i].ordinal, chunks[i].heading_path, chunks[i].text, E[i])
                                 for i in by_doc.get(d.slug, [])])
            n_docs += 1
            n_chunks += len(by_doc.get(d.slug, []))
    return n_docs, n_chunks


t = time.perf_counter()
print(f"first ingest: {ingest(DOCS, CHUNKS, E)} (documents, chunks) written")
print(f"~ first ingest took {time.perf_counter() - t:.1f} s")
print(f"second ingest: {ingest(DOCS, CHUNKS, E)} written (unchanged content is skipped)")
conn.execute("ANALYZE rag.documents, rag.chunks")  # fresh statistics for the planner
size = conn.execute("SELECT pg_size_pretty(pg_total_relation_size('rag.chunks'))").fetchone()[0]
print(f"rows: {conn.execute('SELECT count(*) FROM rag.chunks').fetchone()[0]} chunks")
print(f"~ table + indexes {size}")
print("generated tsv of one chunk: " + conn.execute(
    "SELECT left(tsv::text, 90) FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id "
    "WHERE d.slug = 'runtime-config-resource' ORDER BY ordinal LIMIT 1").fetchone()[0] + " ...")
IDS = {(slug, o): i for i, slug, o in conn.execute(
    "SELECT c.id, d.slug, c.ordinal FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id")}
ROW_OF = {IDS[(c.doc, c.ordinal)]: j for j, c in enumerate(CHUNKS)}  # database id -> row of E

# %%
# Exact nearest neighbours in SQL, checked against NumPy on the same float32 vectors.
section("exact search in SQL vs NumPy")
EXACT_SQL = "SELECT id FROM rag.chunks ORDER BY embedding <=> %s LIMIT %s"
agree = 0
for qv in Q:
    sql_ids = [r[0] for r in conn.execute(EXACT_SQL, (qv, 10))]
    np_rows = np.argsort(-(E @ qv), kind="stable")[:10]
    agree += sql_ids == [IDS[(CHUNKS[j].doc, CHUNKS[j].ordinal)] for j in np_rows]
print(f"top-10 ids identical to NumPy's for {agree}/{len(Q)} questions")
print("<=> is cosine distance 1 - cos; on unit vectors <#> (negative inner product) ranks the same and is cheaper")
plan = conn.execute("EXPLAIN " + EXACT_SQL, (Q[0], 10)).fetchall()
nodes = [r[0].strip().split("  (cost")[0] for r in plan if "(cost" in r[0]]
print("plan without a vector index: " + " / ".join(nodes) + "  (every row's distance computed, then sorted)")


def recall_at(ranked_ids: list[list[int]], k: int, items: list[dict] | None = None) -> float:
    """Mean over questions of the share of evidence strings found in the top-k chunk ids."""
    vals = []
    for ids, g in zip(ranked_ids, items if items is not None else DEV):
        top = set(ids[:k])
        vals.append(np.mean([bool(relevant_ids(e, IDS) & top) for e in g["evidence"]]))
    return float(np.mean(vals))


vector_ranked = [[r[0] for r in conn.execute(EXACT_SQL, (qv, 30))] for qv in Q]
print(f"vector search recall@{K} on dev: {recall_at(vector_ranked, K):.3f}")

# %%
# Approximate search, part 1: IVF from scratch in NumPy (k-means, then search only the nearest lists).
section("from scratch: IVF (k-means lists, search the nearest probes)")
SENT_SPLIT = re.compile(r"(?<=[.!?:])\s+(?=[A-Z0-9(\"“])|\n\n+")
sent_doc: dict[str, str] = {}  # sentence -> the first document it appears in
for d in DOCS:
    for s in SENT_SPLIT.split(re.sub(r"^#+ .+$", "", d.text, flags=re.M)):
        if len(s.split()) >= 5:
            sent_doc.setdefault(s.strip(), d.slug)
sentences = sorted(sent_doc)
order = rng.permutation(len(sentences))
query_sents = [sentences[i] for i in order[:N_QUERY_SENTENCES]]
base_sents = [sentences[i] for i in order[N_QUERY_SENTENCES:]]
t = time.perf_counter()
S = st.encode(base_sents, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)  # (N, 384)
SQ = st.encode(query_sents, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)  # (200, 384)
print(f"{len(base_sents)} sentences to index, {len(query_sents)} held-out sentences as queries")
print(f"~ embedding the sentences took {time.perf_counter() - t:.1f} s")
LISTS = int(round(math.sqrt(len(base_sents))))
exact_top = np.argsort(-(SQ @ S.T), axis=1, kind="stable")[:, :10]  # (200, 10) ground truth


def kmeans(X: FloatArray, k: int, iters: int, g: np.random.Generator) -> tuple[FloatArray, IntArray]:
    """Spherical k-means (B5.1 with cosine): k-means++ start, then assign/update. X (n, d) unit rows -> C (k, d), labels (n,)."""
    C = [X[g.integers(len(X))]]
    for _ in range(1, k):
        dist = 1 - np.max(X @ np.array(C).T, axis=1)  # cosine distance to the nearest centre so far
        C.append(X[g.choice(len(X), p=dist**2 / np.sum(dist**2))])
    C = np.array(C)
    for _ in range(iters):
        labels = np.argmax(X @ C.T, axis=1)
        for j in range(k):
            members = X[labels == j]
            if len(members):
                C[j] = members.mean(axis=0) / np.linalg.norm(members.mean(axis=0))
    return C, np.argmax(X @ C.T, axis=1)


t = time.perf_counter()
C, labels = kmeans(S, LISTS, 10, rng)
sizes = np.bincount(labels, minlength=LISTS)
print(f"k-means: {LISTS} lists (sqrt of {len(base_sents)}), list sizes min {sizes.min()}, median "
      f"{int(np.median(sizes))}, max {sizes.max()}")
print(f"~ k-means took {time.perf_counter() - t:.1f} s")


def ivf_search(qv: FloatArray, probes: int, k: int = 10) -> tuple[IntArray, int]:
    """Search only the `probes` lists whose centres are nearest the query. -> (top-k rows of S, vectors scanned)"""
    near = np.argsort(-(C @ qv))[:probes]  # (probes,) the nearest lists
    cand = np.flatnonzero(np.isin(labels, near))  # rows in those lists
    best = cand[np.argsort(-(S[cand] @ qv), kind="stable")[:k]]
    return best, len(cand)


PROBES = [1, 2, 4, 8, 16, 32]
ivf_np: dict[int, float] = {}
ivf_scanned: dict[int, float] = {}
for p in PROBES:
    rec, scanned = [], []
    for i, qv in enumerate(SQ):
        found, n = ivf_search(qv, p)
        rec.append(len(set(found.tolist()) & set(exact_top[i].tolist())) / 10)
        scanned.append(n)
    ivf_np[p] = float(np.mean(rec))
    ivf_scanned[p] = float(np.mean(scanned)) / len(S)
    print(f"probes {p:2d}: recall@10 vs exact {ivf_np[p]:.3f}, vectors scanned {np.mean(scanned) / len(S):6.1%}")

# %%
# Approximate search, part 2: pgvector's IVFFlat and HNSW indexes on the same sentences.
section("pgvector: IVFFlat and HNSW")
conn.execute(f"""
    CREATE TABLE rag.sentences (id int PRIMARY KEY, doc text NOT NULL, text text NOT NULL, embedding vector({DIM}));
""")
with conn.cursor() as cur:
    cur.executemany("INSERT INTO rag.sentences VALUES (%s, %s, %s, %s)",
                    [(i, sent_doc[s], s, S[i]) for i, s in enumerate(base_sents)])
conn.execute("ANALYZE rag.sentences")
# Index builds use maintenance_work_mem; a parallel build puts it in shared memory, and Docker's default /dev/shm is
# 64 MB, so a larger value fails with "could not resize shared memory segment" unless the container has shm_size set.
conn.execute("SET maintenance_work_mem = '48MB'")
KNN_SQL = "SELECT id FROM rag.sentences ORDER BY embedding <=> %s LIMIT 10"


def bench(setting: str, values: list[int]) -> dict[int, tuple[float, float]]:
    """Recall@10 against exact and median latency (ms) for each value of an index search setting."""
    out = {}
    for v in values:
        conn.execute(f"SET {setting} = {v}")
        rec, lat = [], []
        for i, qv in enumerate(SQ):
            t = time.perf_counter()
            ids = [r[0] for r in conn.execute(KNN_SQL, (qv,))]
            lat.append((time.perf_counter() - t) * 1000)
            rec.append(len(set(ids) & set(exact_top[i].tolist())) / 10)
        out[v] = (float(np.mean(rec)), statistics.median(lat))
    return out


lat_exact = []
for qv in SQ:
    t = time.perf_counter()
    conn.execute(KNN_SQL, (qv,)).fetchall()
    lat_exact.append((time.perf_counter() - t) * 1000)
exact_ms = statistics.median(lat_exact)
print(f"~ exact (sequential scan): median {exact_ms:.2f} ms per query")

t = time.perf_counter()
conn.execute(f"CREATE INDEX sent_ivf ON rag.sentences USING ivfflat (embedding vector_cosine_ops) WITH (lists = {LISTS})")
print(f"~ IVFFlat build {time.perf_counter() - t:.2f} s, size "
      f"{conn.execute('SELECT pg_size_pretty(pg_relation_size(%s))', ('rag.sent_ivf',)).fetchone()[0]}")
conn.execute("SET ivfflat.probes = 4")
plan = [r[0] for r in conn.execute("EXPLAIN ANALYZE " + KNN_SQL, (SQ[0],))]
print("EXPLAIN ANALYZE with the index: " + " / ".join(r.strip().split("  (cost")[0] for r in plan if "(cost" in r))
ivf_pg = bench("ivfflat.probes", PROBES)
for p, (r, ms) in ivf_pg.items():
    print(f"~ IVFFlat probes {p:2d}: recall@10 {r:.3f}, median {ms:.2f} ms")
conn.execute("DROP INDEX rag.sent_ivf")

t = time.perf_counter()
conn.execute("CREATE INDEX sent_hnsw ON rag.sentences USING hnsw (embedding vector_cosine_ops) "
             "WITH (m = 16, ef_construction = 64)")
print(f"~ HNSW build {time.perf_counter() - t:.2f} s, size "
      f"{conn.execute('SELECT pg_size_pretty(pg_relation_size(%s))', ('rag.sent_hnsw',)).fetchone()[0]}")
EF = [10, 20, 40, 80, 160]
hnsw_pg = bench("hnsw.ef_search", EF)
for v, (r, ms) in hnsw_pg.items():
    print(f"~ HNSW ef_search {v:3d}: recall@10 {r:.3f}, median {ms:.2f} ms")
print(f"recall@10 of HNSW at ef_search 40 is >= 0.95: {hnsw_pg[40][0] >= 0.95}; IVFFlat needs >= 8 probes for "
      f"0.9: {ivf_pg[4][0] < 0.9 <= ivf_pg[8][0]}")

# %%
# A metadata filter on an approximate index can return fewer than k rows; iterative scans fix it (pgvector >= 0.8).
section("filtered search on an approximate index")
conn.execute("SET hnsw.ef_search = 40")
FILTER_SQL = "SELECT id FROM rag.sentences WHERE doc = %s ORDER BY embedding <=> %s LIMIT 10"
small_doc = "wal-intro"
n_rows = conn.execute("SELECT count(*) FROM rag.sentences WHERE doc = %s", (small_doc,)).fetchone()[0]
qv = st.encode(["How does write-ahead logging protect data after a crash?"], normalize_embeddings=True)[0]
plan_default = [r[0] for r in conn.execute("EXPLAIN " + FILTER_SQL, (small_doc, qv))]
print("the planner's own choice for a 17-row filter: "
      + " / ".join(r.strip().split("  (cost")[0] for r in plan_default if "(cost" in r))
conn.execute("SET enable_seqscan = off")  # force the index, as the planner will on a big table with a looser filter
conn.execute("SET hnsw.iterative_scan = off")
got_off = len(conn.execute(FILTER_SQL, (small_doc, qv)).fetchall())
conn.execute("SET hnsw.iterative_scan = relaxed_order")
got_on = len(conn.execute(FILTER_SQL, (small_doc, qv)).fetchall())
conn.execute("SET hnsw.iterative_scan = off")
conn.execute("RESET enable_seqscan")
print(f"through the HNSW index, WHERE doc = '{small_doc}' ({n_rows} of {len(base_sents)} rows) ... LIMIT 10 at "
      f"ef_search 40: fewer than 10 rows with iterative_scan off: {got_off < 10}; 10 rows with relaxed_order: "
      f"{got_on == 10}")
print(f"~ rows returned: {got_off} with iterative_scan off, {got_on} with relaxed_order (the graph is random)")
conn.execute("DROP INDEX rag.sent_hnsw")

# %%
# Hybrid search: BM25 from scratch, Postgres full-text search, and reciprocal rank fusion.
section("from scratch: BM25 vs Postgres ts_rank")
STOP = set("a an the of to in on for and or is are was be by with as at it this that what which how do does can i my "
           "me if when there their its from into than then so not no".split())


def words(text: str) -> list[str]:
    """Lowercase word tokens without stop words (no stemming, unlike Postgres's english configuration)."""
    return [w for w in re.findall(r"[a-z0-9_]+", text.lower()) if w not in STOP]


DOC_TOKENS = [words(c.heading_path + " " + c.text) for c in CHUNKS]
DF = Counter(w for d in DOC_TOKENS for w in set(d))
AVGDL = float(np.mean([len(d) for d in DOC_TOKENS]))
TF = [Counter(d) for d in DOC_TOKENS]


def bm25_rank(query: str, k: int = 30, k1: float = 1.2, b: float = 0.75) -> list[int]:
    """Database ids of the top-k chunks by BM25 (Robertson and Zaragoza's form, idf always positive)."""
    n = len(DOC_TOKENS)
    scores = np.zeros(n)
    for w in set(words(query)):
        if w not in DF:
            continue
        idf_w = math.log(1 + (n - DF[w] + 0.5) / (DF[w] + 0.5))
        for j in range(n):
            f = TF[j].get(w, 0)
            if f:
                scores[j] += idf_w * f * (k1 + 1) / (f + k1 * (1 - b + b * len(DOC_TOKENS[j]) / AVGDL))
    top = np.argsort(-scores, kind="stable")[:k]
    return [IDS[(CHUNKS[j].doc, CHUNKS[j].ordinal)] for j in top if scores[j] > 0]


FTS_AND = "SELECT count(*) FROM rag.chunks WHERE tsv @@ plainto_tsquery('english', %s)"
# plainto_tsquery stems the words and joins them with &; swap & for | and parse the result with the 'simple'
# configuration, so the lexemes are not stemmed a second time.
OR_QUERY = "to_tsquery('simple', replace(plainto_tsquery('english', %s)::text, ' & ', ' | '))"
FTS_SQL = (f"SELECT id FROM rag.chunks, {OR_QUERY} q WHERE tsv @@ q "
           "ORDER BY ts_rank(tsv, q) DESC, id LIMIT %s")
zero_and = sum(conn.execute(FTS_AND, (g["question"],)).fetchone()[0] == 0 for g in DEV)
print(f"plainto_tsquery joins words with AND: {zero_and}/{len(DEV)} dev questions match no chunk at all")
print("example: " + conn.execute("SELECT plainto_tsquery('english', %s)::text", (DEV[0]["question"],)).fetchone()[0]
      + "  ->  OR: " + conn.execute(f"SELECT {OR_QUERY}::text", (DEV[0]["question"],)).fetchone()[0])
fts_ranked = [[r[0] for r in conn.execute(FTS_SQL, (g["question"], 30))] for g in DEV]
bm25_ranked = [bm25_rank(g["question"]) for g in DEV]
overlap = np.mean([len(set(a[:10]) & set(b[:10])) / 10 for a, b in zip(fts_ranked, bm25_ranked)])
print(f"top-10 overlap, BM25 (ours) vs ts_rank (OR query): {overlap:.3f}")
print(f"recall@{K}: ts_rank {recall_at(fts_ranked, K):.3f}, BM25 {recall_at(bm25_ranked, K):.3f}")

# %%
section("hybrid search: reciprocal rank fusion")


def rrf(lists: list[list[int]], k: int = RRF_K) -> list[int]:
    """Fuse ranked id lists: score(id) = sum over lists of 1 / (k + rank), rank from 1."""
    score: dict[int, float] = {}
    for lst in lists:
        for rank, i in enumerate(lst, 1):
            score[i] = score.get(i, 0.0) + 1 / (k + rank)
    return sorted(score, key=lambda i: (-score[i], i))


HYBRID_SQL = f"""
WITH vec AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> %(v)s, id) AS rank
    FROM rag.chunks ORDER BY embedding <=> %(v)s, id LIMIT 30
), fts AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank(tsv, q) DESC, id) AS rank
    FROM rag.chunks, {OR_QUERY.replace('%s', '%(q)s')} q
    WHERE tsv @@ q ORDER BY ts_rank(tsv, q) DESC, id LIMIT 30
)
SELECT id, sum(1.0 / ({RRF_K} + rank)) AS score
FROM (SELECT * FROM vec UNION ALL SELECT * FROM fts) both_lists
GROUP BY id ORDER BY score DESC, id LIMIT %(k)s
"""
hybrid_py = [rrf([v, f])[:30] for v, f in zip(vector_ranked, fts_ranked)]
hybrid_sql = [[r[0] for r in conn.execute(HYBRID_SQL, {"v": qv, "q": g["question"], "k": 30})]
              for qv, g in zip(Q, DEV)]
same = sum(a[:10] == b[:10] for a, b in zip(hybrid_py, hybrid_sql))
print(f"one SQL query with two CTEs gives the same top 10 as the Python fusion for {same}/{len(DEV)} questions")
RESULTS = {"vector": vector_ranked, "full-text": fts_ranked, "BM25": bm25_ranked, "hybrid (RRF)": hybrid_py}
ident = [i for i, g in enumerate(DEV) if g["type"] == "identifier"]
other = [i for i, g in enumerate(DEV) if g["type"] != "identifier"]
for name, ranked in RESULTS.items():
    r_i = recall_at([ranked[i] for i in ident], K, [DEV[i] for i in ident])
    r_o = recall_at([ranked[i] for i in other], K, [DEV[i] for i in other])
    print(f"{name:13s} recall@{K}: all {recall_at(ranked, K):.3f}  identifier ({len(ident)}) {r_i:.3f}  "
          f"other ({len(other)}) {r_o:.3f}")
g = DEV[ident[0]]
print(f"identifier question {g['question']!r}: first relevant rank, vector "
      f"{next((r for r, i in enumerate(vector_ranked[ident[0]], 1) if i in relevant_ids(g['evidence'][0], IDS)), '>30')}"
      f", full-text {next((r for r, i in enumerate(fts_ranked[ident[0]], 1) if i in relevant_ids(g['evidence'][0], IDS)), '>30')}")

# %%
# Key plot: IVF from scratch vs pgvector IVFFlat (recall vs probes), and recall vs latency for both indexes.
section("key plot")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=120)
axes[0].plot(PROBES, [ivf_np[p] for p in PROBES], "o-", label="IVF from scratch (NumPy)")
axes[0].plot(PROBES, [ivf_pg[p][0] for p in PROBES], "s--", label="pgvector IVFFlat")
axes[0].set_xscale("log", base=2)
axes[0].set_xlabel(f"probes (of {LISTS} lists, log scale)")
axes[0].set_ylabel("recall@10 against exact search")
axes[0].set_ylim(0, 1.02)
axes[0].set_title("IVF: from scratch and pgvector agree")
axes[0].legend(loc="lower right", fontsize=8)
for p in PROBES:
    axes[0].annotate(f"{ivf_scanned[p]:.0%} scanned", (p, ivf_np[p]), fontsize=7, textcoords="offset points",
                     xytext=(4, -12))
axes[1].plot(EF, [hnsw_pg[v][0] for v in EF], "o-", color="C1", label="pgvector HNSW (m 16, ef_construction 64)")
axes[1].set_xscale("log", base=2)
axes[1].set_xlabel("hnsw.ef_search (candidate list size, log scale)")
axes[1].set_ylabel("recall@10 against exact search")
axes[1].set_ylim(0, 1.02)
axes[1].set_title("HNSW: recall rises with ef_search")
axes[1].legend(loc="lower right", fontsize=8)
fig.suptitle(f"Approximate search on {len(base_sents):,} vectors: recall is a setting you choose and measure")
fig.tight_layout()
fig.savefig(IMG / "i2_2_recall_vs_probes_ef.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print("saved lessons/I/img/i2_2_recall_vs_probes_ef.png")

# %%
# Try this (not graded):
# - Re-run the benchmark with HNSW m = 8 and m = 32 and compare build time, size and recall at ef_search 40.
# - Replace ts_rank with ts_rank_cd(tsv, q, 32) (cover density, length-normalized) and measure recall@5 again.
# - Use <#> with vector_ip_ops instead of <=> with vector_cosine_ops on these unit vectors; the rankings must match.

# %%
conn.close()
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
