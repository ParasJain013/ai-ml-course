# %% [markdown]
# # I2.1 Embedding models and semantic search — lab
# Lesson: lessons/I/i2_1_embeddings_semantic_search.md
# Run: uv run python labs/I/i2_1_embeddings_semantic_search.py   (CPU, defaults: ~3 min on the first run, which
#      downloads 40 PostgreSQL 18 documentation pages, ~2 MB, into data/pg_docs_18/, and all-MiniLM-L6-v2, ~90 MB,
#      into the Hugging Face cache; GloVe and DistilBERT were downloaded in E1.4 and F2.1)
# GPU: no
# Your P7 corpus: set RAG_CORPUS_DIR to a folder of .md or .txt files (one document per file, "# Title" on the first
# line, "##" headings inside) and RAG_GOLDEN to your golden_dev.jsonl in the format of labs/I/rag/golden_pgdocs.jsonl.

# %%
from __future__ import annotations

import json
import os
import re
import sys
import time
import warnings
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import httpx
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from sentence_transformers import SentenceTransformer  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402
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
OUT = ROOT / "outputs" / "i2_1"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "I" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: the same corpus is small enough for the CPU; on a T4 you can swap in a larger embedding model
# (for example a 768-dimensional one; VERIFY (as of 2026-12) names) and BERT-base instead of DistilBERT.
GPU_SCALE = False
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"  # 384 dimensions; VERIFY (as of 2026-12)
ENCODER = "bert-base-uncased" if GPU_SCALE else "distilbert-base-uncased"  # the F2.1 encoder, mean-pooled
REVISIONS = {"sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"}
WINDOW, OVERLAP = 256, 50  # fixed windows, in the embedder's tokens, counting its [CLS] and [SEP]
MAX_CHUNK = 224  # structure-aware and sentence chunks: at most this many text tokens (room for a header)
ENCODER_MAX = 512 if GPU_SCALE else 128  # DistilBERT reads the first 128 tokens of a chunk on the CPU (time)
K = 5
BATCH = 32
torch.set_num_threads(min(12, os.cpu_count() or 4))

# %%
# Data: 40 pages of the PostgreSQL 18 documentation (PostgreSQL Licence; VERIFY (as of 2026-12)), converted from HTML
# to text that keeps the headings as "#" lines, and the golden set of questions written before any retrieval existed.
section("data: the corpus and the golden set")
PG_DOCS = "https://www.postgresql.org/docs/18/"
PAGES = [  # 34 pages, ~88k words; GPU_SCALE could add the rest of the manual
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
    SKIP = {"navheader", "navfooter", "toc", "id_link", "indexterm"}  # navigation, tables of contents, anchors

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
        while self.stack:  # pop to the matching tag; the pages are well formed
            t, started_skip = self.stack.pop()
            self.skip -= started_skip
            if t == tag:
                break
        if self.skip:
            return
        if tag in {"h1", "h2", "h3", "h4"} and self.heading:
            text = re.sub(r"\s+", " ", "".join(self.buf)).strip()
            text = re.sub(r"^[A-Z]?[\d.]+\s+", "", text)  # drop section numbers such as "11.2.1. "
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
    text = "\n\n".join(parser.blocks)
    return text.split("\n\n# Submit correction")[0]


@dataclass
class Doc:
    slug: str  # file name without extension: the document id used by the golden set
    title: str
    source: str  # URL or path, for citations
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
                    time.sleep(0.3)  # be polite to the documentation server
                docs.append((slug, PG_DOCS + slug + ".html", path.read_text(encoding="utf-8")))
    out = []
    for slug, source, text in docs:
        first = text.lstrip().splitlines()[0] if text.strip() else slug
        out.append(Doc(slug, first.lstrip("# ").strip() or slug, source, text))
    return out


def norm(s: str) -> str:
    """Collapse whitespace, so evidence matches across line breaks."""
    return re.sub(r"\s+", " ", s).strip()


DOCS = load_corpus()
GOLDEN_PATH = Path(os.environ.get("RAG_GOLDEN", ROOT / "labs" / "I" / "rag" / "golden_pgdocs.jsonl"))
GOLDEN = [json.loads(line) for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
DEV = [g for g in GOLDEN if g.get("split", "dev") == "dev"]
DEV_ANSWERABLE = [g for g in DEV if g["evidence"]]
by_slug = {d.slug: d for d in DOCS}
missing = [(g["id"], e["doc"]) for g in GOLDEN for e in g["evidence"]
           if e["doc"] not in by_slug or norm(e["text"]) not in norm(by_slug[e["doc"]].text)]
if missing:
    raise SystemExit(f"evidence not found in the corpus (did the docs change? VERIFY the version): {missing[:5]}")
words = sum(len(d.text.split()) for d in DOCS)
print(f"{len(DOCS)} documents, {words:,} words; source {DOCS[0].source.rsplit('/', 1)[0]}/")
print(f"golden set: {len(GOLDEN)} questions, dev {len(DEV)} ({len(DEV_ANSWERABLE)} answerable), "
      f"test {len(GOLDEN) - len(DEV)}; every evidence string found in its document: OK")
types: dict[str, int] = {}
for g in DEV:
    types[g["type"]] = types.get(g["type"], 0) + 1
print(f"dev by type: {dict(sorted(types.items()))}")
print(f"example: {DEV_ANSWERABLE[0]['question']!r} -> evidence in {DEV_ANSWERABLE[0]['evidence'][0]['doc']}: "
      f"{DEV_ANSWERABLE[0]['evidence'][0]['text']!r}")

# %%
# Worked example by hand: normalize, one matrix product, top k, and recall@k for one question.
section("worked example by hand")
E_toy = np.array([[3.0, 4.0, 0.0], [1.0, 0.0, 1.0], [0.0, 2.0, 2.0]])  # 3 chunks, d = 3
q_toy = np.array([0.0, 1.0, 1.0])
E_hat = E_toy / np.linalg.norm(E_toy, axis=1, keepdims=True)
q_hat = q_toy / np.linalg.norm(q_toy)
scores_toy = E_hat @ q_hat
print(f"norms {np.linalg.norm(E_toy, axis=1).round(4).tolist()}, query norm {np.linalg.norm(q_toy):.4f}")
print(f"cosine scores {scores_toy.round(4).tolist()}")
print(f"raw dot products {(E_toy @ q_toy).round(4).tolist()}  <- a long vector wins without normalizing")
top2 = np.argsort(-scores_toy)[:2]
print(f"top-2 chunks by cosine: {top2.tolist()}; if the relevant chunks are {{2, 1}}, recall@1 = "
      f"{len({int(top2[0])} & {2, 1}) / 2:.2f}, recall@2 = {len(set(top2.tolist()) & {2, 1}) / 2:.2f}")


# %%
# From scratch: three chunkers, all counting tokens with the embedding model's tokenizer.
section("from scratch: three chunkers")


@dataclass
class Chunk:
    doc: str  # Doc.slug
    ordinal: int  # position within the document, from 0
    text: str
    heading_path: str  # "Title > Section > Subsection" where the chunk starts


tok = AutoTokenizer.from_pretrained(EMBEDDER, revision=REVISIONS.get(EMBEDDER))


def n_tokens(text: str) -> int:
    """Text tokens in the embedder's vocabulary, without [CLS] and [SEP]."""
    return len(tok(text, add_special_tokens=False)["input_ids"])


def fixed_chunks(doc: Doc, window: int = WINDOW - 2, overlap: int = OVERLAP) -> list[Chunk]:
    """Slide a window of `window` tokens with `overlap` tokens shared between neighbours; cut text by char offsets."""
    enc = tok(doc.text, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    chunks, start, step = [], 0, window - overlap
    while start < len(offs):
        end = min(start + window, len(offs))
        a, b = offs[start][0], offs[end - 1][1]
        chunks.append(Chunk(doc.slug, len(chunks), doc.text[a:b], heading_at(doc, a)))
        if end == len(offs):
            break
        start += step
    return chunks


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


def heading_at(doc: Doc, char: int) -> str:
    """The heading path in force at a character offset."""
    path = doc.title
    for p, _, start in sections(doc):
        if start <= char:
            path = p
    return path


def pack(pieces: list[str], limit: int, joiner: str) -> list[str]:
    """Greedily join consecutive pieces while the total stays within `limit` tokens; split a piece that is too long."""
    out, cur, cur_n = [], [], 0
    for piece in pieces:
        n = n_tokens(piece)
        if n > limit:  # one paragraph longer than a chunk: cut it into windows
            if cur:
                out.append(joiner.join(cur))
                cur, cur_n = [], 0
            enc = tok(piece, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            for s in range(0, len(enc), limit):
                out.append(piece[enc[s][0]:enc[min(s + limit, len(enc)) - 1][1]])
            continue
        if cur and cur_n + n > limit:
            out.append(joiner.join(cur))
            cur, cur_n = [], 0
        cur.append(piece)
        cur_n += n
    if cur:
        out.append(joiner.join(cur))
    return out


def structure_chunks(doc: Doc, limit: int = MAX_CHUNK) -> list[Chunk]:
    """Split on headings first, then pack whole paragraphs; a chunk never crosses a heading."""
    chunks = []
    for path, body, _ in sections(doc):
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        for text in pack(paragraphs, limit, "\n\n"):
            chunks.append(Chunk(doc.slug, len(chunks), text, path))
    return chunks


SENT_SPLIT = re.compile(r"(?<=[.!?:])\s+(?=[A-Z0-9(\"“])|\n\n+")


def sentence_chunks(doc: Doc, limit: int = MAX_CHUNK) -> list[Chunk]:
    """Split the whole document into sentences (ignoring headings) and pack consecutive sentences."""
    body = re.sub(r"^#+ .+$", "", doc.text, flags=re.M)
    sentences = [s.strip() for s in SENT_SPLIT.split(body) if s and s.strip()]
    chunks, pos = [], 0
    for text in pack(sentences, limit, " "):
        start = doc.text.find(text[:40], pos)
        pos = max(pos, start)
        chunks.append(Chunk(doc.slug, len(chunks), text, heading_at(doc, max(start, 0))))
    return chunks


CHUNKERS = {"fixed 256/50": fixed_chunks, "sentences": sentence_chunks, "structure": structure_chunks}
CHUNKS = {name: [c for d in DOCS for c in fn(d)] for name, fn in CHUNKERS.items()}


def relevant(chunks: list[Chunk], ev: dict[str, str]) -> set[int]:
    """Indices of chunks that contain an evidence string whole (same document, whitespace-normalized)."""
    t = norm(ev["text"])
    return {i for i, c in enumerate(chunks) if c.doc == ev["doc"] and t in norm(c.text)}


for name, chunks in CHUNKS.items():
    lens = np.array([n_tokens(c.text) for c in chunks])
    evs = [e for g in DEV_ANSWERABLE for e in g["evidence"]]
    whole = sum(bool(relevant(chunks, e)) for e in evs)
    print(f"{name:13s}: {len(chunks):4d} chunks, text tokens mean {lens.mean():5.1f}, max {lens.max()}; "
          f"dev evidence strings inside one chunk: {whole}/{len(evs)}")

# %%
# From scratch: brute-force search (normalize, one matrix product, argpartition) and recall@k.


def normalize(M: FloatArray) -> FloatArray:
    """Scale each row to unit L2 norm. M (n, d) -> (n, d)."""
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


def top_k(Q: FloatArray, E: FloatArray, k: int) -> IntArray:
    """Indices of the k most similar rows of E for each query. Q (m, d), E (n, d), both unit rows -> (m, k)."""
    S = Q @ E.T  # (m, n) cosine similarities
    part = np.argpartition(-S, kth=k - 1, axis=1)[:, :k]  # (m, k) the k best, unordered: O(n) per query
    order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)  # (m, k) best first


def recall_at_k(ranked: IntArray, chunks: list[Chunk], items: list[dict], k: int) -> FloatArray:
    """Per question: the share of its evidence strings found whole in at least one of the top-k chunks -> (m,)."""
    out = []
    for row, g in zip(ranked, items):
        top = set(row[:k].tolist())
        out.append(np.mean([bool(relevant(chunks, e) & top) for e in g["evidence"]]))
    return np.array(out)


# %%
# Four embedders over the structure chunks: TF-IDF, averaged GloVe, mean-pooled DistilBERT, a sentence embedder.
section("from scratch: four ways to embed the same chunks")
base = CHUNKS["structure"]
texts = [c.text for c in base]
questions = [g["question"] for g in DEV_ANSWERABLE]
results: dict[str, float] = {}
timings: dict[str, float] = {}

t = time.perf_counter()
tfidf = TfidfVectorizer(sublinear_tf=True)  # rows come out L2-normalized (norm="l2" is the default)
E_tfidf = tfidf.fit_transform(texts)
Q_tfidf = tfidf.transform(questions)
S_tfidf = (Q_tfidf @ E_tfidf.T).toarray()  # (m, n) cosine, computed sparse
ranked = np.argsort(-S_tfidf, axis=1, kind="stable")[:, :K]
results["TF-IDF"] = recall_at_k(ranked, base, DEV_ANSWERABLE, K).mean()
timings["TF-IDF"] = time.perf_counter() - t
print(f"TF-IDF: vocabulary {len(tfidf.vocabulary_):,} terms, sparse vectors; recall@{K} = {results['TF-IDF']:.3f}")


def load_glove() -> tuple[dict[str, int], FloatArray]:
    """GloVe 100-d (E1.4) from data/gensim-data, cached as .npy after the first slow text parse."""
    cache = DATA / "i2_cache"
    cache.mkdir(parents=True, exist_ok=True)
    if not (cache / "glove100.npy").exists():
        os.environ.setdefault("GENSIM_DATA_DIR", str(DATA / "gensim-data"))
        import gensim.downloader as gensim_api  # noqa: PLC0415 - only on the first run

        kv = gensim_api.load("glove-wiki-gigaword-100")  # VERIFY (as of 2026-12) the name in gensim-data
        np.save(cache / "glove100.npy", kv.vectors.astype(np.float32))
        (cache / "glove100_vocab.txt").write_text("\n".join(kv.index_to_key), encoding="utf-8")
    vocab = (cache / "glove100_vocab.txt").read_text(encoding="utf-8").split("\n")
    return {w: i for i, w in enumerate(vocab)}, np.load(cache / "glove100.npy").astype(np.float64)


t = time.perf_counter()
glove_index, glove = load_glove()


def glove_embed(text: str) -> FloatArray:
    """Average the GloVe vectors of the known lowercase words. -> (100,)"""
    ids = [glove_index[w] for w in re.findall(r"[a-z0-9_]+", text.lower()) if w in glove_index]
    return glove[ids].mean(axis=0) if ids else np.zeros(glove.shape[1])


E_glove = normalize(np.stack([glove_embed(x) for x in texts]))
Q_glove = normalize(np.stack([glove_embed(x) for x in questions]))
results["GloVe mean"] = recall_at_k(top_k(Q_glove, E_glove, K), base, DEV_ANSWERABLE, K).mean()
timings["GloVe mean"] = time.perf_counter() - t
print(f"GloVe mean: {glove.shape[0]:,} words x {glove.shape[1]} dims; recall@{K} = {results['GloVe mean']:.3f}")


@torch.no_grad()
def mean_pool_embed(model: torch.nn.Module, tokenizer, batch_texts: list[str], max_len: int) -> FloatArray:
    """Run an encoder, average the token vectors where the attention mask is 1. -> (b, d_model)"""
    enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEVICE)
    H = model(**enc).last_hidden_state  # (b, T, d_model)
    mask = enc["attention_mask"].unsqueeze(-1).to(H.dtype)  # (b, T, 1)
    return ((H * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).double().cpu().numpy()


def embed_all(model: torch.nn.Module, tokenizer, items: list[str], max_len: int) -> FloatArray:
    """Mean-pooled, L2-normalized embeddings, batched by length so little compute goes to padding. -> (n, d_model)"""
    order = np.argsort([-len(x) for x in items], kind="stable")
    out = np.vstack([mean_pool_embed(model, tokenizer, [items[j] for j in order[i:i + BATCH]], max_len)
                     for i in range(0, len(items), BATCH)])
    return normalize(out[np.argsort(order)])  # back to the input order


t = time.perf_counter()
enc_tok = AutoTokenizer.from_pretrained(ENCODER)
encoder = AutoModel.from_pretrained(ENCODER).to(DEVICE).eval()
E_bert = embed_all(encoder, enc_tok, texts, ENCODER_MAX)
Q_bert = embed_all(encoder, enc_tok, questions, ENCODER_MAX)
results["DistilBERT mean"] = recall_at_k(top_k(Q_bert, E_bert, K), base, DEV_ANSWERABLE, K).mean()
timings["DistilBERT mean"] = time.perf_counter() - t
print(f"DistilBERT mean-pooled (first {ENCODER_MAX} tokens): {E_bert.shape[1]} dims, never trained for similarity; "
      f"recall@{K} = {results['DistilBERT mean']:.3f}")

# The sentence embedder from scratch: the same mean pooling and normalization, on a model fine-tuned for similarity.
t = time.perf_counter()
st_model = AutoModel.from_pretrained(EMBEDDER, revision=REVISIONS.get(EMBEDDER)).to(DEVICE).eval()
E_mini = embed_all(st_model, tok, texts, 256)
Q_mini = embed_all(st_model, tok, questions, 256)
results["MiniLM (sentence)"] = recall_at_k(top_k(Q_mini, E_mini, K), base, DEV_ANSWERABLE, K).mean()
timings["MiniLM (sentence)"] = time.perf_counter() - t
print(f"all-MiniLM-L6-v2 by hand (mean pool + normalize): {E_mini.shape[1]} dims; "
      f"recall@{K} = {results['MiniLM (sentence)']:.3f}")
print(f"anisotropy, mean cosine between random chunk pairs: DistilBERT "
      f"{np.mean((E_bert @ E_bert.T)[np.triu_indices(len(texts), 1)]):.3f}, MiniLM "
      f"{np.mean((E_mini @ E_mini.T)[np.triu_indices(len(texts), 1)]):.3f}")
for name, s in timings.items():
    print(f"~ {name:18s} embedding time {s:5.1f} s")

# %%
# With sentence-transformers: the library's encode() must give the same vectors and the same top 5.
section("with sentence-transformers")
st = SentenceTransformer(EMBEDDER, revision=REVISIONS.get(EMBEDDER), device=DEVICE)
print(f"max_seq_length {st.max_seq_length} tokens; modules: {[type(m).__name__ for m in st]}")
N_CHECK = 256  # checking a sample keeps the CPU run short; the same code runs on every chunk below
E_lib = st.encode(texts[:N_CHECK], batch_size=BATCH, normalize_embeddings=True, convert_to_numpy=True)
Q_lib = st.encode(questions, batch_size=BATCH, normalize_embeddings=True, convert_to_numpy=True).astype(np.float64)
# float32 inside both models and different padding per batch, so allow 1e-5 rather than 1e-6
np.testing.assert_allclose(E_lib, E_mini[:N_CHECK], atol=1e-5)
np.testing.assert_allclose(Q_lib, Q_mini, atol=1e-5)
print(f"embeddings of {N_CHECK} chunks and {len(questions)} questions match sentence-transformers' encode(): OK")
g0 = DEV_ANSWERABLE[0]
hits = top_k(Q_mini[:1], E_mini, 3)[0]
print(f"query: {g0['question']!r}")
for rank, i in enumerate(hits, 1):
    print(f"  {rank}. {float(E_mini[i] @ Q_mini[0]):.3f} [{base[i].doc}] {base[i].heading_path[:60]!r}: "
          f"{norm(base[i].text)[:70]!r}")

# %%
# Chunking: recall@5 for each chunker with MiniLM, then with the title and heading path added to every chunk.
section("chunking: three strategies, with and without a heading header")


def with_header(c: Chunk) -> str:
    """Prepend the document title and heading path, the context a chunk loses when it is cut out."""
    return f"{c.heading_path}\n\n{c.text}"


chunk_recall: dict[str, dict[str, float]] = {}
for name, chunks in CHUNKS.items():
    row = {}
    for variant, make in [("plain", lambda c: c.text), ("header", with_header)]:
        if name == "sentences" and variant == "header":
            continue  # skipped to keep the CPU run under 5 minutes; try it yourself
        items = [make(c) for c in chunks]
        cut = sum(max(0, n_tokens(x) + 2 - st.max_seq_length) for x in items)
        if name == "structure" and variant == "plain":
            E = E_mini  # already embedded above
        else:
            E = st.encode(items, batch_size=BATCH, normalize_embeddings=True, convert_to_numpy=True).astype(np.float64)
        row[variant] = recall_at_k(top_k(Q_mini, E, K), chunks, DEV_ANSWERABLE, K).mean()
        row[f"cut {variant}"] = cut
    chunk_recall[name] = row
    if "header" in row:
        print(f"{name:13s}: recall@{K} plain {row['plain']:.3f}, with header {row['header']:.3f}; tokens cut by the "
              f"{st.max_seq_length}-token limit: plain {row['cut plain']}, with header {row['cut header']}")
    else:
        print(f"{name:13s}: recall@{K} plain {row['plain']:.3f}; tokens cut by the {st.max_seq_length}-token limit: "
              f"{row['cut plain']}")

# %%
# Three failures by eye.
section("three failures by eye")
all_ev = [(g, e) for g in GOLDEN for e in g["evidence"]]
small = [c for d in DOCS for c in fixed_chunks(d, window=64, overlap=16)]
no_overlap = [c for d in DOCS for c in fixed_chunks(d, window=64, overlap=0)]
split = [(g, e) for g, e in all_ev if not relevant(no_overlap, e)]
print(f"1. answer split across chunks: 256/50 windows cut "
      f"{sum(not relevant(CHUNKS['fixed 256/50'], e) for _, e in all_ev)} of {len(all_ev)} evidence strings "
      f"(dev and test); 64-token windows cut {sum(not relevant(small, e) for _, e in all_ev)} with a 16-token overlap "
      f"and {len(split)} with none")
if split:
    g, e = split[0]
    ev_norm = norm(e["text"])
    for i, c in enumerate(no_overlap):
        tail = norm(c.text)
        if c.doc == e["doc"] and any(tail.endswith(ev_norm[:j]) for j in range(6, len(ev_norm))):
            print(f"   {g['question']!r}: evidence {e['text']!r}")
            print(f"   window {c.ordinal} ends  ...{tail[-70:]!r}")
            print(f"   window {c.ordinal + 1} starts {norm(no_overlap[i + 1].text)[:70]!r}...")
            break
err = [c for c in CHUNKS["structure"] if c.doc == "errcodes-appendix" and "40001" in c.text]
if err:
    c = err[0]
    print("2. a chunk with no context: the plain text of the chunk holding 40001 starts")
    print(f"   {norm(c.text)[:90]!r}")
    print(f"   its header adds: {c.heading_path!r}")
table = [c for c in CHUNKS["structure"] if c.doc == "errcodes-appendix" and " | " in c.text]
print(f"3. a table broken up: the error-code table spans {len(table)} structure chunks; the column header row "
      f"'Error Code | Condition Name' is in {sum('Error Code | Condition Name' in c.text for c in table)} of them")

# %%
# Key plot: recall@5 by embedder, and by chunker with and without the header.
section("key plot")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=120, gridspec_kw={"width_ratios": [4, 3]})
names = list(results)
axes[0].bar(names, [results[n] for n in names], color=[f"C{i}" for i in range(len(names))])
for i, n in enumerate(names):
    axes[0].text(i, results[n] + 0.02, f"{results[n]:.2f}", ha="center")
axes[0].set_ylim(0, 1.05)
axes[0].set_ylabel(f"recall@{K} on {len(DEV_ANSWERABLE)} dev questions")
axes[0].set_title("Embedders (structure chunks)")
axes[0].tick_params(axis="x", labelsize=8)
x = np.arange(len(CHUNKS))
w = 0.38
for j, (variant, hatch) in enumerate([("plain", ""), ("header", "//")]):
    vals = [chunk_recall[n].get(variant, np.nan) for n in CHUNKS]
    axes[1].bar(x + (j - 0.5) * w, vals, w, label=f"{variant} text", hatch=hatch, color="C3" if j else "C1")
    for xi, v in zip(x, vals):
        if not np.isnan(v):
            axes[1].text(xi + (j - 0.5) * w, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
axes[1].set_xticks(x, list(CHUNKS), fontsize=8)
axes[1].set_ylim(0, 1.05)
axes[1].set_ylabel(f"recall@{K}")
axes[1].set_title("Chunkers (MiniLM)")
axes[1].legend(loc="lower right", fontsize=8)
fig.suptitle("TF-IDF beats every dense model here; MiniLM beats raw BERT pooling; "
             "the chunker matters as much as the model", fontsize=10)
fig.tight_layout()
fig.savefig(IMG / "i2_1_recall_by_embedder_chunker.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved lessons/I/img/i2_1_recall_by_embedder_chunker.png")

# %%
# Try this (not graded):
# - Change WINDOW and OVERLAP (128/25, 512/100) and watch "evidence strings inside one chunk" and recall@5 move.
# - Replace the query with "query: ..." and the chunks with "passage: ..." prefixes on a model trained with them
#   (the E5 family; VERIFY (as of 2026-12)) and see why the prefixes matter for such models.
# - Look at the 5 dev questions MiniLM misses most and decide whether chunking, the header or the model is at fault.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
