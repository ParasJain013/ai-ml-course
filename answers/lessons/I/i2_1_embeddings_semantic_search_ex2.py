# %% [markdown]
# # I2.1 exercise 2 — chunkers compared at equal token budget (solution)
# Run after the lab (it reads data/pg_docs_18/, which the lab downloads):
#   uv run python answers/lessons/I/i2_1_embeddings_semantic_search_ex2.py   (CPU: ~5 min, 9 embedding passes)

# %%
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from sentence_transformers import SentenceTransformer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
sys.stdout.reconfigure(encoding="utf-8")
FloatArray = npt.NDArray[np.float64]
SEED = 0
torch.manual_seed(SEED)
torch.set_num_threads(min(12, os.cpu_count() or 4))
T0 = time.perf_counter()
ROOT = next(p for p in [Path(__file__).resolve(), *Path(__file__).resolve().parents] if (p / "pyproject.toml").exists())
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
BUDGETS = [500, 1000]

# %%
# Corpus and golden set, as the lab left them; the chunkers are the lab's, with the size as a parameter.
PAGES = [
    "app-pgdump", "backup-dump", "datatype-datetime", "datatype-json", "datatype-numeric", "ddl-constraints",
    "ddl-generated-columns", "ddl-partitioning", "ddl-rowsecurity", "errcodes-appendix", "explicit-locking",
    "indexes-index-only-scans", "indexes-multicolumn", "indexes-partial", "indexes-types", "mvcc-intro",
    "planner-stats", "queries-with", "role-attributes", "routine-vacuuming", "runtime-config-resource",
    "sql-createindex", "sql-delete", "sql-explain", "sql-insert", "sql-update", "sql-vacuum", "textsearch-controls",
    "textsearch-indexes", "textsearch-intro", "textsearch-tables", "transaction-iso", "tutorial-window", "wal-intro",
]


@dataclass
class Doc:
    slug: str
    title: str
    text: str


@dataclass
class Chunk:
    doc: str
    text: str
    heading_path: str


folder = ROOT / "data" / "pg_docs_18"
if not all((folder / f"{p}.md").exists() for p in PAGES):
    raise SystemExit("Run labs/I/i2_1_embeddings_semantic_search.py first: it downloads the corpus.")
DOCS = []
for slug in PAGES:
    text = (folder / f"{slug}.md").read_text(encoding="utf-8")
    DOCS.append(Doc(slug, text.lstrip().splitlines()[0].lstrip("# ").strip(), text))
GOLDEN = [json.loads(x) for x in (ROOT / "labs/I/rag/golden_pgdocs.jsonl").read_text(encoding="utf-8").splitlines()]
DEV = [g for g in GOLDEN if g["split"] == "dev" and g["evidence"]]
tok = AutoTokenizer.from_pretrained(EMBEDDER, revision=REVISION)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def n_tokens(text: str) -> int:
    return len(tok(text, add_special_tokens=False)["input_ids"])


def sections(doc: Doc) -> list[tuple[str, str, int]]:
    """(heading path, body, char offset) for each '#' section."""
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


def heading_at(secs: list[tuple[str, str, int]], char: int, title: str) -> str:
    return next((p for p, _, s in reversed(secs) if s <= char), title)


def fixed(window: int, overlap: int) -> Callable[[Doc], list[Chunk]]:
    """Fixed windows of `window` tokens including [CLS] and [SEP]."""
    def run(doc: Doc) -> list[Chunk]:
        offs = tok(doc.text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        secs, out, start = sections(doc), [], 0
        while start < len(offs):
            end = min(start + window - 2, len(offs))
            a, b = offs[start][0], offs[end - 1][1]
            out.append(Chunk(doc.slug, doc.text[a:b], heading_at(secs, a, doc.title)))
            if end == len(offs):
                break
            start += window - 2 - overlap
        return out
    return run


def pack(pieces: list[str], limit: int, joiner: str) -> list[str]:
    out, cur, cur_n = [], [], 0
    for piece in pieces:
        n = n_tokens(piece)
        if n > limit:
            if cur:
                out.append(joiner.join(cur))
                cur, cur_n = [], 0
            offs = tok(piece, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            for s in range(0, len(offs), limit):
                out.append(piece[offs[s][0]:offs[min(s + limit, len(offs)) - 1][1]])
            continue
        if cur and cur_n + n > limit:
            out.append(joiner.join(cur))
            cur, cur_n = [], 0
        cur.append(piece)
        cur_n += n
    if cur:
        out.append(joiner.join(cur))
    return out


def structure(limit: int) -> Callable[[Doc], list[Chunk]]:
    def run(doc: Doc) -> list[Chunk]:
        out = []
        for path, body, _ in sections(doc):
            for text in pack([p.strip() for p in body.split("\n\n") if p.strip()], limit, "\n\n"):
                out.append(Chunk(doc.slug, text, path))
        return out
    return run


SENT_SPLIT = re.compile(r"(?<=[.!?:])\s+(?=[A-Z0-9(\"“])|\n\n+")


def sentences(limit: int) -> Callable[[Doc], list[Chunk]]:
    def run(doc: Doc) -> list[Chunk]:
        secs = sections(doc)
        body = re.sub(r"^#+ .+$", "", doc.text, flags=re.M)
        sents = [s.strip() for s in SENT_SPLIT.split(body) if s and s.strip()]
        out, pos = [], 0
        for text in pack(sents, limit, " "):
            start = doc.text.find(text[:40], pos)
            pos = max(pos, start)
            out.append(Chunk(doc.slug, text, heading_at(secs, max(start, 0), doc.title)))
        return out
    return run


# %%
# The new metric: recall when the retrieved text is capped at a token budget instead of at k chunks.


def recall_at_budget(ranked: np.ndarray, chunks: list[Chunk], lens: list[int], items: list[dict], budget: int) -> float:
    """Walk each ranking from the top, keep chunks while the total text tokens fit the budget, score the evidence."""
    vals = []
    for row, g in zip(ranked, items):
        kept, used = [], 0
        for i in row:
            if used + lens[i] > budget:
                break
            kept.append(chunks[i])
            used += lens[i]
        vals.append(np.mean([any(c.doc == e["doc"] and norm(e["text"]) in norm(c.text) for c in kept)
                             for e in g["evidence"]]))
    return float(np.mean(vals))


def recall_at_k(ranked: np.ndarray, chunks: list[Chunk], items: list[dict], k: int) -> float:
    return float(np.mean([np.mean([any(chunks[i].doc == e["doc"] and norm(e["text"]) in norm(chunks[i].text)
                                       for i in row[:k]) for e in g["evidence"]]) for row, g in zip(ranked, items)]))


st = SentenceTransformer(EMBEDDER, revision=REVISION)
Q = st.encode([g["question"] for g in DEV], normalize_embeddings=True)
CONFIGS = {"fixed 256/50": fixed(256, 50), "fixed 128/25": fixed(128, 25), "structure 224": structure(224),
           "structure 112": structure(112), "sentences 224": sentences(224)}
print(f"{'chunker':15s} {'variant':7s} {'chunks':>6s} {'mean tok':>8s} {'R@5':>6s} " +
      " ".join(f"{'B=' + str(b):>7s}" for b in BUDGETS) + "  cut")
rows = []
for name, fn in CONFIGS.items():
    chunks = [c for d in DOCS for c in fn(d)]
    lens = [n_tokens(c.text) for c in chunks]
    for variant in ("plain", "header"):
        items = [c.text if variant == "plain" else f"{c.heading_path}\n\n{c.text}" for c in chunks]
        cut = sum(max(0, n_tokens(x) + 2 - 256) for x in items)  # tokens past the model's 256-token limit
        E = st.encode(items, batch_size=32, normalize_embeddings=True)
        ranked = np.argsort(-(Q @ E.T), axis=1, kind="stable")[:, :60]
        r5 = recall_at_k(ranked, chunks, DEV, 5)
        rb = [recall_at_budget(ranked, chunks, lens, DEV, b) for b in BUDGETS]
        rows.append((name, variant, rb))
        print(f"{name:15s} {variant:7s} {len(chunks):6d} {np.mean(lens):8.1f} {r5:6.3f} "
              + " ".join(f"{r:7.3f}" for r in rb) + f"  {cut}")
for j, b in enumerate(BUDGETS):
    best = max(rows, key=lambda r: r[2][j])
    print(f"best at a {b}-token budget: {best[0]} ({best[1]}) {best[2][j]:.3f}")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
