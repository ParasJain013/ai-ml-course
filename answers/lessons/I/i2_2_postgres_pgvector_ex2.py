# %% [markdown]
# # I2.2 exercise 2 — weighted RRF sweep and a halfvec HNSW index (solution)
# Run after the lab (it reads the rag.chunks table the lab fills):
#   uv run python answers/lessons/I/i2_2_postgres_pgvector_ex2.py   (CPU: ~1 min)

# %%
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import psycopg
import torch
from pgvector.psycopg import register_vector

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from sentence_transformers import SentenceTransformer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
sys.stdout.reconfigure(encoding="utf-8")
SEED = 0
torch.manual_seed(SEED)
T0 = time.perf_counter()
ROOT = next(p for p in [Path(__file__).resolve(), *Path(__file__).resolve().parents] if (p / "pyproject.toml").exists())
DSN = os.environ.get("PG_ADMIN_DSN", "postgresql://postgres:course@127.0.0.1:5433/postgres")
EMBEDDER, REVISION = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
K = 5

conn = psycopg.connect(DSN, autocommit=True)
register_vector(conn)
if not conn.execute("SELECT to_regclass('rag.chunks')").fetchone()[0]:
    raise SystemExit("Run labs/I/i2_2_postgres_pgvector.py first: it creates and fills rag.chunks.")
GOLDEN = [json.loads(x) for x in (ROOT / "labs/I/rag/golden_pgdocs.jsonl").read_text(encoding="utf-8").splitlines()]
DEV = [g for g in GOLDEN if g["split"] == "dev" and g["evidence"]]
st = SentenceTransformer(EMBEDDER, revision=REVISION)
Q = st.encode([g["question"] for g in DEV], normalize_embeddings=True)
ROWS = {i: (slug, text) for i, slug, text in conn.execute(
    "SELECT c.id, d.slug, c.text FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id")}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def recall(ranked: list[list[int]], items: list[dict], k: int = K) -> float:
    """Share of evidence strings found in the top-k chunk ids, averaged over questions."""
    return float(np.mean([np.mean([any(ROWS[i][0] == e["doc"] and norm(e["text"]) in norm(ROWS[i][1])
                                       for i in ids[:k]) for e in g["evidence"]]) for ids, g in zip(ranked, items)]))


# %%
# (a) Weighted RRF: score = w_vec / (k + rank_vec) + w_fts / (k + rank_fts), swept over k and the full-text weight.
OR_QUERY = "to_tsquery('simple', replace(plainto_tsquery('english', %s)::text, ' & ', ' | '))"
vec = [[r[0] for r in conn.execute("SELECT id FROM rag.chunks ORDER BY embedding <=> %s, id LIMIT 30", (q,))]
       for q in Q]
fts = [[r[0] for r in conn.execute(f"SELECT id FROM rag.chunks, {OR_QUERY} q WHERE tsv @@ q "
                                   "ORDER BY ts_rank(tsv, q) DESC, id LIMIT 30", (g["question"],))] for g in DEV]


def wrrf(lists: list[list[int]], weights: list[float], k: float) -> list[int]:
    score: dict[int, float] = {}
    for lst, w in zip(lists, weights):
        for rank, i in enumerate(lst, 1):
            score[i] = score.get(i, 0.0) + w / (k + rank)
    return sorted(score, key=lambda i: (-score[i], i))


ident = [i for i, g in enumerate(DEV) if g["type"] == "identifier"]
print(f"vector only R@{K} {recall(vec, DEV):.3f}; full-text only {recall(fts, DEV):.3f}")
print(f"{'k_rrf':>5s} {'w_fts':>5s} {'R@5 all':>8s} {'R@5 ident':>9s}")
for k in (1, 10, 60, 200):
    for w in (0.5, 1.0, 2.0):
        fused = [wrrf([v, f], [1.0, w], k) for v, f in zip(vec, fts)]
        print(f"{k:5d} {w:5.1f} {recall(fused, DEV):8.3f} "
              f"{recall([fused[i] for i in ident], [DEV[i] for i in ident]):9.3f}")

# %%
# (b) The same embeddings stored as halfvec (16-bit floats), with its own HNSW index, against the vector index.
conn.execute("DROP TABLE IF EXISTS rag.chunks_half")
conn.execute("CREATE TABLE rag.chunks_half AS SELECT id, embedding, embedding::halfvec(384) AS emb_half "
             "FROM rag.chunks")
conn.execute("SET maintenance_work_mem = '48MB'")
conn.execute("CREATE INDEX half_full ON rag.chunks_half USING hnsw (embedding vector_cosine_ops)")
conn.execute("CREATE INDEX half_half ON rag.chunks_half USING hnsw (emb_half halfvec_cosine_ops)")
conn.execute("ANALYZE rag.chunks_half")
size = {n: conn.execute("SELECT pg_relation_size(%s)", (f"rag.{n}",)).fetchone()[0] for n in ("half_full", "half_half")}
conn.execute("SET hnsw.ef_search = 40")
conn.execute("SET enable_seqscan = off")  # 622 rows: without this the planner prefers a scan
exact = [[r[0] for r in conn.execute("SELECT id FROM rag.chunks ORDER BY embedding <=> %s, id LIMIT 10", (q,))]
         for q in Q]
full = [[r[0] for r in conn.execute("SELECT id FROM rag.chunks_half ORDER BY embedding <=> %s LIMIT 10", (q,))]
        for q in Q]
half = [[r[0] for r in conn.execute("SELECT id FROM rag.chunks_half ORDER BY emb_half <=> %s::halfvec(384) LIMIT 10",
                                    (q,))] for q in Q]
plan = [r[0] for r in conn.execute("EXPLAIN SELECT id FROM rag.chunks_half ORDER BY emb_half <=> %s::halfvec(384) "
                                   "LIMIT 10", (Q[0],))]
conn.execute("RESET enable_seqscan")
r_full = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(full, exact)])
r_half = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(half, exact)])
print("halfvec query plan: " + " / ".join(p.strip().split("  (cost")[0] for p in plan if "(cost" in p))
print(f"HNSW on vector(384):  size {size['half_full'] / 1024:.0f} kB, recall@10 vs exact {r_full:.3f}")
print(f"HNSW on halfvec(384): size {size['half_half'] / 1024:.0f} kB, recall@10 vs exact {r_half:.3f}")
print(f"recall@{K} of the halfvec index on the golden set: {recall(half, DEV):.3f} "
      f"(exact float32: {recall(exact, DEV):.3f})")
conn.execute("DROP TABLE rag.chunks_half")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
