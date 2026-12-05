# %% [markdown]
# # E1.3 exercises 1 and 2 — solution
# Run: uv run python answers/lessons/E/e1_3_word2vec_ex2.py   (CPU, ~2-3 min; needs data/text8/text8 from the E1.3 lab
#      and data/imdb/imdb.json.gz from E1.1/E1.2)
# Ex 1 checked numerically; ex 2 (a) gensim ablation of the noise exponent and subsampling, (b) averaged word vectors
# as features for IMDB sentiment, against the E1.2 TF-IDF baseline.

# %%
from __future__ import annotations

import gzip
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec
from gensim.test.utils import datapath
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

sys.stdout.reconfigure(encoding="utf-8")
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())


def section(name: str) -> None:
    print(f"\n== {name} ==")


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# %%
section("exercise 1 checked")
u, vo, vn = np.array([1.0, 0.0]), np.array([0.5, 0.5]), np.array([[1.0, 1.0], [-1.0, 0.0]])


def loss_grads(u, vo, vn):
    so, sn = sigmoid(u @ vo), sigmoid(vn @ u)
    return -np.log(so) - np.log(1 - sn).sum(), (so - 1) * vo + sn @ vn, (so - 1) * u, sn[:, None] * u, so, sn


L, gu, go, gn, so, sn = loss_grads(u, vo, vn)
print(f"s_o {so:.4f}, s_1 {sn[0]:.4f}, s_2 {sn[1]:.4f}; loss {L:.4f}")
print(f"dL/du {np.round(gu, 4).tolist()}, dL/dv_o {np.round(go, 4).tolist()}, dL/dv_1 {np.round(gn[0], 4).tolist()}, "
      f"dL/dv_2 {np.round(gn[1], 4).tolist()}")
u2 = u - 0.5 * gu
L2 = loss_grads(u2, vo, vn)[0]
print(f"after one step (lr 0.5): u {np.round(u2, 4).tolist()}; u.v_o {u @ vo:.4f} -> {u2 @ vo:.4f}; "
      f"u.v_1 {u @ vn[0]:.4f} -> {u2 @ vn[0]:.4f}; u.v_2 {u @ vn[1]:.4f} -> {u2 @ vn[1]:.4f}; loss {L:.4f} -> {L2:.4f}")
K = 5
U, Z = np.random.default_rng(0).normal(size=(4, 3)), np.zeros(3)
print(f"W_out = 0: loss {loss_grads(U[0], Z, np.zeros((K, 3)))[0]:.4f} = (1 + K) ln 2 = {(1 + K) * np.log(2):.4f}; "
      f"dL/du = {loss_grads(U[0], Z, np.zeros((K, 3)))[1].tolist()}")

# %%
section("2(a) ablation with gensim on 5 MB of text8 (dim 100, window 5, K 5, 3 epochs, 1 thread)")
with open(ROOT / "data" / "text8" / "text8", encoding="ascii") as f:
    words = f.read(5_000_000).split()[:-1]
sents = [words[i : i + 10_000] for i in range(0, len(words), 10_000)]
qs_raw = [ln.lower().split() for ln in open(datapath("questions-words.txt"), encoding="utf-8") if not ln.startswith(":")]


def analogy_acc(kv) -> tuple[float, int]:
    """Top-1 accuracy, excluding the three question words, on questions whose 4 words are all in the vocabulary."""
    idx = kv.key_to_index
    qs = np.array([[idx[w] for w in q] for q in qs_raw if all(w in idx for w in q)])
    E = kv.vectors / np.linalg.norm(kv.vectors, axis=1, keepdims=True)
    A, B, C, D = qs.T
    Q = E[B] - E[A] + E[C]
    S = (Q / np.linalg.norm(Q, axis=1, keepdims=True)) @ E.T
    r = np.arange(len(qs))
    S[r, A] = S[r, B] = S[r, C] = -np.inf
    return float(np.mean(S.argmax(1) == D)), len(qs)


for exp_, sample in [(0.0, 1e-3), (0.75, 1e-3), (1.0, 1e-3), (0.75, 0.0)]:
    t = time.perf_counter()
    m = Word2Vec(sentences=sents, vector_size=100, window=5, sg=1, negative=5, ns_exponent=exp_, sample=sample,
                 min_count=5, epochs=3, workers=1, seed=0)
    secs = time.perf_counter() - t
    acc, n = analogy_acc(m.wv)
    print(f"ns_exponent {exp_:4.2f}, sample {sample:g}: analogy {acc:.3f} ({n:,} questions)  ~{secs:.0f} s")
    print(f"    three -> {[w for w, _ in m.wv.most_similar('three', topn=5)]}")
    print(f"    france -> {[w for w, _ in m.wv.most_similar('france', topn=5)]}")

# %%
section("2(b) averaged word2vec vectors as IMDB features (same 8,000 / 2,000 split as E1.2)")
with gzip.open(ROOT / "data" / "imdb" / "imdb.json.gz", "rt", encoding="utf-8") as f:
    imdb = json.load(f)
rng = np.random.default_rng(0)
pick = rng.permutation(len(imdb["train"]["text"]))[:10_000]
texts = [imdb["train"]["text"][i] for i in pick]
y = np.array([imdb["train"]["label"][i] for i in pick])
WORD_RE = re.compile(r"<url>|<num>|\w+(?:['’]\w+)*|[^\w\s]")


def tok(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).replace("<br />", " ")
    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)
    return WORD_RE.findall(re.sub(r"\s+", " ", text.lower()).strip())


toks = [tok(s) for s in texts]
tr, va, y_tr, y_va = toks[:8000], toks[8000:], y[:8000], y[8000:]
t = time.perf_counter()
w2v = Word2Vec(sentences=tr, vector_size=100, window=5, sg=1, negative=5, sample=1e-3, min_count=5, epochs=5,
               workers=1, seed=0)  # trained on the TRAINING reviews only
print(f"~ word2vec on 8,000 reviews: {time.perf_counter() - t:.0f} s")
print(f"vocabulary {len(w2v.wv):,}; neighbours of 'good': {[w for w, _ in w2v.wv.most_similar('good', topn=6)]}")
print(f"neighbours of 'awful': {[w for w, _ in w2v.wv.most_similar('awful', topn=6)]}")


def doc_vec(t: list[str]) -> np.ndarray:
    v = [w2v.wv[w] for w in t if w in w2v.wv.key_to_index]
    return np.mean(v, axis=0) if v else np.zeros(100)


X_tr, X_va = np.array([doc_vec(t) for t in tr]), np.array([doc_vec(t) for t in va])
best = max((accuracy_score(y_va, LogisticRegression(C=C, max_iter=5000).fit(X_tr, y_tr).predict(X_va)), C)
           for C in [0.1, 1.0, 10.0, 100.0])
print(f"averaged word2vec + logistic regression: val accuracy {best[0]:.4f} (C={best[1]:g}); "
      f"E1.2 TF-IDF uni+bigram baseline 0.8965")
print(f"similarity of the averaged vectors of a random positive and a random negative review: "
      f"{np.mean([np.dot(X_tr[i], X_tr[j]) / np.linalg.norm(X_tr[i]) / np.linalg.norm(X_tr[j]) for i, j in zip(np.flatnonzero(y_tr == 1)[:200], np.flatnonzero(y_tr == 0)[:200])]):.3f} (mean of 200 pairs)")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
