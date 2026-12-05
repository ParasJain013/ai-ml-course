# %% [markdown]
# # E1.3 word2vec (skip-gram with negative sampling) from scratch, and embedding geometry — lab
# Lesson: lessons/E/e1_3_word2vec.md
# Run: uv run python labs/E/e1_3_word2vec.py   (CPU, defaults: ~3 min; the first run downloads text8, ~31 MB,
#      into data/text8/)
# GPU: no for the defaults (GPU_SCALE: full text8, 5 epochs, with the PyTorch model)

# %%
from __future__ import annotations

import sys
import time
import urllib.request
import warnings
import zipfile
from collections import Counter
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from gensim.models import Word2Vec
from gensim.test.utils import datapath
from torch import nn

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
IMG = ROOT / "lessons" / "E" / "img"
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (T4); there, train the PyTorch model (the NumPy loop is
# CPU-only and too slow for 100 MB). Defaults fit the laptop CPU in < 5 min.
GPU_SCALE = False
CORPUS_CHARS = None if GPU_SCALE else 5_000_000  # text8 is 100 MB of characters; None = all of it
EPOCHS = 5 if GPU_SCALE else 3
DIM = 100  # embedding size d
WINDOW = 5  # maximum context distance; the actual window is drawn from 1..WINDOW for each centre word
NEG = 5  # negatives per positive pair
MIN_COUNT = 5
MAX_VOCAB = 20_000
SUBSAMPLE_T = 1e-3
LR0 = 0.025  # linearly decayed to ~0, as in the original word2vec
BATCH = 1024
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand: one (centre, context, negative) triple in 2-D, subsampling, and the 3/4-power unigram.
section("worked example by hand")


def sigmoid(z: FloatArray) -> FloatArray:
    return 0.5 * (1 + np.tanh(0.5 * z))


def sgns_loss_grads(u: FloatArray, v_o: FloatArray, v_neg: FloatArray) -> tuple[float, FloatArray, FloatArray, FloatArray]:
    """One centre vector u (d,), its true context v_o (d,), negatives v_neg (K, d).
    L = -log s(u.v_o) - sum_k log s(-u.v_k). Returns L, dL/du, dL/dv_o, dL/dv_neg."""
    s_o, s_n = sigmoid(u @ v_o), sigmoid(v_neg @ u)
    loss = -np.log(s_o) - np.sum(np.log(1 - s_n))
    return float(loss), (s_o - 1) * v_o + s_n @ v_neg, (s_o - 1) * u, s_n[:, None] * u[None, :]


u = np.array([0.5, 1.0])
v_o = np.array([1.0, 0.5])
v_n = np.array([[-0.5, 1.0]])
L, gu, go, gn = sgns_loss_grads(u, v_o, v_n)
print(f"u.v_o = {u @ v_o:.4f}, sigma = {sigmoid(u @ v_o):.4f}; u.v_n = {(v_n @ u)[0]:.4f}, sigma = {sigmoid(v_n @ u)[0]:.4f}")
print(f"loss = -ln {sigmoid(u @ v_o):.4f} - ln (1 - {sigmoid(v_n @ u)[0]:.4f}) = {L:.4f}")
print(f"dL/du = {np.round(gu, 4).tolist()}, dL/dv_o = {np.round(go, 4).tolist()}, dL/dv_neg = {np.round(gn[0], 4).tolist()}")
print(f"subsampling, t = {SUBSAMPLE_T:g}: keep probability sqrt(t / f) for f = 0.04 is {np.sqrt(SUBSAMPLE_T / 0.04):.3f}; "
      f"for f = 0.001 it is {min(1, np.sqrt(SUBSAMPLE_T / 1e-3)):.3f}")
c3 = np.array([100.0, 10.0, 1.0])
print(f"counts {c3.astype(int).tolist()}: unigram {np.round(c3 / c3.sum(), 3).tolist()}, "
      f"^(3/4) {np.round(c3**0.75 / (c3**0.75).sum(), 3).tolist()}")

# %%
# Gradient check (A4.1): central finite differences on every coordinate of u, v_o and v_neg, random d = 5, K = 3.
section("gradient check against finite differences")
u5, vo5, vn5 = rng.normal(size=5), rng.normal(size=5), rng.normal(size=(3, 5))
_, gu5, go5, gn5 = sgns_loss_grads(u5, vo5, vn5)
h = 1e-6


def numeric(f, x: FloatArray) -> FloatArray:
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        g[i] = (f(xp) - f(xm)) / (2 * h)
    return g


for name, ana, num in [("dL/du", gu5, numeric(lambda x: sgns_loss_grads(x, vo5, vn5)[0], u5)),
                       ("dL/dv_o", go5, numeric(lambda x: sgns_loss_grads(u5, x, vn5)[0], vo5)),
                       ("dL/dv_neg", gn5, numeric(lambda x: sgns_loss_grads(u5, vo5, x)[0], vn5))]:
    rel = np.abs(ana - num).max() / max(np.abs(ana).max(), np.abs(num).max())
    print(f"{name:10s} max relative error {rel:.1e}")

# %%
# Data: text8, cleaned English Wikipedia: lowercase a-z and single spaces, no punctuation, about 17 million words.
section("data: text8")
T8 = DATA / "text8"
if not (T8 / "text8").exists():
    T8.mkdir(parents=True, exist_ok=True)
    if not (T8 / "text8.zip").exists():
        urllib.request.urlretrieve("http://mattmahoney.net/dc/text8.zip", T8 / "text8.zip")  # VERIFY (as of 2026-12)
    with zipfile.ZipFile(T8 / "text8.zip") as z:
        z.extractall(T8)
with open(T8 / "text8", encoding="ascii") as f:
    text = f.read(CORPUS_CHARS) if CORPUS_CHARS else f.read()
words = text.split()
if CORPUS_CHARS:
    words = words[:-1]  # the slice may cut the last word in half
counts = Counter(words)
vocab_words = [w for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if c >= MIN_COUNT][:MAX_VOCAB]
stoi = {w: i for i, w in enumerate(vocab_words)}
V = len(vocab_words)
corpus = np.array([stoi[w] for w in words if w in stoi], dtype=np.int64)  # out-of-vocabulary words are dropped
freq = np.array([counts[w] for w in vocab_words], dtype=float)
print(f"{len(text) / 1e6:.0f} MB of text, {len(words):,} words, {len(counts):,} distinct; vocabulary (count >= {MIN_COUNT}, "
      f"at most {MAX_VOCAB:,}): {V:,} words covering {len(corpus) / len(words):.1%} of the corpus")
print(f"most frequent: {vocab_words[:12]}")

# %%
# From scratch in NumPy. (1) Subsample frequent words. (2) Skip-gram pairs with a random window. (3) Negatives
# from the unigram distribution to the 3/4. (4) Mini-batch SGD on W_in and W_out with the gradients above.
section("skip-gram with negative sampling, from scratch in NumPy")
f_rel = freq / freq.sum()
p_keep = np.minimum(1.0, np.sqrt(SUBSAMPLE_T / f_rel))
noise = freq**0.75 / (freq**0.75).sum()
noise_cdf = np.cumsum(noise)
print(f"keep probability: '{vocab_words[0]}' {p_keep[0]:.3f}, '{vocab_words[100]}' {p_keep[100]:.3f}, "
      f"'{vocab_words[2000]}' {p_keep[2000]:.3f}")
print(f"noise distribution P(w) ~ count^0.75: '{vocab_words[0]}' {noise[0]:.4f} (unigram {f_rel[0]:.4f}), "
      f"'{vocab_words[2000]}' {noise[2000]:.6f} (unigram {f_rel[2000]:.6f})")


def make_pairs(corpus: IntArray, gen: np.random.Generator) -> tuple[IntArray, IntArray]:
    """Subsample, then every (centre, context) pair within a random window b in 1..WINDOW of each centre."""
    kept = corpus[gen.uniform(size=len(corpus)) < p_keep[corpus]]
    b = gen.integers(1, WINDOW + 1, size=len(kept))  # the window size of each centre word
    centres, contexts = [], []
    for off in range(1, WINDOW + 1):
        ok = np.flatnonzero(b >= off)  # centres whose window reaches this offset
        for sign in (1, -1):
            j = ok + sign * off
            valid = (j >= 0) & (j < len(kept))
            centres.append(kept[ok[valid]])
            contexts.append(kept[j[valid]])
    c, o = np.concatenate(centres), np.concatenate(contexts)
    perm = gen.permutation(len(c))
    return c[perm], o[perm]


def train_numpy(epochs: int, gen: np.random.Generator) -> tuple[FloatArray, FloatArray, list[float]]:
    W_in = (gen.uniform(size=(V, DIM)) - 0.5) / DIM  # centre-word vectors: small random
    W_out = np.zeros((V, DIM))  # context-word vectors: zero, as in the original code
    pairs = [make_pairs(corpus, gen) for _ in range(epochs)]
    total, step, curve, running = sum(len(c) for c, _ in pairs), 0, [], []
    for c_all, o_all in pairs:
        for s in range(0, len(c_all), BATCH):
            c, o = c_all[s : s + BATCH], o_all[s : s + BATCH]
            n = np.searchsorted(noise_cdf, gen.uniform(size=(len(c), NEG)))  # (B, K) negatives
            lr = LR0 * max(1e-4, 1 - step / total)
            u, vo, vn = W_in[c], W_out[o], W_out[n]  # (B, d), (B, d), (B, K, d)
            s_o = sigmoid(np.einsum("bd,bd->b", u, vo))
            s_n = sigmoid(np.einsum("bkd,bd->bk", vn, u))
            running.append(float(np.mean(-np.log(s_o + 1e-10) - np.log(1 - s_n + 1e-10).sum(1))))
            g_u = (s_o - 1)[:, None] * vo + np.einsum("bk,bkd->bd", s_n, vn)
            g_o = (s_o - 1)[:, None] * u
            g_n = s_n[:, :, None] * u[:, None, :]
            np.add.at(W_in, c, -lr * g_u)  # add.at: a word that appears twice in the batch gets both updates
            np.add.at(W_out, o, -lr * g_o)
            np.add.at(W_out, n.ravel(), -lr * g_n.reshape(-1, DIM))
            step += len(c)
            if len(running) == 200:
                curve.append(float(np.mean(running)))
                running = []
    return W_in, W_out, curve


t = time.perf_counter()
W_in, W_out, curve = train_numpy(EPOCHS, np.random.default_rng(SEED))
print(f"~ NumPy training: {time.perf_counter() - t:.0f} s")
print(f"loss per pair, averaged over blocks of 200 batches: first {curve[0]:.3f}, then "
      + " ".join(f"{v:.3f}" for v in curve[1 :: max(1, len(curve) // 6)]) + f", last {curve[-1]:.3f}")
print(f"(a model that knows nothing, u = 0, scores (1 + {NEG}) ln 2 = {(1 + NEG) * np.log(2):.3f})")

# %%
# The same model in PyTorch: two nn.Embedding tables. Check the loss and the gradients agree with NumPy on one
# batch, from the same weights.
section("the same model in PyTorch, checked on one batch")


class SGNS(nn.Module):
    def __init__(self, V: int, d: int):
        super().__init__()
        self.inp = nn.Embedding(V, d)  # W_in
        self.out = nn.Embedding(V, d)  # W_out

    def forward(self, c: torch.Tensor, o: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        u, vo, vn = self.inp(c), self.out(o), self.out(n)  # (B, d), (B, d), (B, K, d)
        pos = F.logsigmoid((u * vo).sum(-1))  # log s(u.v_o)
        neg = F.logsigmoid(-(vn @ u.unsqueeze(-1)).squeeze(-1)).sum(-1)  # sum_k log s(-u.v_k)
        return -(pos + neg).mean()


model = SGNS(V, DIM).double()
with torch.no_grad():
    model.inp.weight.copy_(torch.from_numpy(W_in))
    model.out.weight.copy_(torch.from_numpy(W_out))
gen = np.random.default_rng(1)
cb, ob = make_pairs(corpus[:20_000], gen)
cb, ob = cb[:BATCH], ob[:BATCH]
nb = np.searchsorted(noise_cdf, gen.uniform(size=(len(cb), NEG)))
loss_t = model(torch.from_numpy(cb), torch.from_numpy(ob), torch.from_numpy(nb))
loss_t.backward()
u, vo, vn = W_in[cb], W_out[ob], W_out[nb]
s_o, s_n = sigmoid(np.einsum("bd,bd->b", u, vo)), sigmoid(np.einsum("bkd,bd->bk", vn, u))
loss_np = np.mean(-np.log(s_o) - np.log(1 - s_n).sum(1))
G_in = np.zeros_like(W_in)
np.add.at(G_in, cb, ((s_o - 1)[:, None] * vo + np.einsum("bk,bkd->bd", s_n, vn)) / len(cb))
print(f"loss: NumPy {loss_np:.10f}, PyTorch {loss_t.item():.10f}")
print(f"gradient of W_in: max |NumPy - autograd| = {np.abs(G_in - model.inp.weight.grad.numpy()).max():.1e}")

# %%
# Embedding geometry: cosine nearest neighbours and analogies, on W_in (the usual choice).
section("nearest neighbours and analogies (NumPy model)")


def unit(M: FloatArray) -> FloatArray:
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


E = unit(W_in)


def neighbours(E: FloatArray, word: str, k: int = 6) -> list[str]:
    sims = E @ E[stoi[word]]
    return [vocab_words[i] for i in np.argsort(-sims)[1 : k + 1]]


def analogy(E: FloatArray, a: str, b: str, c: str, k: int = 3) -> list[str]:
    """a is to b as c is to ? : nearest to b - a + c by cosine, excluding a, b and c themselves."""
    q = E[stoi[b]] - E[stoi[a]] + E[stoi[c]]
    sims = E @ (q / np.linalg.norm(q))
    for w in (a, b, c):
        sims[stoi[w]] = -np.inf
    return [vocab_words[i] for i in np.argsort(-sims)[:k]]


PROBES = ["france", "king", "computer", "three", "good", "war"]
for w in PROBES:
    print(f"{w:10s} -> {neighbours(E, w)}")
for a, b, c in [("man", "king", "woman"), ("france", "paris", "germany"), ("big", "bigger", "small")]:
    print(f"{a} : {b} :: {c} : ? -> {analogy(E, a, b, c)}")


def analogy_accuracy(E: FloatArray, max_q: int | None = None) -> tuple[float, int]:
    """Accuracy on gensim's copy of the Mikolov et al. analogy questions whose 4 words are all in the vocabulary."""
    qs = []
    for line in open(datapath("questions-words.txt"), encoding="utf-8"):
        if line.startswith(":"):
            continue
        q = line.lower().split()
        if all(w in stoi for w in q):
            qs.append([stoi[w] for w in q])
    qs = np.array(qs)[:max_q]
    A, B, C, D = qs.T
    Q = unit(E[B] - E[A] + E[C])
    S = Q @ E.T
    S[np.arange(len(qs)), A] = S[np.arange(len(qs)), B] = S[np.arange(len(qs)), C] = -np.inf
    return float(np.mean(S.argmax(1) == D)), len(qs)


acc_np, n_q = analogy_accuracy(E)
print(f"analogy accuracy (top-1, {n_q:,} questions with all words in the vocabulary): {acc_np:.3f}")

# %%
# gensim's Word2Vec with the same settings, on the same words.
section("gensim Word2Vec, same settings")
t = time.perf_counter()
gm = Word2Vec(sentences=[words[i : i + 10_000] for i in range(0, len(words), 10_000)], vector_size=DIM, window=WINDOW,
              sg=1, negative=NEG, ns_exponent=0.75, sample=SUBSAMPLE_T, min_count=MIN_COUNT, max_final_vocab=MAX_VOCAB,
              alpha=LR0, epochs=EPOCHS, workers=1, seed=SEED)
print(f"~ gensim training: {time.perf_counter() - t:.0f} s")
Eg = np.zeros((V, DIM))
for w, i in stoi.items():
    Eg[i] = gm.wv[w] if w in gm.wv.key_to_index else 0.0
Eg = unit(Eg)
for w in PROBES:
    print(f"{w:10s} -> {neighbours(Eg, w)}")
acc_g, _ = analogy_accuracy(Eg)
print(f"analogy accuracy, gensim: {acc_g:.3f} (ours {acc_np:.3f})")
overlap = np.mean([len(set(neighbours(E, w, 10)) & set(neighbours(Eg, w, 10))) / 10 for w in vocab_words[100:600]])
print(f"overlap of the 10 nearest neighbours, ours vs gensim, words ranked 100-600: {overlap:.3f}")
print("gensim is single-threaded here (workers=1) for reproducibility; a C loop over pairs, not NumPy batches.")

# %%
# Key plot: the training loss, and a 2-D PCA of a few word groups (PCA as in B5.4: SVD of the centred vectors).
section("key plot")
groups = {"countries": ["france", "germany", "italy", "spain", "china", "japan", "russia"],
          "capitals": ["paris", "berlin", "rome", "madrid", "beijing", "tokyo", "moscow"],
          "numbers": ["one", "two", "three", "four", "five", "six", "seven"],
          "verbs (past)": ["went", "said", "took", "made", "wrote", "gave", "became"]}
ws = [w for g in groups.values() for w in g if w in stoi]
X = E[[stoi[w] for w in ws]]
Xc = X - X.mean(0)
_, S, Vt = np.linalg.svd(Xc, full_matrices=False)
P = Xc @ Vt[:2].T
print(f"PCA of {len(ws)} words: the first 2 components explain {(S[:2] ** 2).sum() / (S**2).sum():.1%} of the variance")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=80, gridspec_kw={"width_ratios": [1, 1.4]})
a1.plot(np.arange(1, len(curve) + 1) * 200, curve)
a1.axhline((1 + NEG) * np.log(2), ls=":", c="gray")
a1.text(len(curve) * 100, (1 + NEG) * np.log(2) * 0.97, "u = 0: (1 + K) ln 2", va="top", fontsize=8)
a1.set(xlabel="batch", ylabel="loss per (centre, context) pair", title="SGNS training loss (NumPy)")
i0 = 0
for (g, members), col in zip(groups.items(), ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
    m = [w for w in members if w in stoi]
    a2.scatter(P[i0 : i0 + len(m), 0], P[i0 : i0 + len(m), 1], c=col, label=g, s=20)
    for j, w in enumerate(m):
        a2.annotate(w, P[i0 + j], fontsize=7, xytext=(2, 2), textcoords="offset points")
    i0 += len(m)
a2.legend(fontsize=8)
a2.set(xlabel="PC 1", ylabel="PC 2", title=f"word vectors, 2-D PCA ({len(text) / 1e6:.0f} MB, {EPOCHS} epochs)")
fig.tight_layout()
key_path = IMG / "e1_3_loss_pca.png"
fig.savefig(key_path, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Use W_in + W_out instead of W_in for the neighbours. Better or worse?
# - Turn subsampling off (SUBSAMPLE_T = 1). What happens to the training time and to the neighbours of "three"?
# - Sample negatives from the plain unigram distribution (power 1) or uniformly (power 0).

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
