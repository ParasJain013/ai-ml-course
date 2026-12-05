# %% [markdown]
# # E1.2 Bag-of-words and TF-IDF with a linear classifier, the baseline every text model must beat — lab
# Lesson: lessons/E/e1_2_bow_tfidf.md
# Run: uv run python labs/E/e1_2_bow_tfidf.py   (CPU, defaults: ~1 min; needs the IMDB reviews in data/imdb/,
#      downloaded on the first run of this lab or of E1.1, ~80 MB)
# GPU: no

# %%
from __future__ import annotations

import gzip
import json
import re
import sys
import tarfile
import time
import unicodedata
import urllib.request
import warnings
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB

FloatArray = npt.NDArray[np.float64]
sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252, which cannot print emoji or accents
SEED = 0
rng = np.random.default_rng(SEED)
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
# GPU_SCALE: nothing here needs a GPU; the flag only switches to the full dataset (a few minutes on the CPU).
GPU_SCALE = False
N_REVIEWS = 25_000 if GPU_SCALE else 10_000  # sampled from the official training set, split 80/20 train/val
N_TEST = 25_000 if GPU_SCALE else 5_000  # sampled from the official test set, used once at the end

# %%
# Data: IMDB (as in E1.1), with E1.1's normalize() and word tokenizer.
section("data: IMDB, train / validation / test")
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"  # VERIFY (as of 2026-12)


def load_imdb() -> dict[str, dict[str, list]]:
    """{'train': {'text': [...], 'label': [...]}, 'test': {...}}; label 1 = positive. Cached by E1.1 or here."""
    cache = DATA / "imdb" / "imdb.json.gz"
    if cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as f:
            return json.load(f)
    tgz = DATA / "imdb" / "aclImdb_v1.tar.gz"
    tgz.parent.mkdir(parents=True, exist_ok=True)
    if not tgz.exists():
        urllib.request.urlretrieve(IMDB_URL, tgz)
    rows = {"train": [], "test": []}
    with tarfile.open(tgz, "r:gz") as tar:
        for m in tar:
            parts = m.name.split("/")
            if m.isfile() and len(parts) == 4 and parts[1] in rows and parts[2] in ("pos", "neg"):
                rows[parts[1]].append((m.name, tar.extractfile(m).read().decode("utf-8"), int(parts[2] == "pos")))
    out = {}
    for split, r in rows.items():
        r.sort()
        out[split] = {"text": [t for _, t, _ in r], "label": [y for _, _, y in r]}
    with gzip.open(cache, "wt", encoding="utf-8") as f:
        json.dump(out, f)
    return out


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("<br />", " ")
    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)
    return re.sub(r"\s+", " ", text.lower()).strip()


WORD_RE = re.compile(r"<url>|<num>|\w+(?:['’]\w+)*|[^\w\s]")


def word_tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text)


imdb = load_imdb()
pick = rng.permutation(len(imdb["train"]["text"]))[:N_REVIEWS]
texts = [imdb["train"]["text"][i] for i in pick]
y_all = np.array([imdb["train"]["label"][i] for i in pick])
n_tr = int(0.8 * N_REVIEWS)
tr_texts, va_texts, y_tr, y_va = texts[:n_tr], texts[n_tr:], y_all[:n_tr], y_all[n_tr:]
pick_te = rng.permutation(len(imdb["test"]["text"]))[:N_TEST]
te_texts = [imdb["test"]["text"][i] for i in pick_te]
y_te = np.array([imdb["test"]["label"][i] for i in pick_te])
print(f"train {len(tr_texts):,} (positive {y_tr.mean():.3f}), validation {len(va_texts):,} (positive {y_va.mean():.3f}), "
      f"test {len(te_texts):,} (positive {y_te.mean():.3f})")
# The official split puts different movies in train and test (Maas et al., 2011); our train/val split is random
# within the training set, so a movie can appear in both. VERIFY that claim before relying on it.

# %%
# Worked example by hand: counts and TF-IDF of a 3-document corpus, with scikit-learn's default (smoothed) idf.
section("worked example by hand")
toy = ["great movie", "bad movie", "great great plot"]
toy_tok = [d.split() for d in toy]
terms = sorted({t for d in toy_tok for t in d})
print(f"vocabulary (sorted): {terms}")
C = np.array([[d.count(t) for t in terms] for d in toy_tok], dtype=float)
print(f"counts (rows = documents):\n{C.astype(int).tolist()}")
n_docs = len(toy)
df = (C > 0).sum(0)
idf = np.log((1 + n_docs) / (1 + df)) + 1
print(f"document frequency {df.tolist()}; idf = ln((1 + n) / (1 + df)) + 1 = {np.round(idf, 4).tolist()}")
T = C * idf
print(f"tf x idf:\n{np.round(T, 4).tolist()}")
T = T / np.linalg.norm(T, axis=1, keepdims=True)
print(f"L2-normalized rows:\n{np.round(T, 4).tolist()}")
sk = TfidfVectorizer().fit(toy)
print(f"scikit-learn TfidfVectorizer: max |difference| = {np.abs(sk.transform(toy).toarray() - T).max():.1e}")
print(f"cosine(doc 0, doc 1) = {T[0] @ T[1]:.4f}: they share only 'movie'")

# %%
# From scratch: a vocabulary fitted on the TRAINING texts only, a sparse count matrix, then TF-IDF.
# Fitting the vocabulary or the idf on validation or test text would leak (B1.4).
section("count vectors and TF-IDF from scratch, checked against scikit-learn")


def build_vocab(token_lists: list[list[str]], min_df: int) -> dict[str, int]:
    """Terms that appear in at least min_df documents, in sorted order (as scikit-learn does)."""
    df: dict[str, int] = {}
    for toks in token_lists:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    return {t: i for i, t in enumerate(sorted(t for t, c in df.items() if c >= min_df))}


def with_bigrams(toks: list[str]) -> list[str]:
    return toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]


def count_matrix(token_lists: list[list[str]], vocab: dict[str, int]) -> sp.csr_matrix:
    """(n_docs, |V|) sparse counts; terms not in the vocabulary are dropped (no <unk> column)."""
    rows, cols = [], []
    for r, toks in enumerate(token_lists):
        for t in toks:
            j = vocab.get(t)
            if j is not None:
                rows.append(r)
                cols.append(j)
    X = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(token_lists), len(vocab)))
    X.sum_duplicates()  # repeated (row, col) entries add up to the count
    return X


def fit_idf(X_counts: sp.csr_matrix) -> FloatArray:
    n = X_counts.shape[0]
    df = np.bincount(X_counts.indices, minlength=X_counts.shape[1])  # documents containing each term
    return np.log((1 + n) / (1 + df)) + 1


def tfidf(X_counts: sp.csr_matrix, idf: FloatArray) -> sp.csr_matrix:
    X = X_counts @ sp.diags(idf)
    norms = np.sqrt(np.asarray(X.multiply(X).sum(1))).ravel()
    return sp.diags(1 / np.maximum(norms, 1e-12)) @ X  # L2-normalize each row (an empty row stays 0)


t = time.perf_counter()
tok_tr = [word_tokenize(normalize(s)) for s in tr_texts]
tok_va = [word_tokenize(normalize(s)) for s in va_texts]
tok_te = [word_tokenize(normalize(s)) for s in te_texts]
print(f"~ tokenized in {time.perf_counter() - t:.1f} s")
MIN_DF = 2
V1 = build_vocab(tok_tr, MIN_DF)
Xc_tr = count_matrix(tok_tr, V1)
idf1 = fit_idf(Xc_tr)
X1_tr = tfidf(Xc_tr, idf1)
print(f"unigrams, min_df {MIN_DF}: vocabulary {len(V1):,}; X_train {X1_tr.shape}, "
      f"{X1_tr.nnz:,} non-zeros = {X1_tr.nnz / np.prod(X1_tr.shape):.3%} of the entries")
sk_kw = dict(tokenizer=word_tokenize, preprocessor=normalize, token_pattern=None, lowercase=False, min_df=MIN_DF)
cv = CountVectorizer(**sk_kw).fit(tr_texts)
tv = TfidfVectorizer(**sk_kw).fit(tr_texts)
assert list(cv.get_feature_names_out()) == sorted(V1), "vocabularies differ"
print(f"counts: max |ours - CountVectorizer| = {abs(Xc_tr - cv.transform(tr_texts)).max():.1e}")
print(f"TF-IDF: max |ours - TfidfVectorizer| = {abs(X1_tr - tv.transform(tr_texts)).max():.1e} (target < 1e-6)")
X1_va = tfidf(count_matrix(tok_va, V1), idf1)
V2 = build_vocab([with_bigrams(x) for x in tok_tr], MIN_DF)
Xc2_tr = count_matrix([with_bigrams(x) for x in tok_tr], V2)
idf2 = fit_idf(Xc2_tr)
X2_tr = tfidf(Xc2_tr, idf2)
Xc2_va = count_matrix([with_bigrams(x) for x in tok_va], V2)
X2_va = tfidf(Xc2_va, idf2)
print(f"unigrams + bigrams, min_df {MIN_DF}: vocabulary {len(V2):,}")
oov = sum(t not in V1 for x in tok_va for t in x) / sum(len(x) for x in tok_va)
print(f"validation tokens not in the unigram vocabulary (dropped): {oov:.2%}")

# %%
# From scratch: B2.1's L2-regularized logistic regression, full-batch gradient descent with momentum on the sparse
# matrix. Objective: mean log-loss + (lam / 2) ||w||^2 (no penalty on b). With L2-normalized rows the curvature is
# at most 1/4 + lam, so a step of 1 / (1/4 + lam) is safe.
section("logistic regression from scratch versus scikit-learn")


def sigmoid(z: FloatArray) -> FloatArray:
    return 0.5 * (1 + np.tanh(0.5 * z))  # = 1 / (1 + e^-z), without overflow


def fit_logreg(X: sp.csr_matrix, y: FloatArray, lam: float, steps: int = 6000, mu: float = 0.9) -> tuple[FloatArray, float]:
    n, d = X.shape
    w, b, vw, vb = np.zeros(d), 0.0, np.zeros(d), 0.0
    lr = 1 / (0.25 + lam)
    for _ in range(steps):
        r = sigmoid(X @ w + b) - y  # (n,) residuals p - y
        gw, gb = X.T @ r / n + lam * w, r.mean()
        vw, vb = mu * vw + gw, mu * vb + gb
        w, b = w - lr * vw, b - lr * vb
    return w, b


def logloss(X: sp.csr_matrix, y: FloatArray, w: FloatArray, b: float, lam: float) -> float:
    z = X @ w + b
    return float(np.mean(np.logaddexp(0, z) - y * z) + lam / 2 * w @ w)


C_SK = 10.0  # scikit-learn's C; the same objective has lam = 1 / (C n)
lam = 1 / (C_SK * X1_tr.shape[0])
t = time.perf_counter()
w_ours, b_ours = fit_logreg(X1_tr, y_tr.astype(float), lam)
print(f"~ from scratch: {time.perf_counter() - t:.1f} s")
sk_lr = LogisticRegression(C=C_SK, max_iter=2000).fit(X1_tr, y_tr)
w_sk, b_sk = sk_lr.coef_.ravel(), sk_lr.intercept_[0]
print(f"objective: ours {logloss(X1_tr, y_tr, w_ours, b_ours, lam):.6f}, scikit-learn {logloss(X1_tr, y_tr, w_sk, b_sk, lam):.6f}")
print(f"max |w_ours - w_sklearn| = {np.abs(w_ours - w_sk).max():.4f} (largest |w| = {np.abs(w_sk).max():.2f}); "
      f"validation predictions that agree: {np.mean(((X1_va @ w_ours + b_ours) > 0) == sk_lr.predict(X1_va)):.4f}")

# %%
# The comparison. scikit-learn from here on (same objective, faster solver). C chosen on validation for each.
section("models compared on validation")
results = {}


def evaluate(name: str, model, Xtr, Xva) -> None:
    model.fit(Xtr, y_tr)
    p = model.predict(Xva)
    results[name] = (accuracy_score(y_va, p), f1_score(y_va, p), model)
    print(f"{name:42s} val accuracy {results[name][0]:.4f}  F1 {results[name][1]:.4f}")


print("majority class                             val accuracy "
      f"{max(y_va.mean(), 1 - y_va.mean()):.4f}")
for Cv in [1.0, 10.0, 100.0]:
    evaluate(f"logistic, unigram counts, C={Cv:g}", LogisticRegression(C=Cv, max_iter=3000), count_matrix(tok_tr, V1),
             count_matrix(tok_va, V1))
for Cv in [1.0, 10.0, 100.0]:
    evaluate(f"logistic, unigram TF-IDF, C={Cv:g}", LogisticRegression(C=Cv, max_iter=3000), X1_tr, X1_va)
for Cv in [1.0, 10.0, 100.0]:
    evaluate(f"logistic, uni+bigram TF-IDF, C={Cv:g}", LogisticRegression(C=Cv, max_iter=3000), X2_tr, X2_va)
evaluate("multinomial naive Bayes, uni+bigram counts", MultinomialNB(alpha=1.0), Xc2_tr, Xc2_va)
best = max(results, key=lambda k: results[k][0])
print(f"best on validation: {best}  -> accuracy {results[best][0]:.4f}, F1 {results[best][1]:.4f}  "
      "(the number every later text model must beat)")

# %%
# Reading the best bigram model: its largest weights, "not good", and three mistakes.
section("what the model learned")
bi_name = max((k for k in results if "uni+bigram TF-IDF" in k), key=lambda k: results[k][0])
bi = results[bi_name][2]
uni_name = max((k for k in results if "unigram TF-IDF" in k), key=lambda k: results[k][0])
uni = results[uni_name][2]
itos2 = np.array(sorted(V2, key=V2.get))
order = np.argsort(bi.coef_.ravel())
print(f"20 most positive ({bi_name}): {[str(t) for t in itos2[order[::-1][:20]]]}")
print(f"20 most negative: {[str(t) for t in itos2[order[:20]]]}")
wmap = dict(zip(itos2, bi.coef_.ravel()))
print("weights: " + ", ".join(f"'{t}' {wmap[t]:+.2f}" for t in ["good", "bad", "not", "not good", "not bad"] if t in wmap))
itos1 = np.array(sorted(V1, key=V1.get))
wmap1 = dict(zip(itos1, uni.coef_.ravel()))
for s in ["this movie is not good", "this movie is not bad"]:
    tk = word_tokenize(s)
    p_uni = uni.predict_proba(tfidf(count_matrix([tk], V1), idf1))[0, 1]
    p_bi = bi.predict_proba(tfidf(count_matrix([with_bigrams(tk)], V2), idf2))[0, 1]
    print(f"{s!r:28s} P(positive): unigram {p_uni:.3f}, uni+bigram {p_bi:.3f}")
p_va = bi.predict(X2_va)
wrong = np.flatnonzero(p_va != y_va)
wrong = wrong[np.argsort([len(va_texts[i]) for i in wrong])][:3]  # the three shortest mistakes, to print
for i in wrong:
    print(f"true {'pos' if y_va[i] else 'neg'}, predicted {'pos' if p_va[i] else 'neg'} "
          f"(P(pos) {bi.predict_proba(X2_va[i])[0, 1]:.2f}): {normalize(va_texts[i])[:260]!r}")

# %%
# The test set, once, for the model chosen on validation (refit on the same training data).
section("test set, used once")
if "naive Bayes" in best:
    X_te = count_matrix([with_bigrams(x) for x in tok_te], V2)
elif "uni+bigram" in best:
    X_te = tfidf(count_matrix([with_bigrams(x) for x in tok_te], V2), idf2)
elif "TF-IDF" in best:
    X_te = tfidf(count_matrix(tok_te, V1), idf1)
else:
    X_te = count_matrix(tok_te, V1)
p_te = results[best][2].predict(X_te)
acc_te = accuracy_score(y_te, p_te)
se = np.sqrt(acc_te * (1 - acc_te) / len(y_te))
print(f"{best}: test accuracy {acc_te:.4f} (95% CI {acc_te - 1.96 * se:.4f} to {acc_te + 1.96 * se:.4f}), "
      f"F1 {f1_score(y_te, p_te):.4f}")

# %%
# Key plot: validation accuracy of each model family, and the bigram model's largest weights.
section("key plot")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=80, gridspec_kw={"width_ratios": [1, 1.3]})
fams = {"unigram counts": "logistic, unigram counts", "unigram TF-IDF": "logistic, unigram TF-IDF",
        "uni+bigram TF-IDF": "logistic, uni+bigram TF-IDF", "naive Bayes uni+bi": "multinomial naive Bayes"}
accs = [max(v[0] for k, v in results.items() if k.startswith(p)) for p in fams.values()]
a1.plot(accs, list(fams), "o", color="tab:blue", ms=8)  # dots, not bars: the axis does not start at 0
for yv, a in enumerate(accs):
    a1.text(a + 0.002, yv, f"{a:.3f}", va="center", fontsize=8)
a1.grid(axis="x", alpha=0.3)
a1.set(xlim=(0.85, 0.91), ylim=(-0.5, len(fams) - 0.5), xlabel="validation accuracy (best C; 2,000 reviews, SE ~0.007)",
       title="TF-IDF + bigrams: the baseline to beat")
a1.invert_yaxis()
k = 12
top = np.concatenate([order[:k], order[::-1][:k][::-1]])
a2.barh(range(2 * k), bi.coef_.ravel()[top], color=["tab:red"] * k + ["tab:green"] * k)
a2.set_yticks(range(2 * k), itos2[top], fontsize=7)
a2.set(xlabel="weight (positive = evidence for a positive review)", title=f"largest weights, {bi_name}")
fig.tight_layout()
key_path = IMG / "e1_2_baselines_weights.png"
fig.savefig(key_path, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Fit the vectorizer on train + validation and compare the validation score. Is the leak big here? Why (or why not)?
# - Add trigrams, or raise min_df to 5. What happens to the vocabulary size and the score?
# - Set sublinear_tf=True (tf -> 1 + log tf) in TfidfVectorizer.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
