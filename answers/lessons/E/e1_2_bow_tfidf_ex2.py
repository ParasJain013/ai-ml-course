# %% [markdown]
# # E1.2 exercises 1 and 2 — solution
# Run: uv run python answers/lessons/E/e1_2_bow_tfidf_ex2.py   (CPU, ~1 min; needs data/imdb/imdb.json.gz from E1.1/E1.2)
# Ex 1 is checked numerically; ex 2 (a) negation marking, (b) learning curve: logistic regression versus naive Bayes.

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
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB

sys.stdout.reconfigure(encoding="utf-8")
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
section("exercise 1 checked")
toy = ["good film", "bad film", "not good film"]
tv = TfidfVectorizer().fit(toy)
X = tv.transform(toy).toarray()
print(f"terms {list(tv.get_feature_names_out())}; idf {np.round(tv.idf_, 4).tolist()}")
print(f"row of 'not good film': {np.round(X[2], 3).tolist()}")
S = X @ X.T
print(f"cosines: (0,1) {S[0, 1]:.4f}  (0,2) {S[0, 2]:.4f}  (1,2) {S[1, 2]:.4f}")
w = {"good": 2, "bad": -3, "not": -1, "film": 0}
for s in ["not good film", "not bad film"]:
    z = sum(w[t] for t in s.split())
    print(f"{s!r}: z = {z:+d}, P(positive) = {1 / (1 + np.exp(-z)):.3f}")

# %%
# Same data split as the lab (same seed and sampling), so the numbers are comparable with its validation table.
with gzip.open(ROOT / "data" / "imdb" / "imdb.json.gz", "rt", encoding="utf-8") as f:
    imdb = json.load(f)
rng = np.random.default_rng(0)
pick = rng.permutation(len(imdb["train"]["text"]))[:10_000]
texts = [imdb["train"]["text"][i] for i in pick]
y = np.array([imdb["train"]["label"][i] for i in pick])
tr, va, y_tr, y_va = texts[:8000], texts[8000:], y[:8000], y[8000:]
WORD_RE = re.compile(r"<url>|<num>|\w+(?:['’]\w+)*|[^\w\s]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("<br />", " ")
    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)
    return re.sub(r"\s+", " ", text.lower()).strip()


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text)


NEGATORS = {"not", "no", "never"}


def tokenize_neg(text: str) -> list[str]:
    """Prefix tokens after a negator with NOT_, until the next punctuation token."""
    out, neg = [], False
    for t in WORD_RE.findall(text):
        if re.fullmatch(r"[^\w\s]", t):  # punctuation ends the scope
            neg = False
            out.append(t)
        elif neg:
            out.append("NOT_" + t)
        else:
            out.append(t)
            if t in NEGATORS or t.endswith("n't"):
                neg = True
    return out


print("tokenize_neg('not bad at all. great') ->", tokenize_neg("not bad at all. great"))

# %%
section("2(a) negation marking, validation accuracy (C chosen on validation from 1, 10, 100)")
SE = np.sqrt(0.89 * 0.11 / len(va))
for ngram in [(1, 1), (1, 2)]:
    for name, tok in [("plain", tokenize), ("negation-marked", tokenize_neg)]:
        vec = TfidfVectorizer(tokenizer=tok, preprocessor=normalize, token_pattern=None, lowercase=False, min_df=2,
                              ngram_range=ngram).fit(tr)
        Xtr, Xva = vec.transform(tr), vec.transform(va)
        best = max(((accuracy_score(y_va, LogisticRegression(C=C, max_iter=3000).fit(Xtr, y_tr).predict(Xva)), C)
                    for C in [1.0, 10.0, 100.0]))
        m = LogisticRegression(C=best[1], max_iter=3000).fit(Xtr, y_tr)
        vocab = vec.vocabulary_
        wts = ", ".join(f"{t} {m.coef_[0, vocab[t]]:+.2f}" for t in ["NOT_good", "NOT_bad", "not good", "not bad"]
                        if t in vocab)
        probs = ", ".join(f"{s.split()[-1]!s} {m.predict_proba(vec.transform([s]))[0, 1]:.3f}"
                          for s in ["this movie is not good", "this movie is not bad"])
        print(f"ngrams {ngram} {name:16s} vocab {len(vocab):7,}  val acc {best[0]:.4f} (C={best[1]:g})")
        print(f"    weights: {wts or '-'};  P(positive) 'not good' / 'not bad': {probs}")
print(f"standard error of one accuracy here: {SE:.4f}; a difference needs to be ~2 SE (1.4 points) to be convincing")

# %%
section("2(b) learning curve: uni+bigram TF-IDF logistic (C=10) versus multinomial NB on uni+bigram counts")
sizes = [500, 1000, 2000, 4000, 8000]
rows = []
for n in sizes:
    kw = dict(tokenizer=tokenize, preprocessor=normalize, token_pattern=None, lowercase=False, min_df=2,
              ngram_range=(1, 2))
    tv = TfidfVectorizer(**kw).fit(tr[:n])
    cv = CountVectorizer(**kw).fit(tr[:n])
    a_lr = accuracy_score(y_va, LogisticRegression(C=10.0, max_iter=3000).fit(tv.transform(tr[:n]), y_tr[:n])
                          .predict(tv.transform(va)))
    a_nb = accuracy_score(y_va, MultinomialNB().fit(cv.transform(tr[:n]), y_tr[:n]).predict(cv.transform(va)))
    rows.append((n, a_lr, a_nb))
    print(f"n = {n:5,}: logistic {a_lr:.4f}   naive Bayes {a_nb:.4f}   difference (NB - LR) {a_nb - a_lr:+.4f}")

# %%
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(5, 3.4), dpi=80)
ax.plot(sizes, [r[1] for r in rows], "o-", label="logistic, TF-IDF uni+bi, C=10")
ax.plot(sizes, [r[2] for r in rows], "s-", label="multinomial NB, counts uni+bi")
ax.set(xscale="log", xlabel="training reviews", ylabel="validation accuracy (2,000 reviews)", title="Learning curve")
ax.legend()
ax.grid(alpha=0.3)
out = ROOT / "answers" / "lessons" / "E" / "e1_2_learning_curve.png"
fig.savefig(out, bbox_inches="tight")
print(f"saved {out.relative_to(ROOT).as_posix()}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
