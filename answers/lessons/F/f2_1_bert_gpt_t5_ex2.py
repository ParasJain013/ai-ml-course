# %% [markdown]
# # F2.1 exercise 2 — solution: frozen features against MAX_LEN, and the first against the last tokens of a review
# Run: uv run python answers/lessons/F/f2_1_bert_gpt_t5_ex2.py   (CPU, ~6 min; uses data/imdb/ and the lab's models)

# %%
from __future__ import annotations

import gzip
import json
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from transformers import AutoModel, AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
sys.stdout.reconfigure(encoding="utf-8")
SEED = 0
torch.set_num_threads(8)
T0 = time.perf_counter()
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "f2_1"
OUT.mkdir(parents=True, exist_ok=True)
ENCODER, DECODER = "distilbert-base-uncased", "distilgpt2"
N_REVIEWS, FEAT_BATCH, CV_FOLDS = 500, 32, 5


def section(name: str) -> None:
    print(f"\n== {name} ==")


with gzip.open(ROOT / "data" / "imdb" / "imdb.json.gz", "rt", encoding="utf-8") as f:
    imdb = json.load(f)
pick = np.random.default_rng(SEED).permutation(len(imdb["train"]["text"]))[:N_REVIEWS]
texts = [imdb["train"]["text"][i].replace("<br />", " ") for i in pick]
y = np.array([imdb["train"]["label"][i] for i in pick])
folds = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)


@torch.no_grad()
def mean_features(name: str, max_len: int, side: str = "right") -> np.ndarray:
    """Mean of the last layer's hidden states over the real tokens: (n, d). side='left' keeps the LAST tokens."""
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    tok.truncation_side = side  # special tokens such as [CLS] are kept either way
    m = AutoModel.from_pretrained(name).eval()
    order = np.argsort([len(s) for s in texts])
    out = np.zeros((len(texts), m.config.hidden_size))
    for i in range(0, len(texts), FEAT_BATCH):
        idx = order[i : i + FEAT_BATCH]
        b = tok([texts[j] for j in idx], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        h = m(**b).last_hidden_state.float()
        mask = b["attention_mask"].unsqueeze(-1).float()
        out[idx] = ((h * mask).sum(1) / mask.sum(1)).numpy()
    return out


def fold_scores(X: np.ndarray) -> np.ndarray:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2_000, random_state=SEED))
    return cross_val_score(clf, X, y, cv=folds, scoring="accuracy")


tfidf = cross_val_score(make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                      LogisticRegression(C=10.0, max_iter=2_000, random_state=SEED)),
                        texts, y, cv=folds, scoring="accuracy")
n_tok = np.array([len(t) for t in AutoTokenizer.from_pretrained(DECODER)(texts)["input_ids"]])
print(f"{N_REVIEWS} reviews, positive {y.mean():.3f}; GPT-2 tokens per review: median {np.median(n_tok):.0f}; "
      f"longer than 64: {(n_tok > 64).mean():.0%}, 128: {(n_tok > 128).mean():.0%}, 256: {(n_tok > 256).mean():.0%}")
print(f"TF-IDF (whole review): {tfidf.mean():.3f} +/- {tfidf.std():.3f}")

# %%
section("(a) accuracy against MAX_LEN (first tokens), mean pooling, 5-fold CV")
res: dict[tuple[str, int, str], np.ndarray] = {}
for max_len in [64, 128, 256]:
    for name in [ENCODER, DECODER]:
        t = time.perf_counter()
        res[(name, max_len, "right")] = s = fold_scores(mean_features(name, max_len))
        print(f"MAX_LEN {max_len:3d}  {name:<24} {s.mean():.3f} +/- {s.std():.3f}")
        print(f"~ {time.perf_counter() - t:.0f} s")

# %%
section("(b) the last 128 tokens instead of the first 128")
for name in [ENCODER, DECODER]:
    res[(name, 128, "left")] = s = fold_scores(mean_features(name, 128, side="left"))
    d = s - res[(name, 128, "right")]  # same folds, so compare fold by fold
    print(f"{name:<24} last 128: {s.mean():.3f} +/- {s.std():.3f}; first 128: "
          f"{res[(name, 128, 'right')].mean():.3f}; fold-by-fold difference {d.mean():+.3f} +/- {d.std():.3f} "
          f"(folds where last > first: {(d > 0).sum()} of {CV_FOLDS})")

fig, ax = plt.subplots(figsize=(6, 3.6))
lens = [64, 128, 256]
ax.axhline(tfidf.mean(), color="gray", ls="--", label="TF-IDF, whole review")
for name, c in [(ENCODER, "#4C72B0"), (DECODER, "#DD8452")]:
    mu = [res[(name, L, "right")].mean() for L in lens]
    sd = [res[(name, L, "right")].std() for L in lens]
    ax.errorbar(lens, mu, yerr=sd, marker="o", color=c, capsize=3, label=f"{name} mean, first tokens")
    ax.plot([128], [res[(name, 128, "left")].mean()], marker="*", ms=12, color=c, ls="none",
            label=f"{name} mean, last 128")
ax.set_xscale("log", base=2)
ax.set_xticks(lens, [str(v) for v in lens])
ax.set_xlabel("MAX_LEN (tokens)")
ax.set_ylabel("5-fold accuracy")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "ex2_max_len.png", dpi=120)
print("plot: outputs/f2_1/ex2_max_len.png")
print(f"\n~ elapsed: {time.perf_counter() - T0:.1f} s")
