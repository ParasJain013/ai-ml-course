# %% [markdown]
# # E1.1 exercise 2 — solution
# Run: uv run python answers/lessons/E/e1_1_text_preprocessing_ex2.py   (CPU, ~1 min; needs data/imdb/imdb.json.gz,
#      written by the E1.1 lab)
# (a) The effect of each normalization choice on vocabulary size and test OOV. (b) Padding with and without bucketing.

# %%
from __future__ import annotations

import gzip
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
with gzip.open(ROOT / "data" / "imdb" / "imdb.json.gz", "rt", encoding="utf-8") as f:
    imdb = json.load(f)
train, test = imdb["train"]["text"], imdb["test"]["text"]
WORD_RE = re.compile(r"<url>|<num>|\w+(?:['’]\w+)*|[^\w\s]")


def normalize(text: str, nfkc: bool = True, lower: bool = True, numbers: bool = False) -> str:
    if nfkc:
        text = unicodedata.normalize("NFKC", text)
    text = text.replace("<br />", " ")
    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)
    if numbers:
        text = re.sub(r"\d+(?:[.,]\d+)*", " <num> ", text)
    if lower:
        text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
section("2(a) one normalization change at a time (vocabulary from train, OOV on test)")
settings = {"lab default (NFKC, lower, numbers kept)": {},
            "no lowercasing": {"lower": False},
            "numbers -> <num>": {"numbers": True},
            "no NFKC": {"nfkc": False}}
toks = {}
for name, kw in settings.items():
    tr = [WORD_RE.findall(normalize(s, **kw)) for s in train]
    te = [WORD_RE.findall(normalize(s, **kw)) for s in test]
    c = Counter(t for x in tr for t in x)
    vocab = {t for t, n in c.items() if n >= 5}
    n_te = sum(len(x) for x in te)
    oov = sum(t not in vocab for x in te for t in x) / n_te
    toks[name] = c
    print(f"{name:40s} distinct {len(c):7,}  vocab(min_freq 5) {len(vocab) + 2:7,}  test OOV {oov:.2%}")
base = toks["lab default (NFKC, lower, numbers kept)"]
cased = toks["no lowercasing"]
pairs = sorted(((w, cased[w], cased[w.capitalize()]) for w in ["the", "us", "great", "bad", "it"] if w.capitalize() in cased),
               key=lambda x: -x[1])
print("lowercasing merges, e.g.: " + "; ".join(f"'{w}' {a:,} + '{w.capitalize()}' {b:,}" for w, a, b in pairs))
print(f"'US' (capitals) appears {cased['US']:,} times and 'us' {cased['us']:,}: lowercasing merges the country into the pronoun")
num = toks["numbers -> <num>"]
digits = sum(n for t, n in base.items() if t.isdigit())
print(f"numbers: {sum(1 for t in base if t.isdigit()):,} distinct digit tokens ({digits:,} occurrences) become one "
      f"'<num>' ({num['<num>']:,}); '10' alone appears {base['10']:,} times, mostly in ratings like 7/10")
nfkc_diff = len(toks["no NFKC"]) - len(base)
print(f"NFKC changes the number of distinct tokens by {nfkc_diff:+,} (IMDB is mostly plain ASCII)")

# %%
section("2(b) padding waste in batches of 32, truncated at 512 tokens")
lengths = np.array([min(len(WORD_RE.findall(normalize(s))), 512) for s in train])
rng = np.random.default_rng(0)


def padding_share(order: np.ndarray, B: int = 32) -> float:
    real = padded = 0
    for s in range(0, len(order), B):
        L = lengths[order[s : s + B]]
        real += L.sum()
        padded += L.max() * len(L)
    return 1 - real / padded


r = padding_share(rng.permutation(len(lengths)))
b = padding_share(np.argsort(lengths, kind="stable"))
print(f"random batches: {r:.1%} of the positions are padding; sorted by length: {b:.2%}")
print(f"computation per epoch with bucketing / without: {(1 - r) / (1 - b):.2f} (in padded token positions)")
print("in practice: shuffle the buckets (and shuffle within large chunks before sorting) so batches are not always "
      "in length order")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
