# %% [markdown]
# # E1.1 Text preprocessing: normalization, word and character tokenization, vocabularies, n-grams — lab
# Lesson: lessons/E/e1_1_text_preprocessing.md
# Run: uv run python labs/E/e1_1_text_preprocessing.py   (CPU, defaults: ~30 s; the first run also downloads the
#      IMDB reviews, ~80 MB, into data/imdb/ and caches them as one file)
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
from collections import Counter
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import torch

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
IMG = ROOT / "lessons" / "E" / "img"  # the lesson's key plot, committed
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: nothing here needs a GPU. The only size knob is how many reviews the Zipf plot counts.
GPU_SCALE = False
N_ZIPF = 25_000  # all IMDB training reviews; tokenizing them takes a few seconds on the CPU

# %%
# Data: the IMDB movie-review dataset (Maas et al., 2011): 25,000 training and 25,000 test reviews, half positive.
# The official archive holds one small .txt file per review; we read it once straight from the .tar.gz and cache
# both splits in one compressed JSON file (extracting 100,000 small files on Windows is slow).
section("data: IMDB reviews")
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"  # VERIFY (as of 2026-12)


def load_imdb() -> dict[str, dict[str, list]]:
    """{'train': {'text': [...], 'label': [...]}, 'test': {...}}; label 1 = positive. Sorted by file name."""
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
            parts = m.name.split("/")  # aclImdb/<split>/<pos|neg>/<id>_<rating>.txt
            if m.isfile() and len(parts) == 4 and parts[1] in rows and parts[2] in ("pos", "neg"):
                text = tar.extractfile(m).read().decode("utf-8")
                rows[parts[1]].append((m.name, text, int(parts[2] == "pos")))
    out = {}
    for split, r in rows.items():
        r.sort()
        out[split] = {"text": [t for _, t, _ in r], "label": [y for _, _, y in r]}
    with gzip.open(cache, "wt", encoding="utf-8") as f:
        json.dump(out, f)
    return out


imdb = load_imdb()
train_texts, train_labels = imdb["train"]["text"], imdb["train"]["label"]
test_texts = imdb["test"]["text"]
print(f"train {len(train_texts):,} reviews ({sum(train_labels):,} positive), test {len(test_texts):,}")
print(f"review 0 starts: {train_texts[0][:110]!r}")
print(f"reviews containing an HTML line break '<br />': {np.mean(['<br />' in t for t in train_texts]):.3f}")

# %%
# Normalization. Each step is a choice; each one destroys some information.
section("normalization")


def normalize(text: str, lower: bool = True, numbers: bool = False, urls: bool = True) -> str:
    """Unicode NFKC, HTML line breaks to spaces, optional URL and number placeholders, lowercase, one space."""
    text = unicodedata.normalize("NFKC", text)  # compatibility forms: fullwidth letters, ligatures, composed accents
    text = text.replace("<br />", " ")  # IMDB's HTML line breaks
    if urls:
        text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)
    if numbers:
        text = re.sub(r"\d+(?:[.,]\d+)*", " <num> ", text)
    if lower:
        text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


e_composed, e_decomposed = "café", "café"  # é as one code point, and as e + combining accent
print(f"'café' composed vs decomposed: equal? {e_composed == e_decomposed}; lengths {len(e_composed)}, {len(e_decomposed)}")
print(f"after NFKC: equal? {unicodedata.normalize('NFKC', e_composed) == unicodedata.normalize('NFKC', e_decomposed)}")
for raw in ["Ｃａｆé", "ﬁne", "x²", "Apple vs apple"]:
    print(f"{raw!r:20s} -> NFKC {unicodedata.normalize('NFKC', raw)!r:16s} -> normalize() {normalize(raw)!r}")
print(f"numbers=True: {normalize('I gave it 7/10, not 10/10.', numbers=True)!r}")

# %%
# Two tokenizers. Word tokens: a regex that keeps placeholders, words with an internal apostrophe, and single
# punctuation marks. Character tokens: every character, spaces included.
section("tokenizers on awkward inputs")
WORD_RE = re.compile(r"<url>|<num>|\w+(?:['’]\w+)*|[^\w\s]")


def word_tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text)


def char_tokenize(text: str) -> list[str]:
    return list(text)


awkward = ["Don't stop, it's GREAT!", "a state-of-the-art U.S.A. film", "Zoë and José's café \U0001F600",
           "I gave it 7/10 :)", "see https://example.com/review?id=3 now"]
for s in awkward:
    n = normalize(s)
    print(f"{s!r}\n  words ({len(word_tokenize(n))}): {word_tokenize(n)}\n  chars: {len(char_tokenize(n))}")

# %%
# Worked example by hand: a 3-document corpus, its vocabulary with min_freq = 2, encoding, bigrams and padding.
section("worked example by hand")


class Vocab:
    """token <-> id. Ids 0 and 1 are reserved for <pad> and <unk>; the rest are tokens with count >= min_freq,
    most frequent first (ties broken alphabetically, so the ids are deterministic)."""

    PAD, UNK = "<pad>", "<unk>"

    def __init__(self, token_lists: list[list[str]], min_freq: int = 1, max_size: int | None = None):
        self.counts = Counter(t for toks in token_lists for t in toks)
        kept = sorted((t for t, c in self.counts.items() if c >= min_freq), key=lambda t: (-self.counts[t], t))
        if max_size is not None:
            kept = kept[: max_size - 2]
        self.itos = [self.PAD, self.UNK, *kept]  # id -> token
        self.stoi = {t: i for i, t in enumerate(self.itos)}  # token -> id
        self.pad_id, self.unk_id = 0, 1

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.stoi.get(t, self.unk_id) for t in tokens]  # the fallback key: unknown -> <unk>

    def decode(self, ids: list[int]) -> list[str]:
        return [self.itos[i] for i in ids]


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def pad_batch(seqs: list[list[int]], pad_id: int = 0, max_len: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Truncate to max_len, right-pad with pad_id. -> ids (B, L) int64 and mask (B, L) bool (True = real token)."""
    seqs = [s[:max_len] if max_len else s for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    L = int(lengths.max())
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    mask = torch.arange(L)[None, :] < lengths[:, None]  # from the lengths, not from ids != pad_id
    return ids, mask


docs = ["The movie was great!", "The movie was not great.", "Great acting, great movie."]
toks = [word_tokenize(normalize(d)) for d in docs]
for d, t in zip(docs, toks):
    print(f"{d!r:30s} -> {t}")
v = Vocab(toks, min_freq=2)
print(f"counts: {dict(sorted(v.counts.items(), key=lambda kv: (-kv[1], kv[0])))}")
print(f"vocab (min_freq=2): {dict(v.stoi)}")
ids = [v.encode(t) for t in toks]
for t, i in zip(toks, ids):
    print(f"encode {t} -> {i} -> decode {v.decode(i)}")
print(f"bigrams of doc 1: {ngrams(toks[1], 2)}")
batch, mask = pad_batch(ids)
print(f"padded batch {tuple(batch.shape)}:\n{batch.tolist()}\nmask:\n{mask.int().tolist()}")

# %%
# On IMDB: how big is the vocabulary, and how much of the test set does it cover? Zipf's law explains both.
section("IMDB vocabulary and Zipf's law")
t = time.perf_counter()
train_tok = [word_tokenize(normalize(s)) for s in train_texts[:N_ZIPF]]
test_tok = [word_tokenize(normalize(s)) for s in test_texts]
print(f"~ tokenized {len(train_tok) + len(test_tok):,} reviews in {time.perf_counter() - t:.1f} s")
n_tokens = sum(len(x) for x in train_tok)
counts = Counter(tok for x in train_tok for tok in x)
print(f"train: {n_tokens:,} tokens, {len(counts):,} distinct; mean review length {n_tokens / len(train_tok):.0f} tokens, "
      f"95th percentile {np.percentile([len(x) for x in train_tok], 95):.0f}")
print(f"20 most frequent: {[w for w, _ in counts.most_common(20)]}")
once = sum(1 for c in counts.values() if c == 1)
print(f"words seen exactly once: {once:,} ({once / len(counts):.1%} of the distinct words, {once / n_tokens:.2%} of the tokens)")
test_counts = Counter(tok for x in test_tok for tok in x)
n_test = sum(test_counts.values())
for mf in [1, 2, 5, 10, 50]:
    vv = Vocab(train_tok, min_freq=mf)
    unk = sum(c for w, c in test_counts.items() if w not in vv.stoi)
    print(f"min_freq {mf:2d}: vocab {len(vv):6,} -> test tokens mapped to <unk>: {unk / n_test:.2%}")
freq = np.array(sorted(counts.values(), reverse=True), dtype=float)
rank = np.arange(1, len(freq) + 1)
sel = (rank >= 10) & (rank <= 10_000)
slope, intercept = np.polyfit(np.log(rank[sel]), np.log(freq[sel]), 1)
print(f"Zipf fit on ranks 10-10,000: log f = {intercept:.2f} {slope:+.3f} log r  (Zipf's law predicts a slope near -1)")
coverage = np.cumsum(freq) / freq.sum()
for k in [100, 1_000, 10_000, 20_000]:
    print(f"the {k:6,} most frequent words cover {coverage[k - 1]:.1%} of the training tokens")

# %%
# Character tokens: a tiny vocabulary, no <unk>, much longer sequences.
section("characters versus words")
char_counts = Counter(ch for s in train_texts[:2000] for ch in normalize(s))
cv = Vocab([[c for c, n in char_counts.items() for _ in range(n)]], min_freq=5)
s0 = normalize(train_texts[0])
print(f"character vocabulary (min_freq 5, first 2,000 reviews): {len(cv)} symbols")
print(f"review 0: {len(word_tokenize(s0))} word tokens, {len(char_tokenize(s0))} character tokens")

# %%
# Batching real reviews: encode with a min_freq-5 vocabulary, truncate to 256 tokens, pad, and build the mask that
# every E2 model uses to ignore the padding.
section("a padded batch of reviews")
vocab = Vocab(train_tok, min_freq=5)
four = [vocab.encode(x) for x in train_tok[:4]]
batch, mask = pad_batch(four, vocab.pad_id, max_len=256)
print(f"lengths {[len(x) for x in four]} -> batch {tuple(batch.shape)} {batch.dtype}, mask {tuple(mask.shape)} {mask.dtype}")
print(f"real tokens per row {mask.sum(1).tolist()}; share of the batch that is padding {1 - mask.float().mean():.3f}")
print(f"row 1, first 12 ids {batch[1, :12].tolist()} -> {' '.join(vocab.decode(batch[1, :12].tolist()))}")
print(f"row 3, last 5 ids {batch[3, -5:].tolist()} (padding is id 0)")

# %%
# Key plot: Zipf's law (frequency against rank, log-log) and test-set coverage against vocabulary size.
section("key plot")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=80)
a1.loglog(rank, freq, lw=1, label="IMDB train")
a1.loglog(rank[sel], np.exp(intercept) * rank[sel] ** slope, "--", label=f"fit, slope {slope:.2f}")
a1.set(xlabel="rank r (1 = most frequent word)", ylabel="count f", title="Zipf: a few words are most of the text")
a1.legend()
sizes = np.unique(np.logspace(1, np.log10(len(freq)), 60).astype(int))
cov_test = []
ranked = [w for w, _ in counts.most_common()]
for k in sizes:
    keep = set(ranked[:k])
    cov_test.append(sum(c for w, c in test_counts.items() if w in keep) / n_test)
a2.semilogx(sizes, cov_test)
a2.axvline(len(vocab), ls=":", c="gray")
a2.text(len(vocab) * 1.1, 0.5, f"min_freq 5\n{len(vocab):,} words", fontsize=8)
a2.set(xlabel="vocabulary size (most frequent words kept)", ylabel="share of test tokens covered",
       title="...and a long tail you must cut", ylim=(0, 1))
fig.tight_layout()
key_path = IMG / "e1_1_zipf_coverage.png"
fig.savefig(key_path, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Turn off lowercasing. How much does the vocabulary grow, and which pairs ("The"/"the", "US"/"us") split?
# - Replace numbers with <num> and look at how often "<num> / <num>" appears: what rating information did you lose?
# - Tokenize with str.split() instead of the regex and compare the 20 most frequent tokens.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
