# %% [markdown]
# # F2.2 Pretraining: data pipelines, objective, perplexity, compute cost — lab
# Lesson: lessons/F/f2_2_pretraining.md
# Run: uv run python labs/F/f2_2_pretraining.py   (CPU, defaults: ~4 min; uses data/imdb/ and data/tiny_shakespeare/
#      as in E1.2 and F1.4, and GPT-2 small from the Hugging Face cache, ~550 MB, downloaded on first use)
# GPU: no (GPU_SCALE = True trains the F1.4 GPU-size model instead, for the compute estimate on a T4)

# %%
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.request
import warnings
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import regex
import tiktoken
import torch
import torch.nn.functional as F
from torch import nn

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
sys.stdout.reconfigure(encoding="utf-8")

FloatArray = npt.NDArray[np.float64]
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
OUT = ROOT / "outputs" / "f2_2"  # the packed token file goes here (gitignored, never committed)
IMG = ROOT / "lessons" / "F" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4; VERIFY the GPU you are given).
# The pipeline and the GPT-2 evaluation are the same at both sizes; only the GPT you train for the perplexity and
# compute sections changes (to the F1.4 GPU_SCALE model). Defaults fit the laptop CPU in < 5 min.
GPU_SCALE = False
VOCAB_SIZE = 2_000
N_LAYER = 6 if GPU_SCALE else 4
D_MODEL = 384 if GPU_SCALE else 128
N_HEADS = 6 if GPU_SCALE else 4
BLOCK = 256 if GPU_SCALE else 128
BATCH = 64 if GPU_SCALE else 16
STEPS = 5_000 if GPU_SCALE else 500
WARMUP = 200 if GPU_SCALE else 50
LR = 1e-3 if GPU_SCALE else 2e-3
PACK_BLOCK = 1024  # the packed pretraining file uses GPT-2's context length
N_PERM = 128  # MinHash signature length
BANDS, ROWS = 32, 4  # locality-sensitive hashing: 32 bands of 4 rows (N_PERM = BANDS * ROWS)
SHINGLE = 5  # words per shingle for near-duplicate detection
NGRAM_DECON = 13  # word n-gram length for test-set decontamination (the GPT-3 paper's choice)
T4_PEAK_FP16 = 65e12  # NVIDIA T4 dense fp16 tensor-core peak, FLOP/s: VERIFY (as of 2026-12) on NVIDIA's datasheet
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Data: IMDB's training reviews play the part of a web crawl; its test reviews play the part of a benchmark that
# must not leak into pretraining. (E1.1/E1.2 cached both in data/imdb/.)
section("data: a small 'crawl' (IMDB train) and a 'benchmark' (IMDB test)")
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"  # VERIFY (as of 2026-12)


def load_imdb() -> dict[str, dict[str, list]]:
    """{'train': {'text': [...], 'label': [...]}, 'test': {...}}. Cached by E1.1/E1.2 or here."""
    # from labs/E/e1_2_bow_tfidf.py
    import tarfile

    cache = DATA / "imdb" / "imdb.json.gz"
    if cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as f:
            return json.load(f)
    tgz = DATA / "imdb" / "aclImdb_v1.tar.gz"
    tgz.parent.mkdir(parents=True, exist_ok=True)
    if not tgz.exists():
        print(f"downloading {IMDB_URL}")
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


imdb = load_imdb()
crawl = imdb["train"]["text"]
bench = imdb["test"]["text"]
gpt2_enc = tiktoken.get_encoding("gpt2")  # a fixed, already-trained tokenizer, as a real pipeline would use
EOT = gpt2_enc.eot_token  # <|endoftext|> = 50256
print(f"crawl: {len(crawl):,} documents, {sum(map(len, crawl)):,} characters; benchmark: {len(bench):,} documents")
print(f"raw HTML line breaks: {sum('<br' in s for s in crawl):,} crawl documents contain '<br />'")

# %%
# Worked example by hand: perplexity and bits per byte for 4 tokens, Jaccard similarity of two short sentences,
# and the 6 N D compute estimate.
section("worked example by hand")
p = np.array([0.5, 0.25, 0.125, 0.5])  # the model's probability of each actual next token
nll = -np.log(p)
print(f"probabilities of the actual tokens {p.tolist()}")
print(f"negative log-likelihoods (nats) {np.round(nll, 4).tolist()}; mean {nll.mean():.4f}")
print(f"perplexity exp(mean) = {math.exp(nll.mean()):.4f} (= 2^1.75: as unsure as a fair choice among 3.36 tokens)")
n_bytes = 10
print(f"if those 4 tokens are {n_bytes} bytes of text: total {nll.sum():.4f} nats = {nll.sum() / math.log(2):.4f} "
      f"bits -> {nll.sum() / math.log(2) / n_bytes:.4f} bits per byte")


def shingles(text: str, k: int) -> set[str]:
    """The set of k-word windows of a text (k-shingles)."""
    w = text.split()
    return {" ".join(w[i : i + k]) for i in range(max(1, len(w) - k + 1))}


A, B = shingles("the cat sat on the mat", 3), shingles("the cat sat on a mat", 3)
print(f"3-shingles A {sorted(A)}")
print(f"3-shingles B {sorted(B)}")
print(f"Jaccard |A & B| / |A | B| = {len(A & B)} / {len(A | B)} = {len(A & B) / len(A | B):.4f}")
N_ex, D_ex = 124e6, 10e9
C_ex = 6 * N_ex * D_ex
print(f"compute for N = 124M parameters on D = 10B tokens: 6 N D = {C_ex:.3e} FLOPs; at 40% of a T4's "
      f"{T4_PEAK_FP16 / 1e12:.0f} TFLOP/s: {C_ex / (0.4 * T4_PEAK_FP16) / 3600:.1f} GPU-hours")

# %%
# From scratch, step 1: normalize and exact-deduplicate (hash of the normalized text).
section("pipeline 1: normalize, exact dedup")


def normalize(text: str) -> str:
    """Drop HTML line breaks, lower-case, collapse whitespace. Only for comparing; the kept text is the original."""
    return re.sub(r"\s+", " ", re.sub(r"<br\s*/?>", " ", text.lower())).strip()


def clean(text: str) -> str:
    """The text that goes into training: HTML line breaks become newlines, whitespace runs are trimmed."""
    text = re.sub(r"(<br\s*/?>\s*)+", "\n", text)
    return re.sub(r"[ \t]+", " ", text).strip()


t = time.perf_counter()
tok_count = [len(ids) for ids in gpt2_enc.encode_ordinary_batch([clean(s) for s in crawl])]  # GPT-2 tokens per doc
print(f"~ tokenized the raw crawl in {time.perf_counter() - t:.1f} s")
stages: list[tuple[str, int, int]] = [("raw", len(crawl), sum(tok_count))]


def report(name: str, keep: list[int]) -> None:
    """Print and record how many documents and GPT-2 tokens survive a stage."""
    n_tok = sum(tok_count[i] for i in keep)
    prev_docs, prev_tok = stages[-1][1], stages[-1][2]
    stages.append((name, len(keep), n_tok))
    print(f"{name:<22} kept {len(keep):6,} docs, {n_tok:10,} tokens  (removed {prev_docs - len(keep):5,} docs, "
          f"{prev_tok - n_tok:9,} tokens = {(prev_tok - n_tok) / stages[0][2]:.2%} of the raw tokens)")


seen: dict[str, int] = {}
keep: list[int] = []
for i, s in enumerate(crawl):
    h = hashlib.sha1(normalize(s).encode("utf-8")).hexdigest()  # same text -> same digest
    if h not in seen:
        seen[h] = i
        keep.append(i)
report("exact dedup", keep)
dup_counts = Counter(hashlib.sha1(normalize(s).encode("utf-8")).hexdigest() for s in crawl)
print(f"most copies of one review: {max(dup_counts.values())}")

# %%
# From scratch, step 2: near-duplicates with MinHash and locality-sensitive hashing (LSH).
section("pipeline 2: near-duplicate removal with MinHash + LSH")
PRIME = 4_294_967_311  # a prime just above 2^32; the hash family is (a x + b) mod PRIME
ha = rng.integers(1, 2**32, N_PERM).astype(np.uint64)
hb = rng.integers(0, 2**32, N_PERM).astype(np.uint64)


def minhash(text: str) -> npt.NDArray[np.uint64]:
    """MinHash signature (N_PERM,): for each of N_PERM random hash functions, the minimum over the shingles."""
    x = np.fromiter((zlib.crc32(s.encode("utf-8")) for s in shingles(text, SHINGLE)), dtype=np.uint64)  # (n_sh,)
    return ((np.outer(x, ha) + hb) % PRIME).min(axis=0)  # (n_sh, N_PERM) -> (N_PERM,); values < 2^33, no overflow


# Check on the hand example: the fraction of equal signature entries estimates the Jaccard similarity.
sa = minhash("the cat sat on the mat and then the cat sat on the hat")
sb = minhash("the cat sat on a mat and then the cat sat on the hat")
ja = shingles("the cat sat on the mat and then the cat sat on the hat", SHINGLE)
jb = shingles("the cat sat on a mat and then the cat sat on the hat", SHINGLE)
print(f"two sentences one word apart: true Jaccard {len(ja & jb) / len(ja | jb):.4f}, MinHash estimate "
      f"{(sa == sb).mean():.4f} ({N_PERM} hashes)")
t = time.perf_counter()
docs = [normalize(crawl[i]) for i in keep]
sigs = np.stack([minhash(s) for s in docs])  # (n_docs, N_PERM)
print(f"~ signatures {sigs.shape} in {time.perf_counter() - t:.1f} s")
buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
for j in range(len(docs)):
    for band in range(BANDS):
        buckets[(band, sigs[j, band * ROWS : (band + 1) * ROWS].tobytes())].append(j)
candidates = {(x, y) for js in buckets.values() if len(js) > 1 for x in js for y in js if x < y}
est = {pair: float((sigs[pair[0]] == sigs[pair[1]]).mean()) for pair in candidates}
NEAR = 0.8
near = sorted((pair for pair, e in est.items() if e >= NEAR), key=lambda q: -est[q])
print(f"LSH ({BANDS} bands x {ROWS} rows): {len(candidates)} candidate pairs out of "
      f"{len(docs) * (len(docs) - 1) // 2:,} possible; {len(near)} with estimated Jaccard >= {NEAR}")
x, y = next(q for q in near if est[q] < 1.0)
wa, wb = docs[x].split(), docs[y].split()
same = next((i for i, (u, v) in enumerate(zip(wa, wb)) if u != v), min(len(wa), len(wb)))
print(f"example pair (estimate {est[(x, y)]:.3f}): {len(wa)} and {len(wb)} words, identical for the first {same}; "
      f"then {' '.join(wa[same : same + 6])!r} vs {' '.join(wb[same : same + 6])!r}")
drop = {max(pair) for pair in near}  # keep the first of each near-duplicate pair
keep = [i for j, i in enumerate(keep) if j not in drop]
report("near dedup (MinHash)", keep)

# %%
# From scratch, step 3: decontamination. Remove crawl documents that share a 13-word sequence with the benchmark.
section(f"pipeline 3: decontamination against the benchmark ({NGRAM_DECON}-gram overlap)")


def ngrams(text: str, n: int) -> set[bytes]:
    """64-bit hashes of the word n-grams of a normalized text.

    Not crc32: with ~5 million benchmark n-grams, a 32-bit hash makes about 1 in 800 unrelated n-grams collide
    (5.3e6 / 2^32), and a 250-word review has ~240 n-grams, so a quarter of all documents would be flagged by
    accident. With 64 bits, the chance is about 1e-12 per n-gram.
    """
    w = text.split()
    return {hashlib.blake2b(" ".join(w[i : i + n]).encode("utf-8"), digest_size=8).digest()
            for i in range(len(w) - n + 1)}


t = time.perf_counter()
bench_grams: set[bytes] = set()
for s in bench:
    bench_grams |= ngrams(normalize(s), NGRAM_DECON)
hits = {i: len(ngrams(normalize(crawl[i]), NGRAM_DECON) & bench_grams) for i in keep}
print(f"~ {len(bench_grams):,} benchmark {NGRAM_DECON}-grams, checked in {time.perf_counter() - t:.1f} s")
contaminated = [i for i, h in hits.items() if h > 0]
bench_norm = {normalize(s) for s in bench}
whole = sum(normalize(crawl[i]) in bench_norm for i in contaminated)
print(f"crawl documents sharing at least one {NGRAM_DECON}-gram with the benchmark: {len(contaminated)}; "
      f"of these, {whole} are the whole benchmark review")
one_hit = [i for i in contaminated if hits[i] == 1]
print(f"documents with exactly 1 shared {NGRAM_DECON}-gram: {len(one_hit)} (often a quoted line or a stock phrase)")
keep = [i for i in keep if hits[i] == 0]
report("decontamination", keep)

# %%
# From scratch, step 4: quality heuristics.
section("pipeline 4: quality filters")


def letter_ratio(text: str) -> float:
    """Letters as a fraction of the non-whitespace characters."""
    return sum(c.isalpha() for c in text) / max(1, sum(not c.isspace() for c in text))


def quality(text: str) -> str | None:
    """Return the name of the first rule the document fails, or None if it passes."""
    words = text.split()
    if len(words) < 30:
        return "too short (< 30 words)"
    if letter_ratio(text) < 0.75:
        return "too few letters (< 75% of non-space characters)"
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 4 and len(set(lines)) / len(lines) < 0.7:
        return "repeated lines (> 30% duplicates)"
    if max(Counter(words).values()) / len(words) > 0.2:
        return "one word is > 20% of the text"
    return None


fails = {i: quality(clean(crawl[i])) for i in keep}
for rule, n in Counter(r for r in fails.values() if r).most_common():
    print(f"  {rule}: {n}")
for i in sorted((i for i in keep if fails[i] and "letters" in fails[i]), key=lambda i: letter_ratio(clean(crawl[i]))):
    print(f"  letters {letter_ratio(clean(crawl[i])):.3f}: {clean(crawl[i])[:72]!r}")
keep = [i for i in keep if fails[i] is None]
report("quality filters", keep)

# %%
# From scratch, step 5: tokenize, join with <|endoftext|>, pack into fixed blocks, write a memmap.
section("pipeline 5: tokenize, add <|endoftext|>, pack, write a memmap")
stream: list[int] = []
for i in keep:
    stream.extend(gpt2_enc.encode_ordinary(clean(crawl[i])))
    stream.append(EOT)  # the separator: the model learns that a document ended here
arr = np.array(stream, dtype=np.uint16)  # GPT-2 ids are < 65,536, so 2 bytes per token
assert arr.max() < 2**16 and int(arr[-1]) == EOT
n_blocks = len(arr) // (PACK_BLOCK + 1)
path = OUT / "imdb_train_gpt2.uint16"
mm = np.memmap(path, dtype=np.uint16, mode="w+", shape=(n_blocks * (PACK_BLOCK + 1),))
mm[:] = arr[: n_blocks * (PACK_BLOCK + 1)]
mm.flush()
del mm
print(f"stream {len(arr):,} tokens ({len(keep):,} documents + {len(keep):,} separators); {n_blocks:,} blocks of "
      f"{PACK_BLOCK} + 1 tokens; {len(arr) - n_blocks * (PACK_BLOCK + 1):,} leftover tokens dropped")
print(f"file {path.relative_to(ROOT).as_posix()}: {path.stat().st_size / 1e6:.1f} MB")
reader = np.memmap(path, dtype=np.uint16, mode="r").reshape(n_blocks, PACK_BLOCK + 1)
blk = np.asarray(reader[7])  # any block reads straight from disk, no parsing
print(f"block 7: {int((blk == EOT).sum())} separators inside it; a block spans documents, so attention crosses "
      f"document boundaries unless you mask it (the usual choice: don't, and let <|endoftext|> mark the edge)")
blocks_with_sep = int(sum((np.asarray(reader[j]) == EOT).any() for j in range(n_blocks)))
print(f"blocks containing at least one separator: {blocks_with_sep} of {n_blocks}")
section("pipeline summary")
for name, n_docs, n_tok in stages:
    print(f"{name:<22} {n_docs:6,} docs {n_tok:11,} tokens ({n_tok / stages[0][2]:.2%})")

# %%
# The objective and perplexity. Train the F1.4 GPT (copied below) on tiny Shakespeare, then compute per-token
# perplexity, nats per character and bits per byte, next to the character bigram.
section("the P6-style model: F1.4's GPT on tiny Shakespeare")
TS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
ts_path = DATA / "tiny_shakespeare" / "input.txt"
if not ts_path.exists():
    ts_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {TS_URL}")
    urllib.request.urlretrieve(TS_URL, ts_path)
text = ts_path.read_text(encoding="utf-8")
split = int(0.9 * len(text))
train_text, val_text = text[:split], text[split:]
assert val_text.isascii()  # so here one character is one byte
chars = sorted(set(text))
ci = {c: i for i, c in enumerate(chars)}
counts = np.ones((len(chars), len(chars)))  # add-one smoothing
for a, b in zip(train_text, train_text[1:]):
    counts[ci[a], ci[b]] += 1
logp = np.log(counts / counts.sum(1, keepdims=True))
bigram = -np.mean([logp[ci[a], ci[b]] for a, b in zip(val_text, val_text[1:])])

# from labs/F/f1_3_bpe_tokenization.py (via labs/F/f1_4_small_gpt.py)
PAT = regex.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of pair, left to right, by new_id."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(text: str, vocab_size: int, specials: list[str]) -> tuple[list[tuple[int, int]], dict[int, bytes]]:
    """Learn merges until 256 + len(merges) + len(specials) == vocab_size. -> (merges in order, id -> bytes)."""
    chunk_freq = Counter(PAT.findall(text))
    words = [list(ch.encode("utf-8")) for ch in chunk_freq]
    freqs = list(chunk_freq.values())
    counts_: Counter[tuple[int, int]] = Counter()
    where: dict[tuple[int, int], set[int]] = {}
    for wi, w in enumerate(words):
        for p_ in zip(w, w[1:]):
            counts_[p_] += freqs[wi]
            where.setdefault(p_, set()).add(wi)
    vocab = {i: bytes([i]) for i in range(256)}
    merges: list[tuple[int, int]] = []
    for k in range(vocab_size - 256 - len(specials)):
        if not counts_:
            break
        p_ = max(counts_, key=lambda q: (counts_[q], -q[0], -q[1]))
        for wi in where.pop(p_):
            w, f = words[wi], freqs[wi]
            for q in zip(w, w[1:]):
                counts_[q] -= f
                if counts_[q] == 0:
                    del counts_[q]
            w = words[wi] = merge(w, p_, 256 + k)
            for q in zip(w, w[1:]):
                counts_[q] += f
                where.setdefault(q, set()).add(wi)
        merges.append(p_)
        vocab[256 + k] = vocab[p_[0]] + vocab[p_[1]]
    for s in specials:
        vocab[len(vocab)] = s.encode("utf-8")
    return merges, vocab


def make_encoder(merges: list[tuple[int, int]]):
    """encode(text) -> ids, merges applied in learned order."""
    rank = {p_: i for i, p_ in enumerate(merges)}
    cache: dict[str, list[int]] = {}

    def encode_chunk(chunk: str) -> list[int]:
        if chunk not in cache:
            ids = list(chunk.encode("utf-8"))
            while len(ids) > 1:
                p_ = min(zip(ids, ids[1:]), key=lambda q: rank.get(q, len(rank)))
                if p_ not in rank:
                    break
                ids = merge(ids, p_, 256 + rank[p_])
            cache[chunk] = ids
        return cache[chunk]

    return lambda text: [i for ch in PAT.findall(text) for i in encode_chunk(ch)]


def decode(ids: list[int]) -> str:
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")


merges, vocab = train_bpe(train_text, VOCAB_SIZE, ["<|endoftext|>"])
encode = make_encoder(merges)
tr_ids = torch.tensor(encode(train_text))
va_ids = torch.tensor(encode(val_text))
V = len(vocab)
print(f"BPE vocabulary {V}; train {len(tr_ids):,} tokens, validation {len(va_ids):,} tokens")


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention (F1.1). x (B, T, d) -> (B, T, d)."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n_heads = n_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q, k, v = (t_.view(B, T, self.n_heads, d // self.n_heads).transpose(1, 2) for t_ in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B, h, T, d_k)
        return self.proj(a.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    """Pre-LN transformer block (F1.2). x (B, T, d) -> (B, T, d)."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    """Decoder-only transformer (F1.4, no dropout). idx (B, T) -> logits (B, T, V)."""

    def __init__(self, vocab_: int, d: int, n_layer: int, n_heads: int, block: int):
        super().__init__()
        self.block = block
        self.tok, self.pos = nn.Embedding(vocab_, d), nn.Embedding(block, d)
        self.blocks = nn.ModuleList(Block(d, n_heads) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self.apply(self._init)
        for name, p_ in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p_, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


def lr_at(step: int) -> float:
    """Linear warmup, then cosine decay to 10% of LR. step counts from 0."""
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    progress = (step - WARMUP) / max(1, STEPS - WARMUP)
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


torch.manual_seed(SEED)
model = GPT(V, D_MODEL, N_LAYER, N_HEADS, BLOCK).to(DEVICE)
n_params = sum(p_.numel() for p_ in model.parameters())
decay = [p_ for p_ in model.parameters() if p_.dim() >= 2]
no_decay = [p_ for p_ in model.parameters() if p_.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                        lr=LR, betas=(0.9, 0.95))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s) / LR)
g = torch.Generator().manual_seed(SEED)
t_train = time.perf_counter()
for step in range(STEPS):
    starts = torch.randint(0, len(tr_ids) - BLOCK - 1, (BATCH,), generator=g).tolist()
    xb = torch.stack([tr_ids[s : s + BLOCK] for s in starts]).to(DEVICE)
    yb = torch.stack([tr_ids[s + 1 : s + BLOCK + 1] for s in starts]).to(DEVICE)
    loss = F.cross_entropy(model(xb).reshape(-1, V), yb.reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
train_seconds = time.perf_counter() - t_train
print(f"{N_LAYER} layers, d {D_MODEL}, {n_params:,} parameters; {STEPS} steps of {BATCH} x {BLOCK} tokens; "
      f"last training loss {loss.item():.4f} nats/token")
print(f"~ training: {train_seconds:.0f} s")

# %%
# From scratch: perplexity = exp(mean negative log-likelihood per token), from the logits by hand.
section("perplexity from scratch, and three units")


@torch.no_grad()
def score_windows(m: nn.Module, ids: torch.Tensor, window: int, get_logits) -> tuple[float, int, list[int]]:
    """Non-overlapping windows of `window` tokens. -> (total nats, predicted tokens, the predicted ids in order)."""
    total, n_pred, targets = 0.0, 0, []
    for s in range(0, len(ids) - 1, window):
        x = ids[s : s + window]
        y = ids[s + 1 : s + window + 1]
        x = x[: len(y)]
        logits = get_logits(m, x.unsqueeze(0).to(DEVICE))[0].float()  # (T, V)
        logprobs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)  # log softmax, by hand
        total += -logprobs[torch.arange(len(y)), y.to(DEVICE)].sum().item()  # pick log p(actual next token)
        n_pred += len(y)
        targets.extend(y.tolist())
    return total, n_pred, targets


model.eval()
nats, n_tok, tgt = score_windows(model, va_ids, BLOCK, lambda m, x: m(x))
n_char = len(decode(tgt))  # characters covered by the predicted tokens
n_byte = len(decode(tgt).encode("utf-8"))
ours = {"nats/token": nats / n_tok, "ppl/token": math.exp(nats / n_tok), "nats/char": nats / n_char,
        "bits/byte": nats / n_byte / math.log(2), "context": BLOCK}
print(f"our GPT ({BLOCK}-token windows): {n_tok:,} predicted tokens covering {n_char:,} characters = {n_byte:,} bytes")
print(f"  mean NLL {ours['nats/token']:.4f} nats/token -> perplexity {ours['ppl/token']:.2f} per token")
print(f"  total nats / characters = {ours['nats/char']:.4f} nats/char; / (bytes x ln 2) = {ours['bits/byte']:.4f} bits/byte")
print(f"character bigram: {bigram:.4f} nats/char -> perplexity {math.exp(bigram):.2f} per character, "
      f"{bigram / math.log(2):.4f} bits/byte")
print(f"perplexity says the bigram ({math.exp(bigram):.1f}) beats our GPT ({ours['ppl/token']:.1f}); bits per byte says "
      f"the GPT is better by {bigram / math.log(2) - ours['bits/byte']:.2f} bits on every byte: the two perplexities "
      f"count different things")

# %%
# With Hugging Face: GPT-2 small on the same validation text. Its own loss must equal our from-scratch computation.
section("with Hugging Face: GPT-2 small on the same text")
hf_tok = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").to(DEVICE).eval()
EVAL_CHARS = 40_000 if not GPU_SCALE else len(val_text)  # a slice keeps GPT-2's CPU time to ~half a minute
g2_ids = torch.tensor(hf_tok(val_text[:EVAL_CHARS])["input_ids"])
print(f"GPT-2: {sum(p_.numel() for p_ in gpt2.parameters()):,} parameters, vocabulary {len(hf_tok):,}; "
      f"first {EVAL_CHARS:,} validation characters = {len(g2_ids):,} GPT-2 tokens "
      f"({len(g2_ids) / EVAL_CHARS:.3f} tokens/char)")
with torch.no_grad():
    x = g2_ids[:1024].unsqueeze(0).to(DEVICE)
    hf_loss = gpt2(x, labels=x).loss.item()  # Hugging Face shifts the labels by one internally
mine, n1, _ = score_windows(gpt2, g2_ids[:1024], 1024, lambda m, x_: m(x_).logits)
print(f"first window: Hugging Face loss {hf_loss:.6f}, from scratch {mine / n1:.6f}")
assert abs(hf_loss - mine / n1) < 1e-4
print("matches Hugging Face: OK")
gpt2_res = {}
for window in (1024, BLOCK):
    t = time.perf_counter()
    nats2, n2, tgt2 = score_windows(gpt2, g2_ids, window, lambda m, x_: m(x_).logits)
    covered = hf_tok.decode(tgt2)
    gpt2_res[window] = {"nats/token": nats2 / n2, "ppl/token": math.exp(nats2 / n2), "nats/char": nats2 / len(covered),
                        "bits/byte": nats2 / len(covered.encode("utf-8")) / math.log(2), "context": window}
    print(f"~ GPT-2, {window}-token windows: {time.perf_counter() - t:.0f} s")
# Our model on the same slice, for a like-for-like table
ids_slice = torch.tensor(encode(val_text[:EVAL_CHARS]))
nats_s, n_s, tgt_s = score_windows(model, ids_slice, BLOCK, lambda m, x_: m(x_))
ours_slice = {"nats/token": nats_s / n_s, "ppl/token": math.exp(nats_s / n_s), "nats/char": nats_s / len(decode(tgt_s)),
              "bits/byte": nats_s / len(decode(tgt_s).encode("utf-8")) / math.log(2), "context": BLOCK}
print(f"on the first {EVAL_CHARS:,} validation characters:")
print(f"{'model':<26}{'context':>8}{'ppl/token':>11}{'nats/char':>11}{'bits/byte':>11}")
vs = val_text[:EVAL_CHARS]
big_s = -np.mean([logp[ci[a], ci[b]] for a, b in zip(vs, vs[1:])])  # the bigram on the same slice
rows_ = [("character bigram", 1, math.exp(big_s), big_s, big_s / math.log(2)),
         (f"our GPT ({n_params / 1e6:.2f}M, V={V})", BLOCK, ours_slice["ppl/token"], ours_slice["nats/char"],
          ours_slice["bits/byte"]),
         ("GPT-2 small (124M)", BLOCK, gpt2_res[BLOCK]["ppl/token"], gpt2_res[BLOCK]["nats/char"],
          gpt2_res[BLOCK]["bits/byte"]),
         ("GPT-2 small (124M)", 1024, gpt2_res[1024]["ppl/token"], gpt2_res[1024]["nats/char"],
          gpt2_res[1024]["bits/byte"])]
for name, ctx, ppl, npc, bpb in rows_:
    print(f"{name:<26}{ctx:>8}{ppl:>11.2f}{npc:>11.4f}{bpb:>11.4f}")
print("(the bigram's 'perplexity' is per character, the GPTs' per token of their own tokenizer)")

# %%
# Compute cost: 6 N D for our run, the achieved FLOP/s, a measured matmul rate on this CPU, and a T4 estimate.
section("compute: 6 N D")
D_tokens = STEPS * BATCH * BLOCK
C_run = 6 * n_params * D_tokens
attn_extra = 6 * N_LAYER * BLOCK * D_MODEL * D_tokens  # Kaplan's context term (2 n_layer n_ctx d per token, x3)
print(f"N = {n_params:,} parameters, D = {STEPS} x {BATCH} x {BLOCK} = {D_tokens:,} tokens")
print(f"C = 6 N D = {C_run:.3e} FLOPs; the attention-score term adds {attn_extra / C_run:.1%} at block {BLOCK}")
achieved = C_run / train_seconds
print(f"~ achieved: {achieved / 1e9:.1f} GFLOP/s over {train_seconds:.0f} s of training")
a_ = torch.randn(2048, 2048)
b_ = torch.randn(2048, 2048)
a_ @ b_  # warm-up
t = time.perf_counter()
for _ in range(10):
    a_ @ b_
mm_rate = 10 * 2 * 2048**3 / (time.perf_counter() - t)
print(f"~ a large fp32 matmul on this CPU: {mm_rate / 1e9:.0f} GFLOP/s, so training reached ~{achieved / mm_rate:.0%} "
      f"of what this CPU's matmuls can do")
gpu_C = 6 * 11_513_856 * 5_000 * 64 * 256  # the F1.4 GPU_SCALE run: N from F1.4, D = steps x batch x block
for mfu in (0.2, 0.4):
    print(f"F1.4 GPU_SCALE run: 6 N D = {gpu_C:.3e} FLOPs; on a T4 at {mfu:.0%} of {T4_PEAK_FP16 / 1e12:.0f} TFLOP/s: "
          f"{gpu_C / (mfu * T4_PEAK_FP16) / 60:.1f} minutes")

# %%
# Key plot: (left) tokens left after each pipeline stage; (right) the same models ranked by perplexity per token
# and by bits per byte.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=90)
names = [s[0] for s in stages]
toks = [s[2] / 1e6 for s in stages]
ax1.bar(range(len(names)), toks, color=["grey"] + ["tab:blue"] * (len(names) - 1))
for j, v in enumerate(toks):
    ax1.text(j, v, f"{v:.2f}M", ha="center", va="bottom", fontsize=8)
ax1.set_xticks(range(len(names)), [n.replace(" ", "\n", 1) for n in names], fontsize=8)
ax1.set_ylim(min(toks) * 0.98, max(toks) * 1.01)
ax1.set_ylabel("GPT-2 tokens (millions; axis does not start at 0)")
ax1.set_title("IMDB 'crawl': each stage removes a little")
labels = ["char bigram", f"our GPT\n({n_params / 1e6:.1f}M)", "GPT-2\nctx 128", "GPT-2\nctx 1024"]
ppl = [r[2] for r in rows_]
bpb = [r[4] for r in rows_]
xs = np.arange(len(labels))
ax2.bar(xs - 0.2, ppl, 0.4, label="perplexity per token (own tokenizer)", color="tab:orange")
ax2b = ax2.twinx()
ax2b.bar(xs + 0.2, bpb, 0.4, label="bits per byte", color="tab:green")
ax2.set_xticks(xs, labels, fontsize=8)
ax2.set_ylabel("perplexity per token", color="tab:orange")
ax2b.set_ylabel("bits per byte (lower is better)", color="tab:green")
ax2.set_title("Perplexity ranks the bigram best; bits per byte ranks it worst")
fig.tight_layout()
fig.savefig(IMG / "f2_2_pipeline_and_units.png", dpi=90, bbox_inches="tight")
plt.show()
plt.close(fig)

# %%
# Try this (not graded):
# - SHINGLE = 3 or NEAR = 0.5: how many more pairs are flagged, and are they really duplicates? Print a few.
# - NGRAM_DECON = 8: how many crawl documents now "overlap" the benchmark, and what do the shared 8-grams look like?
# - Score GPT-2 with a sliding window (stride 512, score only the last 512 tokens of each 1024): how much lower is
#   its loss than with non-overlapping windows, and why?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
