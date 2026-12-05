# %% [markdown]
# # F1.3 exercise 2 — solution: vocabulary-size sweep and a randomized round-trip test
# Run: uv run python answers/lessons/F/f1_3_bpe_tokenization_ex2.py   (CPU, ~40 s)

# %%
from __future__ import annotations

import random
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import regex

sys.stdout.reconfigure(encoding="utf-8")
SEED = 0
T0 = time.perf_counter()
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "f1_3"
OUT.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# from labs/F/f1_3_bpe_tokenization.py
PAT = regex.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(text: str, n_merges: int) -> tuple[list[tuple[int, int]], dict[int, bytes]]:
    chunk_freq = Counter(PAT.findall(text))
    words = [list(ch.encode("utf-8")) for ch in chunk_freq]
    freqs = list(chunk_freq.values())
    counts: Counter[tuple[int, int]] = Counter()
    where: dict[tuple[int, int], set[int]] = {}
    for wi, w in enumerate(words):
        for p in zip(w, w[1:]):
            counts[p] += freqs[wi]
            where.setdefault(p, set()).add(wi)
    vocab = {i: bytes([i]) for i in range(256)}
    merges: list[tuple[int, int]] = []
    for k in range(n_merges):
        if not counts:
            break
        p = max(counts, key=lambda q: (counts[q], -q[0], -q[1]))
        for wi in where.pop(p):
            w, f = words[wi], freqs[wi]
            for q in zip(w, w[1:]):
                counts[q] -= f
                if counts[q] == 0:
                    del counts[q]
            w = words[wi] = merge(w, p, 256 + k)
            for q in zip(w, w[1:]):
                counts[q] += f
                where.setdefault(q, set()).add(wi)
        merges.append(p)
        vocab[256 + k] = vocab[p[0]] + vocab[p[1]]
    return merges, vocab


def make_encoder(merges: list[tuple[int, int]]):
    rank = {p: i for i, p in enumerate(merges)}
    cache: dict[str, list[int]] = {}

    def encode_chunk(chunk: str) -> list[int]:
        if chunk not in cache:
            ids = list(chunk.encode("utf-8"))
            while len(ids) > 1:
                p = min(zip(ids, ids[1:]), key=lambda q: rank.get(q, len(rank)))
                if p not in rank:
                    break
                ids = merge(ids, p, 256 + rank[p])
            cache[chunk] = ids
        return cache[chunk]

    return lambda text: [i for ch in PAT.findall(text) for i in encode_chunk(ch)]


text = (ROOT / "data" / "tiny_shakespeare" / "input.txt").read_text(encoding="utf-8")
split = int(0.9 * len(text))
train_text, val_text = text[:split], text[split:]

# %%
section("(a) validation tokens per character against vocabulary size")
sizes = [300, 500, 1_000, 2_000, 4_000, 8_000]
merges_all, vocab_all = train_bpe(train_text, max(sizes) - 256)  # merges are learned in order: train once, cut prefixes
print(f"learned {len(merges_all)} merges once; each V uses the first V - 256 of them")
tpc = []
for V in sizes:
    enc = make_encoder(merges_all[: V - 256])
    n = len(enc(val_text))
    tpc.append(n / len(val_text))
    print(f"V {V:5d}: {tpc[-1]:.3f} tokens/char ({1 / tpc[-1]:.2f} chars/token); embedding at d = 128: "
          f"{V * 128:>9,} parameters")
fig, ax = plt.subplots(figsize=(6, 4), dpi=110)
ax.plot(sizes, tpc, "o-")
ax.set_xscale("log")
ax.set_xlabel("vocabulary size V (log scale)")
ax.set_ylabel("validation tokens per character")
ax.set_title("Each doubling of V buys less compression")
fig.tight_layout()
fig.savefig(OUT / "ex2_vocab_sweep.png", dpi=110)
plt.close(fig)

# %%
section("(b) randomized round-trip test")
merges2k = merges_all[: 2000 - 256]
vocab2k = {i: b for i, b in vocab_all.items() if i < 2000}
encode = make_encoder(merges2k)


def decode(ids: list[int]) -> str:
    return b"".join(vocab2k[i] for i in ids).decode("utf-8", errors="replace")


def decode_broken(ids: list[int]) -> str:
    """The bug: decode each token's bytes on its own, then join the strings."""
    return "".join(vocab2k[i].decode("utf-8", errors="replace") for i in ids)


ALPHABET = (
    [chr(c) for c in range(32, 127)]  # printable ASCII
    + [chr(c) for c in range(0xC0, 0x100)]  # Latin-1 letters (2 bytes in UTF-8)
    + [chr(c) for c in range(0x0905, 0x0939)]  # Devanagari letters (3 bytes)
    + ["😀", "🚀", "👍🏽", "🇮🇳"]  # emoji, including a skin-tone modifier and a flag (multi-code-point)
    + [" ", "  ", "\n", "\t", "\r\n"]
)
rnd = random.Random(SEED)
cases = ["".join(rnd.choice(ALPHABET) for _ in range(rnd.randint(0, 40))) for _ in range(1_000)]
ok = sum(decode(encode(s)) == s for s in cases)
bad = sum(decode_broken(encode(s)) == s for s in cases)
print(f"correct decoder: {ok} / {len(cases)} random strings round-trip")
print(f"broken decoder (per-token UTF-8): {bad} / {len(cases)} round-trip -> the test catches it")
example = next(s for s in cases if decode_broken(encode(s)) != s)
print(f"a failing case: {example!r} -> {decode_broken(encode(example))!r}")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
