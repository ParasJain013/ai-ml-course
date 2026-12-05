# %% [markdown]
# # F1.3 BPE tokenization from scratch, compared with a production tokenizer — lab
# Lesson: lessons/F/f1_3_bpe_tokenization.md
# Run: uv run python labs/F/f1_3_bpe_tokenization.py   (CPU, defaults: ~30 s; uses data/tiny_shakespeare/, downloading
#      it, ~1.1 MB, if missing; tiktoken downloads the GPT-2 and newer OpenAI vocabularies, a few MB, into its cache
#      on the first run)
# GPU: no

# %%
from __future__ import annotations

import json
import sys
import time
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
import regex  # the `regex` package (installed with tiktoken): supports \p{L} (any letter) and \p{N} (any digit)
import tiktoken
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252, which cannot print emoji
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
OUT = ROOT / "outputs" / "f1_3"  # scratch files and the saved tokenizer, gitignored
IMG = ROOT / "lessons" / "F" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: no GPU is involved; the "full size" is a bigger vocabulary trained on more text (for P6's GPU run on a
# TinyStories slice). Defaults fit the laptop CPU in well under a minute.
GPU_SCALE = False
VOCAB_SIZE = 4_000 if GPU_SCALE else 2_000  # 256 byte tokens + merges + special tokens
SPECIALS = ["<|endoftext|>"]

# %%
# Data: tiny Shakespeare, split by contiguous blocks (last 10% = validation). The tokenizer sees only the train split.
section("data")
TS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
ts_path = DATA / "tiny_shakespeare" / "input.txt"
if not ts_path.exists():
    ts_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {TS_URL}")
    urllib.request.urlretrieve(TS_URL, ts_path)
text = ts_path.read_text(encoding="utf-8")
split = int(0.9 * len(text))
train_text, val_text = text[:split], text[split:]
print(f"train {len(train_text):,} characters, validation {len(val_text):,}; all ASCII: {text.isascii()}")
print(f"utf-8 bytes of 'é' {list('é'.encode())}, of '😀' {list('😀'.encode())}, of 'a' {list('a'.encode())}")

# %%
# Worked example by hand: BPE on one string, no pre-tokenization. Ties go to the pair with the smaller ids.
section("worked example by hand: BPE on 'aaabdaaabac'")


def pair_counts(ids: list[int]) -> Counter[tuple[int, int]]:
    """Count adjacent pairs. ids (n,) -> {(a, b): count}."""
    return Counter(zip(ids, ids[1:]))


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


def best_pair(counts: Counter[tuple[int, int]]) -> tuple[int, int]:
    """The most frequent pair; ties broken by the smaller pair (ids compared left to right), so runs are repeatable."""
    return max(counts, key=lambda p: (counts[p], -p[0], -p[1]))


names = {i: chr(i) for i in range(256)}
ids_hand = list(b"aaabdaaabac")
for new_id, label in zip((256, 257, 258), "ZYX"):
    c = pair_counts(ids_hand)
    show = {names[a] + names[b]: n for (a, b), n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))}
    p = best_pair(c)
    ids_hand = merge(ids_hand, p, new_id)
    names[new_id] = label
    print(f"pair counts {show} -> merge {names[p[0]]}{names[p[1]]} = {label}: "
          f"{''.join(names[i] for i in ids_hand)} ({len(ids_hand)} tokens)")
print(f"vocabulary: 256 bytes + Z = aa, Y = ab, X = ZY = aaab; 11 bytes -> {len(ids_hand)} tokens")

# %%
# From scratch: byte-level BPE with GPT-2-style pre-tokenization, incremental pair counts, encode, decode, specials.
section("from scratch: train byte-level BPE on the train split")
# GPT-2's pre-tokenization pattern: contractions, letters with an optional leading space, digits, punctuation runs,
# whitespace. Merges never cross these chunk boundaries, so a token never spans "word" + punctuation.
GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PAT = regex.compile(GPT2_PATTERN)
print(f"pre-tokenized: {PAT.findall("ROMEO: I'll be there at 10:45,  sir!")}")


def train_bpe(text: str, vocab_size: int, specials: list[str]) -> tuple[list[tuple[int, int]], dict[int, bytes]]:
    """Learn merges until 256 + len(merges) + len(specials) == vocab_size. -> (merges in order, id -> bytes)."""
    chunk_freq = Counter(PAT.findall(text))  # each distinct chunk once, with its frequency
    words = [list(ch.encode("utf-8")) for ch in chunk_freq]  # each word a list of byte ids
    freqs = list(chunk_freq.values())
    counts: Counter[tuple[int, int]] = Counter()
    where: dict[tuple[int, int], set[int]] = {}  # pair -> indices of the words that contain it
    for wi, w in enumerate(words):
        for p in zip(w, w[1:]):
            counts[p] += freqs[wi]
            where.setdefault(p, set()).add(wi)
    vocab = {i: bytes([i]) for i in range(256)}
    merges: list[tuple[int, int]] = []
    n_merges = vocab_size - 256 - len(specials)
    for k in range(n_merges):
        if not counts:
            break  # every word is a single token already
        p = best_pair(counts)
        new_id = 256 + k
        for wi in where.pop(p):  # only the words that contain the pair change
            w, f = words[wi], freqs[wi]
            for q in zip(w, w[1:]):  # remove this word's old pairs ...
                counts[q] -= f
                if counts[q] == 0:
                    del counts[q]
            w = words[wi] = merge(w, p, new_id)
            for q in zip(w, w[1:]):  # ... and add its new ones
                counts[q] += f
                where.setdefault(q, set()).add(wi)
        merges.append(p)
        vocab[new_id] = vocab[p[0]] + vocab[p[1]]
    for s in specials:  # special tokens get the last ids; no merge can ever produce them
        vocab[len(vocab)] = s.encode("utf-8")
    return merges, vocab


def make_encoder(merges: list[tuple[int, int]], vocab: dict[int, bytes], specials: list[str]):
    """Build encode(text) -> list of ids, applying merges in the order they were learned (lowest rank first)."""
    rank = {p: i for i, p in enumerate(merges)}
    pair_to_id = {p: 256 + i for i, p in enumerate(merges)}
    special_ids = {s: i for i, b in vocab.items() for s in specials if b == s.encode("utf-8") and i >= 256 + len(merges)}
    cache: dict[str, list[int]] = {}

    def encode_chunk(chunk: str) -> list[int]:
        if chunk in cache:
            return cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            p = min(zip(ids, ids[1:]), key=lambda q: rank.get(q, len(rank)))  # earliest-learned pair present
            if p not in rank:
                break  # no learned merge applies any more
            ids = merge(ids, p, pair_to_id[p])
        cache[chunk] = ids
        return ids

    special_re = regex.compile("(" + "|".join(regex.escape(s) for s in specials) + ")") if specials else None

    def encode(text: str, allow_special: bool = True) -> list[int]:
        out: list[int] = []
        parts = special_re.split(text) if (special_re and allow_special) else [text]
        for part in parts:
            if part in special_ids:
                out.append(special_ids[part])  # a special token is one id, never split into bytes
            elif part:
                for chunk in PAT.findall(part):
                    out.extend(encode_chunk(chunk))
        return out

    return encode


def decode(ids: list[int], vocab: dict[int, bytes]) -> str:
    """Concatenate the bytes of every token, then decode UTF-8 once (a token may hold half a character)."""
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")


t = time.perf_counter()
merges, vocab = train_bpe(train_text, VOCAB_SIZE, SPECIALS)
print(f"~ training took {time.perf_counter() - t:.1f} s")
encode = make_encoder(merges, vocab, SPECIALS)
print(f"vocabulary {len(vocab)} = 256 bytes + {len(merges)} merges + {len(SPECIALS)} special")
show = lambda i: repr(vocab[i].decode("utf-8", errors="replace"))  # noqa: E731
print("first 12 merges: " + ", ".join(f"{show(a)}+{show(b)}" for a, b in merges[:12]))
print("merges 1000-1005: " + ", ".join(show(256 + k) for k in range(1000, 1006)))
longest = sorted(range(256, 256 + len(merges)), key=lambda i: (-len(vocab[i]), i))[:6]
print(f"longest tokens: {[vocab[i].decode() for i in longest]}")
(OUT / "merges.json").write_text(json.dumps({"merges": merges, "specials": SPECIALS}))
print(f"merge list saved to outputs/f1_3/merges.json ({len(merges)} pairs; the vocabulary is rebuilt from it)")

# %%
section("from scratch: encode, decode and the round trip")
sample = "ROMEO: But soft, what light"
enc = encode(sample)
print(f"{sample!r} -> {enc} -> {[vocab[i].decode() for i in enc]}")
val_ids = encode(val_text)
print(f"validation: {len(val_text):,} characters -> {len(val_ids):,} tokens = {len(val_ids) / len(val_text):.3f} "
      f"tokens/char ({len(val_text) / len(val_ids):.2f} chars/token)")
print(f"round trip on the whole validation text: {decode(val_ids, vocab) == val_text}")
awkward = ["  leading spaces", "trailing space ", "Zoë, Ñandú and Bjørk", "naïve café 😀🚀", "日本語のテキスト",
           "x = [i**2 for i in range(10)]\n\tprint(x)", "3.14159 and 1,234,567 and 2026-12-05", "line one\r\nline two",
           "", "hello<|endoftext|>world"]
for s in awkward:
    e = encode(s)
    assert decode(e, vocab) == s, s
print(f"round trip on {len(awkward)} awkward strings (accents, emoji, CJK, code, numbers, \\r\\n, empty): OK")
e = encode("hello<|endoftext|>world")
eot_id = len(vocab) - 1
print(f"'hello<|endoftext|>world' -> {e} = {[vocab[i].decode() for i in e]}: <|endoftext|> is id {eot_id}, "
      f"one token ({e.count(eot_id)} occurrence)")
e_plain = encode("hello<|endoftext|>world", allow_special=False)
print(f"with specials disabled (as for untrusted user text): {len(e_plain)} ordinary tokens {[vocab[i].decode() for i in e_plain]}")
e = encode("naïve 😀")
print(f"'naïve 😀' -> {[vocab[i] for i in e]}  (byte tokens; '😀' alone is {len('😀'.encode())} bytes)")
print(f"decoding one emoji byte alone: {decode([e[-1]], vocab)!r} (U+FFFD: half a character is not text)")

# %%
# With Hugging Face `tokenizers`: the same algorithm (byte-level BPE, GPT-2 pre-tokenization), trained in Rust.
section("with Hugging Face tokenizers: same text, same vocabulary size")
hf = Tokenizer(models.BPE())
hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
hf.decoder = decoders.ByteLevel()
t = time.perf_counter()
hf.train_from_iterator([train_text], trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIALS,
                                                         initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                         show_progress=False))
print(f"~ training took {time.perf_counter() - t:.1f} s")
hf_val = hf.encode(val_text).ids
print(f"HF vocabulary {hf.get_vocab_size()}; validation {len(hf_val):,} tokens = {len(hf_val) / len(val_text):.3f} "
      f"tokens/char; round trip: {hf.decode(hf_val) == val_text}")
# HF stores tokens as printable stand-ins for bytes (space -> 'Ġ'); decoding each id gives the plain string to compare.
hf_strings = {hf.decode([i]) for i in range(hf.get_vocab_size())}
my_strings = {vocab[i].decode("utf-8", errors="replace") for i in range(256, 256 + len(merges))}
print(f"merged tokens in both vocabularies: {len(my_strings & hf_strings):,} of {len(my_strings):,} "
      f"({len(my_strings & hf_strings) / len(my_strings):.0%})")
print(f"'ROMEO: But soft' -> mine {[vocab[i].decode() for i in encode('ROMEO: But soft')]}, "
      f"HF {hf.encode('ROMEO: But soft').tokens}")
assert abs(len(hf_val) - len(val_ids)) / len(val_ids) < 0.02  # same algorithm: token counts within 2%
print("token counts on validation within 2% of each other: OK")

# %%
# With tiktoken: GPT-2's tokenizer (50,257 tokens, trained on web text) and two newer OpenAI vocabularies.
# Vocabulary names and contents: VERIFY (as of 2026-12) in the tiktoken README.
section("with tiktoken: tokens per character on different kinds of text")
TEXTS = {
    "Shakespeare (validation)": val_text[:5_000],
    "modern English": (
        "The deployment failed at three in the morning because the database migration locked the users table for "
        "eleven minutes. We rolled back, added an index concurrently, and shipped the fix the next day. "
        "Nobody was paged twice, which is the real success metric for an on-call rotation."
    ),
    "French": (
        "Le déploiement a échoué à trois heures du matin parce que la migration de la base de données a verrouillé "
        "la table des utilisateurs pendant onze minutes. Nous avons annulé, ajouté un index, puis livré le correctif "
        "le lendemain."
    ),
    "Hindi": (
        "डेटाबेस माइग्रेशन ने उपयोगकर्ता तालिका को ग्यारह मिनट तक लॉक कर दिया, इसलिए सुबह तीन बजे तैनाती विफल हो गई। "
        "हमने बदलाव वापस लिया, एक इंडेक्स जोड़ा और अगले दिन सुधार भेज दिया।"
    ),
    "Python code": (
        "def moving_average(values: list[float], window: int) -> list[float]:\n"
        "    if window <= 0:\n"
        "        raise ValueError(\"window must be positive\")\n"
        "    out = []\n"
        "    for i in range(len(values) - window + 1):\n"
        "        out.append(sum(values[i : i + window]) / window)\n"
        "    return out\n"
    ),
    "numbers": "Invoice 48213: 3 items at 1299.99 each, total 3899.97, due 2026-12-31; ref 0071234567; "
               "pi 3.14159265, e 2.71828182, 1234 + 5678 = 6912.",
}
encoders = {"mine (2k, Shakespeare)": lambda s: encode(s), "HF BPE (2k, Shakespeare)": lambda s: hf.encode(s).ids}
for name in ("gpt2", "cl100k_base", "o200k_base"):
    enc_t = tiktoken.get_encoding(name)
    encoders[f"{name} ({enc_t.n_vocab // 1000}k)"] = lambda s, e=enc_t: e.encode(s, disallowed_special=())
tpc = {k: [len(f(s)) / len(s) for s in TEXTS.values()] for k, f in encoders.items()}
print(f"{'tokens per character':28s}" + "".join(f"{k[:13]:>14s}" for k in TEXTS))
for k, row in tpc.items():
    print(f"{k:28s}" + "".join(f"{v:14.3f}" for v in row))
gpt2 = tiktoken.get_encoding("gpt2")
cl100k = tiktoken.get_encoding("cl100k_base")
print(f"Hindi: {len(TEXTS['Hindi'])} characters = {len(TEXTS['Hindi'].encode())} UTF-8 bytes "
      f"({len(TEXTS['Hindi'].encode()) / len(TEXTS['Hindi']):.2f} bytes/char); French "
      f"{len(TEXTS['French'].encode()) / len(TEXTS['French']):.2f} bytes/char")
for s in ["1234", "12345", " 1234", " 12345", "2026", " 3899.97", " 1000000"]:
    print(f"{s!r:12s} gpt2 {[gpt2.decode([i]) for i in gpt2.encode(s)]!s:28s} "
          f"cl100k {[cl100k.decode([i]) for i in cl100k.encode(s)]!s:30s} mine {[vocab[i].decode() for i in encode(s)]}")

# %%
# Key plot: tokens per character by text type and tokenizer.
fig, ax = plt.subplots(figsize=(11, 4.3), dpi=110)
width = 0.8 / len(tpc)
hatches = ["", "//", "..", "xx", "\\\\"]
for j, ((name, row), h) in enumerate(zip(tpc.items(), hatches)):
    ax.bar(np.arange(len(TEXTS)) + (j - (len(tpc) - 1) / 2) * width, row, width, label=name, hatch=h)
ax.set_xticks(range(len(TEXTS)), list(TEXTS))
ax.set_ylabel("tokens per character (lower = cheaper)")
ax.set_title("The same text costs very different token counts: a tokenizer is cheap on the text it was trained on")
ax.legend(fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(IMG / "f1_3_tokens_per_char.png", dpi=110, bbox_inches="tight")
plt.show()
plt.close(fig)

# %%
# Try this (not graded):
# - VOCAB_SIZE = 500 and 8_000: plot validation tokens/char against vocabulary size.
# - Remove the pre-tokenization (train on the raw byte string): which strange tokens appear (e.g. 'e,\n')?
# - Train on the French text repeated 100 times and encode the Hindi: what happens to tokens/char?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
