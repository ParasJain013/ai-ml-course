# %% [markdown]
# # F2.4 Decoding (greedy, beam search, temperature, top-k, top-p) and the KV cache — lab
# (The title avoids "coding" followed by a colon: Python reads that pattern in the first two lines as an encoding.)
# Lesson: lessons/F/f2_4_decoding.md
# Run: uv run python labs/F/f2_4_decoding.py   (CPU, defaults: ~4 min; uses data/tiny_shakespeare/ as in F1.4, and
#      GPT-2 small from the Hugging Face cache, ~550 MB, downloaded on first use)
# GPU: no

# %%
from __future__ import annotations

import math
import os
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
import numpy.typing as npt
import regex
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
OUT = ROOT / "outputs" / "f2_4"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "F" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: decoding is cheap; the flag only makes the training run and the speed test bigger. Sized for a T4.
GPU_SCALE = False
VOCAB_SIZE = 2_000
N_LAYER, D_MODEL, N_HEADS = 4, 128, 4  # the F1.4 CPU model
BLOCK = 128
BATCH = 16
STEPS = 2_000 if GPU_SCALE else 500
WARMUP = 50
LR = 2e-3
N_NEW = 20  # tokens generated in the Hugging Face comparisons
SPEED_BLOCK = 2_048 if GPU_SCALE else 1_024  # context of the (untrained) model used for the KV-cache speed test
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand: one logits vector over 5 tokens, through every transform.
section("worked example by hand")
toy_logits = np.array([2.0, 1.0, 0.5, 0.0, -1.0])


def softmax(z: FloatArray) -> FloatArray:
    """Softmax of a logits vector (V,) -> (V,)."""
    e = np.exp(z - z.max())
    return e / e.sum()


print(f"logits {toy_logits.tolist()}")
print(f"softmax:          {np.round(softmax(toy_logits), 4).tolist()}")
for temp in (0.5, 2.0):
    print(f"temperature {temp}:  {np.round(softmax(toy_logits / temp), 4).tolist()}")
k = 2
kth = np.sort(toy_logits)[-k]
print(f"top-k (k={k}):      {np.round(softmax(np.where(toy_logits >= kth, toy_logits, -np.inf)), 4).tolist()}")
p_sorted = np.sort(softmax(toy_logits))[::-1]
print(f"sorted probabilities {np.round(p_sorted, 4).tolist()}, cumulative {np.round(np.cumsum(p_sorted), 4).tolist()}")
top_p = 0.8
n_keep = int(np.searchsorted(np.cumsum(p_sorted), top_p) + 1)  # smallest prefix whose sum reaches top_p
print(f"top-p (p={top_p}): keep the first {n_keep} sorted tokens -> "
      f"{np.round(np.r_[p_sorted[:n_keep] / p_sorted[:n_keep].sum(), np.zeros(5 - n_keep)], 4).tolist()}")
# Beam search by hand on a 2-step tree: step-1 probabilities, then step-2 probabilities given each first token.
step1 = {"A": 0.6, "B": 0.4}
step2 = {"A": {"x": 0.35, "y": 0.35, "z": 0.3}, "B": {"x": 0.9, "y": 0.05, "z": 0.05}}
greedy_path = max(step1, key=step1.get)
greedy_path += max(step2[greedy_path], key=step2[greedy_path].get)
paths = {a + b: step1[a] * step2[a][b] for a in step1 for b in step2[a]}
best = max(paths, key=paths.get)
print(f"greedy picks {greedy_path} with probability {step1[greedy_path[0]] * step2[greedy_path[0]][greedy_path[1]]:.2f}; "
      f"the best 2-token sequence is {best} with {paths[best]:.2f} (beam width 2 finds it)")
# KV cache memory per sequence: 2 (K and V) x layers x KV heads x head size x tokens x bytes per number
print(f"KV cache of this lab's GPT (4 layers, 4 heads x 32, fp32) for 128 tokens: "
      f"2 x 4 x 4 x 32 x 128 x 4 = {2 * 4 * 4 * 32 * 128 * 4:,} bytes")

# %%
# Data and the P6-style model (F1.4's GPT, copied, trained for a short run on tiny Shakespeare).
section("the P6-style model: F1.4's GPT on tiny Shakespeare, with a KV cache")
TS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
ts_path = DATA / "tiny_shakespeare" / "input.txt"
if not ts_path.exists():
    ts_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {TS_URL}")
    urllib.request.urlretrieve(TS_URL, ts_path)
text = ts_path.read_text(encoding="utf-8")
train_text = text[: int(0.9 * len(text))]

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
    counts: Counter[tuple[int, int]] = Counter()
    where: dict[tuple[int, int], set[int]] = {}
    for wi, w in enumerate(words):
        for p in zip(w, w[1:]):
            counts[p] += freqs[wi]
            where.setdefault(p, set()).add(wi)
    vocab = {i: bytes([i]) for i in range(256)}
    merges: list[tuple[int, int]] = []
    for k_ in range(vocab_size - 256 - len(specials)):
        if not counts:
            break
        p = max(counts, key=lambda q: (counts[q], -q[0], -q[1]))
        for wi in where.pop(p):
            w, f = words[wi], freqs[wi]
            for q in zip(w, w[1:]):
                counts[q] -= f
                if counts[q] == 0:
                    del counts[q]
            w = words[wi] = merge(w, p, 256 + k_)
            for q in zip(w, w[1:]):
                counts[q] += f
                where.setdefault(q, set()).add(wi)
        merges.append(p)
        vocab[256 + k_] = vocab[p[0]] + vocab[p[1]]
    for s in specials:
        vocab[len(vocab)] = s.encode("utf-8")
    return merges, vocab


def make_encoder(merges: list[tuple[int, int]]):
    """encode(text) -> ids, merges applied in learned order."""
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


def decode(ids: list[int]) -> str:
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")


merges, vocab = train_bpe(train_text, VOCAB_SIZE, ["<|endoftext|>"])
encode = make_encoder(merges)
tr_ids = torch.tensor(encode(train_text))
V = len(vocab)

KVCache = list[tuple[torch.Tensor, torch.Tensor]]  # one (K, V) pair per layer, each (B, h, T_cached, d_k)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with an optional KV cache. x (B, T, d) -> (B, T, d)."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n_heads = n_heads

    def forward(self, x: torch.Tensor, past: tuple[torch.Tensor, torch.Tensor] | None = None
                ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.n_heads, d // self.n_heads).transpose(1, 2) for t in (q, k, v))  # (B, h, T, d_k)
        if past is not None:  # keys and values of the earlier tokens were computed before: reuse them
            k = torch.cat([past[0], k], dim=2)  # (B, h, T_past + T, d_k)
            v = torch.cat([past[1], v], dim=2)
        # With a cache and one new token, the query is the LAST position: it may see every cached key, so no mask.
        a = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        return self.proj(a.transpose(1, 2).reshape(B, T, d)), (k, v)


class Block(nn.Module):
    """Pre-LN transformer block (F1.2), passing the layer's cache through."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, past=None):
        a, kv = self.attn(self.ln1(x), past)
        x = x + a
        return x + self.mlp(self.ln2(x)), kv


class GPT(nn.Module):
    """Decoder-only transformer (F1.4) with a KV cache. idx (B, T) -> logits (B, T, V), new cache."""

    def __init__(self, vocab_: int, d: int, n_layer: int, n_heads: int, block: int):
        super().__init__()
        self.block = block
        self.tok, self.pos = nn.Embedding(vocab_, d), nn.Embedding(block, d)
        self.blocks = nn.ModuleList(Block(d, n_heads) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor, cache: KVCache | None = None) -> tuple[torch.Tensor, KVCache]:
        T = idx.shape[1]
        start = 0 if cache is None else cache[0][0].shape[2]  # the new tokens' positions continue after the cache
        assert start + T <= self.block, f"{start + T} tokens is longer than the block size {self.block}"
        x = self.tok(idx) + self.pos(torch.arange(start, start + T, device=idx.device))
        new_cache: KVCache = []
        for i, b in enumerate(self.blocks):
            x, kv = b(x, None if cache is None else cache[i])
            new_cache.append(kv)
        return self.head(self.ln_f(x)), new_cache


def lr_at(step: int) -> float:
    """Linear warmup, then cosine decay to 10% of LR. step counts from 0."""
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    progress = (step - WARMUP) / max(1, STEPS - WARMUP)
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


torch.manual_seed(SEED)
model = GPT(V, D_MODEL, N_LAYER, N_HEADS, BLOCK).to(DEVICE)
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                        lr=LR, betas=(0.9, 0.95))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s) / LR)
g = torch.Generator().manual_seed(SEED)
t = time.perf_counter()
for step in range(STEPS):
    starts = torch.randint(0, len(tr_ids) - BLOCK - 1, (BATCH,), generator=g).tolist()
    xb = torch.stack([tr_ids[s : s + BLOCK] for s in starts]).to(DEVICE)
    yb = torch.stack([tr_ids[s + 1 : s + BLOCK + 1] for s in starts]).to(DEVICE)
    loss = F.cross_entropy(model(xb)[0].reshape(-1, V), yb.reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
model.eval()
print(f"{sum(p.numel() for p in model.parameters()):,} parameters, {STEPS} steps; last training loss "
      f"{loss.item():.4f} nats/token")
print(f"~ training: {time.perf_counter() - t:.0f} s")

# %%
# From scratch: every transform works on one logits vector (V,). Decoding loops call them once per new token.
section("from scratch: transforms on a logits vector")


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Divide logits (V,) by T: T < 1 sharpens the softmax, T > 1 flattens it. (T -> 0 is greedy.)"""
    return logits / temperature


def apply_top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k largest logits (V,), set the rest to -inf (probability 0 after the softmax)."""
    kth = torch.topk(logits, k).values[-1]
    return logits.masked_fill(logits < kth, -math.inf)


def apply_top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus: keep the smallest set of most likely tokens whose probabilities sum to at least p. (V,) -> (V,)."""
    sorted_logits, order = torch.sort(logits, descending=True)
    cum = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)  # (V,), increasing to 1
    remove = cum - torch.softmax(sorted_logits, dim=-1) >= p  # mass BEFORE this token already reaches p: drop it
    remove_orig = torch.zeros_like(remove).scatter(0, order, remove)  # back to vocabulary order
    return logits.masked_fill(remove_orig, -math.inf)


def apply_repetition_penalty(logits: torch.Tensor, seen: torch.Tensor, penalty: float) -> torch.Tensor:
    """CTRL-style: for tokens already in the sequence, divide a positive logit by penalty, multiply a negative one."""
    out = logits.clone()
    s = out[seen]
    out[seen] = torch.where(s > 0, s / penalty, s * penalty)
    return out


lg = torch.tensor(toy_logits, dtype=torch.float32)
print(f"toy logits through the torch functions: top-k 2 {[round(v, 4) for v in torch.softmax(apply_top_k(lg, 2), -1).tolist()]}")
print(f"                                         top-p 0.8 {[round(v, 4) for v in torch.softmax(apply_top_p(lg, 0.8), -1).tolist()]}")
print(f"repetition penalty 1.3 on tokens 0 and 4: {[round(v, 4) for v in apply_repetition_penalty(lg, torch.tensor([0, 4]), 1.3).tolist()]}")


@torch.no_grad()
def generate(next_logits, prompt: list[int], n_new: int, *, temperature: float = 1.0, top_k: int | None = None,
             top_p: float | None = None, rep_penalty: float = 1.0, greedy: bool = False,
             g: torch.Generator | None = None) -> list[int]:
    """Autoregressive decoding. next_logits(ids list) -> logits (V,) for the next token."""
    ids = list(prompt)
    for _ in range(n_new):
        logits = next_logits(ids).float()
        if rep_penalty != 1.0:
            logits = apply_repetition_penalty(logits, torch.tensor(sorted(set(ids))), rep_penalty)
        if greedy:
            ids.append(int(logits.argmax()))
            continue
        logits = apply_temperature(logits, temperature)
        if top_k is not None:
            logits = apply_top_k(logits, top_k)
        if top_p is not None:
            logits = apply_top_p(logits, top_p)
        ids.append(int(torch.multinomial(torch.softmax(logits, -1), 1, generator=g)))
    return ids


@torch.no_grad()
def beam_search(next_logprobs, prompt: list[int], n_new: int, width: int, eos: int | None = None,
                alpha: float = 1.0) -> tuple[list[int], list[tuple[float, float, list[int]]]]:
    """Beam search. Keeps the `width` best partial sequences by total log-probability; a sequence that emits `eos`
    is finished and scored by total log-prob / (generated length)^alpha. -> (best ids, finished list)."""
    beams = [(0.0, list(prompt))]  # (total log-prob of the generated tokens, ids)
    finished: list[tuple[float, float, list[int]]] = []  # (normalized score, raw total, ids)
    for _ in range(n_new):
        cands = []
        for total, ids in beams:
            lp = next_logprobs(ids)  # (V,)
            top = torch.topk(lp, 2 * width)  # 2 x width so that, after removing finished ones, width remain
            cands += [(total + v, ids + [i]) for v, i in zip(top.values.tolist(), top.indices.tolist())]
        cands.sort(key=lambda c: -c[0])
        beams = []
        for total, ids in cands:
            if eos is not None and ids[-1] == eos:
                n_gen = len(ids) - len(prompt)
                finished.append((total / n_gen**alpha, total, ids))
            else:
                beams.append((total, ids))
            if len(beams) == width:
                break
    for total, ids in beams:  # unfinished beams at the length limit are scored the same way
        finished.append((total / (len(ids) - len(prompt)) ** alpha, total, ids))
    finished.sort(key=lambda f: -f[0])
    return finished[0][2], finished


def ours_logits(ids: list[int]) -> torch.Tensor:
    return model(torch.tensor([ids[-BLOCK:]], device=DEVICE))[0][0, -1]


prompt_text = "ROMEO:\nWhat light is"
prompt = encode(prompt_text)
print(f"prompt {prompt_text!r} = {len(prompt)} tokens; 40 new tokens from our GPT under each strategy:")
settings = [("greedy", dict(greedy=True)),
            ("greedy + repetition penalty 1.3", dict(greedy=True, rep_penalty=1.3)),
            ("temperature 0.7", dict(temperature=0.7)),
            ("temperature 1.2", dict(temperature=1.2)),
            ("top-k 20 (T = 1)", dict(top_k=20)),
            ("top-p 0.9 (T = 1)", dict(top_p=0.9))]
for name, kw in settings:
    out = generate(ours_logits, prompt, 40, g=torch.Generator().manual_seed(SEED), **kw)
    gen = out[len(prompt):]
    print(f"--- {name} (distinct tokens {len(set(gen))}/40):")
    print(decode(out).replace("\n", " | "))
best_ids, _ = beam_search(lambda ids: torch.log_softmax(ours_logits(ids).float(), -1), prompt, 40, width=4)
gen = best_ids[len(prompt):]
print(f"--- beam search, width 4 (distinct tokens {len(set(gen))}/40):")
print(decode(best_ids).replace("\n", " | "))

# %%
# With Hugging Face: GPT-2 small. Greedy and beam search are deterministic, so the token ids must match exactly;
# sampling matches too when both draw with torch.multinomial from the same seed (VERIFY as of 2026-12: this relies on
# the order of Hugging Face's logits processors, temperature then top-k then top-p).
section("with Hugging Face: GPT-2 small, generate() against ours")
hf_tok = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").to(DEVICE).eval()
PAD = hf_tok.eos_token_id


def gpt2_logits(ids: list[int]) -> torch.Tensor:
    return gpt2(torch.tensor([ids], device=DEVICE)).logits[0, -1]


g_prompt = hf_tok("The meaning of life is")["input_ids"]
x = torch.tensor([g_prompt], device=DEVICE)
checks = []
mine = generate(gpt2_logits, g_prompt, N_NEW, greedy=True)
hf = gpt2.generate(x, do_sample=False, max_new_tokens=N_NEW, pad_token_id=PAD)[0].tolist()
checks.append(("greedy", mine == hf))
print(f"greedy: {hf_tok.decode(mine)!r}")
mine = generate(gpt2_logits, g_prompt, N_NEW, greedy=True, rep_penalty=1.3)
hf = gpt2.generate(x, do_sample=False, max_new_tokens=N_NEW, repetition_penalty=1.3, pad_token_id=PAD)[0].tolist()
checks.append(("greedy + repetition penalty 1.3", mine == hf))
print(f"greedy + repetition penalty 1.3: {hf_tok.decode(mine)!r}")
mine, _ = beam_search(lambda ids: torch.log_softmax(gpt2_logits(ids).float(), -1), g_prompt, N_NEW, width=4)
hf = gpt2.generate(x, do_sample=False, num_beams=4, max_new_tokens=N_NEW, pad_token_id=PAD)[0].tolist()
checks.append(("beam search, width 4", mine == hf))
print(f"beam 4: {hf_tok.decode(mine)!r}")
torch.manual_seed(SEED)
hf = gpt2.generate(x, do_sample=True, temperature=0.8, top_k=50, top_p=0.9, max_new_tokens=N_NEW,
                   pad_token_id=PAD)[0].tolist()
torch.manual_seed(SEED)  # the same global generator state for our draws
mine = generate(gpt2_logits, g_prompt, N_NEW, temperature=0.8, top_k=50, top_p=0.9)
checks.append(("sampling, T 0.8, top-k 50, top-p 0.9, seed 0", mine == hf))
print(f"sampled: {hf_tok.decode(mine)!r}")
for name, ok in checks:
    print(f"token ids identical to Hugging Face, {name}: {'OK' if ok else 'MISMATCH'}")
assert all(ok for _, ok in checks)

# Length normalization: end a beam at the first full stop, so finished beams have different lengths.
STOP = hf_tok.encode(".")[0]
for alpha in (0.0, 0.5, 1.0):
    best_ids, fin = beam_search(lambda ids: torch.log_softmax(gpt2_logits(ids).float(), -1), g_prompt, 30, width=4,
                                eos=STOP, alpha=alpha)
    n_gen = len(best_ids) - len(g_prompt)
    print(f"beam 4, stop at '.', alpha {alpha}: {n_gen} new tokens, total log-prob "
          f"{next(f[1] for f in fin if f[2] == best_ids):.3f}: {hf_tok.decode(best_ids[len(g_prompt):])!r}")

# %%
# Key plot, part 1: GPT-2's next-token distribution after a prompt, before and after each transform.
with torch.no_grad():
    logits_gpt2 = gpt2_logits(hf_tok("My favourite food is")["input_ids"]).float()
probs = torch.softmax(logits_gpt2, -1)
top20 = torch.topk(probs, 20).indices
panels = [("softmax (T = 1)", torch.softmax(logits_gpt2, -1)),
          ("temperature 0.5", torch.softmax(apply_temperature(logits_gpt2, 0.5), -1)),
          ("temperature 1.5", torch.softmax(apply_temperature(logits_gpt2, 1.5), -1)),
          ("top-k 5", torch.softmax(apply_top_k(logits_gpt2, 5), -1)),
          ("top-p 0.5", torch.softmax(apply_top_p(logits_gpt2, 0.5), -1))]
section("next-token distribution after 'My favourite food is' (GPT-2)")
for name, pr in panels:
    entropy = -(pr[pr > 0] * pr[pr > 0].log()).sum().item()
    print(f"{name:<16} top token {hf_tok.decode([int(pr.argmax())])!r} p={pr.max().item():.3f}; "
          f"tokens with p > 0: {int((pr > 0).sum()):,}; mass in top 20: {pr[top20].sum().item():.3f}; "
          f"entropy {entropy:.3f} nats")

# %%
# The KV cache: identical logits, then speed. Each step feeds ONE new token and reuses every earlier key and value.
section("KV cache: identical outputs, then speed")


@torch.no_grad()
def greedy_uncached(m: GPT, prompt_ids: list[int], n_new: int) -> tuple[list[int], list[torch.Tensor]]:
    """Recompute the whole sequence every step. -> (ids, last-position logits per step)."""
    ids, all_logits = list(prompt_ids), []
    for _ in range(n_new):
        logits = m(torch.tensor([ids], device=DEVICE))[0][0, -1]
        all_logits.append(logits)
        ids.append(int(logits.argmax()))
    return ids, all_logits


@torch.no_grad()
def greedy_cached(m: GPT, prompt_ids: list[int], n_new: int) -> tuple[list[int], list[torch.Tensor]]:
    """Prefill the prompt once, then feed only the newest token with the cache."""
    ids = list(prompt_ids)
    logits, cache = m(torch.tensor([ids], device=DEVICE))  # prefill: the whole prompt in one pass
    all_logits = []
    for _ in range(n_new):
        last = logits[0, -1]
        all_logits.append(last)
        ids.append(int(last.argmax()))
        logits, cache = m(torch.tensor([[ids[-1]]], device=DEVICE), cache)  # decode: 1 token in, (1, 1, V) out
    return ids, all_logits


n_new = BLOCK - len(prompt)
ids_u, lg_u = greedy_uncached(model, prompt, n_new)
ids_c, lg_c = greedy_cached(model, prompt, n_new)
max_diff = max((a - b).abs().max().item() for a, b in zip(lg_u, lg_c))
print(f"our trained GPT, {n_new} greedy tokens: ids identical {ids_u == ids_c}; max |logit difference| {max_diff:.1e}")
assert ids_u == ids_c and max_diff < 1e-4  # float32 sums in a different order: tiny differences, same argmax
_, cache = model(torch.tensor([ids_c[:-1]], device=DEVICE))
print(f"cache after {len(ids_c) - 1} tokens: {len(cache)} layers x (K, V), each {tuple(cache[0][0].shape)} "
      f"= {sum(k.numel() + v.numel() for k, v in cache) * 4:,} bytes in fp32")

torch.manual_seed(SEED)
speed_model = GPT(V, D_MODEL, N_LAYER, N_HEADS, SPEED_BLOCK).to(DEVICE).eval()  # untrained: speed only
marks = [64, 128, 256, 512, SPEED_BLOCK]


@torch.no_grad()
def time_steps(cached: bool) -> dict[int, float]:
    """Generate SPEED_BLOCK - 1 tokens from a 1-token prompt; -> tokens per second around each length in marks."""
    ids = [0]
    cache = None
    times = []
    for _ in range(SPEED_BLOCK - 1):
        t_ = time.perf_counter()
        if cached:
            logits, cache = speed_model(torch.tensor([ids[-1:]], device=DEVICE), cache)
        else:
            logits, _ = speed_model(torch.tensor([ids], device=DEVICE))
        ids.append(int(logits[0, -1].argmax()))
        times.append(time.perf_counter() - t_)
    return {m: 1 / np.mean(times[max(0, m - 33) : m - 1]) for m in marks}  # mean over the 32 steps before m


t = time.perf_counter()
speed_c = time_steps(True)
speed_u = time_steps(False)
print(f"~ speed test: {time.perf_counter() - t:.0f} s")
for m_ in marks:
    print(f"~ sequence length {m_:5d}: without cache {speed_u[m_]:7.1f} tokens/s, with cache {speed_c[m_]:7.1f} tokens/s "
          f"({speed_c[m_] / speed_u[m_]:.1f}x)")

# %%
# KV-cache memory for 7B-class models at a 32k context (fp16, 2 bytes). Architecture numbers: VERIFY (as of 2026-12)
# against each model's published config.json.
section("KV-cache memory: 7B-class models at 32k tokens")


def kv_bytes(n_layers: int, n_kv_heads: int, d_head: int, seq_len: int, bytes_per: int) -> int:
    """2 (K and V) x layers x KV heads x head size x tokens x bytes, for ONE sequence."""
    return 2 * n_layers * n_kv_heads * d_head * seq_len * bytes_per


GiB = 2**30
weights = 7e9 * 2
for name, nl, nkv, dh in [("32 layers, 32 KV heads x 128 (Llama-2-7B-like)", 32, 32, 128),
                          ("32 layers, 8 KV heads x 128 (Mistral-7B-like, GQA)", 32, 8, 128)]:
    kv = kv_bytes(nl, nkv, dh, 32_768, 2)
    print(f"{name}: {kv / GiB:.1f} GiB per 32k-token sequence; on an 80 GiB GPU after {weights / GiB:.1f} GiB of fp16 "
          f"weights: {int((80 * GiB - weights) // kv)} sequences fit")

# %%
# Key plot: (left) the five distributions; (right) tokens per second against sequence length.
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=90, width_ratios=[1.4, 1])
ax = axes[0]
xs = np.arange(20)
width = 0.16
for j, (name, pr) in enumerate(panels):
    ax.bar(xs + (j - 2) * width, pr[top20].numpy(), width, label=name)
ax.set_xticks(xs, [repr(hf_tok.decode([int(i)]))[1:-1] for i in top20], rotation=60, fontsize=7)
ax.set_ylabel("probability")
ax.set_title("GPT-2 after 'My favourite food is': each transform reshapes the same logits")
ax.legend(fontsize=7)
ax = axes[1]
ax.plot(marks, [speed_u[m_] for m_ in marks], "o-", label="no cache: recompute all T tokens")
ax.plot(marks, [speed_c[m_] for m_ in marks], "s-", label="KV cache: one new token")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("sequence length (tokens)")
ax.set_ylabel("tokens per second (log)")
ax.set_title("Without a cache, each step gets slower as T grows")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(IMG / "f2_4_decoding_and_cache.png", dpi=90, bbox_inches="tight")
plt.show()
plt.close(fig)

# %%
# Try this (not graded):
# - Sample 10 continuations at temperature 1.5 and at 0.3: count distinct tokens and repeated 3-grams.
# - Beam width 1, 2, 8 on GPT-2 with N_NEW = 40: does the best beam get more repetitive as the width grows?
# - Add top-p after temperature 2.0 and before it: which order does Hugging Face use, and why does it matter?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
