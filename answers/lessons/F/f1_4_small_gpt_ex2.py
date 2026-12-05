# %% [markdown]
# # F1.4 exercise 2 — solution: RoPE instead of learned positions, and how much context buys
# Run: uv run python answers/lessons/F/f1_4_small_gpt_ex2.py   (CPU, ~7 min: two training runs at the lab's settings)

# %%
from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import regex
import torch
import torch.nn.functional as F
from torch import nn

SEED = 0
torch.manual_seed(SEED)
torch.set_num_threads(4)
T0 = time.perf_counter()
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "f1_4"
OUT.mkdir(parents=True, exist_ok=True)
VOCAB_SIZE, N_LAYER, D_MODEL, N_HEADS, BLOCK, BATCH = 2_000, 4, 128, 4, 128, 16
STEPS, WARMUP, LR = 800, 80, 2e-3


def section(name: str) -> None:
    print(f"\n== {name} ==")


text = (ROOT / "data" / "tiny_shakespeare" / "input.txt").read_text(encoding="utf-8")
split = int(0.9 * len(text))
train_text, val_text = text[:split], text[split:]

# from labs/F/f1_4_small_gpt.py (tokenizer, unchanged)
PAT = regex.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")


def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(text, vocab_size, specials):
    chunk_freq = Counter(PAT.findall(text))
    words = [list(ch.encode("utf-8")) for ch in chunk_freq]
    freqs = list(chunk_freq.values())
    counts, where = Counter(), {}
    for wi, w in enumerate(words):
        for p in zip(w, w[1:]):
            counts[p] += freqs[wi]
            where.setdefault(p, set()).add(wi)
    vocab = {i: bytes([i]) for i in range(256)}
    merges = []
    for k in range(vocab_size - 256 - len(specials)):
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
    for s in specials:
        vocab[len(vocab)] = s.encode("utf-8")
    return merges, vocab


merges, vocab = train_bpe(train_text, VOCAB_SIZE, ["<|endoftext|>"])
rank = {p: i for i, p in enumerate(merges)}
cache: dict[str, list[int]] = {}


def encode_chunk(chunk):
    if chunk not in cache:
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            p = min(zip(ids, ids[1:]), key=lambda q: rank.get(q, len(rank)))
            if p not in rank:
                break
            ids = merge(ids, p, 256 + rank[p])
        cache[chunk] = ids
    return cache[chunk]


def encode(t):
    return [i for ch in PAT.findall(t) for i in encode_chunk(ch)]


def decode(ids):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")


tr_ids, va_ids, V = torch.tensor(encode(train_text)), torch.tensor(encode(val_text)), len(vocab)


# %%
# RoPE for tensors (B, h, T, d_k): the F1.2 NumPy version rewritten with torch ops.
def rope_t(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Rotate pairs (even, odd) of the last axis by position * theta_i. x (B, h, T, d_k) -> same shape."""
    T, d = x.shape[-2:]
    theta = base ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)  # (d/2,)
    ang = torch.arange(T, dtype=torch.float32)[:, None] * theta  # (T, d/2)
    cos, sin = ang.cos(), ang.sin()
    xe, xo = x[..., 0::2], x[..., 1::2]
    return torch.stack([xe * cos - xo * sin, xe * sin + xo * cos], dim=-1).flatten(-2)  # re-interleave pairs


class Block(nn.Module):
    def __init__(self, d, n_heads, use_rope):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n_heads, self.use_rope = n_heads, use_rope

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.n_heads, -1).transpose(1, 2) for t in (q, k, v))
        if self.use_rope:
            q, k = rope_t(q), rope_t(k)  # queries and keys only, after projection, before the dot product
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, d))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, use_rope: bool):
        super().__init__()
        self.tok = nn.Embedding(V, D_MODEL)
        self.pos = None if use_rope else nn.Embedding(BLOCK, D_MODEL)
        self.blocks = nn.ModuleList(Block(D_MODEL, N_HEADS, use_rope) for _ in range(N_LAYER))
        self.ln_f, self.head = nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, V, bias=False)
        self.head.weight = self.tok.weight
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * N_LAYER))

    def forward(self, idx):
        x = self.tok(idx)
        if self.pos is not None:
            x = x + self.pos(torch.arange(idx.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


def lr_at(s):
    if s < WARMUP:
        return LR * (s + 1) / WARMUP
    return LR * (0.1 + 0.45 * (1 + math.cos(math.pi * (s - WARMUP) / (STEPS - WARMUP))))


@torch.no_grad()
def nats_per_char(m, block):
    """Non-overlapping validation windows of `block` tokens: each window starts with no context."""
    m.eval()
    n = (len(va_ids) - 1) // block
    x, y = va_ids[: n * block].view(n, block), va_ids[1 : n * block + 1].view(n, block)
    tot = sum(F.cross_entropy(m(x[i : i + 64]).reshape(-1, V), y[i : i + 64].reshape(-1), reduction="sum").item()
              for i in range(0, n, 64))
    m.train()
    return tot / len(decode(y.reshape(-1).tolist()))


def train(use_rope: bool) -> nn.Module:
    torch.manual_seed(SEED)
    g = torch.Generator().manual_seed(SEED)
    m = GPT(use_rope)
    decay = [p for p in m.parameters() if p.dim() >= 2]
    no_decay = [p for p in m.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=LR, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s) / LR)
    for _ in range(STEPS):
        s = torch.randint(0, len(tr_ids) - BLOCK - 1, (BATCH,), generator=g).tolist()
        xb = torch.stack([tr_ids[i : i + BLOCK] for i in s])
        yb = torch.stack([tr_ids[i + 1 : i + BLOCK + 1] for i in s])
        loss = F.cross_entropy(m(xb).reshape(-1, V), yb.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
    return m


# %%
section("(a) learned positions vs RoPE, lab settings (800 steps)")
models = {}
for use_rope in (False, True):
    name = "RoPE" if use_rope else "learned positions"
    t = time.perf_counter()
    models[name] = train(use_rope)
    n_p = sum(p.numel() for p in models[name].parameters())
    print(f"{name:17s}: parameters {n_p:,}; validation {nats_per_char(models[name], BLOCK):.4f} nats/char "
          f"(~ {time.perf_counter() - t:.0f} s)")

# %%
section("(b) validation nats/char against context length (non-overlapping windows)")
blocks = [8, 16, 32, 64, 128]
curves = {name: [nats_per_char(m, b) for b in blocks] for name, m in models.items()}
for name, c in curves.items():
    print(f"{name:17s}: " + "  ".join(f"{b}: {v:.4f}" for b, v in zip(blocks, c)))
fig, ax = plt.subplots(figsize=(6, 4), dpi=110)
for (name, c), mk in zip(curves.items(), "os"):
    ax.plot(blocks, c, marker=mk, label=name)
ax.set_xscale("log", base=2)
ax.set_xlabel("window length in tokens (log scale)")
ax.set_ylabel("validation nats per character")
ax.set_title("Most of the gain comes from the first ~16 tokens")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "ex2_context.png", dpi=110)
plt.close(fig)
print(f"~ elapsed: {time.perf_counter() - T0:.0f} s")
