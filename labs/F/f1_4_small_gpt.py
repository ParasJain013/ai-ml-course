# %% [markdown]
# # F1.4 Training a small GPT: tiny on CPU, scaled up on a free GPU — lab
# Lesson: lessons/F/f1_4_small_gpt.md
# Run: uv run python labs/F/f1_4_small_gpt.py   (CPU, defaults: ~4 min; uses data/tiny_shakespeare/, downloading it,
#      ~1.1 MB, if missing)
# GPU: helpful. GPU_SCALE = True (6 layers, d 384, block 256, ~11.5M parameters, fp16) on a free T4: VERIFY the time
#      on your session; budget 30 minutes.

# %%
from __future__ import annotations

import math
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
OUT = ROOT / "outputs" / "f1_4"  # scratch figures, gitignored; checkpoints would go here too (never committed)
IMG = ROOT / "lessons" / "F" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4, 16 GB, fp16 only: no bf16 on a T4;
# VERIFY the GPU you are given). Defaults fit the laptop CPU in < 5 min.
GPU_SCALE = False
VOCAB_SIZE = 2_000  # BPE vocabulary (F1.3), the same at both sizes so the losses stay comparable
N_LAYER = 6 if GPU_SCALE else 4
D_MODEL = 384 if GPU_SCALE else 128
N_HEADS = 6 if GPU_SCALE else 4
BLOCK = 256 if GPU_SCALE else 128  # context length in tokens
BATCH = 64 if GPU_SCALE else 16
STEPS = 5_000 if GPU_SCALE else 800
WARMUP = 200 if GPU_SCALE else 80  # linear warmup steps, then cosine decay to 10% of LR
LR = 1e-3 if GPU_SCALE else 2e-3
DROPOUT = 0.1 if GPU_SCALE else 0.0  # the CPU run is too short to overfit
EVAL_EVERY = 250 if GPU_SCALE else 100
OVERFIT_STEPS = 200
USE_AMP = GPU_SCALE and DEVICE == "cuda"  # fp16 autocast + gradient scaler (C4.2)
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}, mixed precision {USE_AMP}")

# %%
# Data: tiny Shakespeare, last 10% as validation (contiguous). The character bigram baseline from E2.1, recomputed.
section("data and the bigram baseline")
TS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
ts_path = DATA / "tiny_shakespeare" / "input.txt"
if not ts_path.exists():
    ts_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {TS_URL}")
    urllib.request.urlretrieve(TS_URL, ts_path)
text = ts_path.read_text(encoding="utf-8")
split = int(0.9 * len(text))
train_text, val_text = text[:split], text[split:]
chars = sorted(set(text))
ci = {c: i for i, c in enumerate(chars)}
counts = np.ones((len(chars), len(chars)))  # add-one smoothing
for a, b in zip(train_text, train_text[1:]):
    counts[ci[a], ci[b]] += 1
logp = np.log(counts / counts.sum(1, keepdims=True))
bigram = -np.mean([logp[ci[a], ci[b]] for a, b in zip(val_text, val_text[1:])])
print(f"train {len(train_text):,} characters, validation {len(val_text):,}")
print(f"character bigram (add-one), validation: {bigram:.4f} nats/char")

# %%
# Tokenizer: the F1.3 byte-level BPE, copied, trained on the train split only.
section("tokenizer: byte-level BPE from F1.3, train split only")
# from labs/F/f1_3_bpe_tokenization.py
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
    for k in range(vocab_size - 256 - len(specials)):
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
    for s in specials:
        vocab[len(vocab)] = s.encode("utf-8")
    return merges, vocab


def make_encoder(merges: list[tuple[int, int]]):
    """encode(text) -> ids, merges applied in learned order (no special tokens needed in this lab)."""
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
va_ids = torch.tensor(encode(val_text))
V = len(vocab)
assert decode(va_ids.tolist()) == val_text
print(f"vocabulary {V}; train {len(tr_ids):,} tokens, validation {len(va_ids):,} tokens "
      f"({len(va_ids) / len(val_text):.3f} tokens/char); round trip on validation: OK")

# %%
# Worked example by hand: inputs and targets, the initial loss, converting nats per token to nats per character,
# and the learning-rate schedule.
section("worked example by hand")
toy = encode("ROMEO: But soft")
print(f"tokens {toy} = {[decode([i]) for i in toy]}")
print(f"block of 4: inputs x = {toy[:4]}, targets y = {toy[1:5]} (y[t] = x[t + 1]: 4 predictions from one window)")
print(f"initial loss for a uniform guess over V = {V}: ln {V} = {math.log(V):.4f} nats/token")
print(f"example conversion: 3.90 nats/token x {len(va_ids) / len(val_text):.3f} tokens/char = "
      f"{3.90 * len(va_ids) / len(val_text):.4f} nats/char (vs bigram {bigram:.4f})")


def lr_at(step: int) -> float:
    """Linear warmup to LR over WARMUP steps, then cosine decay to 0.1 LR at STEPS. step counts from 0."""
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    progress = (step - WARMUP) / max(1, STEPS - WARMUP)  # 0 -> 1
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


print("learning rate at step " + ", ".join(f"{s}: {lr_at(s):.2e}" for s in (0, WARMUP // 2 - 1, WARMUP - 1,
                                                                             (WARMUP + STEPS) // 2, STEPS - 1)))

# %%
# The model, built from the F1.1 and F1.2 parts.
section("the model: shapes and parameter count")


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention (F1.1). x (B, T, d) -> (B, T, d)."""

    def __init__(self, d: int, n_heads: int, dropout: float):
        super().__init__()
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n_heads, self.dropout = n_heads, dropout
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)  # each (B, T, d)
        q, k, v = (t.view(B, T, self.n_heads, d // self.n_heads).transpose(1, 2) for t in (q, k, v))  # (B, h, T, d_k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.proj_drop(self.proj(a.transpose(1, 2).reshape(B, T, d)))  # (B, T, d)


class Block(nn.Module):
    """Pre-LN transformer block (F1.2). x (B, T, d) -> (B, T, d)."""

    def __init__(self, d: int, n_heads: int, dropout: float):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_heads, dropout)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    """Decoder-only transformer. idx (B, T) token ids -> logits (B, T, V)."""

    def __init__(self, vocab: int, d: int, n_layer: int, n_heads: int, block: int, dropout: float):
        super().__init__()
        self.block = block
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(block, d)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(d, n_heads, dropout) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight  # weight tying: the output layer reuses the (V, d) embedding matrix
        self.apply(self._init)
        for name, p in self.named_parameters():  # GPT-2: scale the projections that write into the residual stream
            if name.endswith("attn.proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor, trace: bool = False) -> torch.Tensor:
        B, T = idx.shape
        assert T <= self.block, f"sequence of {T} tokens is longer than the block size {self.block}"
        x = self.drop(self.tok(idx) + self.pos(torch.arange(T, device=idx.device)))  # (B, T, d)
        if trace:
            print(f"  idx {tuple(idx.shape)} -> token + position embeddings {tuple(x.shape)}")
        for i, b in enumerate(self.blocks):
            x = b(x)
            if trace and i == 0:
                print(f"  after block 1 {tuple(x.shape)} (every block keeps the shape)")
        logits = self.head(self.ln_f(x))  # (B, T, V)
        if trace:
            print(f"  final LayerNorm, LM head -> logits {tuple(logits.shape)}")
        return logits


def get_batch(data: torch.Tensor, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random contiguous windows. -> x (BATCH, BLOCK), y (BATCH, BLOCK), y = x shifted left by one token."""
    starts = torch.randint(0, len(data) - BLOCK - 1, (BATCH,), generator=g).tolist()
    x = torch.stack([data[s : s + BLOCK] for s in starts])
    y = torch.stack([data[s + 1 : s + BLOCK + 1] for s in starts])
    return x.to(DEVICE), y.to(DEVICE)


def count_params(n_layer: int, d: int, vocab: int, block: int) -> int:
    """F1.2's formula: blocks 12 d^2 + 13 d each, tied embedding V d, positions T d, final LN 2 d."""
    return n_layer * (12 * d * d + 13 * d) + vocab * d + block * d + 2 * d


torch.manual_seed(SEED)
model = GPT(V, D_MODEL, N_LAYER, N_HEADS, BLOCK, DROPOUT).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())  # the tied matrix is counted once
assert n_params == count_params(N_LAYER, D_MODEL, V, BLOCK)
print(f"{N_LAYER} layers, d {D_MODEL}, {N_HEADS} heads (d_k {D_MODEL // N_HEADS}), block {BLOCK}, V {V}")
print(f"parameters {n_params:,} (formula agrees); token embedding = LM head {V * D_MODEL:,}, "
      f"blocks {N_LAYER * (12 * D_MODEL**2 + 13 * D_MODEL):,}")
g = torch.Generator().manual_seed(SEED)
xb, yb = get_batch(tr_ids, g)
print("shape trace:")
with torch.no_grad():
    logits = model(xb, trace=True)
    init_loss = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1)).item()
print(f"initial loss {init_loss:.4f} (ln V = {math.log(V):.4f})")

# Causality test: change the last token of a window; the logits at every earlier position must not change.
with torch.no_grad():
    model.eval()
    x2 = xb[:1].clone()
    x2[0, -1] = (x2[0, -1] + 1) % V
    diff = (model(x2) - model(xb[:1])).abs().amax(dim=-1)[0]  # (T,)
    model.train()
print(f"causality: change token {BLOCK}; max logit change at positions 1..{BLOCK - 1}: {diff[:-1].max().item():.1e}, "
      f"at position {BLOCK}: {diff[-1].item():.4f}")

# %%
# Overfit one batch first (C4.3): if the loss does not head to 0, something is broken before any real training.
section(f"overfit one batch: {OVERFIT_STEPS} steps on the same {BATCH} x {BLOCK} tokens")


def make_optimizer(m: nn.Module, lr: float) -> torch.optim.AdamW:
    """AdamW with weight decay on matrices (dim >= 2) only; biases, LayerNorm and nothing else decay-free."""
    decay = [p for p in m.parameters() if p.dim() >= 2]
    no_decay = [p for p in m.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95))


torch.manual_seed(SEED)
probe = GPT(V, D_MODEL, N_LAYER, N_HEADS, BLOCK, 0.0).to(DEVICE)
opt = make_optimizer(probe, 1e-3)
for step in range(1, OVERFIT_STEPS + 1):
    loss = F.cross_entropy(probe(xb).reshape(-1, V), yb.reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step in (1, 50, 100, OVERFIT_STEPS):
        print(f"step {step:3d}: loss {loss.item():.4f}")
del probe, opt

# %%
# Training: AdamW, warmup + cosine, gradient clipping, validation in nats per character.
section(f"training: {STEPS} steps of {BATCH} x {BLOCK} tokens")


@torch.no_grad()
def evaluate(m: nn.Module) -> tuple[float, float]:
    """All non-overlapping validation blocks. -> (nats per token, nats per character)."""
    m.eval()
    n = (len(va_ids) - 1) // BLOCK
    x = va_ids[: n * BLOCK].view(n, BLOCK)
    y = va_ids[1 : n * BLOCK + 1].view(n, BLOCK)
    total = 0.0
    for i in range(0, n, 32):
        lg = m(x[i : i + 32].to(DEVICE)).float()
        total += F.cross_entropy(lg.reshape(-1, V), y[i : i + 32].reshape(-1).to(DEVICE), reduction="sum").item()
    m.train()
    n_chars = len(decode(y.reshape(-1).tolist()))  # characters covered by the predicted tokens
    return total / y.numel(), total / n_chars


torch.manual_seed(SEED)
g = torch.Generator().manual_seed(SEED)
model = GPT(V, D_MODEL, N_LAYER, N_HEADS, BLOCK, DROPOUT).to(DEVICE)
opt = make_optimizer(model, LR)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s) / LR)
scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
train_curve: list[float] = []
val_curve: list[tuple[int, float, float]] = []
grad_norms: list[float] = []
t_train = time.perf_counter()
for step in range(1, STEPS + 1):
    xb, yb = get_batch(tr_ids, g)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
        loss = F.cross_entropy(model(xb).reshape(-1, V), yb.reshape(-1))
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)  # clip the true gradients, not the scaled ones
    grad_norms.append(nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    scaler.step(opt)
    scaler.update()
    sched.step()
    train_curve.append(loss.item())
    if step % EVAL_EVERY == 0 or step == 1:
        vt, vc = evaluate(model)
        val_curve.append((step, vt, vc))
        print(f"step {step:4d}: lr {lr_at(step - 1):.2e}, train {np.mean(train_curve[-EVAL_EVERY:]):.4f} nats/token, "
              f"val {vt:.4f} nats/token = {vc:.4f} nats/char")
print(f"~ training: {time.perf_counter() - t_train:.0f} s")
print(f"gradient norm before clipping: median {np.median(grad_norms):.3f}; clipped (> 1) on "
      f"{np.mean(np.array(grad_norms) > 1):.0%} of steps")
vt, vc = val_curve[-1][1:]
print(f"validation nats per character: bigram {bigram:.4f} | GPT {vc:.4f}  "
      f"(perplexity per token {math.exp(vt):.1f}, bits per character {vc / math.log(2):.3f})")

# %%
section("sampling with temperature")


@torch.no_grad()
def generate(m: nn.Module, prompt: str, n_new: int, temperature: float, g: torch.Generator) -> str:
    """Autoregressive sampling: feed the last BLOCK tokens, sample one token from softmax(logits / temperature)."""
    m.eval()
    idx = torch.tensor([encode(prompt)], device=DEVICE)
    for _ in range(n_new):
        logits = m(idx[:, -BLOCK:])[:, -1].float()  # (1, V): only the last position's prediction is used
        probs = torch.softmax(logits / temperature, dim=-1).cpu()
        idx = torch.cat([idx, torch.multinomial(probs, 1, generator=g).to(DEVICE)], dim=1)
    m.train()
    return decode(idx[0].tolist())


for temp in (0.8, 1.0):
    print(f"--- temperature {temp}:")
    print(generate(model, "ROMEO:", 60, temp, torch.Generator().manual_seed(SEED)))

# %%
# Key plot: loss curves in nats per character, with the bigram baseline; the learning-rate schedule underneath.
tpc = len(va_ids) / len(val_text)  # tokens per character, to put the train loss in the same unit
fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8, 5.5), dpi=110, height_ratios=[3, 1], sharex=True)
w = 20
smooth = np.convolve(train_curve, np.ones(w) / w, mode="valid") * tpc
ax.plot(range(w, len(train_curve) + 1), smooth, label="train (20-step mean, x tokens/char)")
ax.plot([s for s, _, _ in val_curve], [c for _, _, c in val_curve], "o--", label="validation")
ax.axhline(bigram, color="grey", ls=":", label=f"character bigram {bigram:.2f}")
ax.set_ylim(1.0, 3.5)
ax.set_ylabel("cross-entropy (nats per character)")
ax.set_title(f"A {n_params / 1e6:.2f}M-parameter GPT passes the bigram within ~100 steps "
             f"and reaches {vc:.2f} nats/char")
ax.legend()
ax2.plot(range(STEPS), [lr_at(s) for s in range(STEPS)])
ax2.set_xlabel("training step")
ax2.set_ylabel("learning rate")
fig.tight_layout()
fig.savefig(IMG / "f1_4_gpt_loss.png", dpi=110, bbox_inches="tight")
plt.show()
plt.close(fig)

# %%
# Try this (not graded):
# - Untie the head (delete the weight-tying line): parameter count and validation loss after the same steps?
# - WARMUP = 0 with LR = 3e-3: how do the first 50 steps look, and the gradient-norm list?
# - Evaluate with BLOCK // 4 tokens of context (slice the validation blocks): how much does context buy?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
