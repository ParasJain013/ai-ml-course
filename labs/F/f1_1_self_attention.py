# %% [markdown]
# # F1.1 Scaled dot-product self-attention, multi-head attention and causal masking, from scratch — lab
# Lesson: lessons/F/f1_1_self_attention.md
# Run: uv run python labs/F/f1_1_self_attention.py   (CPU, defaults: ~15 s; uses data/tiny_shakespeare/, which the
#      E2 labs downloaded, and downloads it, ~1.1 MB, if it is missing)
# GPU: no

# %%
from __future__ import annotations

import math
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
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
OUT = ROOT / "outputs" / "f1_1"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "F" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (T4). This lab is small; the defaults fit the laptop CPU
# in well under a minute, and GPU_SCALE only makes the "cheating" experiment longer and wider.
GPU_SCALE = False
D_CHEAT = 128 if GPU_SCALE else 64  # width of the one-layer model in the cheating experiment
STEPS_CHEAT = 2_000 if GPU_SCALE else 400
BLOCK = 64  # characters per training window
BATCH = 32
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Data: tiny Shakespeare, as characters (only the cheating experiment at the end uses it).
section("data")
TS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
ts_path = DATA / "tiny_shakespeare" / "input.txt"
if not ts_path.exists():
    ts_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {TS_URL}")
    urllib.request.urlretrieve(TS_URL, ts_path)
text = ts_path.read_text(encoding="utf-8")
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
ids = torch.tensor([stoi[c] for c in text])
n_train = int(0.9 * len(ids))
train_ids, val_ids = ids[:n_train], ids[n_train:]  # contiguous split: the last 10% is validation
print(f"tiny Shakespeare: {len(text):,} characters, vocabulary {len(chars)}; "
      f"train {len(train_ids):,}, validation {len(val_ids):,}")

# %%
# Worked example by hand: 3 tokens, d_model = d_k = 2, one head.
section("worked example by hand: 3 tokens, d_k = 2")
X_hand = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # (T, d_model) = (3, 2): three token vectors
W_q = np.array([[1.0, 0.0], [1.0, 1.0]])  # (d_model, d_k)
W_k = np.eye(2)  # (d_model, d_k)
W_v = np.array([[1.0, 0.0], [0.0, 2.0]])  # (d_model, d_v)
Q_h, K_h, V_h = X_hand @ W_q, X_hand @ W_k, X_hand @ W_v  # each (3, 2)
print(f"Q = X W_q = {Q_h.tolist()}")
print(f"K = X W_k = {K_h.tolist()}")
print(f"V = X W_v = {V_h.tolist()}")
S_h = Q_h @ K_h.T  # (3, 3): row i = query i against every key
print(f"Q K^T = {S_h.tolist()}")
S_scaled = S_h / math.sqrt(2)
print(f"divided by sqrt(d_k) = sqrt(2): {np.round(S_scaled, 4).tolist()}")


def softmax(Z: FloatArray) -> FloatArray:
    """Softmax over the last axis, stable (C1.4). Any shape -> same shape. exp(-inf) = 0."""
    Z = Z - Z.max(axis=-1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=-1, keepdims=True)


A_full = softmax(S_scaled)
print(f"no mask: weights = {np.round(A_full, 4).tolist()}")
print(f"no mask: output = weights V = {np.round(A_full @ V_h, 4).tolist()}")
M_hand = np.triu(np.full((3, 3), -np.inf), k=1)  # (3, 3): -inf above the diagonal, 0 on and below it
print(f"causal mask M = {M_hand.tolist()}")
A_causal = softmax(S_scaled + M_hand)
print(f"causal: weights = {np.round(A_causal, 4).tolist()}")
print(f"causal: output = weights V = {np.round(A_causal @ V_h, 4).tolist()}")

# %%
# From scratch in NumPy: attention for a batch, a causal mask, one self-attention head, then multi-head attention.
section("from scratch: attention, causal mask, multi-head in NumPy")


def causal_mask(T: int) -> FloatArray:
    """Additive causal mask. -> (T, T): 0 where key j <= query i, -inf where j > i (the future)."""
    return np.triu(np.full((T, T), -np.inf), k=1)


def attention(Q: FloatArray, K: FloatArray, V: FloatArray, mask: FloatArray | None = None) -> FloatArray:
    """Scaled dot-product attention. Q (..., T, d_k), K (..., T, d_k), V (..., T, d_v), mask (T, T) -> (..., T, d_v)."""
    d_k = Q.shape[-1]
    S = Q @ np.swapaxes(K, -1, -2) / math.sqrt(d_k)  # (..., T, T): row i = query i against every key
    if mask is not None:
        S = S + mask  # BEFORE the softmax: masked scores become -inf, so their weights become exactly 0
    A = softmax(S)  # (..., T, T), every row sums to 1
    return A @ V  # (..., T, d_v)


def self_attention_head(X: FloatArray, W_q: FloatArray, W_k: FloatArray, W_v: FloatArray,
                        causal: bool = True) -> FloatArray:
    """One head: Q, K, V all projected from the same X. X (B, T, d_model), W_q/W_k (d_model, d_k),
    W_v (d_model, d_v) -> (B, T, d_v)."""
    B, T, _ = X.shape
    Q, K, V = X @ W_q, X @ W_k, X @ W_v  # (B, T, d_k), (B, T, d_k), (B, T, d_v)
    out = attention(Q, K, V, causal_mask(T) if causal else None)
    assert out.shape == (B, T, W_v.shape[1]), out.shape
    return out


def split_heads(X: FloatArray, n_heads: int) -> FloatArray:
    """(B, T, d_model) -> (B, n_heads, T, d_model / n_heads)."""
    B, T, d = X.shape
    return X.reshape(B, T, n_heads, d // n_heads).transpose(0, 2, 1, 3)


def merge_heads(X: FloatArray) -> FloatArray:
    """(B, n_heads, T, d_k) -> (B, T, n_heads * d_k): the inverse of split_heads."""
    B, h, T, d_k = X.shape
    return X.transpose(0, 2, 1, 3).reshape(B, T, h * d_k)


def multi_head_attention(X: FloatArray, W_q: FloatArray, W_k: FloatArray, W_v: FloatArray, W_o: FloatArray,
                         n_heads: int, causal: bool = True) -> FloatArray:
    """Multi-head self-attention. X (B, T, d), W_q/W_k/W_v/W_o (d, d) -> (B, T, d)."""
    B, T, d = X.shape
    assert d % n_heads == 0, "d_model must divide evenly into heads"
    Q = split_heads(X @ W_q, n_heads)  # (B, h, T, d_k)
    K = split_heads(X @ W_k, n_heads)  # (B, h, T, d_k)
    V = split_heads(X @ W_v, n_heads)  # (B, h, T, d_k)
    assert Q.shape == (B, n_heads, T, d // n_heads), Q.shape
    heads = attention(Q, K, V, causal_mask(T) if causal else None)  # (B, h, T, d_k): h attentions in parallel
    out = merge_heads(heads) @ W_o  # (B, T, d): concatenate the heads, then mix them
    assert out.shape == (B, T, d), out.shape
    return out


# The hand example through the batched function: same numbers.
out_hand = self_attention_head(X_hand[None], W_q, W_k, W_v, causal=True)  # (1, 3, 2)
print(f"self_attention_head on the hand example: {np.round(out_hand[0], 4).tolist()}")

B_, T_, D_, H_ = 2, 5, 8, 2
X_ = rng.normal(size=(B_, T_, D_))
Wq_, Wk_, Wv_, Wo_ = (rng.normal(0, 1 / math.sqrt(D_), (D_, D_)) for _ in range(4))
print(f"X {X_.shape} -> Q, K, V {(X_ @ Wq_).shape} -> split into {H_} heads {split_heads(X_ @ Wq_, H_).shape}")
print(f"scores per head (B, h, T, T) = {(split_heads(X_ @ Wq_, H_) @ np.swapaxes(split_heads(X_ @ Wk_, H_), -1, -2)).shape}")
mha_np = multi_head_attention(X_, Wq_, Wk_, Wv_, Wo_, H_)
print(f"multi-head output {mha_np.shape}")
assert np.allclose(merge_heads(split_heads(X_, H_)), X_)
print("merge_heads(split_heads(X)) == X: OK")
# Causality test: change the last token; the outputs at positions 1..T-1 must not move.
X_changed = X_.copy()
X_changed[:, -1] += 10.0
mha_changed = multi_head_attention(X_changed, Wq_, Wk_, Wv_, Wo_, H_)
print(f"change token {T_}: max change at positions 1..{T_ - 1} = {np.abs(mha_changed - mha_np)[:, :-1].max():.1e}, "
      f"at position {T_} = {np.abs(mha_changed - mha_np)[:, -1].max():.4f}")

# %%
# With PyTorch: the same function on tensors, checked against F.scaled_dot_product_attention and
# nn.MultiheadAttention after copying our weights into it. float64 everywhere, so tolerances can be tight.
section("with PyTorch: scaled_dot_product_attention and nn.MultiheadAttention")


def mha_torch(x: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor, W_o: torch.Tensor,
              n_heads: int) -> torch.Tensor:
    """Causal multi-head self-attention, the NumPy code ported. x (B, T, d), W_* (d, d) -> (B, T, d)."""
    B, T, d = x.shape
    q, k, v = (
        (x @ W).view(B, T, n_heads, d // n_heads).transpose(1, 2) for W in (W_q, W_k, W_v)
    )  # each (B, h, T, d_k)
    s = q @ k.transpose(-1, -2) / math.sqrt(d // n_heads)  # (B, h, T, T)
    s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1), float("-inf"))
    out = torch.softmax(s, dim=-1) @ v  # (B, h, T, d_k)
    return out.transpose(1, 2).reshape(B, T, d) @ W_o  # (B, T, d)


x_t = torch.tensor(X_)
Ws = [torch.tensor(W) for W in (Wq_, Wk_, Wv_, Wo_)]
mine = mha_torch(x_t, *Ws, H_)
np.testing.assert_allclose(mine.numpy(), mha_np, rtol=1e-6, atol=1e-8)
print("PyTorch port matches NumPy: OK")

# 1) The fused kernel: give it the same per-head q, k, v.
q_, k_, v_ = ((x_t @ W).view(B_, T_, H_, D_ // H_).transpose(1, 2) for W in Ws[:3])
sdpa = F.scaled_dot_product_attention(q_, k_, v_, is_causal=True)  # (B, h, T, d_k)
fused = sdpa.transpose(1, 2).reshape(B_, T_, D_) @ Ws[3]
np.testing.assert_allclose(fused.numpy(), mha_np, rtol=1e-6, atol=1e-8)
print("matches F.scaled_dot_product_attention(is_causal=True): OK")

# 2) nn.MultiheadAttention. It stores W_q, W_k, W_v stacked in one in_proj_weight of shape (3d, d), each in the
# nn.Linear layout (d_out, d_in), so it computes x @ W^T: we copy our (d_in, d_out) matrices transposed.
# Layout VERIFY (as of 2026-12) in the PyTorch docs for your version.
torch_mha = nn.MultiheadAttention(D_, H_, bias=False, batch_first=True, dtype=torch.float64)
print(f"nn.MultiheadAttention: in_proj_weight {tuple(torch_mha.in_proj_weight.shape)}, "
      f"out_proj.weight {tuple(torch_mha.out_proj.weight.shape)}")
with torch.no_grad():
    torch_mha.in_proj_weight.copy_(torch.cat([Ws[0].T, Ws[1].T, Ws[2].T], dim=0))
    torch_mha.out_proj.weight.copy_(Ws[3].T)
bool_mask = torch.triu(torch.ones(T_, T_, dtype=torch.bool), diagonal=1)  # True = NOT allowed to attend
theirs, _ = torch_mha(x_t, x_t, x_t, attn_mask=bool_mask, need_weights=False)
np.testing.assert_allclose(theirs.detach().numpy(), mha_np, rtol=1e-6, atol=1e-8)
print("matches nn.MultiheadAttention with copied weights: OK")

# %%
# Experiment 1: why divide by sqrt(d_k). Random q and k with unit-variance entries, d_k = 256, 64 keys per query.
section("experiment 1: softmax saturation without the sqrt(d_k) scaling")
D_K, N_KEYS, N_QUERIES = 256, 64, 2_000
q_rand = rng.normal(size=(N_QUERIES, D_K))
k_rand = rng.normal(size=(N_KEYS, D_K))
raw = q_rand @ k_rand.T  # (N_QUERIES, N_KEYS)
A_raw, A_scaled = softmax(raw), softmax(raw / math.sqrt(D_K))
for name, S, A in [("unscaled", raw, A_raw), ("scaled", raw / math.sqrt(D_K), A_scaled)]:
    ent = -(A * np.log(A + 1e-300)).sum(-1)
    jac = A * (1 - A)  # diagonal of the softmax Jacobian: d alpha_j / d s_j = alpha_j (1 - alpha_j)
    print(f"{name:8s}: score std {S.std():6.2f}; largest weight per row: mean {A.max(-1).mean():.3f}, "
          f"rows with max > 0.99: {(A.max(-1) > 0.99).mean():.3f}; entropy {ent.mean():.3f} nats "
          f"(uniform = ln {N_KEYS} = {math.log(N_KEYS):.3f}); mean d alpha_j/d s_j {jac.mean():.2e}")

# %%
# Experiment 2: attention has no notion of order. Shuffle the tokens of X (no mask): the outputs are shuffled the
# same way and otherwise unchanged (permutation-equivariant). With the causal mask that is no longer true.
section("experiment 2: permutation test")
perm = rng.permutation(T_)
out_plain = multi_head_attention(X_, Wq_, Wk_, Wv_, Wo_, H_, causal=False)
out_perm = multi_head_attention(X_[:, perm], Wq_, Wk_, Wv_, Wo_, H_, causal=False)
print(f"permutation {perm.tolist()}")
print(f"no mask: max |attn(X[perm]) - attn(X)[perm]| = {np.abs(out_perm - out_plain[:, perm]).max():.1e}")
out_c = multi_head_attention(X_, Wq_, Wk_, Wv_, Wo_, H_, causal=True)
out_c_perm = multi_head_attention(X_[:, perm], Wq_, Wk_, Wv_, Wo_, H_, causal=True)
print(f"causal: max |attn(X[perm]) - attn(X)[perm]| = {np.abs(out_c_perm - out_c[:, perm]).max():.4f}")

# %%
# Experiment 3: remove the mask and the model cheats. A one-layer character model: token embedding + learned position
# embedding (F1.2 explains why it is needed) -> one causal multi-head self-attention layer with a residual -> a linear
# head. Trained twice, with and without the causal mask, on next-character prediction.
section("experiment 3: the model cheats without the causal mask")


class OneLayerAttnLM(nn.Module):
    """Characters -> logits. idx (B, T) int -> (B, T, V)."""

    def __init__(self, vocab: int, d: int, n_heads: int, block: int, causal: bool):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(block, d)
        self.qkv, self.proj = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, vocab)
        self.n_heads, self.causal = n_heads, causal

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T))  # (B, T, d)
        q, k, v = self.qkv(x).split(x.shape[-1], dim=-1)  # each (B, T, d)
        q, k, v = (t.view(B, T, self.n_heads, -1).transpose(1, 2) for t in (q, k, v))  # (B, h, T, d_k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)  # (B, h, T, d_k)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, -1))  # (B, T, d)
        return self.head(x)  # (B, T, V)


def get_batch(data: torch.Tensor, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows. -> inputs (BATCH, BLOCK), targets (BATCH, BLOCK) = inputs shifted left by one."""
    starts = torch.randint(0, len(data) - BLOCK - 1, (BATCH,), generator=g).tolist()
    xb = torch.stack([data[s : s + BLOCK] for s in starts])
    yb = torch.stack([data[s + 1 : s + BLOCK + 1] for s in starts])
    return xb, yb


@torch.no_grad()
def evaluate(model: nn.Module, data: torch.Tensor) -> tuple[float, float]:
    """-> (mean loss over all positions, loss at the LAST position only), on 256 fixed windows."""
    g = torch.Generator().manual_seed(123)
    xb, yb = zip(*(get_batch(data, g) for _ in range(256 // BATCH)))
    xb, yb = torch.cat(xb), torch.cat(yb)  # (256, BLOCK) each
    logits = model(xb)  # (256, BLOCK, V)
    every = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1)).item()
    last = F.cross_entropy(logits[:, -1], yb[:, -1]).item()  # the last position has no future to copy from
    return every, last


@torch.no_grad()
def generate(model: nn.Module, prompt: str, n_new: int, g: torch.Generator) -> str:
    """Sample n_new characters at temperature 1, feeding back the model's own outputs (as at inference)."""
    idx = torch.tensor([[stoi[c] for c in prompt]])
    for _ in range(n_new):
        logits = model(idx[:, -BLOCK:])[:, -1]  # (1, V): only the last position predicts the next character
        nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=g)
        idx = torch.cat([idx, nxt], dim=1)
    return "".join(chars[i] for i in idx[0].tolist())


curves: dict[str, list[tuple[int, float, float]]] = {}
models: dict[str, nn.Module] = {}
for causal in (True, False):
    name = "causal mask" if causal else "no mask"
    torch.manual_seed(SEED)
    g = torch.Generator().manual_seed(SEED)
    model = OneLayerAttnLM(len(chars), D_CHEAT, 4, BLOCK, causal)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    curves[name] = []
    for step in range(1, STEPS_CHEAT + 1):
        xb, yb = get_batch(train_ids, g)
        loss = F.cross_entropy(model(xb).reshape(-1, len(chars)), yb.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            curves[name].append((step, *evaluate(model, train_ids)))
    models[name] = model
    tr_all, tr_last = evaluate(model, train_ids)
    va_all, va_last = evaluate(model, val_ids)
    print(f"{name:11s}: train loss {tr_all:.4f} (all positions), {tr_last:.4f} (last position); "
          f"validation {va_all:.4f} (all), {va_last:.4f} (last)")
print(f"for reference: uniform guessing = ln {len(chars)} = {math.log(len(chars)):.4f}")
for name, model in models.items():
    sample = generate(model, "ROMEO:", 80, torch.Generator().manual_seed(SEED))
    print(f"--- sample, {name}:\n{sample}")

# %%
# Key plot: (left) the scaling experiment; (right) the cheating experiment.
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=110)
ax = axes[0]
bins = np.linspace(0, 1, 41)
ax.hist(A_raw.max(-1), bins=bins, alpha=0.6, label=f"unscaled  q.k (std {raw.std():.0f})", hatch="//")
ax.hist(A_scaled.max(-1), bins=bins, alpha=0.6, label=f"scaled  q.k / sqrt(d_k) (std {(raw / 16).std():.1f})")
ax.set_xlabel(f"largest attention weight in a row ({N_KEYS} keys, d_k = {D_K})")
ax.set_ylabel(f"number of rows (of {N_QUERIES})")
ax.set_title("Without the sqrt(d_k) scaling the softmax is\nnearly one-hot: one key takes all the weight")
ax.legend(fontsize=8, loc="upper center")
ax = axes[1]
for (name, c), ls in zip(curves.items(), ["-", "--"]):
    st = [s for s, _, _ in c]
    ax.plot(st, [a for _, a, _ in c], ls=ls, marker="o", ms=3, label=f"{name}: all positions")
    ax.plot(st, [b for _, _, b in c], ls=ls, marker="x", ms=4, label=f"{name}: last position only")
ax.set_ylim(0, 4.5)
ax.set_xlabel("training step")
ax.set_ylabel("train cross-entropy (nats per character)")
ax.set_title("Without the mask the loss collapses by copying the\nnext character, except where there is no next one")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(IMG / "f1_1_scaling_and_cheating.png", dpi=110, bbox_inches="tight")
plt.show()
plt.close(fig)

# %%
# Try this (not graded):
# - Experiment 1 with d_k = 16 and d_k = 1024: how does the unscaled row-max histogram move?
# - Put the mask AFTER the softmax (zero the future weights of A) and check the rows no longer sum to 1.
# - In experiment 3, delete self.pos: can the unmasked model still cheat? Why not?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
