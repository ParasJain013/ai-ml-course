# %% [markdown]
# # F1.2 The transformer block: residuals, LayerNorm, MLP, positional encodings — lab
# Lesson: lessons/F/f1_2_transformer_block.md
# Run: uv run python labs/F/f1_2_transformer_block.py   (CPU, defaults: ~2 min; uses data/tiny_shakespeare/,
#      downloading it, ~1.1 MB, if it is missing)
# GPU: no (GPU_SCALE only lengthens the pre-LN / post-LN training comparison)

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
from scipy.special import erf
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
OUT = ROOT / "outputs" / "f1_2"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "F" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (T4). Defaults fit the laptop CPU in < 5 min.
GPU_SCALE = False
N_DEEP = 12  # blocks in the pre-LN / post-LN stacks
D_DEEP = 128 if GPU_SCALE else 64  # width of those stacks
STEPS_DEEP = 2_000 if GPU_SCALE else 300  # training steps per variant
LR_DEEP = 3e-3  # peak learning rate, no warmup unless stated (at 1e-3 all three train alike)
WARMUP_DEEP = 100  # warmup steps for the "post-LN with warmup" run
BLOCK = 64
BATCH = 16
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Data: tiny Shakespeare as characters (used by the pre-LN / post-LN training comparison).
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
train_ids = ids[: int(0.9 * len(ids))]
print(f"{len(text):,} characters, vocabulary {len(chars)}, train {len(train_ids):,}")

# %%
# Worked example by hand: LayerNorm, GELU, a sinusoidal encoding, a RoPE rotation, a parameter count.
section("worked example by hand")
x_hand = np.array([1.0, 2.0, 3.0, 6.0])  # (d,) = (4,): one token's vector
mu = x_hand.mean()
var = ((x_hand - mu) ** 2).mean()  # population variance: divide by d, not d - 1
x_norm = (x_hand - mu) / np.sqrt(var + 1e-5)
print(f"LayerNorm of {x_hand.tolist()}: mean {mu:.4f}, variance {var:.4f}, std {math.sqrt(var):.4f}")
print(f"  normalized = {np.round(x_norm, 4).tolist()} (mean {x_norm.mean():.4f}, variance {x_norm.var():.4f})")
for z in (-2.0, -0.5, 0.0, 1.0, 3.0):
    print(f"GELU({z:+.1f}) = {z:+.1f} * Phi({z:+.1f}) = {z * 0.5 * (1 + erf(z / math.sqrt(2))):+.4f}   "
          f"ReLU = {max(z, 0.0):+.1f}")
# Sinusoidal encoding, d = 4: dimension pairs (0, 1) and (2, 3) use frequencies 1 and 1/100.
for pos in (0, 1, 2):
    pe = [math.sin(pos), math.cos(pos), math.sin(pos / 100), math.cos(pos / 100)]
    print(f"PE(pos={pos}) = {np.round(pe, 4).tolist()}")


def rotate2(v: FloatArray, angle: float) -> FloatArray:
    """Rotate a 2-D vector counter-clockwise by angle (radians). v (2,) -> (2,)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


q2, k2, th = np.array([1.0, 2.0]), np.array([3.0, 1.0]), math.pi / 2  # theta = 90 degrees per position, for hand maths
print(f"RoPE, d = 2, theta = 90 deg: q = {q2.tolist()}, k = {k2.tolist()}, unrotated q.k = {q2 @ k2:.0f}")
for i, j in [(1, 0), (2, 1), (5, 4), (0, 0), (3, 3), (0, 1)]:
    qi, kj = rotate2(q2, i * th), rotate2(k2, j * th)
    print(f"  q at {i}: {np.round(qi, 4).tolist()}, k at {j}: {np.round(kj, 4).tolist()}, "
          f"score {qi @ kj:+.4f}  (offset i - j = {i - j})")
d_, V_, L_, T_ctx = 128, 2_000, 4, 128
per_block = 12 * d_**2 + 13 * d_
print(f"parameters, d = {d_}, V = {V_}, {L_} blocks, block size {T_ctx}: per block 12 d^2 + 13 d = {per_block:,}; "
      f"blocks {L_ * per_block:,}; token embedding V d = {V_ * d_:,}; positions {T_ctx * d_:,}; final LN {2 * d_}; "
      f"total {L_ * per_block + V_ * d_ + T_ctx * d_ + 2 * d_:,}")

# %%
# From scratch in NumPy: LayerNorm, GELU, the MLP, and a whole pre-LN block, checked against PyTorch.
section("from scratch: LayerNorm, GELU, and a pre-LN block in NumPy vs PyTorch")


def layer_norm(X: FloatArray, gamma: FloatArray, beta: FloatArray, eps: float = 1e-5) -> FloatArray:
    """Normalize each token over its d features. X (..., d), gamma/beta (d,) -> (..., d)."""
    mu = X.mean(axis=-1, keepdims=True)  # (..., 1): one mean per token
    var = ((X - mu) ** 2).mean(axis=-1, keepdims=True)  # (..., 1): population variance
    return gamma * (X - mu) / np.sqrt(var + eps) + beta


def gelu(X: FloatArray) -> FloatArray:
    """Exact GELU, x * Phi(x) with Phi the standard normal CDF. Any shape -> same shape."""
    return X * 0.5 * (1.0 + erf(X / math.sqrt(2.0)))


def softmax(Z: FloatArray) -> FloatArray:
    """Stable softmax over the last axis (C1.4)."""
    Z = Z - Z.max(axis=-1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=-1, keepdims=True)


def mha_np(X: FloatArray, p: dict[str, FloatArray], n_heads: int) -> FloatArray:
    """Causal multi-head self-attention with biases (from labs/F/f1_1_self_attention.py). X (B, T, d) -> (B, T, d)."""
    B, T, d = X.shape
    Q, K, V = (
        (X @ p[f"W_{n}"] + p[f"b_{n}"]).reshape(B, T, n_heads, d // n_heads).transpose(0, 2, 1, 3) for n in "qkv"
    )  # each (B, h, T, d_k)
    S = Q @ K.transpose(0, 1, 3, 2) / math.sqrt(d // n_heads) + np.triu(np.full((T, T), -np.inf), k=1)
    out = (softmax(S) @ V).transpose(0, 2, 1, 3).reshape(B, T, d)  # (B, T, d)
    return out @ p["W_o"] + p["b_o"]


def mlp_np(X: FloatArray, p: dict[str, FloatArray]) -> FloatArray:
    """Position-wise MLP: d -> 4d -> GELU -> d, the same weights at every position. X (B, T, d) -> (B, T, d)."""
    return gelu(X @ p["W_1"] + p["b_1"]) @ p["W_2"] + p["b_2"]


def block_np(X: FloatArray, p: dict[str, FloatArray], n_heads: int, pre_ln: bool = True) -> FloatArray:
    """One transformer block. Pre-LN: x + f(LN(x)). Post-LN: LN(x + f(x)). X (B, T, d) -> (B, T, d)."""
    if pre_ln:
        X = X + mha_np(layer_norm(X, p["g1"], p["be1"]), p, n_heads)  # residual path 1
        return X + mlp_np(layer_norm(X, p["g2"], p["be2"]), p)  # residual path 2
    X = layer_norm(X + mha_np(X, p, n_heads), p["g1"], p["be1"])
    return layer_norm(X + mlp_np(X, p), p["g2"], p["be2"])


class Block(nn.Module):
    """Transformer block in PyTorch. x (B, T, d) -> (B, T, d)."""

    def __init__(self, d: int, n_heads: int, pre_ln: bool = True):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n_heads, self.pre_ln = n_heads, pre_ln

    def attn(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.n_heads, -1).transpose(1, 2) for t in (q, k, v))  # (B, h, T, d_k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(a.transpose(1, 2).reshape(B, T, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_ln:
            x = x + self.attn(self.ln1(x))
            return x + self.mlp(self.ln2(x))
        x = self.ln1(x + self.attn(x))
        return self.ln2(x + self.mlp(x))


def block_params_np(blk: Block) -> dict[str, FloatArray]:
    """Copy a PyTorch block's weights out in the course layout W (d_in, d_out): nn.Linear stores (d_out, d_in)."""
    d = blk.proj.weight.shape[0]
    Wqkv, bqkv = blk.qkv.weight.detach().numpy(), blk.qkv.bias.detach().numpy()
    p = {f"W_{n}": Wqkv[i * d : (i + 1) * d].T for i, n in enumerate("qkv")}
    p |= {f"b_{n}": bqkv[i * d : (i + 1) * d] for i, n in enumerate("qkv")}
    p |= {"W_o": blk.proj.weight.detach().numpy().T, "b_o": blk.proj.bias.detach().numpy()}
    p |= {"W_1": blk.mlp[0].weight.detach().numpy().T, "b_1": blk.mlp[0].bias.detach().numpy()}
    p |= {"W_2": blk.mlp[2].weight.detach().numpy().T, "b_2": blk.mlp[2].bias.detach().numpy()}
    p |= {"g1": blk.ln1.weight.detach().numpy(), "be1": blk.ln1.bias.detach().numpy()}
    p |= {"g2": blk.ln2.weight.detach().numpy(), "be2": blk.ln2.bias.detach().numpy()}
    return p


X_ = rng.normal(size=(2, 6, 16))  # (B, T, d)
ln_t = nn.LayerNorm(16, dtype=torch.float64)
with torch.no_grad():
    ln_t.weight.copy_(torch.tensor(rng.normal(size=16)))
    ln_t.bias.copy_(torch.tensor(rng.normal(size=16)))
np.testing.assert_allclose(
    layer_norm(X_, ln_t.weight.detach().numpy(), ln_t.bias.detach().numpy()),
    ln_t(torch.tensor(X_)).detach().numpy(), rtol=1e-6, atol=1e-8,
)
print("layer_norm matches nn.LayerNorm: OK")
np.testing.assert_allclose(gelu(X_), F.gelu(torch.tensor(X_)).numpy(), rtol=1e-6, atol=1e-8)
print("gelu matches F.gelu (exact, erf form): OK")
for pre in (True, False):
    torch.manual_seed(SEED)
    blk = Block(16, 4, pre_ln=pre).double()
    with torch.no_grad():  # random LayerNorm parameters, so the check also covers gamma and beta
        for ln in (blk.ln1, blk.ln2):
            ln.weight.normal_()
            ln.bias.normal_()
    np.testing.assert_allclose(block_np(X_, block_params_np(blk), 4, pre_ln=pre),
                               blk(torch.tensor(X_)).detach().numpy(), rtol=1e-6, atol=1e-8)
    print(f"{'pre-LN' if pre else 'post-LN'} block: NumPy matches PyTorch: OK; X {X_.shape} -> {X_.shape}")

# %%
# Positional encodings. Sinusoidal (added to the embeddings once) and RoPE (applied to q and k in every layer).
section("positional encodings: sinusoidal and RoPE")


def sinusoidal_pe(T: int, d: int) -> FloatArray:
    """PE[pos, 2i] = sin(pos / 10000^(2i/d)), PE[pos, 2i+1] = cos(same). -> (T, d)."""
    pos = np.arange(T)[:, None]  # (T, 1)
    freq = 10000.0 ** (-np.arange(0, d, 2) / d)  # (d/2,): frequency of dimension pair i
    pe = np.zeros((T, d))
    pe[:, 0::2] = np.sin(pos * freq)  # (T, d/2)
    pe[:, 1::2] = np.cos(pos * freq)
    return pe


def rope(X: FloatArray, base: float = 10000.0) -> FloatArray:
    """Rotate each pair (x_2i, x_2i+1) of every position by pos * theta_i. X (..., T, d), d even -> same shape."""
    T, d = X.shape[-2:]
    theta = base ** (-np.arange(0, d, 2) / d)  # (d/2,)
    ang = np.arange(T)[:, None] * theta  # (T, d/2): angle for position m, pair i
    cos, sin = np.cos(ang), np.sin(ang)
    x_even, x_odd = X[..., 0::2], X[..., 1::2]  # (..., T, d/2) each
    out = np.empty_like(X)
    out[..., 0::2] = x_even * cos - x_odd * sin  # 2-D rotation of each pair, as in rotate2
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out


def rope_complex(X: FloatArray, base: float = 10000.0) -> FloatArray:
    """The same rotation written with complex numbers: pair -> x_2i + i x_2i+1, multiply by e^{i m theta}."""
    T, d = X.shape[-2:]
    theta = base ** (-np.arange(0, d, 2) / d)
    z = (X[..., 0::2] + 1j * X[..., 1::2]) * np.exp(1j * np.arange(T)[:, None] * theta)
    return np.stack([z.real, z.imag], axis=-1).reshape(X.shape)


PE = sinusoidal_pe(128, 64)
print(f"sinusoidal PE {PE.shape}; every entry in [-1, 1]: {bool(np.abs(PE).max() <= 1)}; "
      f"|PE[pos]|^2 = d/2 = {(PE**2).sum(-1)[:3].round(4).tolist()}")
print(f"PE[pos] . PE[pos + 5] for pos = 0, 20, 90: "
      f"{[round(float(PE[p] @ PE[p + 5]), 4) for p in (0, 20, 90)]} (depends only on the offset 5)")
T_r, d_r = 32, 16
q_one, k_one = rng.normal(size=d_r), rng.normal(size=d_r)
Qr = rope(np.tile(q_one, (T_r, 1)))  # the SAME query vector placed at every position 0..T-1, then rotated
Kr = rope(np.tile(k_one, (T_r, 1)))
np.testing.assert_allclose(Qr, rope_complex(np.tile(q_one, (T_r, 1))), rtol=1e-6, atol=1e-8)
print("rope (pairwise rotation) matches the complex-number form: OK")
scores = Qr @ Kr.T  # (T, T): score(q at i, k at j)
diag_spread = max(np.ptp(np.diagonal(scores, offset=o)) for o in range(-T_r + 1, T_r))
print(f"RoPE: score(q at i, k at j) for i, j in 0..{T_r - 1}: largest spread along any diagonal i - j = const: "
      f"{diag_spread:.1e}")
print(f"  offset 0: {scores[0, 0]:.4f} {scores[7, 7]:.4f} {scores[20, 20]:.4f}; "
      f"offset 3: {scores[3, 0]:.4f} {scores[10, 7]:.4f} {scores[23, 20]:.4f}; unrotated q.k = {q_one @ k_one:.4f}")
pe_r = sinusoidal_pe(T_r, d_r)
s_add = (q_one + pe_r) @ (k_one + pe_r).T  # learned-free toy: add PE to the vectors, then dot
print(f"additive sinusoidal PE, same test: largest spread along a diagonal {max(np.ptp(np.diagonal(s_add, o)) for o in range(-T_r + 1, T_r)):.4f} "
      f"(not purely relative)")
norms_before = np.linalg.norm(np.tile(q_one, (T_r, 1)), axis=-1)
print(f"RoPE keeps vector lengths: max | |rope(q)| - |q| | = {np.abs(np.linalg.norm(Qr, axis=-1) - norms_before).max():.1e}")

# %%
# Permutation check, now with positions: with learned or sinusoidal positions added, shuffling the tokens no longer
# just shuffles the outputs (compare with F1.1, experiment 2).
section("positions break the permutation symmetry")
torch.manual_seed(SEED)
blk = Block(16, 4).double()
x_p = torch.tensor(rng.normal(size=(1, 6, 16)))
perm = torch.tensor([3, 0, 5, 1, 4, 2])
pe6 = torch.tensor(sinusoidal_pe(6, 16))


def attn_only(x: torch.Tensor) -> torch.Tensor:
    """The block's attention without the causal mask, so only positions can tell order."""
    B, T, d = x.shape
    q, k, v = (t.view(B, T, 4, -1).transpose(1, 2) for t in blk.qkv(x).split(d, dim=-1))
    return blk.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, d))


with torch.no_grad():
    d_no = (attn_only(x_p[:, perm]) - attn_only(x_p)[:, perm]).abs().max().item()
    d_pe = (attn_only(x_p[:, perm] + pe6) - attn_only(x_p + pe6)[:, perm]).abs().max().item()
print(f"no positions: max |f(x[perm]) - f(x)[perm]| = {d_no:.1e}; with sinusoidal PE added: {d_pe:.4f}")

# %%
# Pre-LN vs post-LN, 12 blocks deep. (a) Gradient norm of each block's parameters at initialization, on one batch of
# characters. (b) Short training runs without warmup, and post-LN with warmup.
section(f"pre-LN vs post-LN: {N_DEEP} blocks, d = {D_DEEP}")


class CharStack(nn.Module):
    """Character LM: embeddings + learned positions -> N blocks -> (final LN for pre-LN) -> head. (B, T) -> (B, T, V)."""

    def __init__(self, vocab: int, d: int, n_layer: int, pre_ln: bool):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(BLOCK, d)
        self.blocks = nn.ModuleList(Block(d, 4, pre_ln) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d) if pre_ln else nn.Identity()  # post-LN already ends in a LayerNorm
        self.head = nn.Linear(d, vocab)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


def get_batch(g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    s = torch.randint(0, len(train_ids) - BLOCK - 1, (BATCH,), generator=g).tolist()
    return (torch.stack([train_ids[i : i + BLOCK] for i in s]), torch.stack([train_ids[i + 1 : i + BLOCK + 1] for i in s]))


grad_norms: dict[str, list[float]] = {}
xb, yb = get_batch(torch.Generator().manual_seed(SEED))
for pre in (True, False):
    name = "pre-LN" if pre else "post-LN"
    torch.manual_seed(SEED)
    m = CharStack(len(chars), D_DEEP, N_DEEP, pre)
    F.cross_entropy(m(xb).reshape(-1, len(chars)), yb.reshape(-1)).backward()
    grad_norms[name] = [math.sqrt(sum(float(p.grad.pow(2).sum()) for p in b.parameters())) for b in m.blocks]
    g = grad_norms[name]
    print(f"{name:7s} gradient norm per block at init, block 1 -> {N_DEEP}: {[round(v, 3) for v in g]}")
    print(f"        last / first = {g[-1] / g[0]:.2f}")

freq = torch.bincount(train_ids, minlength=len(chars)).double() / len(train_ids)
print(f"unigram entropy of the train characters: {-(freq * freq.log()).sum().item():.4f} nats/char "
      f"(the loss of a model that ignores context)")
runs: dict[str, list[float]] = {}
for name, pre, warm in [("pre-LN, no warmup", True, 0), ("post-LN, no warmup", False, 0),
                        ("post-LN, warmup", False, WARMUP_DEEP)]:
    torch.manual_seed(SEED)
    g = torch.Generator().manual_seed(SEED)
    m = CharStack(len(chars), D_DEEP, N_DEEP, pre)
    opt = torch.optim.AdamW(m.parameters(), lr=LR_DEEP)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s, w=warm: min(1.0, (s + 1) / w) if w else 1.0)
    losses = []
    for step in range(STEPS_DEEP):
        xb_, yb_ = get_batch(g)
        loss = F.cross_entropy(m(xb_).reshape(-1, len(chars)), yb_.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    runs[name] = losses
    print(f"{name:19s}: mean train loss over steps 1-50 {np.mean(losses[:50]):.4f}, "
          f"last 50 steps {np.mean(losses[-50:]):.4f}")

# %%
# count_params: the formula against PyTorch's own count, for the F1.4 CPU-size GPT skeleton.
section("count_params: formula vs sum(p.numel())")


def count_params(n_layer: int, d: int, vocab: int, block: int, tied: bool = True) -> int:
    """Parameters of a GPT with learned positions, biases everywhere, pre-LN, a final LN and an LM head (no bias)."""
    per_block = 4 * d * d + 4 * d + 8 * d * d + 5 * d + 4 * d  # attention + MLP + 2 LayerNorms = 12 d^2 + 13 d
    head = 0 if tied else vocab * d
    return n_layer * per_block + vocab * d + block * d + 2 * d + head


class GPTSkeleton(nn.Module):
    def __init__(self, n_layer: int, d: int, vocab: int, block: int, tied: bool = True):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(block, d)
        self.blocks = nn.ModuleList(Block(d, 4) for _ in range(n_layer))
        self.ln_f, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)
        if tied:
            self.head.weight = self.tok.weight  # one matrix, counted once by .parameters()


for cfg in [(4, 128, 2_000, 128, True), (4, 128, 2_000, 128, False), (6, 384, 2_000, 256, True),
            (12, 768, 50_257, 1024, True)]:
    sk = GPTSkeleton(*cfg)
    actual = sum(p.numel() for p in sk.parameters())
    assert actual == count_params(*cfg), (actual, count_params(*cfg))
    n_l, d, v, blk_, tied = cfg
    print(f"n_layer {n_l:2d}, d {d:3d}, V {v:6,}, block {blk_:4d}, tied {tied!s:5s}: formula {count_params(*cfg):>11,} "
          f"= PyTorch {actual:>11,}; blocks {n_l * (12 * d * d + 13 * d) / actual:.0%} of it")
    del sk

# %%
# Key plot: (left) sinusoidal encodings; (middle) gradient norm per block at init; (right) training curves.
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=100)
ax = axes[0]
im = ax.imshow(PE, aspect="auto", cmap="RdBu", vmin=-1, vmax=1)
ax.set_xlabel("dimension (pairs: sin, cos)")
ax.set_ylabel("position")
ax.set_title("Sinusoidal encodings: fast waves on the left,\nslow waves on the right, a unique row per position")
fig.colorbar(im, ax=ax, fraction=0.046)
ax = axes[1]
for (name, g), mk in zip(grad_norms.items(), "os"):
    ax.plot(range(1, N_DEEP + 1), g, marker=mk, label=name)
ax.set_yscale("log")
ax.set_xlabel("block (1 = nearest the input)")
ax.set_ylabel("gradient norm of the block's parameters (log scale)")
ax.set_title("At initialization, post-LN gradients shrink\ntowards the input; pre-LN stay level")
ax.legend()
ax = axes[2]
for (name, losses), ls in zip(runs.items(), ["-", "--", ":"]):
    smooth = np.convolve(losses, np.ones(10) / 10, mode="valid")
    ax.plot(range(10, len(losses) + 1), smooth, ls=ls, label=name)
ax.set_xlabel("training step")
ax.set_ylabel("train cross-entropy, nats/char (10-step mean)")
ax.set_title(f"{N_DEEP} blocks at lr {LR_DEEP:g}: training curves")
ax.legend()
fig.tight_layout()
fig.savefig(IMG / "f1_2_pe_and_layernorm.png", dpi=75, bbox_inches="tight")
plt.show()
plt.close(fig)

# %%
# Try this (not graded):
# - LR_DEEP = 3e-3 or N_DEEP = 24: which variant breaks first?
# - Replace learned positions in CharStack with sinusoidal_pe (a fixed buffer): any difference after 300 steps?
# - RoPE with base 100 instead of 10000: plot scores(0, j) against j for a fixed q, k. What changes?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
