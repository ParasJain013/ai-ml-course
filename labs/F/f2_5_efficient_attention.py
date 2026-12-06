# %% [markdown]
# # F2.5 Efficient attention and long context: FlashAttention, multi-query and grouped-query attention — lab
# Lesson: lessons/F/f2_5_efficient_attention.md
# Run: uv run python labs/F/f2_5_efficient_attention.py   (CPU, defaults: ~30 s; no downloads)
# GPU: no (GPU_SCALE = True only lengthens the sequences; on a T4, check which SDPA backend is used: VERIFY)

# %%
from __future__ import annotations

import math
import sys
import time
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
from torch.profiler import ProfilerActivity, profile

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
OUT = ROOT / "outputs" / "f2_5"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "F" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop CPU in < 5 min.
GPU_SCALE = False
FLASH_T = 4_096 if GPU_SCALE else 1_024  # sequence length for the NumPy tiled-attention check
TILE = 128  # query and key tile size
D_HEAD = 64
GEN_D, GEN_HEADS, GEN_LAYERS = 256, 8, 4  # the model used for the MHA / GQA / MQA comparison
GEN_TOKENS = 2_048 if GPU_SCALE else 768  # tokens generated with the KV cache
SDPA_T = [512, 1_024, 2_048, 4_096] if not GPU_SCALE else [1_024, 2_048, 4_096, 8_192]
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand: the online softmax on 3 scores, seen in two tiles ([1] then [3, 2]).
section("worked example by hand: online softmax over two tiles ([1] then [3, 2])")
s = np.array([1.0, 3.0, 2.0])  # scores of one query against 3 keys
v = np.array([10.0, 20.0, 30.0])  # the keys' values (1-dimensional, to keep it small)
w = np.exp(s - s.max())
print(f"direct: weights softmax(s) = {np.round(w / w.sum(), 4).tolist()}, output = {w @ v / w.sum():.4f}")
m, l_, acc = -np.inf, 0.0, 0.0  # running max, running sum of exp(s - m), running weighted sum of values
for tile_s, tile_v in [(s[:1], v[:1]), (s[1:], v[1:])]:
    m_new = max(m, tile_s.max())
    scale = math.exp(m - m_new) if m > -np.inf else 0.0  # old terms were exp(s - m): rescale to exp(s - m_new)
    p = np.exp(tile_s - m_new)
    l_ = l_ * scale + p.sum()
    acc = acc * scale + p @ tile_v
    m = m_new
    print(f"after tile {tile_s.tolist()}: m = {m:.1f}, rescale old by {scale:.4f}, l = {l_:.4f}, acc = {acc:.4f}, "
          f"acc / l = {acc / l_:.4f}")
print("the last acc / l equals the direct output: nothing was approximated, only reordered")
print(f"MHA vs GQA vs MQA cache for one token, 32 layers, 32 query heads of 128, fp16: "
      f"32 KV heads {2 * 32 * 32 * 128 * 2:,} bytes, 8 KV heads {2 * 32 * 8 * 128 * 2:,}, 1 KV head {2 * 32 * 1 * 128 * 2:,}")

# %%
# From scratch: FlashAttention's idea for one head in NumPy. Tiles of queries and keys; never a T x T matrix.
section(f"tiled attention with an online softmax, T = {FLASH_T}, tiles of {TILE}")


def naive_attention(Q: FloatArray, K: FloatArray, V: FloatArray, causal: bool) -> FloatArray:
    """softmax(Q K^T / sqrt(d)) V, building the full (T, T) score matrix. Q, K, V (T, d) -> (T, d)."""
    S = Q @ K.T / math.sqrt(Q.shape[1])  # (T, T): the memory FlashAttention avoids
    if causal:
        S = np.where(np.tril(np.ones_like(S, dtype=bool)), S, -np.inf)
    A = np.exp(S - S.max(axis=1, keepdims=True))
    return (A / A.sum(axis=1, keepdims=True)) @ V


def tiled_attention(Q: FloatArray, K: FloatArray, V: FloatArray, causal: bool, tile: int) -> tuple[FloatArray, int]:
    """The same result, one (tile, tile) block of scores at a time. -> (output (T, d), largest score block size)."""
    T, d = Q.shape
    O = np.zeros_like(Q)
    largest = 0
    for qs in range(0, T, tile):
        q = Q[qs : qs + tile]  # (tq, d)
        m = np.full(len(q), -np.inf)  # running max per query row, (tq,)
        l_ = np.zeros(len(q))  # running sum of exp(score - m), (tq,)
        acc = np.zeros((len(q), d))  # running sum of exp(score - m) * value, (tq, d)
        for ks in range(0, T, tile):
            if causal and ks > qs + len(q) - 1:
                break  # every key in this tile is in the future of every query in the tile: skip it entirely
            s_ = q @ K[ks : ks + tile].T / math.sqrt(d)  # (tq, tk): the only score block ever held
            largest = max(largest, s_.size)
            if causal:
                qi = np.arange(qs, qs + len(q))[:, None]
                ki = np.arange(ks, ks + s_.shape[1])[None, :]
                s_ = np.where(ki <= qi, s_, -np.inf)
            m_new = np.maximum(m, s_.max(axis=1))  # (tq,)
            scale = np.exp(m - m_new)  # rescale what was summed under the old max (exp(-inf) = 0 at the start)
            p = np.exp(s_ - m_new[:, None])  # (tq, tk)
            l_ = l_ * scale + p.sum(axis=1)
            acc = acc * scale[:, None] + p @ V[ks : ks + tile]
            m = m_new
        O[qs : qs + tile] = acc / l_[:, None]
    return O, largest


Q, K, V = (rng.standard_normal((FLASH_T, D_HEAD)) for _ in range(3))
for causal in (False, True):
    t = time.perf_counter()
    ref = naive_attention(Q, K, V, causal)
    t_naive = time.perf_counter() - t
    t = time.perf_counter()
    out, largest = tiled_attention(Q, K, V, causal, TILE)
    t_tiled = time.perf_counter() - t
    err = np.abs(out - ref).max()
    print(f"causal={causal}: max |tiled - naive| = {err:.1e}; largest score block {largest:,} numbers vs "
          f"{FLASH_T * FLASH_T:,} for the full matrix ({FLASH_T * FLASH_T // largest}x less)")
    print(f"~ naive {t_naive:.2f} s, tiled {t_tiled:.2f} s (NumPy loops: the point is the memory, not the speed)")
    assert err < 1e-6
print("tiled attention matches naive attention to within 1e-6: OK")

# %%
# With PyTorch: scaled_dot_product_attention picks a fused kernel; check which one on this machine, and time it
# against attention that builds the (T, T) matrix.
section("with PyTorch: which SDPA kernel runs, and what it saves")
print(f"CUDA available: {torch.cuda.is_available()}; flash backend enabled flag: {torch.backends.cuda.flash_sdp_enabled()}"
      f" (the flags describe CUDA kernels; on a CPU, PyTorch has its own fused path)")
q = torch.randn(1, 8, 1_024, D_HEAD)
with profile(activities=[ProfilerActivity.CPU]) as prof:
    F.scaled_dot_product_attention(q, q, q, is_causal=True)
ops = sorted({e.key for e in prof.key_averages() if "attention" in e.key.lower()})
print(f"aten ops recorded for one SDPA call on the CPU: {ops}")


def manual_attention(q_: torch.Tensor, k_: torch.Tensor, v_: torch.Tensor) -> torch.Tensor:
    """Attention that materializes (B, h, T, T) scores, then masks and softmaxes them."""
    T_ = q_.shape[-2]
    S = q_ @ k_.transpose(-2, -1) / math.sqrt(q_.shape[-1])
    S = S.masked_fill(~torch.ones(T_, T_, dtype=torch.bool).tril(), float("-inf"))
    return torch.softmax(S, dim=-1) @ v_


sdpa_rows = []
for T_ in SDPA_T:
    q = torch.randn(1, 8, T_, D_HEAD)
    k_, v_ = torch.randn_like(q), torch.randn_like(q)
    with torch.no_grad():
        a = manual_attention(q, k_, v_)
        b = F.scaled_dot_product_attention(q, k_, v_, is_causal=True)
        diff = (a - b).abs().max().item()
        times = []
        for fn in (lambda: manual_attention(q, k_, v_), lambda: F.scaled_dot_product_attention(q, k_, v_, is_causal=True)):
            fn()
            t = time.perf_counter()
            for _ in range(3):
                fn()
            times.append((time.perf_counter() - t) / 3)
    score_mb = 8 * T_ * T_ * 4 / 1e6
    sdpa_rows.append((T_, times[0], times[1], score_mb))
    print(f"T {T_:5d}: max |manual - SDPA| {diff:.1e}; the manual version holds {score_mb:,.0f} MB of fp32 scores "
          f"(8 heads)")
    print(f"~ T {T_:5d}: manual {times[0] * 1e3:7.1f} ms, SDPA {times[1] * 1e3:7.1f} ms ({times[0] / times[1]:.1f}x)")

# %%
# MHA, GQA and MQA: one attention module with n_kv_heads. Fewer key/value heads -> a smaller KV cache.
section("multi-head, grouped-query and multi-query attention: one n_kv_heads flag")


class Attention(nn.Module):
    """Causal attention with n_heads query heads sharing n_kv_heads key/value heads (MHA: equal; MQA: 1).
    x (B, T, d) -> (B, T, d); with a cache, keys/values are stored at (B, n_kv_heads, T, d_k)."""

    def __init__(self, d: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        assert n_heads % n_kv_heads == 0, "each KV head must serve the same number of query heads"
        self.h, self.g, self.dk = n_heads, n_kv_heads, d // n_heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * n_kv_heads * self.dk)  # smaller than (d, 2d) when n_kv_heads < n_heads
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, past=None):
        B, T, d = x.shape
        q = self.q(x).view(B, T, self.h, self.dk).transpose(1, 2)  # (B, h, T, d_k)
        k, v = self.kv(x).view(B, T, 2, self.g, self.dk).permute(2, 0, 3, 1, 4)  # each (B, g, T, d_k)
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        rep = self.h // self.g  # query heads per KV head
        a = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                                           is_causal=past is None)
        return self.proj(a.transpose(1, 2).reshape(B, T, d)), (k, v)  # cache the UNrepeated (B, g, T, d_k)


class Model(nn.Module):
    """Pre-LN decoder (F1.4 shape) with the attention above. idx (B, T) -> logits (B, T, V), cache."""

    def __init__(self, vocab: int, d: int, n_layer: int, n_heads: int, n_kv_heads: int, block: int):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(block, d)
        self.ln1 = nn.ModuleList(nn.LayerNorm(d) for _ in range(n_layer))
        self.ln2 = nn.ModuleList(nn.LayerNorm(d) for _ in range(n_layer))
        self.attn = nn.ModuleList(Attention(d, n_heads, n_kv_heads) for _ in range(n_layer))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
                                 for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, idx: torch.Tensor, cache=None):
        start = 0 if cache is None else cache[0][0].shape[2]
        x = self.tok(idx) + self.pos(torch.arange(start, start + idx.shape[1]))
        new = []
        for i in range(len(self.attn)):
            a, kv = self.attn[i](self.ln1[i](x), None if cache is None else cache[i])
            x = x + a
            x = x + self.mlp[i](self.ln2[i](x))
            new.append(kv)
        return self.head(self.ln_f(x)), new


# Check: GQA with repeated KV heads equals PyTorch's own grouped-query path (enable_gqa, VERIFY as of 2026-12)
att = Attention(64, 8, 2)
x = torch.randn(2, 10, 64)
with torch.no_grad():
    mine, (k, v) = att(x)
    q = att.q(x).view(2, 10, 8, 8).transpose(1, 2)
    theirs = att.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                      .transpose(1, 2).reshape(2, 10, 64))
print(f"8 query heads, 2 KV heads: max |mine - SDPA(enable_gqa=True)| = {(mine - theirs).abs().max().item():.1e}")


@torch.no_grad()
def generate_cached(m: Model, n: int) -> tuple[list[int], float, int]:
    """Greedy generation from token 0 with the KV cache. -> (ids, seconds, cache bytes at the end)."""
    ids, cache = [0], None
    t = time.perf_counter()
    for _ in range(n):
        logits, cache = m(torch.tensor([ids[-1:]]), cache)
        ids.append(int(logits[0, -1].argmax()))
    return ids, time.perf_counter() - t, sum(k_.numel() + v_.numel() for k_, v_ in cache) * 4


rows = []
for name, g in [("MHA", GEN_HEADS), ("GQA", 2), ("MQA", 1)]:
    torch.manual_seed(SEED)
    m = Model(2_000, GEN_D, GEN_LAYERS, GEN_HEADS, g, GEN_TOKENS + 1).eval()
    n_attn = sum(p.numel() for a_ in m.attn for p in a_.parameters())
    ids, sec, cache_bytes = generate_cached(m, GEN_TOKENS)
    rows.append((name, g, n_attn, cache_bytes, GEN_TOKENS / sec))
    print(f"{name}: {GEN_HEADS} query heads, {g} KV head(s): attention parameters {n_attn:,}; "
          f"KV cache after {GEN_TOKENS} tokens {cache_bytes / 1e6:.2f} MB ({cache_bytes / rows[0][3]:.3f} of MHA)")
    print(f"~ {name}: {GEN_TOKENS / sec:.0f} tokens/s with the cache")
print("(untrained models: only memory and speed are compared here; quality needs training, see the lesson)")

# %%
# Long context: a sliding-window mask. Each query sees at most W earlier tokens, so the cache can be capped at W.
section("sliding-window attention: the mask")
T_s, W = 8, 3
sw = np.array([[1 if 0 <= i - j < W else 0 for j in range(T_s)] for i in range(T_s)])
for i, row in enumerate(sw):
    print(f"  query {i + 1}: {row.tolist()}")
print(f"each row has at most {W} ones; after {T_s} tokens a causal mask has {T_s * (T_s + 1) // 2} ones, "
      f"the window {sw.sum()}")

# %%
# Key plot: (left) time of manual attention vs SDPA against T, with the score-matrix memory; (right) KV-cache size
# for MHA / GQA / MQA.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), dpi=90)
Ts = [r[0] for r in sdpa_rows]
ax1.loglog(Ts, [r[1] * 1e3 for r in sdpa_rows], "o-", label="manual: builds (8, T, T) scores")
ax1.loglog(Ts, [r[2] * 1e3 for r in sdpa_rows], "s-", label="F.scaled_dot_product_attention")
for T_, t_man, _, mb in sdpa_rows:
    ax1.annotate(f"{mb:,.0f} MB of scores", (T_, t_man * 1e3), fontsize=7, xytext=(-30, 6), textcoords="offset points")
ax1.set_xlabel("sequence length T (log)")
ax1.set_ylabel("ms per call, CPU (log)")
ax1.set_title("Fused attention never stores the T x T scores")
ax1.legend(fontsize=8)
ax2.bar([f"{r[0]}\n{r[1]} KV heads" for r in rows], [r[3] / 1e6 for r in rows], color=["tab:blue", "tab:orange", "tab:green"])
for j, r in enumerate(rows):
    ax2.text(j, r[3] / 1e6, f"{r[3] / 1e6:.1f} MB", ha="center", va="bottom", fontsize=8)
ax2.set_ylabel(f"KV cache after {GEN_TOKENS} tokens (MB)")
ax2.set_title(f"{GEN_HEADS} query heads; the cache shrinks with the KV heads")
fig.tight_layout()
fig.savefig(IMG / "f2_5_efficient_attention.png", dpi=90, bbox_inches="tight")
plt.show()
plt.close(fig)

# %%
# Try this (not graded):
# - TILE = 32 and 512: the result does not change; how do the NumPy time and the largest block change?
# - Run the profiler cell on a Colab T4 with CUDA tensors in fp16: which kernel name appears?
# - Convert the MHA model to GQA by averaging each group's K and V projection weights (Ainslie et al., 2023):
#   how different are the logits before any further training?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
