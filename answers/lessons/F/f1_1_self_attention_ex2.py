# %% [markdown]
# # F1.1 exercise 2 — solution: padding + causal mask, and attention's quadratic cost
# Run: uv run python answers/lessons/F/f1_1_self_attention_ex2.py   (CPU, ~20 s)

# %%
from __future__ import annotations

import math
import time

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F

FloatArray = npt.NDArray[np.float64]
SEED = 0
rng = np.random.default_rng(SEED)
torch.set_num_threads(4)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# from labs/F/f1_1_self_attention.py
def softmax(Z: FloatArray) -> FloatArray:
    Z = Z - Z.max(axis=-1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=-1, keepdims=True)


def split_heads(X: FloatArray, n_heads: int) -> FloatArray:
    B, T, d = X.shape
    return X.reshape(B, T, n_heads, d // n_heads).transpose(0, 2, 1, 3)


def merge_heads(X: FloatArray) -> FloatArray:
    B, h, T, d_k = X.shape
    return X.transpose(0, 2, 1, 3).reshape(B, T, h * d_k)


# %%
# (a) Padding mask combined with the causal mask.
section("(a) padding + causal mask")


def combined_mask(pad: npt.NDArray[np.bool_]) -> FloatArray:
    """pad (B, T) True = real token. -> additive mask (B, 1, T, T): -inf where key j > i (future) or key j is padding."""
    B, T = pad.shape
    causal_ok = np.tril(np.ones((T, T), dtype=bool))  # (T, T): key j <= query i
    ok = causal_ok[None, None, :, :] & pad[:, None, None, :]  # (B, 1, T, T): broadcast the key mask over queries/heads
    return np.where(ok, 0.0, -np.inf)


def mha_padded(X: FloatArray, Wq: FloatArray, Wk: FloatArray, Wv: FloatArray, Wo: FloatArray, n_heads: int,
               pad: npt.NDArray[np.bool_]) -> FloatArray:
    """Causal multi-head self-attention that never attends to padding keys. X (B, T, d), pad (B, T) -> (B, T, d)."""
    Q, K, V = (split_heads(X @ W, n_heads) for W in (Wq, Wk, Wv))  # (B, h, T, d_k)
    S = Q @ K.transpose(0, 1, 3, 2) / math.sqrt(Q.shape[-1]) + combined_mask(pad)  # (B, h, T, T)
    A = softmax(S)
    assert np.isfinite(A).all(), "a fully masked row produced nan"
    return merge_heads(A @ V) @ Wo


B, T, d, h = 2, 5, 8, 2
lengths = np.array([5, 3])
pad = np.arange(T)[None, :] < lengths[:, None]  # (B, T): built from lengths (E1.1)
X = rng.normal(size=(B, T, d))
Ws = [rng.normal(0, 1 / math.sqrt(d), (d, d)) for _ in range(4)]
mine = mha_padded(X, *Ws, h, pad)
print(f"padding mask (True = real):\n{pad.astype(int)}")

# Reference: SDPA with a boolean attn_mask where True = ALLOWED (the opposite convention to nn.MultiheadAttention).
xt = torch.tensor(X)
Wt = [torch.tensor(W) for W in Ws]
q, k, v = ((xt @ W).view(B, T, h, d // h).transpose(1, 2) for W in Wt[:3])
allowed = torch.tensor(np.tril(np.ones((T, T), dtype=bool)))[None, None] & torch.tensor(pad)[:, None, None, :]
ref = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed).transpose(1, 2).reshape(B, T, d) @ Wt[3]
np.testing.assert_allclose(mine, ref.numpy(), rtol=1e-6, atol=1e-8)
print("matches F.scaled_dot_product_attention(attn_mask=causal & padding): OK")

X2 = X.copy()
X2[1, 3:] += 100.0  # change the two padding tokens of sequence 2
out2 = mha_padded(X2, *Ws, h, pad)
real = pad[:, :, None]
print(f"change the padding vectors of sequence 2: max change at real positions "
      f"{np.abs(np.where(real, out2 - mine, 0)).max():.1e}")
print("no fully masked row: every query i sees key 0, which is real whenever padding is on the right")

# %%
# (b) Time NumPy attention against T; the slope of log(time) vs log(T) should approach 2.
section("(b) timing against T")


def mha_np(X: FloatArray, Ws: list[FloatArray], n_heads: int) -> FloatArray:
    Q, K, V = (split_heads(X @ W, n_heads) for W in Ws[:3])
    T = X.shape[1]
    S = Q @ K.transpose(0, 1, 3, 2) / math.sqrt(Q.shape[-1]) + np.triu(np.full((T, T), -np.inf), k=1)
    return merge_heads(softmax(S) @ V) @ Ws[3]


d_b, h_b = 256, 4
Wb = [rng.normal(0, 1 / math.sqrt(d_b), (d_b, d_b)) for _ in range(4)]
Ts = [64, 128, 256, 512, 1024, 2048]
times = []
for T_ in Ts:
    Xb = rng.normal(size=(1, T_, d_b))
    reps = max(1, 2048 // T_)
    t0 = time.perf_counter()
    for _ in range(reps):
        mha_np(Xb, Wb, h_b)
    times.append((time.perf_counter() - t0) / reps)
    print(f"~ T {T_:5d}: {times[-1] * 1e3:8.2f} ms")
slope_all = np.polyfit(np.log(Ts), np.log(times), 1)[0]
slope_big = np.polyfit(np.log(Ts[-3:]), np.log(times[-3:]), 1)[0]
print(f"~ slope of log(time) vs log(T): all points {slope_all:.2f}, T >= 512 {slope_big:.2f}")
print(f"scores tensor at T = 2048, h = 4, fp64: {4 * 2048 * 2048 * 8 / 2**20:.0f} MiB per sequence")
