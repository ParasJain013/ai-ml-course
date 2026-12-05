# %% [markdown]
# # F1.2 exercise 2 — solution: RMSNorm, and RoPE's shift invariance inside attention
# Run: uv run python answers/lessons/F/f1_2_transformer_block_ex2.py   (CPU, ~5 s)

# %%
from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import torch

FloatArray = npt.NDArray[np.float64]
SEED = 0
rng = np.random.default_rng(SEED)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
section("(a) RMSNorm from scratch vs torch.nn.RMSNorm")


def rms_norm(X: FloatArray, gamma: FloatArray, eps: float = 1e-6) -> FloatArray:
    """X (..., d), gamma (d,) -> (..., d). Divide by the root mean square; no mean subtraction, no beta."""
    rms = np.sqrt((X**2).mean(axis=-1, keepdims=True) + eps)  # (..., 1)
    return gamma * X / rms


X = rng.normal(1.0, 2.0, size=(3, 5, 16))  # nonzero mean on purpose, to show RMSNorm does not remove it
gamma = rng.normal(size=16)
ref = torch.nn.RMSNorm(16, eps=1e-6, dtype=torch.float64)
with torch.no_grad():
    ref.weight.copy_(torch.tensor(gamma))
np.testing.assert_allclose(rms_norm(X, gamma), ref(torch.tensor(X)).detach().numpy(), rtol=1e-6, atol=1e-8)
print("rms_norm matches torch.nn.RMSNorm: OK")
ones = np.ones(16)
print(f"mean of a token after RMSNorm (gamma = 1): {rms_norm(X, ones).mean(-1)[0, :3].round(4).tolist()} "
      f"(not 0: the mean is kept); root mean square: {np.sqrt((rms_norm(X, ones) ** 2).mean(-1))[0, :3].round(4).tolist()}")

# %%
section("(b) shift the positions by 100: RoPE vs sinusoidal")


def rope(X: FloatArray, start: int, base: float = 10000.0) -> FloatArray:
    """Rotate pairs of X (T, d) for positions start .. start + T - 1."""
    T, d = X.shape
    theta = base ** (-np.arange(0, d, 2) / d)
    ang = (start + np.arange(T))[:, None] * theta  # (T, d/2)
    cos, sin = np.cos(ang), np.sin(ang)
    out = np.empty_like(X)
    out[:, 0::2] = X[:, 0::2] * cos - X[:, 1::2] * sin
    out[:, 1::2] = X[:, 0::2] * sin + X[:, 1::2] * cos
    return out


def sinusoidal(T: int, d: int, start: int) -> FloatArray:
    pos = (start + np.arange(T))[:, None]
    freq = 10000.0 ** (-np.arange(0, d, 2) / d)
    pe = np.zeros((T, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(pos * freq), np.cos(pos * freq)
    return pe


def softmax(Z: FloatArray) -> FloatArray:
    Z = Z - Z.max(axis=-1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=-1, keepdims=True)


def attend(Q: FloatArray, K: FloatArray, V: FloatArray) -> FloatArray:
    T, d = Q.shape
    S = Q @ K.T / math.sqrt(d) + np.triu(np.full((T, T), -np.inf), k=1)
    return softmax(S) @ V


T, d = 10, 16
Xt = rng.normal(size=(T, d))
Wq, Wk, Wv = (rng.normal(0, 1 / math.sqrt(d), (d, d)) for _ in range(3))


def rope_attention(X: FloatArray, start: int) -> FloatArray:
    return attend(rope(X @ Wq, start), rope(X @ Wk, start), X @ Wv)  # RoPE on q and k only


def sinusoidal_attention(X: FloatArray, start: int) -> FloatArray:
    Xp = X + sinusoidal(T, d, start)  # added to the input, as in the 2017 paper
    return attend(Xp @ Wq, Xp @ Wk, Xp @ Wv)


for name, f in [("RoPE", rope_attention), ("sinusoidal", sinusoidal_attention)]:
    diff = np.abs(f(Xt, 0) - f(Xt, 100)).max()
    print(f"{name:10s}: max |out(positions 0..9) - out(positions 100..109)| = {diff:.1e}")
