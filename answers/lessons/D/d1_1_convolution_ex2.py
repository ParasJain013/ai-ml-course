# %% [markdown]
# # D1.1 Exercise 2 solution (and a check of exercise 1) — answer key
# Run: uv run python answers/lessons/D/d1_1_convolution_ex2.py   (CPU, ~2 s)

# %%
from __future__ import annotations

import time
from itertools import product

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from numpy.lib.stride_tricks import sliding_window_view

FloatArray = npt.NDArray[np.float64]
SEED = 0
rng = np.random.default_rng(SEED)
T0 = time.perf_counter()


def section(name: str) -> None:
    print(f"\n== {name} ==")


def out_size(n: int, k: int, p: int, s: int) -> int:
    """The output-shape formula: floor((n + 2p - k) / s) + 1."""
    return (n + 2 * p - k) // s + 1


# %%
section("check of exercise 1")
X1 = np.array([[1, 0, 2, 1, 0], [0, 1, 1, 0, 2], [3, 1, 0, 1, 1], [0, 2, 1, 0, 1], [1, 0, 0, 2, 1]], dtype=np.float64)
sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
y1 = F.conv2d(torch.tensor(X1)[None, None], torch.tensor(sobel_y)[None, None], stride=2, padding=1)[0, 0]
print(f"(a) shape {tuple(y1.shape)} (formula {out_size(5, 3, 1, 2)}):")
print(y1.numpy().astype(int))
x = torch.zeros(1, 3, 64, 64)
for c_in, c_out, k, s, p in [(3, 8, 5, 1, 0), (8, 16, 3, 2, 1), (16, 16, 3, 2, 0)]:
    layer = torch.nn.Conv2d(c_in, c_out, k, stride=s, padding=p)
    x = layer(x)
    print(f"(b) Conv2d({c_in}, {c_out}, {k}, stride={s}, padding={p}) -> {tuple(x.shape[1:])}, "
          f"params {sum(q.numel() for q in layer.parameters())}")
Xh = torch.tensor([[1, 2, 0, 1], [0, 1, 3, 1], [2, 1, 0, 2], [1, 0, 1, 3]], dtype=torch.float64, requires_grad=True)
Kh = torch.tensor([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=torch.float64, requires_grad=True)
Yh = F.conv2d(Xh[None, None], Kh[None, None])[0, 0]
(Yh * torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.float64)).sum().backward()
print("(c) dL/dK:")
print(Kh.grad.numpy().astype(int))
print(f"(c) dL/dX[1, 2] = {Xh.grad[1, 2].item():.0f}")


# %%
# 2(a): no Python loops. sliding_window_view gives a read-only VIEW (no copy) of every k x k window.
section("2(a) conv2d with sliding_window_view + einsum")


def conv2d_strided(X: FloatArray, W: FloatArray, b: FloatArray, stride: int, padding: int) -> FloatArray:
    """Loop-free conv. X (N, C_in, H, W), W (C_out, C_in, k, k), b (C_out,) -> (N, C_out, H_out, W_out)."""
    k = W.shape[-1]
    Xp = np.pad(X, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    win = sliding_window_view(Xp, (k, k), axis=(2, 3))  # (N, C_in, Hp-k+1, Wp-k+1, k, k), every stride-1 window
    win = win[:, :, ::stride, ::stride]  # keep every stride-th window start: (N, C_in, H_out, W_out, k, k)
    # sum over c (input channel), u, v (kernel offsets) for every n, o, i, j
    return np.einsum("ncijuv,ocuv->noij", win, W, optimize=True) + b[None, :, None, None]


n_ok = 0
for k, stride, padding in product([1, 3, 5], [1, 2, 3], [0, 1, 2]):
    X = rng.normal(size=(2, 3, 9, 8))
    W = rng.normal(size=(4, 3, k, k))
    b = rng.normal(size=4)
    mine = conv2d_strided(X, W, b, stride, padding)
    theirs = F.conv2d(torch.tensor(X), torch.tensor(W), torch.tensor(b), stride=stride, padding=padding).numpy()
    assert mine.shape == theirs.shape, (mine.shape, theirs.shape)
    np.testing.assert_allclose(mine, theirs, rtol=1e-10, atol=1e-10)
    n_ok += 1
print(f"{n_ok} settings match F.conv2d (float64): OK")


# %%
# 2(b): the convolution as a dense matrix. Row r of M is output position r; it holds the kernel's 9
# weights at the columns of the 9 input pixels in that window, zeros elsewhere.
section("2(b) convolution as a matrix")


def conv_matrix(kernel: FloatArray, h: int, w: int) -> FloatArray:
    """Dense matrix of a valid, stride-1 conv. kernel (k, k), input (h, w) -> M (h_out*w_out, h*w)."""
    k = kernel.shape[0]
    h_out, w_out = h - k + 1, w - k + 1
    M = np.zeros((h_out * w_out, h * w))
    for i in range(h_out):
        for j in range(w_out):
            for u in range(k):
                for v in range(k):
                    M[i * w_out + j, (i + u) * w + (j + v)] = kernel[u, v]  # row-major vec()
    return M


kernel = rng.normal(size=(3, 3))
M = conv_matrix(kernel, 5, 5)
X5 = rng.normal(size=(5, 5))
np.testing.assert_allclose(M @ X5.ravel(), F.conv2d(torch.tensor(X5)[None, None], torch.tensor(kernel)[None, None])
                           .numpy().ravel(), rtol=1e-12, atol=1e-12)
print(f"M shape {M.shape}; vec(Y) = M vec(X) matches F.conv2d: OK")
nz = M[M != 0]
print(f"non-zero entries {nz.size} of {M.size} ({nz.size / M.size:.1%}); distinct non-zero values {np.unique(nz).size}")


# from labs/D/d1_1_convolution.py: im2col, col2im and the backward pass
def im2col(X: FloatArray, k: int, stride: int, padding: int) -> tuple[FloatArray, int, int]:
    """Unfold windows. X (N, C, H, W) -> cols (N * H_out * W_out, C * k * k), plus H_out, W_out."""
    N, C, H, Wd = X.shape
    h_out, w_out = out_size(H, k, padding, stride), out_size(Wd, k, padding, stride)
    Xp = np.pad(X, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    cols = np.empty((N, C, k, k, h_out, w_out))
    for di in range(k):
        for dj in range(k):
            cols[:, :, di, dj] = Xp[:, :, di : di + stride * h_out : stride, dj : dj + stride * w_out : stride]
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * h_out * w_out, C * k * k), h_out, w_out


def col2im(dcols: FloatArray, X_shape: tuple[int, ...], k: int, stride: int, padding: int) -> FloatArray:
    """Fold row gradients back into the image, adding overlaps. dcols (P, C*k*k) -> (N, C, H, W)."""
    N, C, H, Wd = X_shape
    h_out, w_out = out_size(H, k, padding, stride), out_size(Wd, k, padding, stride)
    d = dcols.reshape(N, h_out, w_out, C, k, k).transpose(0, 3, 4, 5, 1, 2)
    dXp = np.zeros((N, C, H + 2 * padding, Wd + 2 * padding))
    for di in range(k):
        for dj in range(k):
            dXp[:, :, di : di + stride * h_out : stride, dj : dj + stride * w_out : stride] += d[:, :, di, dj]
    return dXp[:, :, padding : padding + H, padding : padding + Wd]


dY = rng.normal(size=(3, 3))
dX_matrix = (M.T @ dY.ravel()).reshape(5, 5)
dX_col2im = col2im(dY.reshape(-1, 1) @ kernel.reshape(1, -1), (1, 1, 5, 5), 3, 1, 0)[0, 0]
np.testing.assert_allclose(dX_matrix, dX_col2im, rtol=1e-12, atol=1e-12)
print("M.T @ vec(dY) equals the col2im input gradient: OK")
print("sparsity pattern of M (x = non-zero):")
for row in M:
    print("  " + "".join("x" if v != 0 else "." for v in row))

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
