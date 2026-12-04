# %% [markdown]
# # D1.4 Exercise 2 solution (and a check of exercise 1) — answer key
# Run: uv run python answers/lessons/D/d1_4_efficient_architectures_ex2.py   (CPU, ~3 s)

# %%
from __future__ import annotations

import time

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

FloatArray = npt.NDArray[np.float64]
SEED = 0
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
T0 = time.perf_counter()


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
section("check of exercise 1")


def conv_cost(c_in: int, c_out: int, k: int, m: int, groups: int = 1) -> tuple[int, int]:
    """(weights, multiply-adds) of a conv with m output positions."""
    w = c_out * (c_in // groups) * k * k
    return w, w * m


std = conv_cost(128, 256, 5, 28 * 28)
dw, pw = conv_cost(128, 128, 5, 28 * 28, groups=128), conv_cost(128, 256, 1, 28 * 28)
print(f"(a) standard: weights {std[0]:,}, MACs {std[1]:,}")
print(f"(a) separable: weights {dw[0]:,} + {pw[0]:,} = {dw[0] + pw[0]:,}, MACs {dw[1] + pw[1]:,}; "
      f"ratio {(dw[0] + pw[0]) / std[0]:.5f} (1/256 + 1/25 = {1 / 256 + 1 / 25:.5f}), {std[0] / (dw[0] + pw[0]):.1f}x cheaper")
g4 = nn.Conv2d(128, 256, 5, groups=4, bias=False)
print(f"(b) groups=4: weight shape {tuple(g4.weight.shape)}, weights {g4.weight.numel():,}, "
      f"MACs {conv_cost(128, 256, 5, 784, groups=4)[1]:,}")
inv = nn.Sequential(nn.Conv2d(32, 192, 1, bias=False), nn.Conv2d(192, 192, 3, padding=1, groups=192, bias=False),
                    nn.Conv2d(192, 32, 1, bias=False))
basic = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.Conv2d(32, 32, 3, padding=1, bias=False))
for name, blk in [("inverted residual t=6", inv), ("BasicBlock 32", basic)]:
    w = sum(m.weight.numel() for m in blk)
    acts = []
    h = torch.zeros(1, 32, 32, 32)
    for m in blk:
        h = m(h)
        acts.append(h.numel())
    print(f"(c) {name:22s} weights {w:,}  MACs at 32x32 {w * 1024:,}  intermediate activations per image {acts[:-1]}")


# %%
# 2(a): grouped convolution from scratch = an independent ordinary conv per group of channels.
section("2(a) grouped convolution from scratch")


def out_size(n: int, k: int, p: int, s: int) -> int:
    return (n + 2 * p - k) // s + 1


# from labs/D/d1_1_convolution.py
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


# from labs/D/d1_1_convolution.py
def conv2d_im2col(X: FloatArray, W: FloatArray, stride: int, padding: int) -> FloatArray:
    """Conv as a matmul. X (N, C_in, H, W), W (C_out, C_in, k, k) -> (N, C_out, H_out, W_out)."""
    N = X.shape[0]
    C_out, C_in, k, _ = W.shape
    cols, h_out, w_out = im2col(X, k, stride, padding)
    return (cols @ W.reshape(C_out, -1).T).reshape(N, h_out, w_out, C_out).transpose(0, 3, 1, 2)


def grouped_conv(X: FloatArray, W: FloatArray, groups: int, stride: int = 1, padding: int = 1) -> FloatArray:
    """X (N, C_in, H, W), W (C_out, C_in / groups, k, k) -> (N, C_out, H_out, W_out)."""
    C_in, C_out = X.shape[1], W.shape[0]
    assert C_in % groups == 0 and C_out % groups == 0, "channels must divide into groups"
    gi, go = C_in // groups, C_out // groups
    outs = [conv2d_im2col(X[:, g * gi : (g + 1) * gi], W[g * go : (g + 1) * go], stride, padding) for g in range(groups)]
    return np.concatenate(outs, axis=1)  # group g's outputs are channels g*go .. (g+1)*go - 1


X = rng.normal(size=(2, 8, 7, 6))
for g in [1, 2, 4, 8]:
    W = rng.normal(size=(16, 8 // g, 3, 3))
    mine = grouped_conv(X, W, g)
    theirs = F.conv2d(torch.tensor(X), torch.tensor(W), padding=1, groups=g).numpy()
    np.testing.assert_allclose(mine, theirs, rtol=1e-10, atol=1e-10)
    print(f"groups={g}: W {W.shape} -> Y {mine.shape} matches F.conv2d: OK")

# %%
# 2(b): arithmetic intensity per layer (float32; each tensor read or written once: a lower bound on traffic).
section("2(b) multiply-adds, bytes and arithmetic intensity per conv")


def layer_costs(model: nn.Module, input_shape: tuple[int, ...]) -> list[tuple[str, int, int, float]]:
    """(description, MACs, bytes, MACs per byte) for every Conv2d in one forward pass."""
    rows: list[tuple[str, int, int, float]] = []

    def hook(m: nn.Conv2d, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        macs = out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        nbytes = 4 * (inp[0].numel() + m.weight.numel() + out.numel())
        kind = "depthwise" if m.groups == m.in_channels > 1 else f"{m.kernel_size[0]}x{m.kernel_size[1]}"
        rows.append((f"{kind} {m.in_channels}->{m.out_channels}", macs, nbytes, macs / nbytes))

    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    with torch.no_grad():
        model.eval()(torch.zeros(input_shape))
    for h in handles:
        h.remove()
    return rows


def standard_block(c: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())


def separable_block(c: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                         nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())


for c, hw in [(32, 64), (512, 8)]:
    for name, blk in [("standard", standard_block(c)), ("separable", separable_block(c))]:
        for desc, macs, nbytes, inten in layer_costs(blk, (8, c, hw, hw)):
            print(f"C={c:3d} {hw}x{hw} {name:9s} {desc:18s} MACs {macs / 1e6:8.2f} M  bytes {nbytes / 1e6:6.2f} MB  "
                  f"intensity {inten:6.1f} MAC/B")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
