# %% [markdown]
# # D1.1 Convolution from scratch: kernels, stride, padding and the output-shape formula — lab
# Lesson: lessons/D/d1_1_convolution.md
# Run: uv run python labs/D/d1_1_convolution.py   (CPU, defaults: ~10 s)
# GPU: no

# %%
from __future__ import annotations

import sys
import time
import warnings
from itertools import product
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
from scipy.signal import correlate2d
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
OUT = ROOT / "outputs" / "d1_1"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "D" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: this lab is small on purpose and runs the same everywhere; the knob only makes the
# timing batch bigger (sized for a T4, where the NumPy versions still run on the CPU).
GPU_SCALE = False
IMAGE_SIZE = 64  # side of the synthetic grayscale image for the hand-made kernels
TIME_BATCH = 64 if GPU_SCALE else 8  # images in the timing comparison, each (3, 32, 32)

# %%
# Data: a synthetic 64 x 64 grayscale "scene" (no download): a bright square, a disc, a diagonal bar
# and mild noise. Hard edges in every direction, so each kernel has something to find.
section("data: a synthetic grayscale image")


def make_scene(size: int, rng: np.random.Generator) -> FloatArray:
    """Draw a square, a disc and a diagonal bar on a dark background. -> (size, size) in [0, 1]."""
    yy, xx = np.mgrid[0:size, 0:size] / size  # (size, size) coordinates in [0, 1)
    img = np.full((size, size), 0.15)
    img[(yy > 0.15) & (yy < 0.45) & (xx > 0.1) & (xx < 0.4)] = 0.9  # square
    img[(yy - 0.68) ** 2 + (xx - 0.68) ** 2 < 0.2**2] = 0.6  # disc
    img[np.abs(yy - (1.1 - xx)) < 0.04] = 1.0  # diagonal bar
    return np.clip(img + rng.normal(0, 0.03, img.shape), 0, 1)


scene = make_scene(IMAGE_SIZE, rng)
print(f"scene {scene.shape}, min {scene.min():.3f}, max {scene.max():.3f}, mean {scene.mean():.3f}")

# %%
# Worked example by hand: a 4 x 4 input and a 3 x 3 vertical-edge kernel, three settings.
section("worked example by hand")
X_hand = np.array([[1, 2, 0, 1], [0, 1, 3, 1], [2, 1, 0, 2], [1, 0, 1, 3]], dtype=np.float64)
K_hand = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float64)


def out_size(n: int, k: int, p: int, s: int) -> int:
    """The output-shape formula: floor((n + 2p - k) / s) + 1."""
    return (n + 2 * p - k) // s + 1


def conv2d_single(x: FloatArray, k: FloatArray, stride: int = 1, padding: int = 0) -> FloatArray:
    """Naive 2-D cross-correlation of one channel. x (H, W), k (kh, kw) -> (H_out, W_out)."""
    xp = np.pad(x, padding)  # zeros around the border
    kh, kw = k.shape
    h_out = out_size(x.shape[0], kh, padding, stride)
    w_out = out_size(x.shape[1], kw, padding, stride)
    y = np.zeros((h_out, w_out))
    for i in range(h_out):
        for j in range(w_out):
            window = xp[i * stride : i * stride + kh, j * stride : j * stride + kw]
            y[i, j] = np.sum(window * k)  # elementwise product, then sum
    return y


first_window = X_hand[0:3, 0:3]
print(f"top-left window:\n{first_window}")
print(f"window * kernel summed: {np.sum(first_window * K_hand):.0f}")
for p, s in [(0, 1), (1, 1), (1, 2)]:
    y = conv2d_single(X_hand, K_hand, stride=s, padding=p)
    print(f"padding {p}, stride {s}: formula floor((4 + 2*{p} - 3) / {s}) + 1 = {out_size(4, 3, p, s)}; output {y.shape}")
    print(y.astype(int))
y_torch = F.conv2d(torch.tensor(X_hand)[None, None], torch.tensor(K_hand)[None, None], padding=1)
np.testing.assert_allclose(conv2d_single(X_hand, K_hand, padding=1), y_torch[0, 0].numpy())
print("padding 1 result matches F.conv2d: OK")

# %%
# Hand-made kernels on the scene: what does each one "look for"?
section("hand-made kernels")
KERNELS: dict[str, FloatArray] = {
    "box blur": np.full((3, 3), 1 / 9),
    "Gaussian blur": np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16,
    "Sobel x (vertical edges)": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64),
    "Sobel y (horizontal edges)": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64),
    "sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float64),
}
responses: dict[str, FloatArray] = {}
for name, k in KERNELS.items():
    r = conv2d_single(scene, k, padding=1)  # 'same' size output
    responses[name] = r
    print(f"{name:27s} kernel sum {k.sum():5.2f}  output {r.shape}  min {r.min():6.3f}  max {r.max():6.3f}")
np.testing.assert_allclose(responses["Sobel x (vertical edges)"],
                           correlate2d(scene, KERNELS["Sobel x (vertical edges)"], mode="same"))
print("Sobel x matches scipy.signal.correlate2d(mode='same'): OK")
flat = np.full((5, 5), 0.7)
print(f"on a flat patch: box blur {conv2d_single(flat, KERNELS['box blur'])[1, 1]:.3f}, "
      f"Sobel x {conv2d_single(flat, KERNELS['Sobel x (vertical edges)'])[1, 1]:.3f}, "
      f"sharpen {conv2d_single(flat, KERNELS['sharpen'])[1, 1]:.3f}")

# %%
# Translation equivariance: shift the input, and the output shifts by the same amount.
section("translation equivariance")
shifted = np.roll(scene, shift=(3, 5), axis=(0, 1))
r_shift = conv2d_single(shifted, KERNELS["Sobel x (vertical edges)"], padding=1)
r_then_shift = np.roll(responses["Sobel x (vertical edges)"], shift=(3, 5), axis=(0, 1))
inner = (slice(8, -8), slice(8, -8))  # ignore the wrapped-around border rows and columns
print(f"conv(shift(x)) vs shift(conv(x)), max |difference| away from the border: "
      f"{np.abs(r_shift[inner] - r_then_shift[inner]).max():.2e}")

# %%
# From scratch: multi-channel conv2d, twice. Input X (N, C_in, H, W), weights W (C_out, C_in, k, k).
section("from scratch: multi-channel conv2d, loops")


def conv2d_loops(X: FloatArray, W: FloatArray, b: FloatArray, stride: int, padding: int) -> FloatArray:
    """Naive multi-channel conv. X (N, C_in, H, W), W (C_out, C_in, k, k), b (C_out,) -> (N, C_out, H_out, W_out)."""
    N, C_in, H, Wd = X.shape
    C_out, _, k, _ = W.shape
    Xp = np.pad(X, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    h_out, w_out = out_size(H, k, padding, stride), out_size(Wd, k, padding, stride)
    Y = np.zeros((N, C_out, h_out, w_out))
    for n_i in range(N):
        for o in range(C_out):
            for i in range(h_out):
                for j in range(w_out):
                    window = Xp[n_i, :, i * stride : i * stride + k, j * stride : j * stride + k]  # (C_in, k, k)
                    Y[n_i, o, i, j] = np.sum(window * W[o]) + b[o]  # sums over C_in AND the k x k window
    return Y


X_small = rng.normal(size=(2, 3, 5, 5))
W_small = rng.normal(size=(4, 3, 3, 3))
b_small = rng.normal(size=4)
Y_small = conv2d_loops(X_small, W_small, b_small, stride=1, padding=0)
print(f"X {X_small.shape}, W {W_small.shape}, b {b_small.shape} -> Y {Y_small.shape}")
print(f"Y[0, 0, 0, 0] = sum over 3 channels x 3 x 3 window + b = {Y_small[0, 0, 0, 0]:.4f}")
print(f"  the same by hand: {np.sum(X_small[0, :, :3, :3] * W_small[0]) + b_small[0]:.4f}")

# %%
# im2col: copy every k x k x C_in window into one row, then ONE matrix multiplication does every dot product.
section("from scratch: im2col + one matmul")


def im2col(X: FloatArray, k: int, stride: int, padding: int) -> tuple[FloatArray, int, int]:
    """Unfold windows. X (N, C, H, W) -> cols (N * H_out * W_out, C * k * k), plus H_out, W_out."""
    N, C, H, Wd = X.shape
    h_out, w_out = out_size(H, k, padding, stride), out_size(Wd, k, padding, stride)
    Xp = np.pad(X, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    cols = np.empty((N, C, k, k, h_out, w_out))
    for di in range(k):  # only k * k Python iterations; each copies a strided slice of every window
        for dj in range(k):
            cols[:, :, di, dj] = Xp[:, :, di : di + stride * h_out : stride, dj : dj + stride * w_out : stride]
    # (N, C, k, k, H_out, W_out) -> (N, H_out, W_out, C, k, k) -> one row per output position
    cols = cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * h_out * w_out, C * k * k)
    return cols, h_out, w_out


def conv2d_im2col(X: FloatArray, W: FloatArray, b: FloatArray, stride: int, padding: int) -> FloatArray:
    """Conv as a matmul. X (N, C_in, H, W), W (C_out, C_in, k, k), b (C_out,) -> (N, C_out, H_out, W_out)."""
    N = X.shape[0]
    C_out, C_in, k, _ = W.shape
    cols, h_out, w_out = im2col(X, k, stride, padding)  # (N*H_out*W_out, C_in*k*k)
    W_row = W.reshape(C_out, C_in * k * k)  # each filter flattened into one row
    Y = cols @ W_row.T + b  # (N*H_out*W_out, C_out): the A2.2 shape rule (P, D) @ (D, C_out)
    return Y.reshape(N, h_out, w_out, C_out).transpose(0, 3, 1, 2)


cols, ho, wo = im2col(X_small, 3, 1, 0)
print(f"cols {cols.shape} = (N * H_out * W_out, C_in * k * k) = ({2} * {ho} * {wo}, {3} * 3 * 3)")
print(f"W as rows {W_small.reshape(4, -1).shape}; cols @ W_row.T -> {(cols @ W_small.reshape(4, -1).T).shape}")
np.testing.assert_allclose(conv2d_im2col(X_small, W_small, b_small, 1, 0), Y_small, rtol=1e-10, atol=1e-12)
print("im2col version equals the loop version: OK")

# %%
# With PyTorch: check both against F.conv2d over a grid of kernel sizes, strides and paddings,
# and check every output shape against the formula.
section("with PyTorch: F.conv2d on a grid of settings")
n_checked = 0
for k, stride, padding in product([1, 3, 5], [1, 2, 3], [0, 1, 2]):
    X = rng.normal(size=(2, 3, 9, 8))  # non-square on purpose
    W = rng.normal(size=(4, 3, k, k))
    b = rng.normal(size=4)
    mine_loops = conv2d_loops(X, W, b, stride, padding)
    mine_cols = conv2d_im2col(X, W, b, stride, padding)
    theirs = F.conv2d(torch.tensor(X), torch.tensor(W), torch.tensor(b), stride=stride, padding=padding).numpy()
    expected_shape = (2, 4, out_size(9, k, padding, stride), out_size(8, k, padding, stride))
    assert theirs.shape == expected_shape == mine_cols.shape, (theirs.shape, expected_shape)
    np.testing.assert_allclose(mine_loops, theirs, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(mine_cols, theirs, rtol=1e-10, atol=1e-10)
    n_checked += 1
print(f"{n_checked} settings (k in 1,3,5; stride in 1,2,3; padding in 0,1,2), input (2, 3, 9, 8), float64")
print("loops and im2col match F.conv2d; every shape matches floor((n + 2p - k) / s) + 1: OK")
X32 = rng.normal(size=(2, 3, 9, 8)).astype(np.float32)
W32 = rng.normal(size=(4, 3, 3, 3)).astype(np.float32)
b32 = np.zeros(4, dtype=np.float32)
diff32 = np.abs(conv2d_im2col(X32.astype(np.float64), W32.astype(np.float64), b32.astype(np.float64), 1, 1)
                - F.conv2d(torch.tensor(X32), torch.tensor(W32), padding=1).numpy()).max()
print(f"float32 PyTorch vs float64 im2col: max |difference| {diff32:.1e} (< 1e-5: OK)" if diff32 < 1e-5 else "FAIL")

# %%
# nn.Conv2d is the same function with learnable W and b; its weight has exactly the shape we used.
section("nn.Conv2d: weights, parameters and the MLP comparison")
conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=5, stride=1, padding=2)
print(f"nn.Conv2d(3, 16, 5, padding=2): weight {tuple(conv.weight.shape)}, bias {tuple(conv.bias.shape)}")
n_conv = sum(p.numel() for p in conv.parameters())
print(f"parameters: 16 * 3 * 5 * 5 + 16 = {16 * 3 * 5 * 5 + 16} (torch: {n_conv})")
x_img = torch.randn(1, 3, 32, 32)
print(f"on a (1, 3, 32, 32) image -> {tuple(conv(x_img).shape)}")
with torch.no_grad():
    mine = conv2d_im2col(x_img.double().numpy(), conv.weight.double().numpy(), conv.bias.double().numpy(), 1, 2)
np.testing.assert_allclose(mine, conv(x_img).detach().numpy(), rtol=1e-4, atol=1e-5)  # float32 module
print("our im2col conv with nn.Conv2d's weights matches nn.Conv2d (float32, atol 1e-5): OK")
dense_out = 16 * 32 * 32
dense_params = 3 * 32 * 32 * dense_out + dense_out
print(f"a dense layer with the same input and output sizes: {3 * 32 * 32} x {dense_out} + {dense_out} = {dense_params:,} parameters")
print(f"ratio dense / conv: {dense_params / n_conv:,.0f}x")

# %%
# Backward pass from scratch. With Y = cols @ W_row.T + b, the gradients are matmuls too (A4.3, C1.2):
# dW_row = dY_flat.T @ cols, db = dY summed, dcols = dY_flat @ W_row; then col2im scatter-adds dcols
# back into the image, because one input pixel sits in several overlapping windows.
section("backward pass from scratch, checked against autograd")


def col2im(dcols: FloatArray, X_shape: tuple[int, ...], k: int, stride: int, padding: int) -> FloatArray:
    """Fold row gradients back into the image, adding overlaps. dcols (N*H_out*W_out, C*k*k) -> (N, C, H, W)."""
    N, C, H, Wd = X_shape
    h_out, w_out = out_size(H, k, padding, stride), out_size(Wd, k, padding, stride)
    d = dcols.reshape(N, h_out, w_out, C, k, k).transpose(0, 3, 4, 5, 1, 2)  # (N, C, k, k, H_out, W_out)
    dXp = np.zeros((N, C, H + 2 * padding, Wd + 2 * padding))
    for di in range(k):
        for dj in range(k):
            dXp[:, :, di : di + stride * h_out : stride, dj : dj + stride * w_out : stride] += d[:, :, di, dj]
    return dXp[:, :, padding : padding + H, padding : padding + Wd]  # drop the padding's gradient


def conv2d_backward(dY: FloatArray, X: FloatArray, W: FloatArray, stride: int, padding: int
                    ) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Gradients of a conv. dY (N, C_out, H_out, W_out) -> dX (N, C_in, H, W), dW (C_out, C_in, k, k), db (C_out,)."""
    C_out, C_in, k, _ = W.shape
    cols, _, _ = im2col(X, k, stride, padding)  # (P, C_in*k*k), P = N*H_out*W_out
    dY_flat = dY.transpose(0, 2, 3, 1).reshape(-1, C_out)  # (P, C_out), rows in the same order as cols
    dW = (dY_flat.T @ cols).reshape(W.shape)  # (C_out, P) @ (P, C_in*k*k)
    db = dY_flat.sum(axis=0)  # (C_out,)
    dcols = dY_flat @ W.reshape(C_out, -1)  # (P, C_out) @ (C_out, C_in*k*k)
    dX = col2im(dcols, X.shape, k, stride, padding)
    return dX, dW, db


for stride, padding in [(1, 0), (1, 1), (2, 1), (3, 2)]:
    X = rng.normal(size=(2, 3, 7, 6))
    W = rng.normal(size=(4, 3, 3, 3))
    b = rng.normal(size=4)
    Xt, Wt, bt = (torch.tensor(a, requires_grad=True) for a in (X, W, b))
    Yt = F.conv2d(Xt, Wt, bt, stride=stride, padding=padding)
    R = torch.randn_like(Yt)  # random weights on the outputs, so no error can cancel out
    (Yt * R).sum().backward()  # dL/dY = R
    dX, dW, db = conv2d_backward(R.numpy(), X, W, stride, padding)
    for mine_g, ref in [(dX, Xt.grad), (dW, Wt.grad), (db, bt.grad)]:
        np.testing.assert_allclose(mine_g, ref.numpy(), rtol=1e-10, atol=1e-10)
    print(f"stride {stride}, padding {padding}: dX {dX.shape}, dW {dW.shape}, db {db.shape} match autograd: OK")

# The worked example's backward pass: X_hand, K_hand, no padding, dL/dY = 1 everywhere.
dX_h, dW_h, db_h = conv2d_backward(np.ones((1, 1, 2, 2)), X_hand[None, None], K_hand[None, None], 1, 0)
print("worked example, dY = ones (2, 2): dW = sum of the 2x2 block of X under each kernel entry:")
print(dW_h[0, 0].astype(int))
print(f"db = {db_h[0]:.0f}; dX:")
print(dX_h[0, 0].astype(int))

# A pixel's gradient sums over every window that contains it: count windows per pixel with dY = 1.
ones_dX, _, _ = conv2d_backward(np.ones((1, 1, 3, 3)), np.zeros((1, 1, 5, 5)), np.ones((1, 1, 3, 3)), 1, 0)
print("5x5 input, 3x3 kernel, no padding: dX with dY = 1 and W = 1 (windows covering each pixel):")
print(ones_dX[0, 0].astype(int))

# %%
# Timing: the point of im2col is speed. (Timings vary; the lines start with ~.)
section("timing")
X_t = rng.normal(size=(TIME_BATCH, 3, 32, 32))
W_t = rng.normal(size=(16, 3, 3, 3))
b_t = np.zeros(16)
t = time.perf_counter()
conv2d_loops(X_t, W_t, b_t, 1, 1)
t_loops = time.perf_counter() - t
t = time.perf_counter()
for _ in range(10):
    conv2d_im2col(X_t, W_t, b_t, 1, 1)
t_cols = (time.perf_counter() - t) / 10
Xt32, Wt32 = torch.tensor(X_t, dtype=torch.float32), torch.tensor(W_t, dtype=torch.float32)
F.conv2d(Xt32, Wt32, padding=1)  # warm-up
t = time.perf_counter()
for _ in range(10):
    F.conv2d(Xt32, Wt32, padding=1)
t_torch = (time.perf_counter() - t) / 10
print(f"batch ({TIME_BATCH}, 3, 32, 32), 16 filters 3x3, padding 1:")
print(f"~ loops {t_loops * 1e3:8.1f} ms   im2col {t_cols * 1e3:6.2f} ms   F.conv2d (float32) {t_torch * 1e3:6.2f} ms")
print(f"~ im2col is {t_loops / t_cols:,.0f}x faster than the loops")

# %%
# Key plot: the scene and what each hand-made kernel responds to.
section("key plot")
fig, axes = plt.subplots(2, 3, figsize=(10, 6.8), dpi=120)
panels = [("input image", scene)] + list(responses.items())
for ax, (name, img) in zip(axes.flat, panels):
    if name.startswith("Sobel"):
        lim = np.abs(img).max()
        im = ax.imshow(img, cmap="RdBu_r", vmin=-lim, vmax=lim)  # signed: red = dark-to-bright, blue = the reverse
    else:
        im = ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
fig.suptitle("Each 3x3 kernel is a pattern detector: blurs average, Sobel kernels fire only on edges of one orientation")
fig.tight_layout()
key_path = IMG / "d1_1_kernels.png"
fig.savefig(key_path, dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Flip K_hand left-right and run the worked example: that is the "true" (flipped) convolution of
#   signal processing; compare with scipy.signal.convolve2d. Deep learning libraries skip the flip.
# - Apply Sobel x then Sobel y to the scene (two layers, no non-linearity). Is the result a new kind
#   of detector, or just one 5x5 kernel? Check by convolving the two kernels with each other.
# - Replace np.pad's zeros with mode="reflect" in conv2d_single and look at the border of the blur.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
