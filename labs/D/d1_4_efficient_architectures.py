# %% [markdown]
# # D1.4 Efficient architectures: depthwise separable convolutions (MobileNet, EfficientNet) — lab
# Lesson: lessons/D/d1_4_efficient_architectures.md
# Run: uv run python labs/D/d1_4_efficient_architectures.py   (CPU, defaults: ~40 s; no downloads:
#      the models are built with random weights and their published accuracy is read from torchvision)
# GPU: no

# %%
from __future__ import annotations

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
import torchvision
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
OUT = ROOT / "outputs" / "d1_4"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "D" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: this lab measures latency on the machine it runs on; the knob only adds repetitions.
# On a GPU, the ranking of the models by latency can differ from the CPU's: that is part of the lesson.
GPU_SCALE = False
TIMING_REPEATS = 30 if GPU_SCALE else 10
torch.set_num_threads(torch.get_num_threads())  # use every core; latency numbers are for this laptop
print(f"~ torch {torch.__version__}, device {DEVICE}, CPU threads {torch.get_num_threads()}")

# %%
# Worked example by hand: C_in = 32, C_out = 64, k = 3, output 16 x 16 (padding 1, stride 1). No biases.
section("worked example by hand")


def conv_cost(c_in: int, c_out: int, k: int, h_out: int, w_out: int, groups: int = 1) -> tuple[int, int]:
    """(weights, multiply-adds) of a conv with `groups` groups: each output channel sees c_in / groups inputs."""
    weights = c_out * (c_in // groups) * k * k
    return weights, weights * h_out * w_out  # every weight is used once per output position


def separable_cost(c_in: int, c_out: int, k: int, h_out: int, w_out: int) -> tuple[int, int]:
    """Depthwise k x k (groups = c_in) followed by a 1 x 1 pointwise conv."""
    dw = conv_cost(c_in, c_in, k, h_out, w_out, groups=c_in)
    pw = conv_cost(c_in, c_out, 1, h_out, w_out)
    return dw[0] + pw[0], dw[1] + pw[1]


std = conv_cost(32, 64, 3, 16, 16)
dw = conv_cost(32, 32, 3, 16, 16, groups=32)
pw = conv_cost(32, 64, 1, 16, 16)
sep = separable_cost(32, 64, 3, 16, 16)
print(f"standard 3x3, 32 -> 64:  weights 64*32*9 = {std[0]:,}   multiply-adds x 16*16 = {std[1]:,}")
print(f"depthwise 3x3, 32 groups: weights 32*1*9  = {dw[0]:,}       multiply-adds = {dw[1]:,}")
print(f"pointwise 1x1, 32 -> 64:  weights 64*32   = {pw[0]:,}     multiply-adds = {pw[1]:,}")
print(f"separable total:          weights {sep[0]:,}    multiply-adds {sep[1]:,}")
print(f"ratio separable / standard = {sep[1] / std[1]:.4f}; formula 1/C_out + 1/k^2 = 1/64 + 1/9 = {1 / 64 + 1 / 9:.4f}")

# %%
# From scratch: depthwise and pointwise convolutions in NumPy, checked against F.conv2d.
section("from scratch: depthwise and pointwise convolutions")


def depthwise_conv(X: FloatArray, D: FloatArray, padding: int) -> FloatArray:
    """One k x k filter per channel, no mixing across channels. X (N, C, H, W), D (C, k, k) -> (N, C, H_out, W_out)."""
    N, C, H, W = X.shape
    k = D.shape[-1]
    Xp = np.pad(X, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    h_out, w_out = H + 2 * padding - k + 1, W + 2 * padding - k + 1
    Y = np.zeros((N, C, h_out, w_out))
    for u in range(k):  # loop over kernel offsets (k * k iterations), vectorized over N, C and positions
        for v in range(k):
            Y += Xp[:, :, u : u + h_out, v : v + w_out] * D[None, :, u, v, None, None]
    return Y


def pointwise_conv(X: FloatArray, P: FloatArray) -> FloatArray:
    """1 x 1 conv = a matrix multiply over channels at every pixel. X (N, C_in, H, W), P (C_out, C_in) -> (N, C_out, H, W)."""
    return np.einsum("oc,nchw->nohw", P, X)


X = rng.normal(size=(2, 32, 16, 16))
D = rng.normal(size=(32, 3, 3))
P = rng.normal(size=(64, 32))
Y_dw = depthwise_conv(X, D, padding=1)
Y_sep = pointwise_conv(Y_dw, P)
Xt = torch.tensor(X)
ref_dw = F.conv2d(Xt, torch.tensor(D)[:, None], padding=1, groups=32)  # weight (C, 1, k, k)
ref_sep = F.conv2d(ref_dw, torch.tensor(P)[:, :, None, None])  # weight (C_out, C_in, 1, 1)
np.testing.assert_allclose(Y_dw, ref_dw.numpy(), rtol=1e-10, atol=1e-10)
np.testing.assert_allclose(Y_sep, ref_sep.numpy(), rtol=1e-10, atol=1e-10)
print(f"X {X.shape} -> depthwise {Y_dw.shape} -> pointwise {Y_sep.shape}")
print("depthwise matches F.conv2d(groups=32), pointwise matches a 1x1 F.conv2d: OK")

# A separable block is a standard conv with a constrained ("rank-1 per pair of channels") kernel:
# W[o, c, u, v] = P[o, c] * D[c, u, v]. Build that kernel and check it gives the same output.
W_equiv = P[:, :, None, None] * D[None, :, :, :]  # (64, 32, 3, 3)
Y_std = F.conv2d(Xt, torch.tensor(W_equiv), padding=1).numpy()
np.testing.assert_allclose(Y_sep, Y_std, rtol=1e-9, atol=1e-9)
print(f"equivalent standard kernel {W_equiv.shape}: same output: OK")
# A random standard kernel is NOT of that form: for a fixed input channel c, the 64 output channels'
# 3x3 slices are all multiples of D[c] in the separable case (rank 1), but not in general.
W_rand = rng.normal(size=(64, 32, 3, 3))
rank_sep = np.linalg.matrix_rank(W_equiv[:, 0].reshape(64, 9))
rank_rand = np.linalg.matrix_rank(W_rand[:, 0].reshape(64, 9))
print(f"rank of the (64, 9) matrix of slices W[:, 0]: separable {rank_sep}, random standard kernel {rank_rand}")

# %%
# With PyTorch: count weights and multiply-adds with forward hooks, and check the formula.
section("with PyTorch: counting weights and multiply-adds")


def count_macs(model: nn.Module, x: torch.Tensor) -> int:
    """Multiply-adds of every Conv2d and Linear in one forward pass, measured with forward hooks."""
    total = 0

    def hook(m: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total
        if isinstance(m, nn.Conv2d):
            k_h, k_w = m.kernel_size
            total += out.numel() // out.shape[0] * (m.in_channels // m.groups) * k_h * k_w
        elif isinstance(m, nn.Linear):
            total += out.numel() // out.shape[0] * m.in_features

    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model.eval()(x)
    for hd in handles:
        hd.remove()
    return total


def standard_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU())


def separable_block(c_in: int, c_out: int) -> nn.Sequential:
    """MobileNet v1's block: depthwise 3x3 + BN + ReLU, then pointwise 1x1 + BN + ReLU."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_in, 3, padding=1, groups=c_in, bias=False), nn.BatchNorm2d(c_in), nn.ReLU(),
        nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
    )


def conv_weights(model: nn.Module) -> int:
    return sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Conv2d))


x16 = torch.randn(1, 32, 16, 16)
for name, blk, formula in [("standard", standard_block(32, 64), std), ("separable", separable_block(32, 64), sep)]:
    w, macs = conv_weights(blk), count_macs(blk, x16)
    print(f"{name:9s} block 32 -> 64 at 16x16: conv weights {w:,} (formula {formula[0]:,}), "
          f"multiply-adds {macs:,} (formula {formula[1]:,})")
    assert (w, macs) == formula

# %%
# Timing on this CPU: theory says ~8x fewer multiply-adds. What does the clock say? (Lines with ~ vary.)
section("timing a standard and a separable block on this CPU")


def time_module(model: nn.Module, x: torch.Tensor, repeats: int) -> float:
    """Median seconds per forward pass, after 2 warm-up passes."""
    model.eval()
    with torch.inference_mode():
        for _ in range(2):
            model(x)
        times = []
        for _ in range(repeats):
            t = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - t)
    return float(np.median(times))


block_rows = []
for c in [32, 128, 512]:
    hw = {32: 64, 128: 32, 512: 8}[c]  # wide layers sit at low resolution, as in a real network
    x = torch.randn(8, c, hw, hw)
    s_blk, p_blk = standard_block(c, c), separable_block(c, c)
    ratio_macs = count_macs(p_blk, x[:1]) / count_macs(s_blk, x[:1])
    t_s, t_p = time_module(s_blk, x, TIMING_REPEATS), time_module(p_blk, x, TIMING_REPEATS)
    block_rows.append((c, hw, ratio_macs, t_p / t_s))
    print(f"C = {c:3d} at {hw}x{hw}: separable/standard multiply-adds {ratio_macs:.3f} (formula {1 / c + 1 / 9:.3f})")
    print(f"~   time standard {t_s * 1e3:7.2f} ms, separable {t_p * 1e3:7.2f} ms, separable/standard {t_p / t_s:.2f}")

# %%
# torchvision models: parameters, multiply-adds, CPU latency, and published ImageNet accuracy.
section("torchvision models: size, compute, latency and accuracy")
MODELS = {
    "mobilenet_v3_small": torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
    "mobilenet_v3_large": torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1,
    "efficientnet_b0": torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1,
    "resnet18": torchvision.models.ResNet18_Weights.IMAGENET1K_V1,
    "resnet50": torchvision.models.ResNet50_Weights.IMAGENET1K_V1,
}
x224 = torch.randn(1, 3, 224, 224)
x224_b8 = torch.randn(8, 3, 224, 224)
table = []
for name, weights in MODELS.items():
    model = getattr(torchvision.models, name)(weights=None)  # random weights: same architecture, no download
    params = sum(p.numel() for p in model.parameters())
    assert params == weights.meta["num_params"], (params, weights.meta["num_params"])
    macs = count_macs(model, x224)
    acc = weights.meta["_metrics"]["ImageNet-1K"]["acc@1"]  # VERIFY in the torchvision docs
    t1 = time_module(model, x224, TIMING_REPEATS)
    t8 = time_module(model, x224_b8, max(3, TIMING_REPEATS // 3))
    table.append((name, params, macs, acc, t1, t8))
    print(f"{name:19s} params {params / 1e6:5.2f} M  multiply-adds {macs / 1e9:5.3f} G  "
          f"published ImageNet top-1 {acc:.1f}% (torchvision GFLOPs {weights.meta['_ops']:.3f})")
    print(f"~ {name:19s} CPU latency batch 1: {t1 * 1e3:6.1f} ms   batch 8: {t8 * 1e3:6.1f} ms ({t8 / 8 * 1e3:5.1f} ms/image)")
mob, rn = table[0], table[3]
print(f"mobilenet_v3_small vs resnet18: {rn[1] / mob[1]:.1f}x fewer params, {rn[2] / mob[2]:.0f}x fewer multiply-adds, "
      f"{rn[3] - mob[3]:.1f} points lower top-1")
print(f"~ and {rn[4] / mob[4]:.1f}x faster at batch 1 on this CPU")

# %%
# Key plot: published accuracy against measured CPU latency, and the block-level cost ratios.
section("key plot")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=120)
markers = ["o", "s", "D", "^", "v"]
for (name, params, macs, acc, t1, _), mk in zip(table, markers):
    axes[0].scatter(t1 * 1e3, acc, s=40 + params / 1e6 * 6, marker=mk, label=f"{name} ({params / 1e6:.1f} M params)")
axes[0].set(title="Accuracy versus latency on this laptop CPU (marker area ~ params)",
            xlabel="latency, batch 1, 224x224 (ms, log scale)", ylabel="published ImageNet top-1 (%)", xscale="log")
axes[0].legend(loc="upper left", fontsize=8)
cs = [str(r[0]) for r in block_rows]
xpos = np.arange(len(cs))
axes[1].bar(xpos - 0.2, [r[2] for r in block_rows], width=0.4, label="multiply-adds (separable / standard)", hatch="//")
axes[1].bar(xpos + 0.2, [r[3] for r in block_rows], width=0.4, label="measured time (separable / standard)")
axes[1].axhline(1.0, color="gray", lw=0.8, ls=":")
axes[1].set(title="Separable blocks save far more arithmetic than time", xlabel="channels C (C -> C block)",
            ylabel="ratio, separable / standard", xticks=xpos, xticklabels=cs)
axes[1].legend(loc="upper right", fontsize=8)
fig.tight_layout()
key_path = IMG / "d1_4_accuracy_latency.png"
fig.savefig(key_path, dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Time the models at batch 32. Which ranking changes, and why might a GPU rank them differently again?
# - Change k to 5 and 7 in the worked example. How does the separable/standard ratio change, and why
#   does the formula 1/C_out + 1/k^2 predict it?
# - torch.compile both blocks (CPU) and re-time them; does the gap close?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
