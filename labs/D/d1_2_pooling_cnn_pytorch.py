# %% [markdown]
# # D1.2 Pooling, receptive fields and a CNN in PyTorch — lab
# Lesson: lessons/D/d1_2_pooling_cnn_pytorch.md
# Run: uv run python labs/D/d1_2_pooling_cnn_pytorch.py   (CPU, defaults: ~1 min; uses the
#      Fashion-MNIST files from C2.2 in data/fashion_mnist/, downloading them if missing, ~30 MB)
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
from matplotlib.patches import Rectangle
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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
OUT = ROOT / "outputs" / "d1_2"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "D" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min.
GPU_SCALE = False
N_TRAIN = 50_000 if GPU_SCALE else 10_000  # Fashion-MNIST training images used
N_VAL = 10_000 if GPU_SCALE else 2_000  # validation images, held out from the training split
N_TEST = 10_000 if GPU_SCALE else 2_000  # official test split images, used once at the end
EPOCHS = 20 if GPU_SCALE else 8
BATCH_SIZE = 64
LR = 1e-3  # Adam (C3.1), the same for both models so the comparison is about the architecture
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand: 2x2 max and average pooling with stride 2 on a 4x4 input, and the backward pass.
section("worked example by hand")
X_hand = np.array([[1, 3, 2, 0], [4, 2, 1, 5], [0, 1, 3, 2], [2, 6, 1, 1]], dtype=np.float64)


def pool2d_forward(X: FloatArray, k: int, stride: int, mode: str) -> tuple[FloatArray, FloatArray]:
    """Max or average pooling, no padding. X (N, C, H, W) -> Y (N, C, H_out, W_out), plus argmax (N, C, H_out, W_out)."""
    N, C, H, W = X.shape
    h_out, w_out = (H - k) // stride + 1, (W - k) // stride + 1
    Y = np.zeros((N, C, h_out, w_out))
    arg = np.zeros((N, C, h_out, w_out), dtype=np.int64)  # flat index of the winner inside each k x k window
    for i in range(h_out):
        for j in range(w_out):
            win = X[:, :, i * stride : i * stride + k, j * stride : j * stride + k].reshape(N, C, k * k)
            if mode == "max":
                arg[:, :, i, j] = win.argmax(axis=-1)  # ties: the first maximum, as PyTorch does
                Y[:, :, i, j] = win.max(axis=-1)
            else:
                Y[:, :, i, j] = win.mean(axis=-1)
    return Y, arg


def pool2d_backward(dY: FloatArray, X_shape: tuple[int, ...], arg: FloatArray, k: int, stride: int, mode: str
                    ) -> FloatArray:
    """Gradient of pooling. dY (N, C, H_out, W_out) -> dX (N, C, H, W)."""
    dX = np.zeros(X_shape)
    N, C, h_out, w_out = dY.shape
    for i in range(h_out):
        for j in range(w_out):
            rows, cols = slice(i * stride, i * stride + k), slice(j * stride, j * stride + k)
            if mode == "max":
                # only the winner affected the output, so only it receives the gradient
                u, v = np.divmod(arg[:, :, i, j], k)  # (N, C) row and column inside the window
                n_idx, c_idx = np.meshgrid(np.arange(N), np.arange(C), indexing="ij")
                np.add.at(dX, (n_idx, c_idx, i * stride + u, j * stride + v), dY[:, :, i, j])
            else:
                # every input in the window contributed 1/k^2 of the output
                dX[:, :, rows, cols] += dY[:, :, i, j][:, :, None, None] / (k * k)
    return dX


Ym, argm = pool2d_forward(X_hand[None, None], 2, 2, "max")
Ya, _ = pool2d_forward(X_hand[None, None], 2, 2, "avg")
print(f"input:\n{X_hand.astype(int)}")
print(f"max pool 2x2, stride 2:\n{Ym[0, 0].astype(int)}")
print(f"avg pool 2x2, stride 2:\n{Ya[0, 0]}")
dY_hand = np.array([[1.0, 2.0], [3.0, 4.0]])[None, None]
print(f"backward with dL/dY = [[1, 2], [3, 4]]")
print(f"max pool dX (gradient goes to each window's winner only):\n{pool2d_backward(dY_hand, (1, 1, 4, 4), argm, 2, 2, 'max')[0, 0].astype(int)}")
print(f"avg pool dX (each window shares its gradient equally):\n{pool2d_backward(dY_hand, (1, 1, 4, 4), argm, 2, 2, 'avg')[0, 0]}")

# %%
# From scratch versus PyTorch: forward and backward, max and average, on random data.
section("pooling from scratch, checked against PyTorch")
for mode, k, stride in [("max", 2, 2), ("max", 3, 2), ("max", 3, 1), ("avg", 2, 2), ("avg", 3, 2)]:
    X = rng.normal(size=(2, 3, 9, 8))
    Y, arg = pool2d_forward(X, k, stride, mode)
    Xt = torch.tensor(X, requires_grad=True)
    pool = F.max_pool2d if mode == "max" else F.avg_pool2d
    Yt = pool(Xt, kernel_size=k, stride=stride)
    R = torch.randn_like(Yt)
    (Yt * R).sum().backward()
    np.testing.assert_allclose(Y, Yt.detach().numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pool2d_backward(R.numpy(), X.shape, arg, k, stride, mode), Xt.grad.numpy(),
                               rtol=1e-12, atol=1e-12)
    print(f"{mode} pool k={k} stride={stride}: Y {Y.shape}, forward and backward match PyTorch: OK")
print("(k=3, stride 2 and stride 1 are overlapping windows: one input can win in several windows)")

# %%
# Small shifts: max pooling's output does not change when the winner moves inside its window.
section("pooling and small shifts")
x_dot = np.zeros((1, 1, 8, 8))
x_dot[0, 0, 2, 2] = 1.0  # one bright pixel
for shift in [0, 1, 2]:
    xs = np.roll(x_dot, shift, axis=3)
    ym, _ = pool2d_forward(xs, 2, 2, "max")
    print(f"bright pixel at column {2 + shift}: max-pooled row 1 = {ym[0, 0, 1].astype(int).tolist()}")

# %%
# Receptive field calculator. Walk the layers in order, keeping two numbers:
#   r = receptive field so far (in input pixels), j = jump (input pixels between neighbouring units).
# A layer with kernel k and stride s gives r <- r + (k - 1) * j and j <- j * s.
section("receptive field calculator")


def receptive_field(layers: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """RF and jump after each layer. layers: [(kernel, stride), ...] -> [(r, j), ...]."""
    r, j, out = 1, 1, []
    for k, s in layers:
        r = r + (k - 1) * j
        j = j * s
        out.append((r, j))
    return out


STACKS = {
    "three 3x3 convs": [(3, 1), (3, 1), (3, 1)],
    "one 7x7 conv": [(7, 1)],
    "conv3, pool2, conv3, pool2, conv3": [(3, 1), (2, 2), (3, 1), (2, 2), (3, 1)],
    "LeNet-style: conv5, pool2, conv5, pool2": [(5, 1), (2, 2), (5, 1), (2, 2)],
}
for name, layers in STACKS.items():
    rf = receptive_field(layers)
    print(f"{name:40s} r after each layer {[r for r, _ in rf]}, jumps {[j for _, j in rf]}")
print(f"weights with C channels in and out: three 3x3 convs 3 x 9 C^2 = {3 * 9} C^2; one 7x7 conv {7 * 7} C^2")


# %%
# Check the calculator on a real network: back-propagate a gradient of 1 from ONE output unit and see
# which input pixels receive a non-zero gradient. All weights are set to 1 and there are no ReLUs, so
# nothing cancels; average pooling (not max) so that every pixel in the window is connected.
section("receptive field, measured by back-propagating one pixel")


def build_stack(layers: list[tuple[int, int]]) -> nn.Sequential:
    """A single-channel stack: conv for stride-1 layers, average pooling for stride-2 layers, weights = 1."""
    mods: list[nn.Module] = []
    for k, s in layers:
        if s == 1:
            conv = nn.Conv2d(1, 1, k, bias=False)
            nn.init.ones_(conv.weight)
            mods.append(conv)
        else:
            mods.append(nn.AvgPool2d(k, s))
    return nn.Sequential(*mods).double()


measured: dict[str, np.ndarray] = {}
for name, layers in STACKS.items():
    net = build_stack(layers)
    x = torch.zeros(1, 1, 48, 48, dtype=torch.float64, requires_grad=True)
    y = net(x)
    ci, cj = y.shape[2] // 2, y.shape[3] // 2  # a unit near the centre of the output
    y[0, 0, ci, cj].backward()
    nz = (x.grad[0, 0] != 0).numpy()
    rows, cols = np.where(nz.any(axis=1))[0], np.where(nz.any(axis=0))[0]
    size = (rows.max() - rows.min() + 1, cols.max() - cols.min() + 1)
    measured[name] = x.grad[0, 0].numpy()
    predicted = receptive_field(layers)[-1][0]
    print(f"{name:40s} output {tuple(y.shape[2:])}, non-zero input region {size[0]}x{size[1]}, "
          f"calculator {predicted}: {'OK' if size == (predicted, predicted) else 'MISMATCH'}")

# The same check with max pooling: the gradient reaches only the winners, so the region that ACTUALLY
# influenced this output for this input is smaller than the receptive field.
net_max = nn.Sequential(nn.Conv2d(1, 1, 3), nn.MaxPool2d(2), nn.Conv2d(1, 1, 3), nn.MaxPool2d(2), nn.Conv2d(1, 1, 3)).double()
x = torch.randn(1, 1, 48, 48, dtype=torch.float64, requires_grad=True)
y = net_max(x)
y[0, 0, y.shape[2] // 2, y.shape[3] // 2].backward()
print(f"same stack with max pooling and random weights: {(x.grad != 0).sum().item()} input pixels get gradient "
      f"(the receptive field has {receptive_field(STACKS['conv3, pool2, conv3, pool2, conv3'])[-1][0] ** 2})")

# %%
# Data: Fashion-MNIST, the C2.2 split sizes scaled up. Loaded once into tensors (fast on the CPU).
section("data: Fashion-MNIST")
fm_root = DATA / "fashion_mnist"
fm_train = torchvision.datasets.FashionMNIST(fm_root, train=True, download=True)
fm_test = torchvision.datasets.FashionMNIST(fm_root, train=False, download=True)
print(f"source: torchvision.datasets.FashionMNIST -> {fm_root.relative_to(ROOT).as_posix()}")
gen = torch.Generator().manual_seed(SEED)
idx = torch.randperm(len(fm_train), generator=gen)
tr_idx, va_idx = idx[:N_TRAIN], idx[N_TRAIN : N_TRAIN + N_VAL]
te_idx = torch.randperm(len(fm_test), generator=gen)[:N_TEST]


def to_float(images: torch.Tensor) -> torch.Tensor:
    """uint8 (n, 28, 28) -> float32 (n, 1, 28, 28) in [0, 1]."""
    return images.float().div(255).unsqueeze(1)


X_tr, y_tr = to_float(fm_train.data[tr_idx]), fm_train.targets[tr_idx]
X_va, y_va = to_float(fm_train.data[va_idx]), fm_train.targets[va_idx]
X_te, y_te = to_float(fm_test.data[te_idx]), fm_test.targets[te_idx]
print(f"train {tuple(X_tr.shape)}, val {tuple(X_va.shape)}, test {tuple(X_te.shape)}; pixel range [0, 1]")
val_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=512)
test_loader = DataLoader(TensorDataset(X_te, y_te), batch_size=512)

# %%
# With PyTorch: a LeNet-style CNN. Print every layer's output shape and check it against the formula.
section("a LeNet-style CNN: shapes and parameters")


def lenet_style() -> nn.Sequential:
    """Conv(1->6, 5, pad 2) -> pool -> Conv(6->16, 5) -> pool -> 400 -> 120 -> 84 -> 10."""
    return nn.Sequential(
        nn.Conv2d(1, 6, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool2d(2),  # (6, 28, 28) -> (6, 14, 14)
        nn.Conv2d(6, 16, kernel_size=5), nn.ReLU(), nn.MaxPool2d(2),  # (16, 10, 10) -> (16, 5, 5)
        nn.Flatten(),  # (16 * 5 * 5,) = (400,)
        nn.Linear(400, 120), nn.ReLU(),
        nn.Linear(120, 84), nn.ReLU(),
        nn.Linear(84, 10),  # logits
    )


def small_cnn() -> nn.Sequential:
    """A small modern CNN: 3x3 convs with padding 1, 32 then 64 channels, one linear head."""
    return nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # (32, 28, 28) -> (32, 14, 14)
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # (64, 14, 14) -> (64, 7, 7)
        nn.Flatten(),  # (64 * 7 * 7,) = (3136,)
        nn.Linear(64 * 7 * 7, 10),
    )


def mlp() -> nn.Sequential:
    """The Part C MLP (C2.2): 784 -> 256 -> 10, without dropout."""
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


torch.manual_seed(SEED)
cnn = lenet_style()
h = torch.zeros(1, 1, 28, 28)
for layer in cnn:
    h = layer(h)
    print(f"{type(layer).__name__:10s} -> {tuple(h.shape[1:])}  params {n_params(layer):>6}")
print(f"LeNet-style total params {n_params(cnn):,}")
h = torch.zeros(1, 1, 28, 28)
for layer in small_cnn():
    h = layer(h)
    if not isinstance(layer, nn.ReLU):
        print(f"small CNN {type(layer).__name__:10s} -> {tuple(h.shape[1:])}  params {n_params(layer):>6}")
print(f"small CNN total params {n_params(small_cnn()):,}; MLP 784-256-10 params {n_params(mlp()):,}")


# %%
# Train both with the same data, optimizer, learning rate, batches and epochs (the C2.2 loops).
section("training the CNN and the MLP")


def train_one_epoch(model: nn.Module, loader: DataLoader, opt: torch.optim.Optimizer) -> float:
    """One pass over loader; return the mean per-example training loss."""
    model.train()
    total, count = 0.0, 0
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        loss = F.cross_entropy(model(X), y)
        loss.backward()
        opt.step()
        total += loss.item() * len(y)
        count += len(y)
    return total / count


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    """Return (mean loss, accuracy) in eval mode."""
    model.eval()
    total, correct, count = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        logits = model(X)
        total += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        count += len(y)
    return total / count, correct / count


results: dict[str, dict[str, list[float]]] = {}
models: dict[str, nn.Module] = {}
for name, make in [("MLP 784-256-10", mlp), ("LeNet-style CNN", lenet_style), ("small CNN 32-64", small_cnn)]:
    torch.manual_seed(SEED)
    model = make().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    # a fresh loader with the same seed: every model sees the same batches in the same order
    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(SEED))
    hist: dict[str, list[float]] = {"train_loss": [], "val_acc": []}
    t_m = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        tr = train_one_epoch(model, train_loader, opt)
        _, va = evaluate(model, val_loader)
        hist["train_loss"].append(tr)
        hist["val_acc"].append(va)
    print(f"{name:18s} params {n_params(model):>7,}  train loss by epoch {' '.join(f'{v:.3f}' for v in hist['train_loss'])}")
    print(f"{'':18s} val acc by epoch {' '.join(f'{v:.3f}' for v in hist['val_acc'])}")
    print(f"~ {name}: {time.perf_counter() - t_m:.1f} s for {EPOCHS} epochs")
    results[name], models[name] = hist, model

# %%
# The test set, once, at the end; then the same test images shifted right and down by 1-3 pixels
# (zeros fill the gap). The models never saw shifted images in training.
section("test set, once, and shifted test images")


def shift_images(X: torch.Tensor, s: int) -> torch.Tensor:
    """Move every image s pixels right and s pixels down, filling with 0. (n, 1, 28, 28) -> same."""
    return F.pad(X, (s, 0, s, 0))[:, :, :28, :28]


SHIFTS = [0, 1, 2, 3]
shift_acc: dict[str, list[float]] = {}
for name, model in models.items():
    te_loss, te_acc = evaluate(model, test_loader)
    shift_acc[name] = [evaluate(model, DataLoader(TensorDataset(shift_images(X_te, s), y_te), batch_size=512))[1]
                       for s in SHIFTS]
    print(f"{name:18s} test loss {te_loss:.4f}  test accuracy {te_acc:.4f}  "
          f"shifted by 1, 2, 3 px: {' '.join(f'{a:.3f}' for a in shift_acc[name][1:])}")

# %%
# Global average pooling: average each channel over all positions. The output no longer depends on H and W.
section("global average pooling")
gap = nn.AdaptiveAvgPool2d(1)
for hw in [(5, 5), (7, 7), (13, 9)]:
    fmap = torch.randn(2, 16, *hw)
    print(f"feature map {tuple(fmap.shape)} -> GAP -> {tuple(gap(fmap).flatten(1).shape)}; "
          f"equals mean over H, W: {torch.allclose(gap(fmap).flatten(1), fmap.mean(dim=(2, 3)))}")

# %%
# Key plot: (left) the measured receptive field of one unit; (right) CNN vs MLP validation accuracy.
section("key plot")
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=120)
g = measured["conv3, pool2, conv3, pool2, conv3"]
im = axes[0].imshow(g, cmap="viridis")
nz_r, nz_c = np.where(g != 0)
rf_size = receptive_field(STACKS["conv3, pool2, conv3, pool2, conv3"])[-1][0]
axes[0].add_patch(Rectangle((nz_c.min() - 0.5, nz_r.min() - 0.5), rf_size, rf_size, fill=False, ec="white", ls="--", lw=1.5))
axes[0].set(title=f"One unit after conv3-pool2-conv3-pool2-conv3\nsees an {rf_size}x{rf_size} input patch (dashed: calculator)",
            xlabel="input column (pixels)", ylabel="input row (pixels)")
fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03, label="gradient of the unit w.r.t. the pixel")
epochs = range(1, EPOCHS + 1)
for (name, hist), marker in zip(results.items(), ["o-", "s--", "^:"]):
    axes[1].plot(epochs, hist["val_acc"], marker, label=f"{name}, {n_params(models[name]):,} params")
    axes[2].plot(SHIFTS, shift_acc[name], marker, label=name)
axes[1].set(title="The small CNN beats the MLP with 4x fewer parameters", xlabel="epoch",
            ylabel="validation accuracy (fraction)")
axes[1].legend(loc="lower right")
axes[2].set(title="CNNs tolerate 1-2 pixel shifts better; none is shift invariant",
            xlabel="test images shifted by (pixels, right and down)", ylabel="test accuracy (fraction)",
            xticks=SHIFTS, ylim=(0, 1))
axes[2].axhline(0.1, color="gray", lw=0.8, ls=":")
axes[2].legend(loc="lower left")
fig.tight_layout()
key_path = IMG / "d1_2_receptive_field_cnn_vs_mlp.png"
fig.savefig(key_path, dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Replace both MaxPool2d layers with AvgPool2d, and then with stride-2 convolutions. Which is best here?
# - Add nn.AdaptiveAvgPool2d(1) before the small CNN's head (Linear(64, 10)) and redo the shift test.
# - Shuffle the pixels of every image with ONE fixed permutation (same for train and test) and retrain
#   both models. The MLP does not care; the CNN loses its advantage. Why?
# - Remove the padding from the first conv and fix the Linear(400, ...) size that breaks.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
