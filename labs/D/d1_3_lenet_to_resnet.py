# %% [markdown]
# # D1.3 Architectures from LeNet to ResNet: what each added, and why residual connections work — lab
# Lesson: lessons/D/d1_3_lenet_to_resnet.md
# Run: uv run python labs/D/d1_3_lenet_to_resnet.py   (CPU, defaults: ~2.5 min plus a one-time
#      ~170 MB CIFAR-10 download into data/cifar10/)
# GPU: helpful (GPU_SCALE trains 56-layer networks on the full CIFAR-10; about 40 min on a T4, VERIFY)

# %%
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import matplotlib
import matplotlib.ticker

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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
OUT = ROOT / "outputs" / "d1_3"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "D" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4; VERIFY the time on the
# day). The paper's figure compares 20 and 56 layers on all 50,000 images for ~64,000 steps; GPU_SCALE
# is a shorter version of that. On a GPU also add random-crop and flip augmentation (D2.2) and AMP (C4.2).
GPU_SCALE = False
N_TRAIN = 45_000 if GPU_SCALE else 5_000  # CIFAR-10 training images (the rest of the 50,000 is validation)
N_VAL = 5_000 if GPU_SCALE else 1_000
BLOCKS_PER_STAGE = 9 if GPU_SCALE else 3  # depth = 6n + 2: n = 3 -> 20 layers, n = 9 -> 56 layers
EPOCHS = 30 if GPU_SCALE else 3
BATCH_SIZE = 128
LR = 0.05  # SGD with momentum 0.9 and weight decay 5e-4, cosine decay to 0 (C3.1, C3.2)
LOG_EVERY = 10  # steps between per-layer gradient-norm readings
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand: a chain of scalar "layers", plain versus residual.
section("worked example: gradients through plain and residual chains")
# Plain:    h_l = a * h_(l-1)              -> dh_L/dh_0 = a^L
# Residual: h_l = h_(l-1) + a * h_(l-1)    -> dh_L/dh_0 = (1 + a)^L
# A layer that has not learned anything useful yet has a small a. Take a = 0.5 and a = 0.05, L = 10.
for a in (0.5, 0.05):
    plain, residual = a**10, (1 + a) ** 10
    print(f"a = {a}: plain chain gradient a^10 = {plain:.3g}; residual chain (1 + a)^10 = {residual:.4f}")
x = torch.tensor(1.0, requires_grad=True)
h = x
for _ in range(10):
    h = h + 0.05 * h
h.backward()
print(f"autograd, residual chain with a = 0.05: dh_10/dh_0 = {x.grad.item():.4f}")
print("block with f(x) = 0 (all residual weights zero): output = ReLU(x + 0) = x for x >= 0, the identity")

# %%
# Parameter counts from the definitions, by formula, checked against torchvision.
section("parameter counts: LeNet-5, VGG-16, ResNet-18")


def conv_params(c_in: int, c_out: int, k: int, bias: bool = True) -> int:
    """Weights of a k x k conv, plus one bias per output channel if bias."""
    return c_out * c_in * k * k + (c_out if bias else 0)


def bn_params(c: int) -> int:
    """BatchNorm's learnable gamma and beta (running statistics are buffers, not parameters)."""
    return 2 * c


def linear_params(d_in: int, d_out: int) -> int:
    return d_in * d_out + d_out


lenet = conv_params(1, 6, 5) + conv_params(6, 16, 5) + linear_params(400, 120) + linear_params(120, 84) + linear_params(84, 10)
print(f"LeNet-style (full C3 connections, as in D1.2): {lenet:,}")

VGG16_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]
vgg_conv, c_in = 0, 3
for v in VGG16_CFG:
    if v != "M":
        vgg_conv += conv_params(c_in, v, 3)
        c_in = v
vgg_fc = linear_params(512 * 7 * 7, 4096) + linear_params(4096, 4096) + linear_params(4096, 1000)
vgg_tv = sum(p.numel() for p in torchvision.models.vgg16(weights=None).parameters())
print(f"VGG-16: conv layers {vgg_conv:,} + fully connected {vgg_fc:,} = {vgg_conv + vgg_fc:,} (torchvision {vgg_tv:,})")
print(f"  share of VGG-16's parameters in the first fully connected layer: {linear_params(25088, 4096) / (vgg_conv + vgg_fc):.1%}")


def basic_block_params(c_in: int, c_out: int, stride: int) -> int:
    """Two 3x3 convs (no bias) + 2 BatchNorms, plus a 1x1 projection + BN when the shape changes."""
    p = conv_params(c_in, c_out, 3, bias=False) + bn_params(c_out) + conv_params(c_out, c_out, 3, bias=False) + bn_params(c_out)
    if stride != 1 or c_in != c_out:
        p += conv_params(c_in, c_out, 1, bias=False) + bn_params(c_out)
    return p


rn18 = conv_params(3, 64, 7, bias=False) + bn_params(64)
c_in = 64
for c_out, stride in [(64, 1), (128, 2), (256, 2), (512, 2)]:  # 4 stages of 2 blocks
    rn18 += basic_block_params(c_in, c_out, stride) + basic_block_params(c_out, c_out, 1)
    c_in = c_out
rn18 += linear_params(512, 1000)
rn18_tv = sum(p.numel() for p in torchvision.models.resnet18(weights=None).parameters())
print(f"ResNet-18: {rn18:,} (torchvision {rn18_tv:,})")
assert vgg_conv + vgg_fc == vgg_tv and rn18 == rn18_tv
print("formulas match torchvision: OK")
for name, w in [("ResNet-18", torchvision.models.ResNet18_Weights.IMAGENET1K_V1),
                ("VGG-16", torchvision.models.VGG16_Weights.IMAGENET1K_V1)]:
    m = w.meta  # read from torchvision's metadata; no weights are downloaded
    print(f"{name}: torchvision ImageNet top-1 {m['_metrics']['ImageNet-1K']['acc@1']:.1f}%, {m['_ops']:.2f} GFLOPs per image (VERIFY)")

# Receptive field of ResNet-18 along its main path: conv7/2, maxpool3/2, then 4 stages of four 3x3
# convs, the first of stages 2-4 with stride 2 (D1.2's recursion).
rf_layers = [(7, 2), (3, 2)] + [(3, 1)] * 4
for _ in range(3):
    rf_layers += [(3, 2)] + [(3, 1)] * 3
r, j = 1, 1
for k, s in rf_layers:
    r, j = r + (k - 1) * j, j * s
print(f"ResNet-18 receptive field (main path): {r} pixels, jump {j}; a 224x224 input ends as a {224 // j}x{224 // j} map")


# %%
# From scratch: the ResNet basic block, with a switch that removes the shortcut ("plain" network).
section("from scratch: BasicBlock, ResNet-20 and plain-20")


class BasicBlock(nn.Module):
    """3x3 conv-BN-ReLU, 3x3 conv-BN, + shortcut, ReLU. x (B, c_in, H, W) -> (B, c_out, H/stride, W/stride)."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1, residual: bool = True) -> None:
        super().__init__()
        self.residual = residual
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)  # BN follows: no bias
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut: nn.Module = nn.Identity()
        if residual and (stride != 1 or c_in != c_out):
            # projection shortcut: a 1x1 conv with the same stride makes x the same shape as F(x)
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))  # F(x)
        if self.residual:
            out = out + self.shortcut(x)  # x + F(x)
        return F.relu(out)


def cifar_resnet(n: int, residual: bool, width: int = 16, n_classes: int = 10) -> nn.Sequential:
    """He et al.'s CIFAR ResNet with 6n + 2 layers: a 3x3 stem, 3 stages of n blocks (16, 32, 64 channels), GAP, linear."""
    layers: list[nn.Module] = [nn.Conv2d(3, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
    c_in = width
    for stage, c_out in enumerate([width, 2 * width, 4 * width]):
        for b in range(n):
            stride = 2 if (b == 0 and stage > 0) else 1  # halve H and W at the start of stages 2 and 3
            layers.append(BasicBlock(c_in, c_out, stride, residual))
            c_in = c_out
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c_in, n_classes)]
    net = nn.Sequential(*layers)
    for m in net.modules():  # He initialization for ReLU networks (C3.3), as torchvision's ResNets do
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    return net


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def n_weight_layers(model: nn.Module) -> int:
    """Convs on the main path plus linear layers (projection shortcuts are not counted, as in the paper)."""
    shortcut_convs = sum(1 for m in model.modules() if isinstance(m, BasicBlock) for s in m.shortcut.modules() if isinstance(s, nn.Conv2d))
    return sum(isinstance(m, (nn.Conv2d, nn.Linear)) for m in model.modules()) - shortcut_convs


blk = BasicBlock(16, 16)
print(f"BasicBlock(16, 16): params {n_params(blk):,} = 2 x 16*16*9 + 2 x 2*16")
blk_down = BasicBlock(16, 32, stride=2)
print(f"BasicBlock(16, 32, stride 2): params {n_params(blk_down):,} (projection shortcut {n_params(blk_down.shortcut)})")
x = torch.randn(2, 16, 32, 32)
print(f"  shapes: x {tuple(x.shape)} -> F(x) and shortcut(x) both {tuple(blk_down.shortcut(x).shape)} -> output {tuple(blk_down(x).shape)}")
with torch.no_grad():  # zero the last BN's gamma: F(x) = 0, so the block passes ReLU(x) straight through
    blk.bn2.weight.zero_()
    blk.eval()
    xp = torch.relu(torch.randn(2, 16, 8, 8))
    print(f"  with the last BN's gamma = 0, BasicBlock(x) == x for x >= 0: {torch.allclose(blk(xp), xp)}")
torch.manual_seed(SEED)
resnet = cifar_resnet(BLOCKS_PER_STAGE, residual=True)
plain = cifar_resnet(BLOCKS_PER_STAGE, residual=False)
print(f"ResNet-{n_weight_layers(resnet)}: {n_params(resnet):,} params; plain-{n_weight_layers(plain)}: {n_params(plain):,} params")
h = torch.zeros(1, 3, 32, 32)
for i, layer in enumerate(resnet):
    h = layer(h)
    if isinstance(layer, (BasicBlock, nn.AdaptiveAvgPool2d, nn.Linear)) and (i < 5 or isinstance(layer, (nn.AdaptiveAvgPool2d, nn.Linear))
                                                                         or layer.conv1.stride[0] == 2):
        print(f"  layer {i:2d} {type(layer).__name__:17s} -> {tuple(h.shape[1:])}")

# %%
# Data: a CIFAR-10 subset, normalized with the training subset's per-channel mean and std.
section("data: CIFAR-10 subset")
cifar_root = DATA / "cifar10"
cifar_train = torchvision.datasets.CIFAR10(cifar_root, train=True, download=True)
print(f"source: torchvision.datasets.CIFAR10 -> {cifar_root.relative_to(ROOT).as_posix()}")
gen = torch.Generator().manual_seed(SEED)
idx = torch.randperm(len(cifar_train), generator=gen)
images = torch.tensor(cifar_train.data).permute(0, 3, 1, 2).float().div(255)  # (50000, 32, 32, 3) uint8 -> (50000, 3, 32, 32)
labels = torch.tensor(cifar_train.targets)
X_tr, y_tr = images[idx[:N_TRAIN]], labels[idx[:N_TRAIN]]
X_va, y_va = images[idx[N_TRAIN : N_TRAIN + N_VAL]], labels[idx[N_TRAIN : N_TRAIN + N_VAL]]
mean, std = X_tr.mean(dim=(0, 2, 3), keepdim=True), X_tr.std(dim=(0, 2, 3), keepdim=True)  # training rows only (B1.4)
X_tr, X_va = (X_tr - mean) / std, (X_va - mean) / std
print(f"train {tuple(X_tr.shape)}, val {tuple(X_va.shape)}; channel means {[round(v, 3) for v in mean.flatten().tolist()]}")
print(f"classes {cifar_train.classes}")
print(f"train class counts {torch.bincount(y_tr, minlength=10).tolist()}")

# %%
# Train both networks identically: same initial seed, same batches, same optimizer and schedule.
# Log the training loss every step and the gradient norm of every conv layer every LOG_EVERY steps.
section("training plain-20 and ResNet-20")


def conv_layers_in_order(model: nn.Module) -> list[nn.Conv2d]:
    """Main-path convolutions from input to output (shortcut projections excluded)."""
    shortcut_ids = {id(s) for m in model.modules() if isinstance(m, BasicBlock) for s in m.shortcut.modules()}
    return [m for m in model.modules() if isinstance(m, nn.Conv2d) and id(m) not in shortcut_ids]


@torch.no_grad()
def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    """(mean loss, accuracy) in eval mode, in batches of 500."""
    model.eval()
    total, correct = 0.0, 0
    for i in range(0, len(y), 500):
        logits = model(X[i : i + 500].to(DEVICE))
        total += F.cross_entropy(logits, y[i : i + 500].to(DEVICE), reduction="sum").item()
        correct += (logits.argmax(1) == y[i : i + 500].to(DEVICE)).sum().item()
    return total / len(y), correct / len(y)


def train(model: nn.Module) -> dict[str, list]:
    """Train with SGD + momentum + cosine schedule; return losses, gradient norms and per-epoch metrics."""
    model.to(DEVICE)
    # drop_last: 5,000 = 39 x 128 + 8, and BatchNorm statistics of an 8-image last batch are noisy enough to spike the loss
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(SEED))
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(loader))
    convs = conv_layers_in_order(model)
    hist: dict[str, list] = {"step_loss": [], "grad_norms": [], "train_eval": [], "val": []}
    step = 0
    for _ in range(EPOCHS):
        model.train()
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = F.cross_entropy(model(X), y)
            loss.backward()
            if step % LOG_EVERY == 0:
                hist["grad_norms"].append([c.weight.grad.norm().item() for c in convs])
            opt.step()
            sched.step()
            hist["step_loss"].append(loss.item())
            step += 1
        hist["train_eval"].append(evaluate(model, X_tr, y_tr))  # the training set, in eval mode
        hist["val"].append(evaluate(model, X_va, y_va))
    return hist


runs: dict[str, dict[str, list]] = {}
for name, model in [(f"plain-{n_weight_layers(plain)}", plain), (f"ResNet-{n_weight_layers(resnet)}", resnet)]:
    t_m = time.perf_counter()
    runs[name] = train(model)
    h = runs[name]
    print(f"{name:10s} train loss (eval mode) by epoch {' '.join(f'{l:.3f}' for l, _ in h['train_eval'])}  "
          f"train acc {' '.join(f'{a:.3f}' for _, a in h['train_eval'])}")
    print(f"{'':10s} val loss by epoch {' '.join(f'{l:.3f}' for l, _ in h['val'])}  val acc {' '.join(f'{a:.3f}' for _, a in h['val'])}")
    print(f"~ {name}: {time.perf_counter() - t_m:.1f} s")

# %%
# Gradient norms per layer (the C4.3 tooling): first layer vs last layer, at the first step and on average.
section("gradient norms per conv layer")
for name, h in runs.items():
    g = np.array(h["grad_norms"])  # (n_readings, n_convs)
    first, mean = g[0], g.mean(axis=0)
    print(f"{name:10s} step 0: first conv {first[0]:.4f}, middle {first[len(first) // 2]:.4f}, last {first[-1]:.4f}; "
          f"ratio first/last {first[0] / first[-1]:.2f}")
    print(f"{'':10s} mean over training: first {mean[0]:.4f}, middle {mean[len(mean) // 2]:.4f}, last {mean[-1]:.4f}; "
          f"ratio first/last {mean[0] / mean[-1]:.2f}")

# %%
# Key plot: training loss per step (smoothed) and the mean gradient norm per layer.
section("key plot")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=120)
for (name, h), style in zip(runs.items(), ["--", "-"]):
    loss = np.array(h["step_loss"])
    smooth = np.convolve(loss, np.ones(10) / 10, mode="valid")  # 10-step moving average
    axes[0].plot(np.arange(len(smooth)) + 9, smooth, style, label=name)
    g = np.array(h["grad_norms"]).mean(axis=0)
    axes[1].plot(np.arange(1, len(g) + 1), g, style, marker="o", ms=3, label=name)
axes[0].set(title="Same layers, same data: the network with shortcuts trains faster",
            xlabel="training step (batch of 128)", ylabel="training loss (10-step mean, nats)")
axes[0].legend(loc="best")
axes[1].set(title="Gradient norm per conv layer, averaged over training", xlabel="conv layer (1 = nearest the input)",
            ylabel="L2 norm of the weight gradient (log scale)", yscale="log")
axes[1].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
axes[1].legend(loc="best")
fig.tight_layout()
key_path = IMG / "d1_3_plain_vs_resnet.png"
fig.savefig(key_path, dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Set BLOCKS_PER_STAGE = 5 (32 layers) and compare plain-32 with plain-20 on the TRAINING loss:
#   the degradation problem is that the deeper plain net is worse on training data, not just validation.
# - Initialize every block's bn2.weight to zero (torchvision's zero_init_residual=True) so each block
#   starts as the identity, and compare the first epoch of ResNet-20 with and without it.
# - Remove BatchNorm from both networks (replace with nn.Identity) and lower LR to 0.01. Which one still trains?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
