# %% [markdown]
# # D1.2 Exercise 2 solution (and a check of exercises 1 and 3) — answer key
# Run: uv run python answers/lessons/D/d1_2_pooling_cnn_pytorch_ex2.py   (CPU, ~1.5 min; Fashion-MNIST in data/)

# %%
from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 0
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
DATA = ROOT / "data"
N_TRAIN, N_VAL, N_TEST, EPOCHS, BATCH_SIZE, LR = 10_000, 2_000, 2_000, 8, 64, 1e-3


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
section("check of exercise 1")
X1 = torch.tensor([[1, 5, 2, 0, 3], [4, 2, 6, 1, 0], [0, 3, 1, 7, 2], [2, 1, 0, 4, 1], [5, 0, 2, 1, 3]],
                  dtype=torch.float64, requires_grad=True)
Y1 = F.max_pool2d(X1[None, None], kernel_size=3, stride=2)
Y1.sum().backward()
print(f"(a) Y {tuple(Y1.shape[2:])}: {Y1[0, 0].int().tolist()}")
print(f"(a) dL/dX:\n{X1.grad.int()}")


def receptive_field(layers: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """RF and jump after each layer. layers: [(kernel, stride), ...] -> [(r, j), ...]."""
    r, j, out = 1, 1, []
    for k, s in layers:
        r, j = r + (k - 1) * j, j * s
        out.append((r, j))
    return out


vgg_start = [(3, 1), (3, 1), (2, 2), (3, 1), (3, 1), (2, 2), (3, 1), (3, 1), (3, 1), (2, 2)]
print(f"(b) VGG-16 start, (r, j) per layer: {receptive_field(vgg_start)}")
extra, layers = 0, list(vgg_start)
while receptive_field(layers)[-1][0] < 100:
    layers.append((3, 1))
    extra += 1
print(f"(b) extra 3x3 convs to reach r >= 100: {extra} (r = {receptive_field(layers)[-1][0]})")
for head in ["flatten", "gap"]:
    mods: list[nn.Module] = [nn.Conv2d(3, 32, 3, padding=1), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.MaxPool2d(2)]
    mods += [nn.Flatten(), nn.Linear(64 * 8 * 8, 10)] if head == "flatten" else [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10)]
    h, trace = torch.zeros(1, 3, 32, 32), []
    for m in mods:
        h = m(h)
        trace.append(tuple(h.shape[1:]))
    print(f"(c) {head:7s} head: {trace}, params {sum(p.numel() for m in mods for p in m.parameters()):,}")
chest = [(3, 1), (3, 1), (2, 2)] * 6
print(f"(3) six conv3-conv3-pool2 blocks: final (r, j) {receptive_field(chest)[-1]}, "
      f"final map on 256x256: {256 // 2 ** 6}x{256 // 2 ** 6}")


# %%
# 2(a): read kernel_size and stride from the modules themselves.
section("2(a) receptive field read from a model")


def as_int(v: int | tuple[int, ...]) -> int:
    """Square kernels and strides only: (3, 3) -> 3."""
    if isinstance(v, tuple):
        assert len(set(v)) == 1, f"non-square {v} not supported"
        return v[0]
    return v


def rf_from_model(model: nn.Sequential) -> list[tuple[str, int, int]]:
    """(layer name, r, j) after every conv or pooling layer of a Sequential; other layers do not change r or j."""
    r, j, out = 1, 1, []
    for name, m in model.named_children():
        if isinstance(m, (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d)):
            k, s = as_int(m.kernel_size), as_int(m.stride)
            if isinstance(m, nn.Conv2d):
                assert as_int(m.dilation) == 1, "dilation not supported"
            r, j = r + (k - 1) * j, j * s
            out.append((f"{name}:{type(m).__name__}", r, j))
    return out


def measured_rf(model: nn.Sequential, size: int = 64) -> int:
    """Side of the input region that can affect one central unit of the last spatial layer.
    Rebuild the conv/pool part as single-channel, all-ones convs and average pools (nothing cancels)."""
    mods: list[nn.Module] = []
    for m in model.children():
        if isinstance(m, nn.Flatten):
            break
        if isinstance(m, nn.Conv2d):
            c = nn.Conv2d(1, 1, m.kernel_size, m.stride, m.padding, bias=False)
            nn.init.ones_(c.weight)
            mods.append(c)
        elif isinstance(m, (nn.MaxPool2d, nn.AvgPool2d)):
            mods.append(nn.AvgPool2d(m.kernel_size, m.stride))
    net = nn.Sequential(*mods).double()
    x = torch.zeros(1, 1, size, size, dtype=torch.float64, requires_grad=True)
    y = net(x)
    y[0, 0, y.shape[2] // 2, y.shape[3] // 2].backward()
    rows = torch.where((x.grad[0, 0] != 0).any(dim=1))[0]
    return int(rows.max() - rows.min() + 1)


def lenet_style() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(400, 120), nn.ReLU(), nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10))


def small_cnn(head: str = "flatten") -> nn.Sequential:
    body: list[nn.Module] = [nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
    if head == "flatten":
        return nn.Sequential(*body, nn.Flatten(), nn.Linear(64 * 7 * 7, 10))
    return nn.Sequential(*body, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))


for name, model in [("LeNet-style", lenet_style()), ("small CNN", small_cnn())]:
    rf = rf_from_model(model)
    print(f"{name}: {[(n, r, j) for n, r, j in rf]}")
    print(f"  calculator {rf[-1][1]}, measured {measured_rf(model)}: "
          f"{'OK' if rf[-1][1] == measured_rf(model) else 'MISMATCH'}")

# %%
# 2(b): GAP head versus flatten head, trained exactly like the lab.
section("2(b) global-average-pooling head versus flatten head")
fm_root = DATA / "fashion_mnist"
fm_train = torchvision.datasets.FashionMNIST(fm_root, train=True, download=True)
fm_test = torchvision.datasets.FashionMNIST(fm_root, train=False, download=True)
gen = torch.Generator().manual_seed(SEED)
idx = torch.randperm(len(fm_train), generator=gen)
te_idx = torch.randperm(len(fm_test), generator=gen)[:N_TEST]
to_float = lambda imgs: imgs.float().div(255).unsqueeze(1)  # noqa: E731  uint8 (n, 28, 28) -> (n, 1, 28, 28)
X_tr, y_tr = to_float(fm_train.data[idx[:N_TRAIN]]), fm_train.targets[idx[:N_TRAIN]]
X_te, y_te = to_float(fm_test.data[te_idx]), fm_test.targets[te_idx]


def shift_images(X: torch.Tensor, s: int) -> torch.Tensor:
    """Move images s pixels right and down, filling with 0."""
    return F.pad(X, (s, 0, s, 0))[:, :, :28, :28]


@torch.no_grad()
def accuracy(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    return (model(X.to(DEVICE)).argmax(1) == y.to(DEVICE)).float().mean().item()


for head in ["flatten", "gap"]:
    torch.manual_seed(SEED)
    model = small_cnn(head).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    for _ in range(EPOCHS):
        model.train()
        for X, y in loader:
            opt.zero_grad()
            F.cross_entropy(model(X.to(DEVICE)), y.to(DEVICE)).backward()
            opt.step()
    accs = [accuracy(model, shift_images(X_te, s), y_te) for s in range(4)]
    print(f"{head:7s} head: params {sum(p.numel() for p in model.parameters()):>6,}  test acc {accs[0]:.4f}  "
          f"shifted 1, 2, 3 px: {accs[1]:.3f} {accs[2]:.3f} {accs[3]:.3f}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
