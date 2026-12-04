# %% [markdown]
# # D1.3 exercise 2: reference solution (answers/ only)
# Run: uv run python answers/lessons/D/d1_3_lenet_to_resnet_ex2.py   (CPU, ~1.5 min; needs data/cifar10 from the lab)
# (a) zero_init_residual: every block starts as the identity; check it, then train ResNet-20 for one epoch with and
#     without it. (b) Gradient norms per layer at initialization for plain and residual networks of 20 and 56 layers.

# %%
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 0
torch.manual_seed(SEED)
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
N_TRAIN, N_VAL, BATCH_SIZE, LR = 5_000, 1_000, 128, 0.05


def section(name: str) -> None:
    print(f"\n== {name} ==")


class BasicBlock(nn.Module):
    """As in the lab: conv-BN-ReLU, conv-BN, + shortcut (identity or 1x1 projection), ReLU."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1, residual: bool = True) -> None:
        super().__init__()
        self.residual = residual
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut: nn.Module = nn.Identity()
        if residual and (stride != 1 or c_in != c_out):
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        if self.residual:
            out = out + self.shortcut(x)
        return F.relu(out)


def cifar_resnet(n: int, residual: bool, zero_init_residual: bool = False) -> nn.Sequential:
    """6n + 2 layers. zero_init_residual: set every block's last BN gamma to 0, so F(x) = 0 at the start."""
    layers: list[nn.Module] = [nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU()]
    c_in = 16
    for stage, c_out in enumerate([16, 32, 64]):
        for b in range(n):
            layers.append(BasicBlock(c_in, c_out, 2 if (b == 0 and stage > 0) else 1, residual))
            c_in = c_out
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c_in, 10)]
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    if zero_init_residual:
        for m in net.modules():
            if isinstance(m, BasicBlock):
                nn.init.zeros_(m.bn2.weight)
    return net


# %%
section("(a) zero_init_residual: identity blocks at initialization")
torch.manual_seed(SEED)
net = cifar_resnet(3, residual=True, zero_init_residual=True)
x = torch.randn(4, 3, 32, 32)
h = x
same = []
with torch.no_grad():
    for layer in net:
        h_in = h
        h = layer(h)
        if isinstance(layer, BasicBlock) and isinstance(layer.shortcut, nn.Identity):
            same.append(torch.allclose(h, h_in))  # input is >= 0 (after a ReLU), so ReLU(x + 0) = x
print(f"identity-shortcut blocks whose output equals their input at initialization: {sum(same)} of {len(same)}")
print("(the 2 projection blocks output ReLU(BN(W_s x)) instead: they still change the shape)")

cifar = torchvision.datasets.CIFAR10(ROOT / "data" / "cifar10", train=True, download=True)
idx = torch.randperm(len(cifar), generator=torch.Generator().manual_seed(SEED))  # the lab's subset
images = torch.tensor(cifar.data).permute(0, 3, 1, 2).float().div(255)
labels = torch.tensor(cifar.targets)
X_tr, y_tr = images[idx[:N_TRAIN]], labels[idx[:N_TRAIN]]
X_va, y_va = images[idx[N_TRAIN : N_TRAIN + N_VAL]], labels[idx[N_TRAIN : N_TRAIN + N_VAL]]
mean, std = X_tr.mean(dim=(0, 2, 3), keepdim=True), X_tr.std(dim=(0, 2, 3), keepdim=True)
X_tr, X_va = (X_tr - mean) / std, (X_va - mean) / std


@torch.no_grad()
def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    logits = torch.cat([model(X[i : i + 500]) for i in range(0, len(y), 500)])
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def train_one_epoch(model: nn.Module) -> list[float]:
    """One epoch, SGD + momentum, constant learning rate (so the two runs differ only in the init)."""
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(SEED))
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
    model.train()
    losses = []
    for X, y in loader:
        loss = F.cross_entropy(model(X), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


for zi in (False, True):
    torch.manual_seed(SEED)
    model = cifar_resnet(3, residual=True, zero_init_residual=zi)
    losses = train_one_epoch(model)
    tl, ta = evaluate(model, X_tr, y_tr)
    vl, va = evaluate(model, X_va, y_va)
    print(f"zero_init_residual={zi!s:5s}: first-step loss {losses[0]:.3f}, mean loss steps 1-10 {np.mean(losses[:10]):.3f}, "
          f"last 10 {np.mean(losses[-10:]):.3f}; after 1 epoch train loss {tl:.3f}, val acc {va:.3f}")

# %%
section("(b) gradient norm per conv layer at initialization, one batch")


def init_grad_norms(n: int, residual: bool) -> np.ndarray:
    torch.manual_seed(SEED)
    model = cifar_resnet(n, residual)
    model.train()
    F.cross_entropy(model(X_tr[:BATCH_SIZE]), y_tr[:BATCH_SIZE]).backward()
    shortcut_ids = {id(s) for m in model.modules() if isinstance(m, BasicBlock) for s in m.shortcut.modules()}
    return np.array([m.weight.grad.norm().item() for m in model.modules()
                     if isinstance(m, nn.Conv2d) and id(m) not in shortcut_ids])


for n in (3, 9):
    for residual in (False, True):
        g = init_grad_norms(n, residual)
        name = f"{'ResNet' if residual else 'plain'}-{6 * n + 2}"
        print(f"{name:10s} first conv {g[0]:.4f}  last conv {g[-1]:.4f}  first/last {g[0] / g[-1]:6.2f}  "
              f"smallest/largest layer {g.min() / g.max():.2e}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
