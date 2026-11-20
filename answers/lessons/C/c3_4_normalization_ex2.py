# %% [markdown]
# # C3.4 Exercise 2 solution (and a check of exercise 1b) — answer key
# Run: uv run python answers/lessons/C/c3_4_normalization_ex2.py   (CPU, ~2 min; Fashion-MNIST in data/)

# %%
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import v2

FloatArray = npt.NDArray[np.float64]
SEED = 0
rng = np.random.default_rng(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
EPS, M = 1e-5, 0.1
EPOCHS = 2


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# The lesson's functions (from labs/C/c3_4_normalization.py).
def batchnorm_forward(X: FloatArray, gamma: FloatArray, beta: FloatArray, running: dict[str, FloatArray],
                      training: bool) -> tuple[FloatArray, tuple[FloatArray, FloatArray, FloatArray]]:
    """BatchNorm over axis 0. X (N, d) -> (N, d)."""
    if training:
        mu, var, n = X.mean(axis=0), X.var(axis=0), X.shape[0]
        running["mean"] = (1 - M) * running["mean"] + M * mu
        running["var"] = (1 - M) * running["var"] + M * var * n / (n - 1)
    else:
        mu, var = running["mean"], running["var"]
    sigma = np.sqrt(var + EPS)
    X_hat = (X - mu) / sigma
    return gamma * X_hat + beta, (X_hat, sigma, gamma)


def norm_backward(dY: FloatArray, cache: tuple[FloatArray, FloatArray, FloatArray],
                  axis: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """dX, dgamma, dbeta for y = gamma * x_hat + beta, normalized along `axis`."""
    X_hat, sigma, gamma = cache
    G = dY * gamma
    dX = (G - G.mean(axis=axis, keepdims=True) - X_hat * (G * X_hat).mean(axis=axis, keepdims=True)) / sigma
    return dX, (dY * X_hat).sum(axis=0), dY.sum(axis=0)


# %%
section("check of exercise 1(b)")
x = torch.tensor([[0.0], [2.0], [4.0]], dtype=torch.float64, requires_grad=True)
bn1 = nn.BatchNorm1d(1, eps=1e-12).double()  # eps must be > 0; 1e-12 is invisible at 6 decimals
with torch.no_grad():
    bn1.weight.fill_(2.0)
bn1(x).backward(torch.tensor([[0.0], [0.0], [1.0]], dtype=torch.float64))
print(f"dL/dx {np.round(x.grad.flatten().numpy(), 6).tolist()}  dL/dgamma {bn1.weight.grad.item():.6f}  "
      f"dL/dbeta {bn1.bias.grad.item():.6f}  sum of dL/dx {x.grad.sum().item():.1e}")


# %%
section("BatchNorm2d from scratch")


def batchnorm2d_forward(X: FloatArray, gamma: FloatArray, beta: FloatArray, running: dict[str, FloatArray],
                        training: bool) -> tuple[FloatArray, tuple]:
    """BatchNorm per channel over (B, H, W). X (B, C, H, W) -> (B, C, H, W)."""
    B, C, H, W = X.shape
    flat = X.transpose(0, 2, 3, 1).reshape(-1, C)  # (B*H*W, C): every pixel of every image is a "row"
    Y_flat, cache = batchnorm_forward(flat, gamma, beta, running, training)
    return Y_flat.reshape(B, H, W, C).transpose(0, 3, 1, 2), (cache, X.shape)


def batchnorm2d_backward(dY: FloatArray, cache2d: tuple) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Backward of batchnorm2d_forward: reshape the gradient the same way and reuse norm_backward."""
    cache, (B, C, H, W) = cache2d
    dX_flat, dg, db = norm_backward(dY.transpose(0, 2, 3, 1).reshape(-1, C), cache, axis=0)
    return dX_flat.reshape(B, H, W, C).transpose(0, 3, 1, 2), dg, db


bn2 = nn.BatchNorm2d(3).double()
with torch.no_grad():
    bn2.weight.copy_(torch.from_numpy(rng.normal(1.0, 0.2, 3)))
    bn2.bias.copy_(torch.from_numpy(rng.normal(0.0, 0.2, 3)))
gamma, beta = bn2.weight.detach().numpy().copy(), bn2.bias.detach().numpy().copy()
running = {"mean": np.zeros(3), "var": np.ones(3)}
for _ in range(3):
    X_np = rng.normal(2.0, 3.0, size=(8, 3, 5, 5))
    dY_np = rng.normal(size=(8, 3, 5, 5))
    Y_mine, cache = batchnorm2d_forward(X_np, gamma, beta, running, training=True)
    dX_mine, dg, db = batchnorm2d_backward(dY_np, cache)
    X_t = torch.tensor(X_np, requires_grad=True)
    bn2.zero_grad()
    Y_t = bn2(X_t)
    Y_t.backward(torch.from_numpy(dY_np))
    for a, b in [(Y_mine, Y_t), (dX_mine, X_t.grad), (dg, bn2.weight.grad), (db, bn2.bias.grad),
                 (running["mean"], bn2.running_mean), (running["var"], bn2.running_var)]:
        np.testing.assert_allclose(a, b.detach().numpy(), rtol=1e-10, atol=1e-12)
print("BatchNorm2d (8, 3, 5, 5), 3 training steps: output, dX, dgamma, dbeta, running stats match: OK")
print(f"statistics per channel come from 8 x 5 x 5 = {8 * 5 * 5} numbers")

# %%
section("BatchNorm versus LayerNorm at three batch sizes")
full = torchvision.datasets.FashionMNIST(ROOT / "data" / "fashion_mnist", train=True, download=True,
                                         transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]))
idx = torch.randperm(len(full), generator=torch.Generator().manual_seed(SEED))
train_ds, val_ds = Subset(full, idx[:6000].tolist()), Subset(full, idx[6000:7000].tolist())
pix = full.data[idx[:6000]].float() / 255
PM, PS = pix.mean().item(), pix.std().item()
val_loader = DataLoader(val_ds, batch_size=256)


def make(norm: str) -> nn.Sequential:
    """20-layer ReLU MLP with BatchNorm1d or LayerNorm after each Linear, He init."""
    torch.manual_seed(SEED)
    layers: list[nn.Module] = []
    for a, b in zip([784] + [256] * 19, [256] * 20, strict=True):
        layers += [nn.Linear(a, b, bias=False), nn.BatchNorm1d(b) if norm == "BatchNorm" else nn.LayerNorm(b), nn.ReLU()]
    model = nn.Sequential(*layers, nn.Linear(256, 10)).to(DEVICE)
    for m in model:
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
    return model


for bs in (4, 16, 64):
    for norm in ("BatchNorm", "LayerNorm"):
        model = make(norm)
        opt = torch.optim.SGD(model.parameters(), lr=0.01 * bs / 64, momentum=0.9)  # linear scaling (C3.2)
        loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=True,
                            generator=torch.Generator().manual_seed(SEED))
        t_run = time.perf_counter()
        for _ in range(EPOCHS):
            model.train()
            for X, y in loader:
                opt.zero_grad()
                nn.functional.cross_entropy(model((X.flatten(1).to(DEVICE) - PM) / PS), y.to(DEVICE)).backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            acc = sum((model((X.flatten(1).to(DEVICE) - PM) / PS).argmax(1) == y.to(DEVICE)).sum().item()
                      for X, y in val_loader) / len(val_ds)
        print(f"batch {bs:>2}, lr {0.01 * bs / 64:.5f}, {norm}: val acc {acc:.4f}  ({len(loader) * EPOCHS} steps)")
        print(f"~ took {time.perf_counter() - t_run:.1f} s")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
