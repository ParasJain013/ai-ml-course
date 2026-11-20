# %% [markdown]
# # C3.3 Exercise 2 solution — answer key
# Run: uv run python answers/lessons/C/c3_3_initialization_ex2.py   (CPU, ~10 s; Fashion-MNIST in data/)

# %%
from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path

import torch
import torchvision
from torch import nn
from torchvision.transforms import v2

SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
DEPTH, WIDTH, PROBE = 20, 256, 512


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
full = torchvision.datasets.FashionMNIST(ROOT / "data" / "fashion_mnist", train=True, download=True,
                                         transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]))
idx = torch.randperm(len(full), generator=torch.Generator().manual_seed(SEED))
pixels = full.data[idx[:6000]].float() / 255
mean, std = pixels.mean(), pixels.std()
X = ((pixels[:PROBE].reshape(PROBE, -1) - mean) / std).to(DEVICE)  # (512, 784), standardized
y = full.targets[idx[:PROBE]].to(DEVICE)


def make_mlp(act: type[nn.Module], init: Callable[[torch.Tensor], None] | None) -> nn.Sequential:
    """784 -> 256 x 20 -> 10; init(weight) on every Linear and zero biases (None = PyTorch default)."""
    torch.manual_seed(SEED)
    sizes = [784] + [WIDTH] * DEPTH
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-1], sizes[1:], strict=True):
        layers += [nn.Linear(a, b), act()]
    model = nn.Sequential(*layers, nn.Linear(WIDTH, 10)).to(DEVICE)
    if init is not None:
        for m in model:
            if isinstance(m, nn.Linear):
                init(m.weight)
                nn.init.zeros_(m.bias)
    return model


def init_report(model: nn.Sequential, X: torch.Tensor, y: torch.Tensor, every: int = 5) -> list[float]:
    """Print per hidden layer: activation mean and std, dead-unit fraction, weight-gradient norm; return the stds."""
    acts: list[torch.Tensor] = []
    hooks = [m.register_forward_hook(lambda mod, i, out: acts.append(out.detach()))
             for m in model if isinstance(m, (nn.ReLU, nn.Tanh))]
    model.zero_grad()
    nn.functional.cross_entropy(model(X), y).backward()
    for h in hooks:
        h.remove()
    linears = [m for m in model if isinstance(m, nn.Linear)]
    for l, (a, lin) in enumerate(zip(acts, linears, strict=False), start=1):
        dead = (a == 0).all(dim=0).float().mean().item()  # units that output 0 for every example
        if l == 1 or l % every == 0:
            print(f"  layer {l:>2}: mean {a.mean().item():.3g}  std {a.std().item():.3g}  dead {dead:.1%}  "
                  f"grad norm {lin.weight.grad.norm().item():.3g}")
    return [a.std().item() for a in acts]


# %%
section("init_report: 20-layer ReLU MLP")
for name, init in [("He", lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu")),
                   ("PyTorch default", None),
                   ("orthogonal, gain sqrt(2)", lambda w: nn.init.orthogonal_(w, gain=math.sqrt(2)))]:
    print(name)
    init_report(make_mlp(nn.ReLU, init), X, y)

# %%
section("gain sweep for tanh + xavier_normal: kept signal versus saturation")
print("  gain   std(l20)/std(l1)   saturated |a| > 0.99: layer 1   layer 20")
for g in (1.0, 1.25, 1.5, 5 / 3, 2.0, 3.0):
    acts: list[torch.Tensor] = []
    model = make_mlp(nn.Tanh, lambda w, g=g: nn.init.xavier_normal_(w, gain=g))
    hooks = [m.register_forward_hook(lambda mod, i, out: acts.append(out.detach())) for m in model if isinstance(m, nn.Tanh)]
    with torch.no_grad():
        model(X)
    for h in hooks:
        h.remove()
    sat = [(a.abs() > 0.99).float().mean().item() for a in (acts[0], acts[-1])]
    print(f"  {g:.3f}  {acts[-1].std().item() / acts[0].std().item():>10.3f}   {sat[0]:>27.1%}   {sat[1]:>7.1%}")
print(f"nn.init.calculate_gain('tanh') = {nn.init.calculate_gain('tanh'):.4f}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
