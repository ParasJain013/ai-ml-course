# %% [markdown]
# # C4.3 Exercise 2 solution — answer key
# Run: uv run python answers/lessons/C/c4_3_debugging_training_ex2.py   (CPU, ~15 s; Fashion-MNIST in data/)

# %%
from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path

import torch
import torchvision
from torch import nn

SEED = 0
torch.manual_seed(SEED)
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
HIDDEN = 256


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# Data: the lab's first 4,000 shuffled Fashion-MNIST training images (copied from labs/C/c4_3_debugging_training.py)
fm = torchvision.datasets.FashionMNIST(ROOT / "data" / "fashion_mnist", train=True, download=True)
perm = torch.randperm(len(fm), generator=torch.Generator().manual_seed(SEED))
X = fm.data[perm][:4000].float().div(255).reshape(-1, 784)
y = fm.targets[perm][:4000]

LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def sanity_checks(make_model: Callable[[], nn.Module],
                  make_optimizer: Callable[[nn.Module], torch.optim.Optimizer],
                  loss_fn: LossFn, X: torch.Tensor, y: torch.Tensor, k: int) -> dict[str, tuple[bool, str]]:
    """Run five pre-training checks; return {check: (passed, evidence)}. X (n, d), y (n,) class indices."""
    out: dict[str, tuple[bool, str]] = {}
    torch.manual_seed(SEED)
    model = make_model()
    model.train()

    # (i) starting loss within 10% of ln K on a large batch
    with torch.no_grad():
        start = loss_fn(model(X[:512]), y[:512]).item()
    out["start loss ~ ln K"] = (abs(start - math.log(k)) < 0.1 * math.log(k), f"{start:.3f} vs {math.log(k):.3f}")

    # (iii) every trainable parameter is in the optimizer
    opt = make_optimizer(model)
    in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    missing = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in in_opt]
    out["all trainable params in optimizer"] = (not missing, f"missing {missing}" if missing else "all present")

    # (iv) every parameter receives a non-zero gradient on one batch
    opt.zero_grad()
    loss_fn(model(X[:64]), y[:64]).backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    out["every param gets a gradient"] = (not no_grad, f"none for {no_grad}" if no_grad else "all non-zero")

    # (ii) overfit one batch of 32 with the real optimizer settings
    torch.manual_seed(SEED)
    model = make_model()
    opt = make_optimizer(model)
    Xb, yb = X[:32], y[:32]
    for _ in range(200):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(Xb), yb)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        final = loss_fn(model(Xb), yb).item()
        acc = (model(Xb).argmax(1) == yb).float().mean().item()
    out["overfit one batch"] = (final < 0.05 and acc == 1.0, f"loss {final:.3f}, acc {acc:.2f}")

    # (v) evaluation is deterministic: the same model on the same input twice
    with torch.no_grad():
        a, b = model(X[:256]), model(X[:256])
    out["eval twice is identical"] = (torch.equal(a, b), f"max diff {(a - b).abs().max().item():.2e}")
    return out


def mlp() -> nn.Module:
    return nn.Sequential(nn.Linear(784, HIDDEN), nn.ReLU(), nn.Dropout(0.2), nn.Linear(HIDDEN, 10))


class AlwaysDropout(nn.Module):
    """A hand-written dropout with the classic bug: training=True hard-coded, so eval() cannot turn it off."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.dropout(x, 0.2, training=True)


def frozen_first() -> nn.Module:
    m = mlp()
    m[0].weight.requires_grad_(False)  # a freeze left in place by accident (C2.1)
    return m


def sgd(lr: float = 0.05) -> Callable[[nn.Module], torch.optim.Optimizer]:
    return lambda m: torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=lr, momentum=0.9)


ce: LossFn = nn.functional.cross_entropy
shuffled_y = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(SEED + 2))]
cases: dict[str, tuple[Callable[[], nn.Module], Callable[[nn.Module], torch.optim.Optimizer], LossFn, torch.Tensor]] = {
    "healthy": (mlp, sgd(), ce, y),
    "softmax before CE": (mlp, sgd(), lambda z, t: ce(torch.softmax(z, 1), t), y),
    "lr 100x": (mlp, sgd(5.0), ce, y),
    "layer not in optimizer": (mlp, lambda m: torch.optim.SGD(m[0].parameters(), lr=0.05, momentum=0.9), ce, y),
    "frozen layer": (frozen_first, sgd(), ce, y),
    "dropout always on": (lambda: nn.Sequential(nn.Linear(784, HIDDEN), nn.ReLU(), AlwaysDropout(),
                                                nn.Linear(HIDDEN, 10)), sgd(), ce, y),
    "shuffled labels": (mlp, sgd(), ce, shuffled_y),
}

section("sanity checks against planted bugs")
names = list(sanity_checks(*cases["healthy"][:3], X, y, 10))
print(f"{'case':<24}" + "".join(f"{n[:22]:>24}" for n in names))
for case, (mm, mo, lf, yy) in cases.items():
    res = sanity_checks(mm, mo, lf, X, yy, 10)
    print(f"{case:<24}" + "".join(f"{'pass' if ok else 'FAIL':>24}" for ok, _ in res.values()))
    for n, (ok, ev) in res.items():
        if not ok:
            print(f"    {n}: {ev}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
