# %% [markdown]
# # C3.1 Exercise 2 solution — answer key
# Run: uv run python answers/lessons/C/c3_1_optimizers_ex2.py   (CPU, ~5 s)

# %%
from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import torch

FloatArray = npt.NDArray[np.float64]
SEED = 0
rng = np.random.default_rng(SEED)
T0 = time.perf_counter()


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
class SGD:
    """SGD with optional momentum and Nesterov momentum, PyTorch's form (no dampening)."""

    def __init__(self, params: list[FloatArray], lr: float, momentum: float = 0.0, nesterov: bool = False) -> None:
        self.params, self.lr, self.mu, self.nesterov = params, lr, momentum, nesterov
        self.v: list[FloatArray | None] = [None] * len(params)

    def step(self, grads: list[FloatArray]) -> None:
        for i, (p, g) in enumerate(zip(self.params, grads, strict=True)):
            if self.mu:
                self.v[i] = g.copy() if self.v[i] is None else self.mu * self.v[i] + g
                # Nesterov: step along the gradient plus the *next* velocity's momentum part
                g = g + self.mu * self.v[i] if self.nesterov else self.v[i]
            p -= self.lr * g


class RMSprop:
    """RMSprop (torch defaults alpha=0.99, eps=1e-8, no momentum, not centered): Adam's denominator only."""

    def __init__(self, params: list[FloatArray], lr: float = 1e-2, alpha: float = 0.99, eps: float = 1e-8) -> None:
        self.params, self.lr, self.alpha, self.eps = params, lr, alpha, eps
        self.s = [np.zeros_like(p) for p in params]

    def step(self, grads: list[FloatArray]) -> None:
        for p, g, s in zip(self.params, grads, self.s, strict=True):
            s *= self.alpha
            s += (1 - self.alpha) * g * g
            p -= self.lr * g / (np.sqrt(s) + self.eps)  # no bias correction in RMSprop


class Adam:
    """Adam (from the lesson), no weight decay."""

    def __init__(self, params: list[FloatArray], lr: float = 1e-3, b1: float = 0.9, b2: float = 0.999,
                 eps: float = 1e-8) -> None:
        self.params, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]
        self.s = [np.zeros_like(p) for p in params]

    def step(self, grads: list[FloatArray]) -> None:
        self.t += 1
        for p, g, m, s in zip(self.params, grads, self.m, self.s, strict=True):
            m *= self.b1
            m += (1 - self.b1) * g
            s *= self.b2
            s += (1 - self.b2) * g * g
            p -= self.lr * (m / (1 - self.b1**self.t)) / (np.sqrt(s / (1 - self.b2**self.t)) + self.eps)


# %%
section("match torch.optim over 100 steps")
X_ls = rng.normal(size=(32, 5))
Y_ls = rng.normal(size=(32, 3))
W0, b0 = rng.normal(size=(5, 3)), rng.normal(size=3)


def ls_grads(W: FloatArray, b: FloatArray) -> list[FloatArray]:
    """Gradients of mean squared error ||X W + b - Y||^2 / n. W (5, 3), b (3,)."""
    resid = X_ls @ W + b - Y_ls
    return [2 * X_ls.T @ resid / len(X_ls), 2 * resid.mean(axis=0)]


cases = [
    ("SGD nesterov 0.9", lambda ps: SGD(ps, lr=0.05, momentum=0.9, nesterov=True),
     lambda ps: torch.optim.SGD(ps, lr=0.05, momentum=0.9, nesterov=True)),
    ("RMSprop", lambda ps: RMSprop(ps, lr=0.01), lambda ps: torch.optim.RMSprop(ps, lr=0.01)),
]
for name, make_mine, make_torch in cases:
    mine = [W0.copy(), b0.copy()]
    theirs = [torch.tensor(W0, requires_grad=True), torch.tensor(b0, requires_grad=True)]
    opt_mine, opt_torch = make_mine(mine), make_torch(theirs)
    for _ in range(100):
        opt_mine.step(ls_grads(*mine))
        for p, g in zip(theirs, ls_grads(*(q.detach().numpy() for q in theirs)), strict=True):
            p.grad = torch.from_numpy(g)
        opt_torch.step()
    for a, b in zip(mine, theirs, strict=True):
        np.testing.assert_allclose(a, b.detach().numpy(), rtol=1e-10, atol=1e-12)
    print(f"{name:<17} matches torch.optim to 1e-10 over 100 steps: OK")

# %%
section("steps to f < 1e-6 on the quadratic (kappa = 50)")
H = np.diag([0.5, 25.0])


def steps_to_converge(make_opt: Callable[[list[FloatArray]], object], max_steps: int = 2000) -> int | None:
    """Steps until f(p) = p^T H p / 2 < 1e-6, or None if not within max_steps (or diverged)."""
    p = np.array([-4.0, 1.5])
    opt = make_opt([p])
    for t in range(1, max_steps + 1):
        opt.step([H @ p])
        f = 0.5 * p @ H @ p
        if not np.isfinite(f) or f > 1e6:
            return None
        if f < 1e-6:
            return t
    return None


grid = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
makers = {
    "SGD": lambda lr: (lambda ps: SGD(ps, lr)),
    "momentum 0.9": lambda lr: (lambda ps: SGD(ps, lr, momentum=0.9)),
    "Nesterov 0.9": lambda lr: (lambda ps: SGD(ps, lr, momentum=0.9, nesterov=True)),
    "RMSprop": lambda lr: (lambda ps: RMSprop(ps, lr)),
    "Adam": lambda lr: (lambda ps: Adam(ps, lr)),
}
print(f"{'optimizer':<14}" + "".join(f"{lr:>8}" for lr in grid) + "   best")
for name, mk in makers.items():
    res = [steps_to_converge(mk(lr)) for lr in grid]
    ok = [(r, lr) for r, lr in zip(res, grid, strict=True) if r is not None]
    best = f"{min(ok)[0]} steps at lr {min(ok)[1]}" if ok else "none"
    print(f"{name:<14}" + "".join(f"{'-' if r is None else r:>8}" for r in res) + f"   {best}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
