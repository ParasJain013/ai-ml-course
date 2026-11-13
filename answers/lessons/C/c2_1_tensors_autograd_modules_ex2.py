# %% [markdown]
# # C2.1 Exercise 1 check and Exercise 2 solution — answer key
# Run: uv run python answers/lessons/C/c2_1_tensors_autograd_modules_ex2.py   (CPU, ~3 s)

# %%
from __future__ import annotations

import time
import warnings

import numpy as np
import torch
from torch import nn

SEED = 0
torch.manual_seed(SEED)
T0 = time.perf_counter()


def section(name: str) -> None:
    print(f"\n== {name} ==")


def show(t: torch.Tensor) -> str:
    """Format a small tensor on one line, rounded to 4 decimals, without -0.0."""
    return str((np.round(t.detach().double().numpy(), 4) + 0.0).tolist())


# %%
section("exercise 1 check")
x = torch.arange(12.0).view(3, 4)
s = x[:, 1:3]
print(f"(a) x stride {x.stride()}  x.T stride {x.T.stride()}  x[:, 1:3] stride {s.stride()} offset {s.storage_offset()}")
print(f"    x.T[3, 2] = {x.T[3, 2].item()} at storage index 3*1 + 2*4 = 11")
print(f"    contiguous: x {x.is_contiguous()}  x.T {x.T.is_contiguous()}  x[:, 1:3] {s.is_contiguous()}")
lin = nn.Linear(3, 2).double()
with torch.no_grad():
    lin.weight.copy_(torch.tensor([[1.0, 0.0, -1.0], [2.0, 1.0, 0.0]]))
    lin.bias.copy_(torch.tensor([0.0, 1.0]))
out = lin(torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64))
(out**2).sum().backward()
print(f"(b) out {show(out)}  weight.grad {show(lin.weight.grad)} {tuple(lin.weight.grad.shape)}  bias.grad {show(lin.bias.grad)}")

# %%
# Exercise 2: an MLP of MyLinear layers, registered with nn.ModuleList.


class MyLinear(nn.Module):
    """A dense layer y = x W + b with W stored as (d_in, d_out)."""

    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        bound = 1.0 / d_in**0.5
        self.W = nn.Parameter(torch.empty(d_in, d_out).uniform_(-bound, bound))
        self.b = nn.Parameter(torch.empty(d_out).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (n, d_in) -> (n, d_out)."""
        return x @ self.W + self.b


class MLP(nn.Module):
    """MyLinear layers with ReLU between them, none after the last. sizes = [d_in, h1, ..., d_out]."""

    def __init__(self, sizes: list[int]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(MyLinear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (n, sizes[0]) -> (n, sizes[-1])."""
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = torch.relu(x)
        return x


class ListMLP(nn.Module):
    """The bug: layers kept in a plain Python list are invisible to nn.Module."""

    def __init__(self, sizes: list[int]) -> None:
        super().__init__()
        self.layers = [MyLinear(a, b) for a, b in zip(sizes[:-1], sizes[1:])]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = torch.relu(x)
        return x


section("exercise 2a: registration")
mlp = MLP([4, 8, 3]).double()
print(f"ModuleList MLP parameters: {sum(p.numel() for p in mlp.parameters())} (4*8 + 8 + 8*3 + 3 = 67)")
print(f"plain-list MLP parameters: {sum(p.numel() for p in ListMLP([4, 8, 3]).parameters())}")

# %%
section("exercise 2b: matches nn.Sequential")
ref = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).double()
with torch.no_grad():
    for mine, theirs in zip(mlp.layers, [ref[0], ref[2]]):
        theirs.weight.copy_(mine.W.T)  # (d_in, d_out) -> (d_out, d_in)
        theirs.bias.copy_(mine.b)
X = torch.randn(6, 4, dtype=torch.float64)
y_mine, y_ref = mlp(X), ref(X)
torch.testing.assert_close(y_mine, y_ref, rtol=1e-12, atol=1e-12)
R = torch.randn(6, 3, dtype=torch.float64)
(y_mine * R).sum().backward()
(y_ref * R).sum().backward()
worst = 0.0
for mine, theirs in zip(mlp.layers, [ref[0], ref[2]]):
    worst = max(worst, (mine.W.grad - theirs.weight.grad.T).abs().max().item())
    worst = max(worst, (mine.b.grad - theirs.bias.grad).abs().max().item())
assert worst < 1e-12, worst
print(f"outputs match; max |grad difference| over 4 parameters: {'< 1e-12' if worst < 1e-12 else worst}")

# %%
section("exercise 2c: Square as an autograd.Function")


class Square(torch.autograd.Function):
    """f(x) = x^2 with backward grad_out * 2x."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return x * x

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return grad_out * 2 * x


class SquareWrong(torch.autograd.Function):
    """The same forward; the backward forgets the factor 2 (the '=' instead of '+=' symptom from C1.3)."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return x * x

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return grad_out * x


xc = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
print(f"gradcheck(Square): {torch.autograd.gradcheck(Square.apply, (xc,), eps=1e-6, atol=1e-6)}")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ok = torch.autograd.gradcheck(SquareWrong.apply, (xc,), eps=1e-6, atol=1e-6, raise_exception=False)
print(f"gradcheck(SquareWrong): {ok}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
