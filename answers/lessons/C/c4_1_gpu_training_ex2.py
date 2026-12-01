# %% [markdown]
# # C4.1 Exercise 2 solution — answer key
# Run: uv run python answers/lessons/C/c4_1_gpu_training_ex2.py   (CPU, ~3 s)

# %%
from __future__ import annotations

import copy
import time

import torch
from torch import nn

SEED = 0
torch.manual_seed(SEED)
T0 = time.perf_counter()


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
def training_memory(model: nn.Module, X: torch.Tensor, y: torch.Tensor,
                    make_opt: type[torch.optim.Optimizer], **opt_kwargs: float) -> dict[str, int]:
    """Run one training step on a copy of `model`; return measured bytes by category. X (B, d), y (B,)."""
    model = copy.deepcopy(model).train()
    opt = make_opt(model.parameters(), **opt_kwargs)
    param_ptrs = {p.data_ptr() for p in model.parameters()}
    saved: dict[int, int] = {}
    kinds: dict[str, int] = {}

    def pack(t: torch.Tensor) -> torch.Tensor:
        if t.data_ptr() not in param_ptrs and t.data_ptr() not in saved:
            saved[t.data_ptr()] = t.numel() * t.element_size()
            key = f"{tuple(t.shape)} {str(t.dtype).removeprefix('torch.')}"
            kinds[key] = kinds.get(key, 0) + 1
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = nn.functional.cross_entropy(model(X), y)
    loss.backward()
    opt.step()
    out = {
        "weights": sum(p.numel() * p.element_size() for p in model.parameters()),
        "buffers": sum(b.numel() * b.element_size() for b in model.buffers()),
        "grads": sum(p.grad.numel() * p.grad.element_size() for p in model.parameters()),
        "optimizer": sum(v.numel() * v.element_size() for s in opt.state.values() for v in s.values()
                         if torch.is_tensor(v) and v.ndim > 0),
        "activations": sum(saved.values()),
    }
    out["_kinds"] = kinds  # type: ignore[assignment]
    return out


def make_model() -> nn.Module:
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Linear(784, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 10))


B = 64
X, y = torch.randn(B, 784), torch.randint(0, 10, (B,))
model = make_model()

section("breakdown at batch 64")
for name, cls, kw in (("Adam", torch.optim.Adam, {"lr": 1e-3}),
                      ("SGD momentum", torch.optim.SGD, {"lr": 0.1, "momentum": 0.9})):
    m = training_memory(model, X, y, cls, **kw)
    kinds = m.pop("_kinds")
    print(f"{name:<13} " + ", ".join(f"{k} {v:,} B" for k, v in m.items()))
print("saved tensors (shape dtype: count):")
for k, v in kinds.items():
    print(f"  {k}: {v}")

# %%
section("fixed and per-example parts")
m1 = training_memory(model, X[:32], y[:32], torch.optim.Adam, lr=1e-3)
m2 = training_memory(model, X, y, torch.optim.Adam, lr=1e-3)
per_example = (m2["activations"] - m1["activations"]) / 32
fixed_act = m2["activations"] - per_example * B
fixed = m2["weights"] + m2["buffers"] + m2["grads"] + m2["optimizer"] + fixed_act
print(f"per example {per_example:,.0f} B; batch-independent saved tensors {fixed_act:,.0f} B; fixed total {fixed:,.0f} B")


def largest_batch(budget: int) -> int:
    """Largest batch whose estimated training memory fits in `budget` bytes."""
    return int((budget - fixed) // per_example)


BUDGET = 64 * 2**20
b_max = largest_batch(BUDGET)
print(f"largest batch within {BUDGET:,} B (64 MiB): {b_max:,}")
for b in (b_max, 1 << b_max.bit_length()):
    Xb, yb = torch.randn(b, 784), torch.randint(0, 10, (b,))
    mb = training_memory(model, Xb, yb, torch.optim.Adam, lr=1e-3)
    mb.pop("_kinds")
    total = sum(mb.values())
    print(f"measured at batch {b:,}: {total:,} B -> fits: {total <= BUDGET}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
