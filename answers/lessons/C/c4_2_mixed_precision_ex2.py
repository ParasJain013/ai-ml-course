# %% [markdown]
# # Answer key C4.2, exercise 2: accumulation with ragged micro-batches, a scaler and clipping
# Run: uv run python answers/lessons/C/c4_2_mixed_precision_ex2.py   (CPU, ~30 s)

# %%
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn

SEED = 0
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()
N_TRAIN = 6_000
EPOCHS = 3


def repo_root() -> Path:
    """Find the course folder (works under `uv run` and in VS Code cells)."""
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run from inside the ai-ml-course folder.")


def section(name: str) -> None:
    print(f"\n== {name} ==")


ROOT = repo_root()
fm = torchvision.datasets.FashionMNIST(ROOT / "data" / "fashion_mnist", train=True, download=True)
perm = torch.randperm(len(fm), generator=torch.Generator().manual_seed(SEED))
X_all = fm.data[perm][:N_TRAIN].float().div(255).reshape(-1, 784).to(DEVICE)
y_all = fm.targets[perm][:N_TRAIN].to(DEVICE)


def make_mlp(hidden: int = 256) -> nn.Sequential:
    """784-hidden-hidden-10 MLP, seeded (the lab's model)."""
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Linear(784, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, 10)).to(DEVICE)


def flat_grad(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.grad.flatten() for p in model.parameters()])


# %%
def accumulate(model: nn.Module, scaler: torch.amp.GradScaler,
               micro_batches: list[tuple[torch.Tensor, torch.Tensor]], dtype: torch.dtype) -> None:
    """Backward over every micro-batch; each mean loss is weighted by its share b_j / B of the batch."""
    total = sum(len(y) for _, y in micro_batches)
    for X, y in micro_batches:
        with torch.autocast(DEVICE, dtype=dtype, enabled=dtype != torch.float32):
            loss = nn.functional.cross_entropy(model(X), y) * (len(y) / total)  # not / len(micro_batches)
        scaler.scale(loss).backward()  # .grad += d(S * w_j * L_j)


def train_step_accumulate(model: nn.Module, opt: torch.optim.Optimizer, scaler: torch.amp.GradScaler,
                          micro_batches: list[tuple[torch.Tensor, torch.Tensor]], max_norm: float,
                          dtype: torch.dtype = torch.float32) -> float:
    """One optimizer step from several micro-batches, with loss scaling and clipping. Return the true grad norm."""
    opt.zero_grad(set_to_none=True)
    accumulate(model, scaler, micro_batches, dtype)
    scaler.unscale_(opt)  # grads are now the real gradient; clip against the real norm
    norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    scaler.step(opt)  # skips the step if unscale_ found inf/NaN
    scaler.update()
    return float(norm)


# %%
section("(i) ragged micro-batches 50 + 50 + 28 equal one batch of 128")
X, y = X_all[:128], y_all[:128]
model = make_mlp()
off = torch.amp.GradScaler(DEVICE, enabled=False)
model.zero_grad()
nn.functional.cross_entropy(model(X), y).backward()
full = flat_grad(model)
model.zero_grad()
accumulate(model, off, [(X[:50], y[:50]), (X[50:100], y[50:100]), (X[100:], y[100:])], torch.float32)
mine = flat_grad(model)
torch.testing.assert_close(mine, full, rtol=1e-6, atol=1e-6)
print(f"weighted by b_j / B: max abs difference {(mine - full).abs().max().item():.1e}: OK")
model.zero_grad()
for Xj, yj in [(X[:50], y[:50]), (X[50:100], y[50:100]), (X[100:], y[100:])]:
    (nn.functional.cross_entropy(model(Xj), yj) / 3).backward()  # the common mistake
wrong = flat_grad(model)
print(f"divided by 3 instead: relative error {((wrong - full).norm() / full.norm()).item():.4f}")

# %%
section("(ii) clipping with and without unscale_")
for do_unscale in (True, False):
    model = make_mlp()
    scaler = torch.amp.GradScaler(DEVICE)  # enabled: initial scale 2^16
    model.zero_grad()
    accumulate(model, scaler, [(X[:64], y[:64]), (X[64:], y[64:])], torch.float16)
    if do_unscale:
        scaler.unscale_(torch.optim.SGD(model.parameters(), lr=0.0))
    norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    print(f"unscale_ first: {str(do_unscale):<5}  norm seen by clip_grad_norm_ {norm.item():12.4f}")
    if do_unscale:
        true_norm = norm.item()
    else:
        print(f"ratio {norm.item() / true_norm:.1f} = the loss scale {scaler.get_scale():.0f}")

# %%
section("(iii) 3 epochs: accumulation 4 x 32 versus batch 128, same seed, float32")


def run(micro: int) -> list[float]:
    """Train EPOCHS epochs at batch 128, as 128 // micro micro-batches. Return per-step losses."""
    model = make_mlp()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler(DEVICE, enabled=False)
    gen = torch.Generator().manual_seed(SEED)
    losses = []
    for _ in range(EPOCHS):
        order = torch.randperm(N_TRAIN, generator=gen).to(DEVICE)
        for i in range(0, N_TRAIN, 128):
            idx = order[i : i + 128]
            mbs = [(X_all[idx[j : j + micro]], y_all[idx[j : j + micro]]) for j in range(0, len(idx), micro)]
            train_step_accumulate(model, opt, scaler, mbs, max_norm=1e9)
            with torch.no_grad():
                losses.append(nn.functional.cross_entropy(model(X_all[idx]), y_all[idx]).item())
    return losses


big, acc = run(128), run(32)
d = np.abs(np.array(big) - np.array(acc))
print(f"{len(big)} steps; mean loss of the last 20 steps: batch 128 {np.mean(big[-20:]):.4f}, "
      f"4 x 32 {np.mean(acc[-20:]):.4f}")
print(f"largest per-step loss difference {d.max():.1e} (float32 rounding: the sums run in a different order)")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
