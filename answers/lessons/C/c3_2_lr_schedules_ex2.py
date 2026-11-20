# %% [markdown]
# # C3.2 Exercise 2 solution — answer key
# Run: uv run python answers/lessons/C/c3_2_lr_schedules_ex2.py   (CPU, ~40 s; Fashion-MNIST in data/)

# %%
from __future__ import annotations

import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import v2

SEED = 0
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
N_TRAIN, N_VAL, BATCH_SIZE, EPOCHS = 6_000, 1_000, 64, 10


def section(name: str) -> None:
    print(f"\n== {name} ==")


def warmup_cosine(t: int, lr_max: float, warmup: int, total: int, lr_min: float = 0.0) -> float:
    """From the lesson: linear warmup to lr_max over `warmup` steps, then cosine to lr_min."""
    if t < warmup:
        return lr_max * (t + 1) / warmup
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * (t - warmup) / (total - warmup)))


# %%
class WarmupCosine(lr_scheduler.LRScheduler):
    """Linear warmup + cosine decay as a PyTorch scheduler; state_dict() saves warmup, total and the step."""

    def __init__(self, optimizer: torch.optim.Optimizer, warmup: int, total: int, lr_min: float = 0.0,
                 last_epoch: int = -1) -> None:
        if warmup < 1 or warmup >= total:
            raise ValueError(f"need 1 <= warmup < total, got warmup={warmup}, total={total}")
        self.warmup, self.total, self.lr_min = warmup, total, lr_min
        super().__init__(optimizer, last_epoch)  # calls step() once: last_epoch becomes 0

    def get_lr(self) -> list[float]:
        # last_epoch counts scheduler steps (PyTorch's name), here batches
        return [warmup_cosine(self.last_epoch, base, self.warmup, self.total, self.lr_min) for base in self.base_lrs]


section("scheduler class and state_dict round trip")
T, W, PEAK = 940, 94, 0.1


def fresh() -> tuple[torch.optim.Optimizer, WarmupCosine]:
    p = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=PEAK, momentum=0.9)
    return opt, WarmupCosine(opt, W, T)


opt, sched = fresh()
straight = []
for _ in range(T):
    straight.append(opt.param_groups[0]["lr"])
    opt.step()
    sched.step()
assert straight == [warmup_cosine(t, PEAK, W, T) for t in range(T)]
print(f"WarmupCosine equals warmup_cosine() for all {T} steps: OK")

opt, sched = fresh()
resumed = []
for _ in range(300):
    resumed.append(opt.param_groups[0]["lr"])
    opt.step()
    sched.step()
saved = {"optimizer": opt.state_dict(), "scheduler": sched.state_dict()}
opt, sched = fresh()  # a new process would rebuild everything like this
opt.load_state_dict(saved["optimizer"])
sched.load_state_dict(saved["scheduler"])
for _ in range(300, T):
    resumed.append(opt.param_groups[0]["lr"])
    opt.step()
    sched.step()
assert resumed == straight
print(f"stop at 300, save, rebuild, load, continue: all {T} rates identical to the straight run: OK")
print(f"scheduler state_dict keys: {sorted(saved['scheduler'])}")

# %%
section("data")
to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
full = torchvision.datasets.FashionMNIST(ROOT / "data" / "fashion_mnist", train=True, download=True, transform=to_tensor)
idx = torch.randperm(len(full), generator=torch.Generator().manual_seed(SEED))
train_ds, val_ds = Subset(full, idx[:N_TRAIN].tolist()), Subset(full, idx[N_TRAIN : N_TRAIN + N_VAL].tolist())
val_loader = DataLoader(val_ds, batch_size=256)
print(f"train {len(train_ds)}, val {len(val_ds)}")


def make_mlp() -> nn.Module:
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10)).to(DEVICE)


def make_loader() -> DataLoader:
    return DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(SEED))


# %%
section("LR range test with AdamW")


def range_test(lo: float, hi: float, steps: int = 100, beta: float = 0.9) -> tuple[list[float], list[float]]:
    model, loss_fn = make_mlp(), nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lo)
    factor, avg, best, lrs, sm = (hi / lo) ** (1 / (steps - 1)), 0.0, math.inf, [], []
    batches = iter(make_loader())
    for i in range(steps):
        try:
            X, y = next(batches)
        except StopIteration:
            batches = iter(make_loader())
            X, y = next(batches)
        lr = lo * factor**i
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad()
        loss = loss_fn(model(X.to(DEVICE)), y.to(DEVICE))
        loss.backward()
        opt.step()
        avg = beta * avg + (1 - beta) * loss.item()
        s = avg / (1 - beta ** (i + 1))
        lrs.append(lr)
        sm.append(s)
        best = min(best, s)
        if not math.isfinite(s) or s > 4 * best:
            break
    return lrs, sm


lrs, sm = range_test(1e-6, 1.0)
i_min = int(np.argmin(sm))
i_steep = int(np.argmin(np.gradient(np.array(sm), np.log10(lrs))[: i_min + 1]))
print(f"swept {len(lrs)} batches; minimum {sm[i_min]:.4f} at lr {lrs[i_min]:.2e}; steepest fall at lr {lrs[i_steep]:.2e}")
print(f"suggested range: about {lrs[i_steep] / 3:.0e} to {lrs[i_min] / 3:.0e} (SGD's was about 1e-2 to 0.5)")
peak = float(f"{lrs[i_steep]:.0e}")  # round to one significant figure
print(f"chosen peak: {peak:.0e}")

# %%
section("AdamW + warmup + cosine, three warmup lengths")
steps_total = EPOCHS * math.ceil(N_TRAIN / BATCH_SIZE)
for warm in (0, 47, 282):
    model, loss_fn = make_mlp(), nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=peak)
    sched = (lr_scheduler.CosineAnnealingLR(opt, T_max=steps_total) if warm == 0
             else WarmupCosine(opt, warm, steps_total))
    loader, first = make_loader(), []
    for epoch in range(EPOCHS):
        model.train()
        for X, y in loader:
            opt.zero_grad()
            loss = loss_fn(model(X.to(DEVICE)), y.to(DEVICE))
            loss.backward()
            opt.step()
            sched.step()
            if epoch == 0:
                first.append(loss.item())
    model.eval()
    with torch.no_grad():
        vl = sum(loss_fn(model(X.to(DEVICE)), y.to(DEVICE)).item() * len(y) for X, y in val_loader) / len(val_ds)
    print(f"warmup {warm:>3} steps: mean loss over the first 20 steps {np.mean(first[:20]):.4f}, "
          f"max {max(first[:20]):.4f};  final val loss {vl:.4f}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
