# %% [markdown]
# # C3.2 Learning-rate schedules: warmup, cosine decay, one-cycle, the LR range test — lab
# Lesson: lessons/C/c3_2_lr_schedules.md
# Run: uv run python labs/C/c3_2_lr_schedules.py   (CPU, defaults: ~40 s; uses the Fashion-MNIST files
#      in data/fashion_mnist/, downloading them if they are missing)
# GPU: no

# %%
from __future__ import annotations

import math
import sys
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from torch import nn
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import v2

SEED = 0
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()


def repo_root() -> Path:
    """Find the course folder (works under `uv run` and in VS Code cells)."""
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run labs from inside the ai-ml-course folder.")


ROOT = repo_root()
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "c3_2"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "C" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min.
GPU_SCALE = False
N_TRAIN = 50_000 if GPU_SCALE else 6_000  # Fashion-MNIST training images
N_VAL = 10_000 if GPU_SCALE else 1_000  # validation images, held out from the training split
EPOCHS = 30 if GPU_SCALE else 10
BATCH_SIZE = 64
HIDDEN = 256
RANGE_STEPS = 100  # batches in the LR range test
RANGE_LO, RANGE_HI = 1e-5, 10.0  # learning rates swept by the range test
MOMENTUM = 0.9
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# The four schedules as plain functions of the step number t = 0, 1, ..., total - 1.
# Each returns the learning rate to use for step t (the update that happens after batch t).


def step_decay(t: int, lr0: float, step_size: int, gamma: float) -> float:
    """lr0 * gamma ** floor(t / step_size): drop by a factor gamma every step_size steps."""
    return lr0 * gamma ** (t // step_size)


def cosine(t: int, lr_max: float, total: int, lr_min: float = 0.0) -> float:
    """Half a cosine from lr_max at t = 0 down to lr_min at t = total."""
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * t / total))


def warmup_cosine(t: int, lr_max: float, warmup: int, total: int, lr_min: float = 0.0) -> float:
    """Linear warmup from lr_max / warmup up to lr_max over `warmup` steps, then cosine decay to lr_min."""
    if t < warmup:
        return lr_max * (t + 1) / warmup
    return cosine(t - warmup, lr_max, total - warmup, lr_min)


def one_cycle(t: int, lr_max: float, total: int, pct_start: float = 0.3, div: float = 25.0,
              final_div: float = 1e4) -> float:
    """One-cycle (torch.optim.lr_scheduler.OneCycleLR defaults): cosine up from lr_max / div to lr_max
    over the first pct_start of training, then cosine down to lr_max / div / final_div."""
    lr_start, lr_end = lr_max / div, lr_max / div / final_div
    peak = pct_start * total - 1  # the step at which lr_max is reached

    def anneal(a: float, b: float, frac: float) -> float:
        return b + (a - b) / 2 * (1 + math.cos(math.pi * frac))  # cosine from a (frac 0) to b (frac 1)

    if t <= peak:
        return anneal(lr_start, lr_max, t / peak)
    return anneal(lr_max, lr_end, (t - peak) / (total - 1 - peak))


# %%
# Worked example by hand: warmup 2 steps, then cosine, peak 0.1, 10 steps in total.
section("worked example: warmup + cosine by hand")
lrs = [warmup_cosine(t, 0.1, warmup=2, total=10) for t in range(10)]
print("t:  " + " ".join(f"{t:>8}" for t in range(10)))
print("lr: " + " ".join(f"{lr:8.6f}" for lr in lrs))
print(f"step decay (0.1, x0.5 every 4 steps): {[round(step_decay(t, 0.1, 4, 0.5), 4) for t in range(10)]}")

# %%
# Check every schedule against torch.optim.lr_scheduler, step by step.
section("from scratch versus torch.optim.lr_scheduler")
TOTAL = 940  # 10 epochs of 94 batches, the training run below
WARMUP = 94  # one epoch
LR_PEAK = 0.1


def torch_lrs(make_sched: Callable[[torch.optim.Optimizer], lr_scheduler.LRScheduler], lr0: float,
              total: int) -> list[float]:
    """Learning rate a torch scheduler gives for steps 0..total-1 (call step() after each update)."""
    p = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=lr0)
    sched = make_sched(opt)
    out = []
    for _ in range(total):
        out.append(opt.param_groups[0]["lr"])
        opt.step()  # (no gradient: the parameter does not move; only the schedule matters here)
        sched.step()
    return out


with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)  # "optimizer.step() before lr_scheduler.step()": not here
    checks = {
        "step decay": ([step_decay(t, LR_PEAK, 282, 0.1) for t in range(TOTAL)],
                       torch_lrs(lambda o: lr_scheduler.StepLR(o, step_size=282, gamma=0.1), LR_PEAK, TOTAL)),
        "cosine": ([cosine(t, LR_PEAK, TOTAL) for t in range(TOTAL)],
                   torch_lrs(lambda o: lr_scheduler.CosineAnnealingLR(o, T_max=TOTAL), LR_PEAK, TOTAL)),
        "warmup + cosine": (
            [warmup_cosine(t, LR_PEAK, WARMUP, TOTAL) for t in range(TOTAL)],
            torch_lrs(lambda o: lr_scheduler.SequentialLR(o, schedulers=[
                lr_scheduler.LinearLR(o, start_factor=1 / WARMUP, end_factor=1.0, total_iters=WARMUP - 1),
                lr_scheduler.CosineAnnealingLR(o, T_max=TOTAL - WARMUP)], milestones=[WARMUP]), LR_PEAK, TOTAL)),
        "one-cycle": ([one_cycle(t, LR_PEAK, TOTAL) for t in range(TOTAL)],
                      torch_lrs(lambda o: lr_scheduler.OneCycleLR(o, max_lr=LR_PEAK, total_steps=TOTAL,
                                                                  cycle_momentum=False), LR_PEAK, TOTAL)),
    }
for name, (mine, theirs) in checks.items():
    np.testing.assert_allclose(mine, theirs, rtol=1e-6, atol=1e-12)  # torch's cosine is recursive: rounding
    print(f"{name:<16} {TOTAL} steps: first {mine[0]:.6f}  max {max(mine):.6f}  last {mine[-1]:.2e}; "
          f"matches torch: OK")

# %%
# Data: Fashion-MNIST, the same subsets as C2.2.
section("data: Fashion-MNIST")
fm_root = DATA / "fashion_mnist"
to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
fm_train_full = torchvision.datasets.FashionMNIST(fm_root, train=True, download=True, transform=to_tensor)
idx = torch.randperm(len(fm_train_full), generator=torch.Generator().manual_seed(SEED))
train_ds = Subset(fm_train_full, idx[:N_TRAIN].tolist())
val_ds = Subset(fm_train_full, idx[N_TRAIN : N_TRAIN + N_VAL].tolist())
val_loader = DataLoader(val_ds, batch_size=256)
print(f"train {len(train_ds)}, val {len(val_ds)}; {math.ceil(N_TRAIN / BATCH_SIZE)} batches per epoch")


def make_mlp() -> nn.Module:
    """784-256-10 MLP, seeded so every run starts from the same weights."""
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Flatten(), nn.Linear(784, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 10)).to(DEVICE)


def make_loader() -> DataLoader:
    """Shuffling training loader with its own seeded generator: every run sees the same batches."""
    return DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(SEED))


# %%
# The LR range test from scratch: one short run, the learning rate multiplied by a constant factor
# every batch, from RANGE_LO to RANGE_HI; stop early once the loss explodes.
section("LR range test")


def lr_range_test(lo: float, hi: float, steps: int, beta: float = 0.9) -> tuple[list[float], list[float]]:
    """Return (learning rates, smoothed losses) of an exponential LR sweep over `steps` batches."""
    model, loss_fn = make_mlp(), nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=lo, momentum=MOMENTUM)
    factor = (hi / lo) ** (1 / (steps - 1))  # lr_i = lo * factor ** i, so lr_{steps-1} = hi
    lrs, smoothed, avg, best = [], [], 0.0, math.inf
    batches = iter(make_loader())
    model.train()
    for i in range(steps):
        try:
            X, y = next(batches)
        except StopIteration:  # more steps than one epoch: start a new epoch
            batches = iter(make_loader())
            X, y = next(batches)
        lr = lo * factor**i
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad()
        loss = loss_fn(model(X.to(DEVICE)), y.to(DEVICE))
        loss.backward()
        opt.step()
        avg = beta * avg + (1 - beta) * loss.item()  # exponential moving average of the loss...
        s = avg / (1 - beta ** (i + 1))  # ...with Adam's bias correction (C3.1)
        lrs.append(lr)
        smoothed.append(s)
        best = min(best, s)
        if not math.isfinite(s) or s > 4 * best:  # diverged: no point going further
            break
    return lrs, smoothed


rt_lrs, rt_loss = lr_range_test(RANGE_LO, RANGE_HI, RANGE_STEPS)
i_min = int(np.argmin(rt_loss))
log_lrs = np.log10(rt_lrs)
slopes = np.gradient(np.array(rt_loss), log_lrs)  # d loss / d log10(lr)
i_steep = int(np.argmin(slopes[: i_min + 1]))  # steepest fall before the minimum
lr_pick = rt_lrs[i_min] / 10
print(f"swept {len(rt_lrs)} batches from {rt_lrs[0]:.0e} to {rt_lrs[-1]:.2e} (stopped when the loss passed 4x its best)")
for i in range(0, len(rt_lrs), 10):
    print(f"  lr {rt_lrs[i]:.2e}  smoothed loss {rt_loss[i]:.4f}")
print(f"lowest smoothed loss {rt_loss[i_min]:.4f} at lr {rt_lrs[i_min]:.3f}; steepest fall at lr {rt_lrs[i_steep]:.3f}")
print(f"pick: a tenth of the lr at the minimum = {lr_pick:.3f}")

# %%
# Train the same MLP with a constant learning rate and with warmup + cosine, both peaking at the pick
# and at 3x the pick. The schedule is stepped every batch, not every epoch.
section("constant versus warmup + cosine")


def train(schedule: Callable[[int], float]) -> tuple[list[float], list[float], list[float]]:
    """Train for EPOCHS with lr = schedule(step); return per-epoch train loss, val loss, val accuracy."""
    model, loss_fn = make_mlp(), nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=schedule(0), momentum=MOMENTUM)
    loader, t = make_loader(), 0
    hist: tuple[list[float], list[float], list[float]] = ([], [], [])
    for _ in range(EPOCHS):
        model.train()
        total, count = 0.0, 0
        for X, y in loader:
            for group in opt.param_groups:
                group["lr"] = schedule(t)  # what a scheduler's step() does, from scratch
            X, y = X.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            opt.step()
            total, count, t = total + loss.item() * len(y), count + len(y), t + 1
        model.eval()
        with torch.no_grad():
            vl, vc, vn = 0.0, 0, 0
            for X, y in val_loader:
                logits = model(X.to(DEVICE))
                vl += loss_fn(logits, y.to(DEVICE)).item() * len(y)
                vc += (logits.argmax(1) == y.to(DEVICE)).sum().item()
                vn += len(y)
        for h, v in zip(hist, (total / count, vl / vn, vc / vn), strict=True):
            h.append(v)
    return hist


steps_total = EPOCHS * math.ceil(N_TRAIN / BATCH_SIZE)
warm = math.ceil(N_TRAIN / BATCH_SIZE)  # one epoch of warmup
runs: dict[str, tuple[list[float], list[float], list[float]]] = {}
for mult in (1, 3):
    peak = mult * lr_pick
    runs[f"constant {peak:.3f}"] = train(lambda t, p=peak: p)
    runs[f"warmup+cosine {peak:.3f}"] = train(lambda t, p=peak: warmup_cosine(t, p, warm, steps_total))
for name, (tr, vl, va) in runs.items():
    print(f"{name:<21} final train loss {tr[-1]:.4f}  val loss {vl[-1]:.4f}  val acc {va[-1]:.4f}  "
          f"best val loss {min(vl):.4f} (epoch {int(np.argmin(vl)) + 1})")
    print(f"~ {name} val loss per epoch: {[round(v, 4) for v in vl]}")

# %%
# Key plot: the four schedules, the range test, and the validation curves.
section("key plot")
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), dpi=120)
for (name, (mine, _)), st in zip(checks.items(), ["-", "--", "-.", ":"], strict=True):
    axes[0].plot(range(TOTAL), mine, st, lw=2, label=name)
axes[0].set(title="Four schedules over 10 epochs (peak 0.1)", xlabel="step (batch)", ylabel="learning rate")
axes[0].legend(loc="upper right", fontsize=8)
axes[1].plot(rt_lrs, rt_loss, "o-", ms=3)
axes[1].axvline(rt_lrs[i_min], ls="--", color="tab:red", label=f"minimum, lr {rt_lrs[i_min]:.2f}")
axes[1].axvline(rt_lrs[i_steep], ls="-.", color="tab:orange", label=f"steepest fall, lr {rt_lrs[i_steep]:.3f}")
axes[1].axvline(lr_pick, ls=":", color="tab:green", label=f"pick = min / 10 = {lr_pick:.3f}")
axes[1].set_xscale("log")
axes[1].set(title="LR range test: loss falls, flattens, then explodes", xlabel="learning rate (log scale)",
            ylabel="smoothed training loss (nats)")
axes[1].legend(loc="upper left", fontsize=8)
for (name, (_, vl, _)), st in zip(runs.items(), ["o--", "o-", "s--", "s-"], strict=True):
    axes[2].plot(range(1, EPOCHS + 1), vl, st, ms=4, label=name)
axes[2].set(title="At 3x the pick, warmup + cosine ends lowest", xlabel="epoch",
            ylabel="validation loss (nats per example)")
axes[2].legend(loc="upper right", fontsize=8)
fig.tight_layout()
key_path = IMG / "c3_2_schedules_range_test.png"
fig.savefig(key_path, dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Run the range test with torch.optim.Adam instead of SGD: the useful range moves down by about
#   two orders of magnitude.
# - Replace the warmup with none (warmup=0 is not allowed by the function; use cosine directly) at 3x
#   the pick and watch the first epoch.
# - Step the scheduler once per *epoch* instead of per batch with warmup_cosine(t=epoch, ...,
#   total=EPOCHS): the warmup becomes a single huge jump.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
