# %% [markdown]
# # C4.2 Mixed precision (fp16/bf16, autocast, loss scaling), gradient accumulation and checkpointing — lab
# Lesson: lessons/C/c4_2_mixed_precision.md
# Run: uv run python labs/C/c4_2_mixed_precision.py   (CPU, defaults: ~60 s; uses the Fashion-MNIST files
#      in data/fashion_mnist/, downloading them if they are missing)
# GPU: required for the speed and memory measurements (Colab T4); everything else runs on the CPU.

# %%
from __future__ import annotations

import math
import sys
import time
import warnings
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
from torch.utils.checkpoint import checkpoint_sequential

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
OUT = ROOT / "outputs" / "c4_2"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "C" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min.
GPU_SCALE = False
N_TRAIN = 50_000 if GPU_SCALE else 6_000
EPOCHS = 10 if GPU_SCALE else 3
HIDDEN = 2048 if GPU_SCALE else 256  # wide enough on the GPU for tensor cores to matter
BATCH_SIZE = 256 if GPU_SCALE else 128
DEEP_LAYERS, DEEP_WIDTH, DEEP_BATCH = (32, 2048, 512) if GPU_SCALE else (16, 512, 256)  # checkpointing
print(f"~ torch {torch.__version__}, device {DEVICE}")
if DEVICE == "cuda":
    print(f"~ GPU: {torch.cuda.get_device_name()}, bf16 supported: {torch.cuda.is_bf16_supported()}")

# %%
# The three formats: range (max, smallest normal, smallest subnormal) and precision (eps).
section("float formats")
for dt in (torch.float32, torch.float16, torch.bfloat16):
    f = torch.finfo(dt)
    sub = f.smallest_normal * f.eps  # the smallest subnormal: one unit in the last place below the smallest normal
    print(f"{str(dt).removeprefix('torch.'):<9} bits {f.bits}  max {f.max:.3e}  smallest normal {f.smallest_normal:.3e}  "
          f"smallest subnormal {sub:.3e}  eps {f.eps:.3e}")
values = [1e-8, 1e-5, 70_000.0, 1 + 1e-3]
print("value       " + "".join(f"{str(dt).removeprefix('torch.'):>14}" for dt in (torch.float32, torch.float16,
                                                                                    torch.bfloat16)))
for v in values:
    print(f"{v:<12g}" + "".join(f"{torch.tensor(v, dtype=dt).item():>14.6g}"
                                 for dt in (torch.float32, torch.float16, torch.bfloat16)))

# %%
# Worked example by hand: a gradient of 2e-9 underflows in fp16; loss scaling by 2^16 rescues it.
section("worked example: loss scaling by hand")
S = 2.0**16


def toy_grad(dtype: torch.dtype, scale: float) -> tuple[float, float]:
    """One weight w = 1, input x = 1e-4, target t = 9e-5: loss (w x - t)^2. Return (residual, unscaled grad)."""
    w = torch.tensor(1.0, dtype=dtype, requires_grad=True)
    x, t = torch.tensor(1e-4, dtype=dtype), torch.tensor(9e-5, dtype=dtype)
    r = w * x - t
    # The loss is computed in float32: 2^16 itself overflows fp16 (max 65504), so `scale * r**2` in fp16
    # would be inf. This is what autocast does too: losses and their scaling run in float32.
    (scale * r.float() ** 2).backward()
    return r.item(), w.grad.float().item() / scale  # unscale in float32


for name, dt, sc in (("fp32", torch.float32, 1.0), ("fp16", torch.float16, 1.0), ("fp16 x 2^16", torch.float16, S)):
    r, g = toy_grad(dt, sc)
    print(f"{name:<12} residual {r:.4e}  gradient {g:.4e}")
print(f"by hand: 2 r x = 2 x 1e-5 x 1e-4 = 2e-9 < fp16's smallest subnormal {2**-24:.3e} -> 0")
print(f"scaled: 2 x 2^16 x 1e-5 x 1e-4 = {2 * S * 1e-5 * 1e-4:.4e}, representable; / 2^16 in fp32 = {2e-9:.1e}")
w16 = torch.tensor(1.0, dtype=torch.float16)
print(f"fp16 weight update: 1 + 1e-4 = {(w16 + torch.tensor(1e-4, dtype=torch.float16)).item()} (lost); "
      f"fp32: {1 + 1e-4:.4f}; bf16: {(torch.tensor(1.0, dtype=torch.bfloat16) + 1e-3).item()} for 1 + 1e-3")

# %%
# Data and model, shared by the cells below.
section("data")
fm = torchvision.datasets.FashionMNIST(DATA / "fashion_mnist", train=True, download=True)
perm = torch.randperm(len(fm), generator=torch.Generator().manual_seed(SEED))
X_all = fm.data[perm][:N_TRAIN].float().div(255).reshape(-1, 784).to(DEVICE)
y_all = fm.targets[perm][:N_TRAIN].to(DEVICE)
print(f"X {tuple(X_all.shape)}, y {tuple(y_all.shape)}")


def make_mlp(hidden: int = HIDDEN, dtype: torch.dtype = torch.float32) -> nn.Sequential:
    """784-hidden-hidden-10 MLP, seeded."""
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Linear(784, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, 10)).to(DEVICE, dtype)


# %%
# How many real gradients would underflow in fp16? Train in fp32 for one epoch, then look at one
# step's gradients: the fraction below fp16's smallest subnormal, with and without a scale of 2^16.
section("real gradients in fp16")
model = make_mlp()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for i in range(0, N_TRAIN, BATCH_SIZE):
    opt.zero_grad()
    nn.functional.cross_entropy(model(X_all[i : i + BATCH_SIZE]), y_all[i : i + BATCH_SIZE]).backward()
    opt.step()
opt.zero_grad()
# Weight gradients live in .grad. Activation gradients (dL/d(layer output)) are never stored, so catch
# them with hooks: a forward hook on each layer registers a tensor hook on that layer's output, which
# autograd calls with the output's gradient during backward. Under fp16 autocast both kinds pass
# through fp16 in backward; the activation gradients are the smaller ones.
act_grads: list[torch.Tensor] = []


def catch_output_grad(module: nn.Module, inputs: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
    out.register_hook(lambda grad: act_grads.append(grad.detach().flatten()))


handles = [m.register_forward_hook(catch_output_grad) for m in model]
nn.functional.cross_entropy(model(X_all[:BATCH_SIZE]), y_all[:BATCH_SIZE]).backward()
for h in handles:
    h.remove()
weight_g = torch.cat([p.grad.flatten() for p in model.parameters()])
act_g = torch.cat(act_grads)
for name, g in (("weight", weight_g), ("activation", act_g)):
    nonzero = g[g != 0].abs()
    print(f"{name} gradients: {len(nonzero):,} non-zero, median {nonzero.median().item():.1e}")
    for sc in (1.0, 2.0**10, S):
        lost = (nonzero * sc).half().float() == 0
        # below the smallest normal (2^-14 = 6.1e-5), fp16 is subnormal: fewer significant bits, more rounding
        sub = (nonzero * sc) < 2.0**-14
        print(f"  scale {sc:>7.0f}: {lost.float().mean().item():6.1%} become 0 in fp16, "
              f"{sub.float().mean().item():6.1%} are subnormal (imprecise)")
act_nonzero = act_g[act_g != 0].abs()
grad_log10 = np.log10(act_nonzero.cpu().double().numpy())

# %%
# A dynamic loss scaler from scratch, checked against torch.amp.GradScaler step by step.
# Rule: if any gradient is inf/NaN, skip the step and halve the scale; after `interval` good steps
# in a row, double it.


class LossScaler:
    """Dynamic loss scaling (the algorithm of torch.amp.GradScaler with its default factors)."""

    def __init__(self, init_scale: float = 2.0**16, growth: float = 2.0, backoff: float = 0.5,
                 interval: int = 2000) -> None:
        self.scale, self.growth, self.backoff, self.interval = init_scale, growth, backoff, interval
        self.good_steps = 0

    def step(self, params: list[torch.Tensor], opt: torch.optim.Optimizer) -> bool:
        """Unscale grads, step if all finite; update the scale. Return True if the step was taken."""
        finite = all(torch.isfinite(p.grad).all() for p in params)
        if finite:
            for p in params:
                p.grad.div_(self.scale)
            opt.step()
            self.good_steps += 1
            if self.good_steps == self.interval:
                self.scale *= self.growth
                self.good_steps = 0
        else:
            self.scale *= self.backoff
            self.good_steps = 0
        return finite


section("dynamic loss scaler, from scratch versus torch.amp.GradScaler")
events = [1, 1, 1, 1e35, 1, 1, 1, 1, 1e35, 1e35, 1, 1]  # 1e35 * 2^16 overflows even float32: an inf gradient
mine_hist, theirs_hist = [], []
for which in ("mine", "torch"):
    p = nn.Parameter(torch.tensor([1.0]))
    opt = torch.optim.SGD([p], lr=0.0)  # lr 0: only the scaling logic matters here
    scaler = LossScaler(interval=3) if which == "mine" else torch.amp.GradScaler(DEVICE, growth_interval=3)
    for c in events:
        opt.zero_grad()
        scale = scaler.scale if which == "mine" else scaler.get_scale()
        loss = (p * c).sum()
        if which == "mine":
            (loss * scale).backward()
            took = scaler.step([p], opt)
        else:
            scaler.scale(loss).backward()
            before = opt.state_dict()["state"]
            scaler.step(opt)
            scaler.update()
            took = math.isfinite(p.grad.item())  # the grad stays inf when the step was skipped
        (mine_hist if which == "mine" else theirs_hist).append((scale, took))
print("gradient factor  " + " ".join(f"{c:>7.0e}" for c in events))
print("scale (mine)     " + " ".join(f"{s:>7.0f}" for s, _ in mine_hist))
print("step taken       " + " ".join(f"{'yes' if t else 'skip':>7}" for _, t in mine_hist))
assert mine_hist == theirs_hist, (mine_hist, theirs_hist)
print("same scales and skips as torch.amp.GradScaler: OK")

# %%
# Mixed-precision training with torch.autocast: fp32, bf16 autocast, and fp16 autocast + GradScaler,
# from the same initial weights and batches. On the GPU this is the real thing (fp16 on a T4); on the
# laptop CPU, autocast runs the same code, slower than fp32 (no fast 16-bit matrix units).
section("training: fp32 versus autocast")


def train(mode: str) -> tuple[list[float], float, str]:
    """Train EPOCHS epochs; return per-step losses, seconds, and the dtype of the first layer's output."""
    model = make_mlp()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[mode]
    scaler = torch.amp.GradScaler(DEVICE, enabled=mode == "fp16")
    gen = torch.Generator().manual_seed(SEED)
    losses: list[float] = []
    seen_dtype = ""
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(EPOCHS):
        order = torch.randperm(N_TRAIN, generator=gen).to(DEVICE)
        for i in range(0, N_TRAIN, BATCH_SIZE):
            idx = order[i : i + BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, dtype=dtype, enabled=mode != "fp32"):
                h = model[0](X_all[idx])
                seen_dtype = seen_dtype or str(h.dtype).removeprefix("torch.")
                logits = model[1:](h)
                loss = nn.functional.cross_entropy(logits, y_all[idx])  # autocast runs this in fp32
            scaler.scale(loss).backward()  # a no-op multiplier when the scaler is disabled
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return losses, time.perf_counter() - t, seen_dtype


curves = {}
for mode in ("fp32", "bf16", "fp16"):
    losses, sec, dt = train(mode)
    curves[mode] = losses
    tail = float(np.mean(losses[-20:]))
    print(f"{mode}: first-layer output dtype {dt:<9} mean loss of the last 20 steps {tail:.4f}")
    print(f"~ {mode}: {sec:.1f} s")
for mode in ("bf16", "fp16"):
    diff = np.max(np.abs(np.array(curves[mode][-20:]) - np.array(curves["fp32"][-20:])))
    print(f"{mode} versus fp32, last 20 steps: largest loss difference {diff:.4f}")

# %%
# Gradient accumulation from scratch, in float64 so the comparison is exact up to rounding:
# 4 micro-batches of 32, each loss divided by 4, summed into .grad, equal one batch of 128.
section("gradient accumulation")
g_i = np.array([1.0, 2.0, 3.0, 6.0])  # the lesson's hand example: per-example gradients of one weight
micro_means = g_i.reshape(2, 2).mean(axis=1)  # 2 micro-batches of 2
print(f"by hand: per-example gradients {g_i.tolist()}, batch mean {g_i.mean():.1f}; micro-batch means "
      f"{micro_means.tolist()}; sum / 2 = {micro_means.sum() / 2:.1f}; sum without / 2 = {micro_means.sum():.1f}")


def grads(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.grad.flatten() for p in model.parameters()])


def accumulated(model: nn.Module, X: torch.Tensor, y: torch.Tensor, micro: int, divide: bool = True) -> torch.Tensor:
    """Sum of micro-batch gradients of loss / n_micro (the accumulation recipe). X (B, d) -> flat grad."""
    model.zero_grad()
    n_micro = len(X) // micro
    for j in range(n_micro):
        loss = nn.functional.cross_entropy(model(X[j * micro : (j + 1) * micro]), y[j * micro : (j + 1) * micro])
        (loss / n_micro if divide else loss).backward()  # backward() adds into .grad
    return grads(model)


Xb, yb = X_all[:128].double(), y_all[:128]
mlp64 = make_mlp(64, torch.float64)
mlp64.zero_grad()
nn.functional.cross_entropy(mlp64(Xb), yb).backward()
full = grads(mlp64)
acc = accumulated(mlp64, Xb, yb, micro=32)
torch.testing.assert_close(acc, full, rtol=1e-10, atol=1e-12)
print(f"4 x 32 with loss / 4 equals one batch of 128: max abs difference {(acc - full).abs().max().item():.1e}: OK")
no_div = accumulated(mlp64, Xb, yb, micro=32, divide=False)
print(f"forgetting the / 4: gradient norm ratio {(no_div.norm() / full.norm()).item():.4f}")
torch.manual_seed(SEED)
bn = nn.Sequential(nn.Linear(784, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 10)).to(DEVICE, torch.float64)
bn.zero_grad()
nn.functional.cross_entropy(bn(Xb), yb).backward()
bn_full = grads(bn)
bn_acc = accumulated(bn, Xb, yb, micro=32)
rel = ((bn_acc - bn_full).norm() / bn_full.norm()).item()
print(f"with BatchNorm: relative difference between 4 x 32 and 128: {rel:.4f} (not equal: the statistics differ)")

# %%
# Activation checkpointing: a deep MLP, with and without torch.utils.checkpoint. Count the bytes held
# for backward between the forward and the backward pass (saved_tensors_hooks, as in C4.1), check that
# the gradients are identical, and time both.
section("activation checkpointing")
torch.manual_seed(SEED)
deep = nn.Sequential(*[m for _ in range(DEEP_LAYERS) for m in (nn.Linear(DEEP_WIDTH, DEEP_WIDTH), nn.ReLU())])
deep = deep.to(DEVICE)
Xd = torch.randn(DEEP_BATCH, DEEP_WIDTH, device=DEVICE)


def held_bytes(segments: int) -> tuple[int, torch.Tensor, float]:
    """Forward + backward with `segments` checkpoint segments (0 = none). Return (bytes saved, grads, seconds)."""
    params = {p.data_ptr() for p in deep.parameters()}
    seen: dict[int, int] = {}

    def pack(t: torch.Tensor) -> torch.Tensor:
        if t.data_ptr() not in params:
            seen[t.data_ptr()] = t.numel() * t.element_size()
        return t

    deep.zero_grad()
    x = Xd.clone().requires_grad_(True)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = deep(x) if segments == 0 else checkpoint_sequential(deep, segments, x, use_reentrant=False)
    out.square().mean().backward()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
        print(f"~ segments {segments}: peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")
    return sum(seen.values()), torch.cat([p.grad.flatten() for p in deep.parameters()]), time.perf_counter() - t


per_tensor = DEEP_BATCH * DEEP_WIDTH * 4
base_bytes, base_grads, _ = held_bytes(0)
times = {s: float(np.median([held_bytes(s)[2] for _ in range(3)])) for s in (0, 4)}
ck_bytes, ck_grads, _ = held_bytes(4)
torch.testing.assert_close(ck_grads, base_grads, rtol=0, atol=0)
print(f"{DEEP_LAYERS} x (Linear {DEEP_WIDTH} + ReLU), batch {DEEP_BATCH}: one activation = {per_tensor:,} B")
print(f"no checkpointing: {base_bytes:,} B held for backward = {base_bytes // per_tensor} activations")
print(f"4 segments:       {ck_bytes:,} B held for backward = {ck_bytes // per_tensor} activations")
print("gradients identical with and without checkpointing: OK")
print(f"~ time per forward + backward: {1e3 * times[0]:.0f} ms without, {1e3 * times[4]:.0f} ms with "
      f"({times[4] / times[0] - 1:+.0%})")

# %%
# Key plot: where real gradients sit relative to fp16's range, and the three training curves.
section("key plot")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=120)
axes[0].hist(grad_log10, bins=80, color="tab:blue", alpha=0.8, label="|activation gradient| (fp32 run)")
axes[0].axvline(np.log10(2.0**-24), color="tab:red", ls="--", label="fp16 smallest subnormal (6e-8)")
axes[0].axvline(np.log10(2.0**-14), color="tab:orange", ls="-.", label="fp16 smallest normal (6e-5)")
axes[0].axvline(np.log10(2.0**-24 / S), color="tab:green", ls=":", label="underflow line once scaled by 2^16")
axes[0].set(title="Half the activation gradients sit below fp16's normal range",
            xlabel="log10 |activation gradient| (scaling by 2^16 shifts them +4.8)",
            ylabel="count of gradient entries")
axes[0].legend(loc="upper left", fontsize=8)
for (mode, losses), st in zip(curves.items(), ["-", "--", ":"]):
    smooth = np.convolve(losses, np.ones(10) / 10, mode="valid")
    axes[1].plot(smooth, st, lw=1.5, label=mode if mode == "fp32" else f"{mode} autocast")
axes[1].set(title="Mixed precision trains like fp32", xlabel="step",
            ylabel="training loss (nats, 10-step average)")
axes[1].legend(loc="upper right")
fig.tight_layout()
key_path = IMG / "c4_2_fp16_range_training.png"
fig.savefig(key_path, dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Train in "pure" fp16 (model.half(), no autocast, no scaler) and watch the loss stall or go NaN.
# - On a T4, compare fp16 autocast with bf16 autocast: bf16 runs but without tensor-core speed.
# - Change checkpoint segments from 4 to 2, 8 and 16 and plot memory and time against it (sqrt(L) is best).

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
