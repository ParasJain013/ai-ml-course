# %% [markdown]
# # C2.3 Saving, loading, reproducibility and device handling — lab
# Lesson: lessons/C/c2_3_saving_reproducibility_devices.md
# Run: uv run python labs/C/c2_3_saving_reproducibility_devices.py   (CPU, defaults: ~5 s)
# GPU: no (runs unchanged on one; see get_device)

# %%
from __future__ import annotations

import os
import pickle
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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
OUT = ROOT / "outputs" / "c2_3"  # scratch figures, gitignored
CKPT = OUT / "checkpoints"  # checkpoints: gitignored (outputs/ and *.pt), never committed
IMG = ROOT / "lessons" / "C" / "img"  # the lesson's key plot, committed
CKPT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU. Defaults fit the laptop CPU in < 5 min.
# The digits MLP is tiny; GPU_SCALE only trains it longer. On a GPU, the resume test still passes
# because seed_everything turns on deterministic algorithms (and sets CUBLAS_WORKSPACE_CONFIG).
GPU_SCALE = False
EPOCHS = 8 if GPU_SCALE else 4  # the straight run; the resumed run stops halfway and continues
BATCH_SIZE = 64
HIDDEN = 128
LR = 0.05
MOMENTUM = 0.9  # SGD with momentum (C3.1) so that the optimizer carries state between steps


# %%
# Device handling: pick the best available accelerator, once, and pass it around.
def get_device() -> torch.device:
    """Return cuda if an NVIDIA GPU is usable, else mps (Apple silicon), else cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


device = get_device()
print(f"~ torch {torch.__version__}; get_device() -> {device}")

# %%
# Data: scikit-learn's digits (bundled), split 60/20/20 with stratification, pixels scaled to [0, 1].
section("data")
digits = load_digits()
X_all = digits.images.reshape(len(digits.target), -1) / 16.0  # (1797, 64)
y_all = digits.target
X_tr, X_rest, y_tr, y_rest = train_test_split(X_all, y_all, test_size=0.4, stratify=y_all, random_state=SEED)
X_va, X_te, y_va, y_te = train_test_split(X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=SEED)
train_ds = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr))
val_ds = TensorDataset(torch.tensor(X_va, dtype=torch.float32), torch.tensor(y_va))
print(f"train {len(train_ds)}  val {len(val_ds)}  test {len(y_te)} (test unused here); x (64,), y int64")
print(f"steps per epoch: ceil({len(train_ds)} / {BATCH_SIZE}) = {-(-len(train_ds) // BATCH_SIZE)}")

# %%
# Worked example by hand: why a checkpoint must contain the optimizer state.
# One parameter theta, SGD with momentum: v <- mu * v + g;  theta <- theta - lr * v.
section("worked example: momentum state")


def two_steps(resume_without_state: bool) -> list[float]:
    """Take two momentum-SGD steps on one parameter with gradients 2 then 1; return theta after each."""
    theta = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
    opt = torch.optim.SGD([theta], lr=0.1, momentum=0.9)
    thetas = []
    for k, g in enumerate((2.0, 1.0)):
        if k == 1 and resume_without_state:
            opt = torch.optim.SGD([theta], lr=0.1, momentum=0.9)  # a fresh optimizer: momentum buffer lost
        opt.zero_grad()
        theta.grad = torch.tensor(g, dtype=torch.float64)  # set the gradient directly, for the example
        opt.step()
        thetas.append(round(theta.item(), 4))
    return thetas


print(f"with optimizer state:    theta after step 1, 2 = {two_steps(False)}")
print(f"optimizer rebuilt after step 1: theta = {two_steps(True)}")
probe = nn.Parameter(torch.zeros(2))
probe_opt = torch.optim.SGD([probe], lr=0.1, momentum=0.9)
probe.grad = torch.ones(2)
probe_opt.step()
print(f"optimizer.state_dict() after one step: state {probe_opt.state_dict()['state']}")

# %%
# Worked example by hand: a random generator is a deterministic sequence; its state is its position.
section("worked example: generator state")
g = torch.Generator().manual_seed(SEED)
first = torch.rand(3, generator=g)
saved = g.get_state()  # the position after 3 draws
second = torch.rand(3, generator=g)
g.set_state(saved)  # rewind to the saved position
again = torch.rand(3, generator=g)
print(f"draws 1-3 {[round(v, 4) for v in first.tolist()]}  draws 4-6 {[round(v, 4) for v in second.tolist()]}")
print(f"after set_state(saved): {[round(v, 4) for v in again.tolist()]}  identical to draws 4-6: {torch.equal(second, again)}")
print(f"generator state: a {saved.dtype} tensor of {saved.numel()} bytes")


# %%
# Reproducibility: seed every source of randomness, and ask PyTorch for deterministic kernels.
section("reproducibility: seeding")


def seed_everything(seed: int) -> np.random.Generator:
    """Seed Python and PyTorch (CPU and all GPUs), force deterministic kernels; return a seeded NumPy Generator."""
    random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic cuBLAS on CUDA
    torch.use_deterministic_algorithms(True)  # raise an error if an op has no deterministic implementation
    torch.backends.cudnn.benchmark = False  # do not pick algorithms by timing (that choice can vary)
    return np.random.default_rng(seed)  # NumPy randomness is passed around explicitly, never global


def make_model() -> nn.Module:
    """A 64-128-10 MLP with dropout, so training uses the global torch RNG as well as the loader's."""
    return nn.Sequential(nn.Linear(64, HIDDEN), nn.ReLU(), nn.Dropout(0.2), nn.Linear(HIDDEN, 10))


Generators = dict[str, Any]  # {"loader": torch.Generator, "numpy": np.random.Generator}


def make_training(seed: int) -> tuple[nn.Module, torch.optim.Optimizer, DataLoader, Generators]:
    """Build model, optimizer, a shuffling loader with its own generator, and a NumPy generator, from one seed."""
    np_rng = seed_everything(seed)
    model = make_model().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    loader_gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=loader_gen)
    return model, opt, loader, {"loader": loader_gen, "numpy": np_rng}


def train_one_epoch(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, optimizer: torch.optim.Optimizer,
                    device: torch.device) -> list[float]:
    """C2.2's loop, returning every step's loss (to compare runs step by step)."""
    model.train()
    losses = []
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device) -> tuple[float, float]:
    """C2.2's evaluation loop: (mean per-example loss, accuracy) in eval mode."""
    model.eval()
    total, correct, count = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        total += loss_fn(logits, y).item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        count += len(y)
    return total / count, correct / count


loss_fn = nn.CrossEntropyLoss()
val_loader = DataLoader(val_ds, batch_size=256)
finals = []
for seed in (SEED, SEED, SEED + 1):
    model, opt, loader, _ = make_training(seed)
    for _ in range(2):
        train_one_epoch(model, loader, loss_fn, opt, device)
    finals.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
print(f"two runs with seed {SEED}: weights bitwise identical = {torch.equal(finals[0], finals[1])}")
print(f"seed {SEED} versus seed {SEED + 1}: max |weight difference| = {(finals[0] - finals[2]).abs().max().item():.4f}")
print(f"deterministic algorithms on: {torch.are_deterministic_algorithms_enabled()}")


# %%
# From scratch: a checkpoint is a dict of everything the next step depends on, written atomically.
section("saving a checkpoint")


def save_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int,
                    gens: Generators) -> None:
    """Write model, optimizer, epoch and every RNG state to path, via a temporary file and a rename."""
    state = {
        "epoch": epoch,  # the number of completed epochs
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": {
            "python": random.getstate(),
            "numpy": gens["numpy"].bit_generator.state,  # a dict of plain ints and strings
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loader": gens["loader"].get_state(),
        },
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic on the same filesystem: a crash mid-save never leaves half a file


def load_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, gens: Generators) -> int:
    """Restore everything save_checkpoint wrote; return the number of completed epochs."""
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["rng"]["python"])
    gens["numpy"].bit_generator.state = state["rng"]["numpy"]
    torch.set_rng_state(state["rng"]["torch_cpu"].cpu())
    if torch.cuda.is_available() and state["rng"]["torch_cuda"]:
        torch.cuda.set_rng_state_all(state["rng"]["torch_cuda"])
    gens["loader"].set_state(state["rng"]["loader"].cpu())
    return state["epoch"]


model, opt, loader, gen = make_training(SEED)
train_one_epoch(model, loader, loss_fn, opt, device)
ckpt_path = CKPT / "demo.pt"
save_checkpoint(ckpt_path, model, opt, 1, gen)
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
print(f"saved {ckpt_path.relative_to(ROOT).as_posix()} (outputs/ is gitignored)")
print(f"~ size on disk: {ckpt_path.stat().st_size / 1024:.0f} KB")
print(f"top-level keys: {list(ckpt)}")
print(f"model keys: {[(k, tuple(v.shape)) for k, v in ckpt['model'].items()]}")
print(f"optimizer keys: {list(ckpt['optimizer'])}; momentum buffers for {len(ckpt['optimizer']['state'])} parameters")
print(f"rng keys: {list(ckpt['rng'])}")
ignored = subprocess.run(["git", "check-ignore", "-q", str(ckpt_path)], cwd=ROOT).returncode == 0
print(f"git check-ignore says the checkpoint is ignored: {ignored}")

# %%
# The test that matters: 4 epochs straight versus 2 epochs, save, rebuild everything, load, 2 more.
section("straight versus resumed")


def straight_run(epochs: int) -> tuple[list[float], nn.Module]:
    """Train for `epochs` epochs without interruption; return step losses and the model."""
    model, opt, loader, _ = make_training(SEED)
    losses: list[float] = []
    for _ in range(epochs):
        losses += train_one_epoch(model, loader, loss_fn, opt, device)
    return losses, model


def resumed_run(epochs: int, keep_optimizer: bool = True, keep_rng: bool = True) -> tuple[list[float], nn.Module]:
    """Train half the epochs, checkpoint, rebuild from scratch, resume; optionally drop part of the state."""
    model, opt, loader, gen = make_training(SEED)
    losses: list[float] = []
    for _ in range(epochs // 2):
        losses += train_one_epoch(model, loader, loss_fn, opt, device)
    path = CKPT / "resume.pt"
    save_checkpoint(path, model, opt, epochs // 2, gen)
    del model, opt, loader, gen  # as if the process had crashed
    model, opt, loader, gen = make_training(SEED + 99)  # new objects; the seed must not matter after loading
    state = torch.load(path, map_location=device, weights_only=True)
    if keep_optimizer and keep_rng:
        start = load_checkpoint(path, model, opt, gen)
    else:  # the partial resumes people write by mistake
        model.load_state_dict(state["model"])
        if keep_optimizer:
            opt.load_state_dict(state["optimizer"])
        if keep_rng:
            torch.set_rng_state(state["rng"]["torch_cpu"].cpu())
            gen["loader"].set_state(state["rng"]["loader"].cpu())
        start = state["epoch"]
    for _ in range(start, epochs):
        losses += train_one_epoch(model, loader, loss_fn, opt, device)
    return losses, model


runs = {
    "straight": straight_run(EPOCHS),
    "resumed (full checkpoint)": resumed_run(EPOCHS),
    "resumed, no optimizer state": resumed_run(EPOCHS, keep_optimizer=False),
    "resumed, no RNG states": resumed_run(EPOCHS, keep_rng=False),
}
ref_losses, ref_model = runs["straight"]
for name, (losses, mdl) in runs.items():
    diff = max(abs(a - b) for a, b in zip(losses, ref_losses))
    same_w = all(torch.equal(p, q) for p, q in zip(mdl.parameters(), ref_model.parameters()))
    acc = evaluate(mdl, val_loader, loss_fn, device)[1]
    print(f"{name:<28} steps {len(losses)}  max |loss - straight| {diff:.6f}  weights identical {str(same_w):<5}  val accuracy {acc:.4f}")

# %%
# Loading safely: torch.load unpickles, and unpickling can run code. weights_only=True refuses anything
# that is not tensors, numbers, strings and plain containers.
section("weights_only and untrusted files")


class Payload:
    """An object whose unpickling calls a function of the attacker's choice (here a harmless print)."""

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (print, ("   !! code from inside the file just ran: this could have been anything",))


evil = CKPT / "untrusted.pt"
torch.save({"weight": torch.zeros(2), "extra": Payload()}, evil)
print("torch.load(..., weights_only=False):")
torch.load(evil, weights_only=False)
for kwargs in ({"weights_only": True}, {}):
    try:
        torch.load(evil, **kwargs)
    except pickle.UnpicklingError as exc:
        label = "weights_only=True" if kwargs else "the default"
        reason = next(line for line in str(exc).splitlines() if "Unsupported global" in line)
        print(f"torch.load(..., {label}) refuses: {reason.split('Unsupported global: ')[1].split(' Please')[0]}")
whole = CKPT / "whole_model.pt"
torch.save(make_model(), whole)  # pickles the classes by import path, not just the numbers
try:
    torch.load(whole, weights_only=True)
except pickle.UnpicklingError:
    print("a whole pickled model (torch.save(model)) cannot be loaded with weights_only=True: save state_dict() instead")

# %%
# Device-agnostic code: create on the right device, move batches, load with map_location.
section("device handling")
model_d = make_model().to(device)
first_param = next(model_d.parameters())
xb, yb = next(iter(val_loader))
xb = xb.to(device)
noise = torch.randn(xb.shape, device=xb.device)  # new tensors inside code: follow the input's device
out = model_d(xb + 0.0 * noise)
print(f"~ parameters on {first_param.device}, batch on {xb.device}, output on {out.device}")
cpu_state = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]
print(f"map_location='cpu' puts every tensor on cpu: {all(v.device.type == 'cpu' for v in cpu_state.values())}")
print(f"the same code runs on cpu, cuda or mps: device chosen once by get_device(), never hard-coded")

# %%
# Key plot: the straight and resumed runs' step losses lie on top of each other; a resume that drops
# the optimizer state does not.
section("key plot")
steps_per_epoch = -(-len(train_ds) // BATCH_SIZE)
fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
ax.plot(runs["straight"][0], "-", lw=4, alpha=0.4, label=f"{EPOCHS} epochs straight")
ax.plot(runs["resumed (full checkpoint)"][0], "k--", lw=1, label="2 + checkpoint + 2 (full state)")
ax.plot(runs["resumed, no optimizer state"][0], ":", color="tab:red", lw=1.5, label="resumed without optimizer state")
ax.axvline(steps_per_epoch * EPOCHS // 2, color="gray", lw=0.8)
ax.text(steps_per_epoch * EPOCHS // 2 + 1, ax.get_ylim()[1] * 0.9, "resume", color="gray")
ax.set(title="A full checkpoint resumes exactly; dropping optimizer state does not",
       xlabel="training step", ylabel="batch training loss (cross-entropy, log scale)", yscale="log")
ax.legend(loc="best")
fig.tight_layout()
key_path = IMG / "c2_3_resume_curves.png"
fig.savefig(key_path, dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Remove the DataLoader's `generator=` in make_training: shuffling then draws from the global torch
#   RNG, the same stream dropout uses, so any change to the model changes the data order too.
# - Save with torch.save(state, path) directly and kill the process (Ctrl+C) during a large save:
#   the file is left truncated. The tmp-then-os.replace pattern never leaves a partial checkpoint.
# - Load the checkpoint into make_model() with one layer renamed and read the load_state_dict error:
#   it lists missing and unexpected keys. strict=False silences it, which is rarely what you want.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
