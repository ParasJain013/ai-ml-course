# %% [markdown]
# # C2.3 Exercise 1 check and Exercise 2 solution — answer key
# Run: uv run python answers/lessons/C/c2_3_saving_reproducibility_devices_ex2.py   (CPU, ~5 s)

# %%
from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 0
T0 = time.perf_counter()
EPOCHS, BATCH_SIZE, STOP_AT = 4, 64, 40  # resume from global step 40 (inside epoch 3)


def repo_root() -> Path:
    """Find the course folder."""
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run from inside the ai-ml-course folder.")


CKPT = repo_root() / "outputs" / "c2_3_ex2"  # gitignored
CKPT.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
section("exercise 1 check")
theta, v, thetas = 0.0, 0.0, []
for k, g in enumerate((1.0, 1.0, -1.0)):
    v = g if k == 0 else 0.5 * v + g
    theta -= 0.5 * v
    thetas.append(theta)
theta_no_state = thetas[1] - 0.5 * (-1.0)  # fresh optimizer at step 3: v = g3
print(f"(a) theta_1..3 = {thetas}   theta_3 after resume without optimizer state = {theta_no_state}")
steps = -(-50_000 // 128)
print(f"(b) steps per epoch {steps}; epoch 4 starts at global step {3 * steps + 1}")
big = np.float32(2**24)
print(f"(c) float32: (2^24 + 1) - 2^24 = {(big + np.float32(1)) - big}   (2^24 - 2^24) + 1 = {(big - big) + np.float32(1)}")

# %%
# Exercise 2: resume in the middle of an epoch.
digits = load_digits()
X = digits.images.reshape(len(digits.target), -1) / 16.0
X_tr, X_va, y_tr, y_va = train_test_split(X, digits.target, test_size=0.4, stratify=digits.target, random_state=SEED)
train_ds = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr))
val_loader = DataLoader(TensorDataset(torch.tensor(X_va, dtype=torch.float32), torch.tensor(y_va)), batch_size=256)
loss_fn = nn.CrossEntropyLoss()


def build(seed: int) -> tuple[nn.Module, torch.optim.Optimizer, DataLoader, torch.Generator]:
    """Seed everything, then build model, optimizer and a loader with its own generator."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 10)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    gen = torch.Generator().manual_seed(seed)
    return model, opt, DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=gen), gen


@torch.no_grad()
def val_accuracy(model: nn.Module) -> float:
    """Accuracy on the validation split, in eval mode."""
    model.eval()
    correct = sum((model(Xb.to(device)).argmax(1) == yb.to(device)).sum().item() for Xb, yb in val_loader)
    return correct / len(val_loader.dataset)


def save(path: Path, model: nn.Module, opt: torch.optim.Optimizer, epoch: int, step_in_epoch: int,
         epoch_start_gen: torch.Tensor, best_acc: float) -> None:
    """Checkpoint mid-epoch. The loader's generator state is the one from the START of this epoch, so the
    resumed epoch reproduces the same shuffle and then skips the batches already used."""
    state = {
        "epoch": epoch,  # the epoch in progress (0-based)
        "step_in_epoch": step_in_epoch,  # batches of it already used
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "best_acc": best_acc,
        "rng": {"python": random.getstate(), "torch_cpu": torch.get_rng_state(), "loader_epoch_start": epoch_start_gen},
    }
    torch.save(state, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)


def run(stop_at: int | None, resume_from: Path | None) -> tuple[list[float], nn.Module]:
    """Train EPOCHS epochs. stop_at: save after that global step and return. resume_from: load and continue."""
    model, opt, loader, gen = build(SEED if resume_from is None else SEED + 99)
    start_epoch, skip, best_acc, losses = 0, 0, -1.0, []
    if resume_from is not None:
        st = torch.load(resume_from, map_location=device, weights_only=True)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        random.setstate(st["rng"]["python"])
        torch.set_rng_state(st["rng"]["torch_cpu"])
        gen.set_state(st["rng"]["loader_epoch_start"])  # rewind the shuffle to the start of the epoch
        start_epoch, skip, best_acc = st["epoch"], st["step_in_epoch"], st["best_acc"]
    step = start_epoch * len(loader) + skip
    for epoch in range(start_epoch, EPOCHS):
        epoch_start_gen = gen.get_state()
        model.train()
        for i, (Xb, yb) in enumerate(loader):  # the loader draws this epoch's order from gen here
            if epoch == start_epoch and i < skip:
                continue  # fetched but not trained on: dropout's RNG is untouched, the order is unchanged
            opt.zero_grad()
            loss = loss_fn(model(Xb.to(device)), yb.to(device))
            loss.backward()
            opt.step()
            losses.append(loss.item())
            step += 1
            if stop_at is not None and step == stop_at:
                save(CKPT / "mid_epoch.pt", model, opt, epoch, i + 1, epoch_start_gen, best_acc)
                return losses, model
        acc = val_accuracy(model)
        if acc > best_acc:  # "best" checkpoint: weights only, written on improvement
            best_acc = acc
            torch.save(model.state_dict(), CKPT / "best.pt")
            print(f"  epoch {epoch + 1}: val accuracy {acc:.4f} (new best, saved best.pt)")
        else:
            print(f"  epoch {epoch + 1}: val accuracy {acc:.4f}")
    return losses, model


section("exercise 2: resume mid-epoch")
print("straight run:")
straight, m_straight = run(None, None)
print(f"first part (stops after global step {STOP_AT}):")
part1, _ = run(STOP_AT, None)
print("resumed run:")
part2, m_resumed = run(None, CKPT / "mid_epoch.pt")
resumed = part1 + part2
same_w = all(torch.equal(p, q) for p, q in zip(m_straight.parameters(), m_resumed.parameters()))
print(f"steps: straight {len(straight)}, resumed {len(part1)} + {len(part2)}")
print(f"step losses identical: {straight == resumed}   final weights identical: {same_w}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
