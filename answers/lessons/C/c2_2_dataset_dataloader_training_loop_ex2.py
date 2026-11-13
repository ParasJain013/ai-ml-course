# %% [markdown]
# # C2.2 Exercise 2 solution — answer key
# Run: uv run python answers/lessons/C/c2_2_dataset_dataloader_training_loop_ex2.py   (CPU, ~10 s)

# %%
from __future__ import annotations

import time

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

SEED = 0
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()
EPOCHS = 30


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
class DigitsDataset(Dataset):
    """scikit-learn digits as (x (1, 8, 8) float32 in [0, 1], y int64 ())."""

    def __init__(self, images: np.ndarray, labels: np.ndarray) -> None:
        self.X = torch.tensor(images / 16.0, dtype=torch.float32).unsqueeze(1)  # (n, 8, 8) -> (n, 1, 8, 8)
        self.y = torch.tensor(labels, dtype=torch.long)  # (n,)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[i], self.y[i]


section("data")
digits = load_digits()
idx = np.arange(len(digits.target))
idx_tr, idx_rest = train_test_split(idx, test_size=0.4, stratify=digits.target, random_state=SEED)
idx_va, idx_te = train_test_split(idx_rest, test_size=0.5, stratify=digits.target[idx_rest], random_state=SEED)
train_ds, val_ds, test_ds = (DigitsDataset(digits.images[i], digits.target[i]) for i in (idx_tr, idx_va, idx_te))
x0, y0 = train_ds[0]
print(f"train {len(train_ds)}  val {len(val_ds)}  test {len(test_ds)};  x {tuple(x0.shape)} {x0.dtype} max {x0.max().item():.2f}, y {y0.dtype}")


# %%
def train_one_epoch(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, optimizer: torch.optim.Optimizer,
                    device: str) -> float:
    """Run one pass over loader, updating model; return the mean per-example training loss."""
    model.train()
    total, count = 0.0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        count += len(y)
    return total / count


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: str,
             ks: tuple[int, ...] = (1,)) -> tuple[float, dict[int, float]]:
    """Return (mean per-example loss, {k: top-k accuracy}) in eval mode."""
    model.eval()
    total, count = 0.0, 0
    hits = dict.fromkeys(ks, 0)
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)  # (B, K)
        total += loss_fn(logits, y).item() * len(y)
        top = logits.topk(max(ks), dim=1).indices  # (B, max k), best class first
        for k in ks:
            hits[k] += (top[:, :k] == y[:, None]).any(dim=1).sum().item()
        count += len(y)
    return total / count, {k: h / count for k, h in hits.items()}


# %%
section("training")
torch.manual_seed(SEED)
model = nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)).to(DEVICE)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.SGD(model.parameters(), lr=0.1)
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(SEED))
for epoch in range(1, EPOCHS + 1):
    tr = train_one_epoch(model, train_loader, loss_fn, opt, DEVICE)
    if epoch in (1, 10, EPOCHS):
        va_loss, va_acc = evaluate(model, DataLoader(val_ds, batch_size=256), loss_fn, DEVICE, ks=(1, 3))
        print(f"epoch {epoch}: train loss {tr:.4f}  val loss {va_loss:.4f}  top-1 {va_acc[1]:.4f}  top-3 {va_acc[3]:.4f}")

# %%
section("mean of batch means versus per-example mean")


@torch.no_grad()
def mean_of_batch_means(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: str) -> float:
    """The biased version: every batch weighs the same, however many examples it holds."""
    model.eval()
    means = [loss_fn(model(X.to(device)), y.to(device)).item() for X, y in loader]
    return sum(means) / len(means)


for bs in (100, 7, 359):
    loader = DataLoader(val_ds, batch_size=bs)
    last = len(val_ds) - (len(loader) - 1) * bs
    per_example = evaluate(model, loader, loss_fn, DEVICE)[0]
    print(f"batch size {bs:>3} ({len(loader)} batches, last {last:>3}): mean of batch means {mean_of_batch_means(model, loader, loss_fn, DEVICE):.6f}   per-example {per_example:.6f}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
