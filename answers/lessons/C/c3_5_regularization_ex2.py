# %% [markdown]
# # C3.5 Exercise 2 solution — answer key
# Run: uv run python answers/lessons/C/c3_5_regularization_ex2.py   (CPU, ~15 s; Fashion-MNIST in data/)

# %%
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import v2

SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
EPOCHS, MC_PASSES = 60, 30


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
class EarlyStopping:
    """Stop when the validation loss has not improved by more than min_delta for `patience` epochs;
    keep the best weights in memory."""

    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        self.patience, self.min_delta = patience, min_delta
        self.best, self.best_epoch, self.wait, self.epoch = float("inf"), 0, 0, 0
        self.best_state: dict[str, torch.Tensor] | None = None

    def step(self, val_loss: float, model: nn.Module | None = None) -> bool:
        """Record one epoch's validation loss; return True if training should stop now."""
        self.epoch += 1
        if val_loss < self.best - self.min_delta:  # a real improvement
            self.best, self.best_epoch, self.wait = val_loss, self.epoch, 0
            if model is not None:
                self.best_state = copy.deepcopy(model.state_dict())  # a copy, not a reference to live tensors
        else:
            self.wait += 1
        return self.wait >= self.patience

    def restore(self, model: nn.Module) -> None:
        """Load the best weights back into model."""
        if self.best_state is None:
            raise RuntimeError("no improvement was ever recorded")
        model.load_state_dict(self.best_state)


section("EarlyStopping on exercise 1(c)")
seq = [1.00, 0.80, 0.72, 0.715, 0.70, 0.705, 0.69, 0.71, 0.72, 0.73]
for md in (0.0, 0.01):
    es = EarlyStopping(patience=3, min_delta=md)
    stopped = next((e for e, v in enumerate(seq, start=1) if es.step(v)), None)
    print(f"min_delta {md}: stop after epoch {stopped}, restore epoch {es.best_epoch} (val loss {es.best})")
print(f"(0.70 - 0.01 in float64 is {0.70 - 0.01!r}; 0.69 < that: {0.69 < 0.70 - 0.01})")

# %%
section("data and the dropout model (as in the lab)")
tt = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
full = torchvision.datasets.FashionMNIST(ROOT / "data" / "fashion_mnist", train=True, download=True, transform=tt)
idx = torch.randperm(len(full), generator=torch.Generator().manual_seed(SEED))


def tensors(ids: torch.Tensor) -> TensorDataset:
    return TensorDataset(full.data[ids].unsqueeze(1).float() / 255, full.targets[ids])


train_ds, val_ds = tensors(idx[:1000]), tensors(idx[6000:7000])
X_val, y_val = val_ds.tensors[0].to(DEVICE), val_ds.tensors[1].to(DEVICE)
torch.manual_seed(SEED)
model = nn.Sequential(nn.Flatten(), nn.Linear(784, 512), nn.ReLU(), nn.Dropout(0.5),
                      nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.5), nn.Linear(512, 10)).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
loader = DataLoader(train_ds, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(SEED))
for _ in range(EPOCHS):
    model.train()
    for X, y in loader:
        opt.zero_grad()
        nn.functional.cross_entropy(model(X.to(DEVICE)), y.to(DEVICE)).backward()
        opt.step()
print(f"trained the 784-512-512-10 dropout-0.5 MLP for {EPOCHS} epochs on {len(train_ds)} images")

# %%
section("Monte Carlo dropout")
with torch.no_grad():
    model.eval()
    p_eval = torch.softmax(model(X_val), dim=1)  # (1000, 10)
    model.train()  # dropout on (there is no BatchNorm in this model, so nothing else changes)
    torch.manual_seed(SEED)
    p_mc_all = torch.stack([torch.softmax(model(X_val), dim=1) for _ in range(MC_PASSES)])  # (30, 1000, 10)
    model.eval()
p_mc = p_mc_all.mean(dim=0)  # (1000, 10): the average of the 30 thinned networks' probabilities


def nll_acc(p: torch.Tensor) -> tuple[float, float]:
    """Mean negative log-probability of the true class, and accuracy. p (n, 10)."""
    return (-torch.log(p[torch.arange(len(y_val)), y_val].clamp_min(1e-12)).mean().item(),
            (p.argmax(1) == y_val).float().mean().item())


for name, p in [("eval mode (dropout off)", p_eval), (f"MC dropout, {MC_PASSES} passes", p_mc)]:
    loss, acc = nll_acc(p)
    print(f"{name:<24} val loss {loss:.4f}  val acc {acc:.4f}")
pred = p_mc.argmax(1)
spread = p_mc_all[:, torch.arange(len(y_val)), pred].std(dim=0)  # (1000,) std of the predicted class's probability
wrong = (pred != y_val).cpu().numpy()
s = spread.cpu().numpy()
print(f"spread (std of the predicted class's probability over {MC_PASSES} passes): "
      f"correct mean {s[~wrong].mean():.4f}, wrong mean {s[wrong].mean():.4f}")
print(f"AUROC of spread for flagging wrong predictions: {roc_auc_score(wrong, s):.4f} (0.5 = useless)")
conf = p_mc.max(1).values.cpu().numpy()
print(f"for comparison, AUROC of (1 - max probability): {roc_auc_score(wrong, 1 - conf):.4f}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
