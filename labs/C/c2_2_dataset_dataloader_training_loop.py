# %% [markdown]
# # C2.2 Dataset, DataLoader and the training loop; train versus eval mode — lab
# Lesson: lessons/C/c2_2_dataset_dataloader_training_loop.md
# Run: uv run python labs/C/c2_2_dataset_dataloader_training_loop.py   (CPU, defaults: ~15 s plus a
#      one-time ~30 MB Fashion-MNIST download into data/fashion_mnist/)
# GPU: no

# %%
from __future__ import annotations

import math
import sys
import time
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.datasets import load_wine
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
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
OUT = ROOT / "outputs" / "c2_2"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "C" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min. On a GPU, also set NUM_WORKERS = 2 and pin_memory=True in the DataLoaders (C4.1).
GPU_SCALE = False
N_TRAIN = 50_000 if GPU_SCALE else 6_000  # Fashion-MNIST training images used
N_VAL = 10_000 if GPU_SCALE else 1_000  # validation images, held out from the training split
N_TEST = 10_000 if GPU_SCALE else 2_000  # images from the official test split, used once at the end
EPOCHS = 30 if GPU_SCALE else 10
BATCH_SIZE = 64
HIDDEN = 256
LR = 0.1  # plain SGD; better optimizers are C3.1
NUM_WORKERS = 0  # 0 = load in the main process; see the lesson for workers on Windows
print(f"~ torch {torch.__version__}, torchvision {torchvision.__version__}, device {DEVICE}")

# %%
# Data 1: a CSV file. scikit-learn's wine data (bundled) is written once to data/wine/wine.csv, so the
# Dataset below reads a real file the way it would read yours.
section("data: a CSV file")
wine_csv = DATA / "wine" / "wine.csv"
if not wine_csv.exists():  # idempotent: written once, read every run
    wine_csv.parent.mkdir(parents=True, exist_ok=True)
    load_wine(as_frame=True).frame.to_csv(wine_csv, index=False)
print(f"source: sklearn.datasets.load_wine -> {wine_csv.relative_to(ROOT).as_posix()}")
wine = pd.read_csv(wine_csv)
print(f"{wine_csv.relative_to(ROOT).as_posix()}: {wine.shape[0]} rows, {wine.shape[1] - 1} features + target")
print(f"class counts: {wine['target'].value_counts().sort_index().tolist()}")


# %%
# A Dataset needs two methods: __len__ and __getitem__(i) -> one example.
class CsvDataset(Dataset):
    """Rows of a CSV as (x float32 (d,), y int64 ()) pairs, standardized with given statistics."""

    def __init__(self, frame: pd.DataFrame, target: str, mean: np.ndarray, std: np.ndarray) -> None:
        features = frame.drop(columns=[target]).to_numpy(dtype=np.float32)  # (n, d)
        self.X = torch.from_numpy((features - mean) / std).float()  # (n, d)
        self.y = torch.tensor(frame[target].to_numpy(), dtype=torch.long)  # (n,) class indices

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[i], self.y[i]


wine_perm = rng.permutation(len(wine))
wine_tr, wine_va = wine.iloc[wine_perm[:128]], wine.iloc[wine_perm[128:]]
feat_tr = wine_tr.drop(columns=["target"]).to_numpy(dtype=np.float32)
mu, sd = feat_tr.mean(axis=0), feat_tr.std(axis=0)  # statistics from the training rows only (B1.4)
wine_train_ds = CsvDataset(wine_tr, "target", mu, sd)
wine_val_ds = CsvDataset(wine_va, "target", mu, sd)
x0, y0 = wine_train_ds[0]
print(f"train {len(wine_train_ds)} rows, val {len(wine_val_ds)} rows; ds[0] -> x {tuple(x0.shape)} {x0.dtype}, y {y0.item()} {y0.dtype}")

# %%
# Worked example by hand: shuffling, batching and the last partial batch, for n = 10 and B = 4.
section("worked example: batches by hand")
n_toy, b_toy = 10, 4
toy = torch.utils.data.TensorDataset(torch.arange(n_toy))  # example i is just the number i
toy_loader = DataLoader(toy, batch_size=b_toy, shuffle=True, generator=torch.Generator().manual_seed(SEED))
perm = [i for (batch,) in toy_loader for i in batch.tolist()]  # the shuffled order of epoch 1
print(f"epoch-1 order from DataLoader(shuffle=True), generator seed {SEED}: {perm}")
print(f"drop_last=False: {math.ceil(n_toy / b_toy)} batches {[perm[i:i + b_toy] for i in range(0, n_toy, b_toy)]}")
print(f"drop_last=True:  {n_toy // b_toy} batches {[perm[i:i + b_toy] for i in range(0, n_toy - n_toy % b_toy, b_toy)]}")
batch_means, batch_sizes = [0.5, 0.7, 1.0], [4, 4, 2]
mean_of_means = sum(batch_means) / len(batch_means)
per_example = sum(m * s for m, s in zip(batch_means, batch_sizes)) / sum(batch_sizes)
print(f"batch mean losses {batch_means}, sizes {batch_sizes}")
print(f"mean of batch means {mean_of_means:.4f}   true per-example mean {per_example:.4f}")


# %%
# From scratch: a minimal data loader. Shuffle with a seeded generator, slice into batches, collate.
section("from scratch: a minimal data loader")


def collate(examples: Sequence[tuple[torch.Tensor, ...]]) -> tuple[torch.Tensor, ...]:
    """Turn a list of B examples (x, y) into a batch (X (B, ...), y (B,)) by stacking each field."""
    return tuple(torch.stack(field) for field in zip(*examples))


class SimpleLoader:
    """Iterate over a Dataset in shuffled mini-batches, like torch.utils.data.DataLoader."""

    def __init__(self, ds: Dataset, batch_size: int, shuffle: bool, drop_last: bool, generator: torch.Generator) -> None:
        self.ds, self.batch_size, self.shuffle, self.drop_last, self.gen = ds, batch_size, shuffle, drop_last, generator

    def __len__(self) -> int:
        n = len(self.ds)
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, ...]]:
        n = len(self.ds)
        # Matching DataLoader exactly means consuming its generator the same way. Per epoch it draws
        # (1) one number to seed worker processes, (2) the permutation, and (3) when the sampler runs
        # out, a second permutation it throws away (RandomSampler's code path for num_samples > n).
        torch.empty((), dtype=torch.int64).random_(generator=self.gen)  # (1)
        order = torch.randperm(n, generator=self.gen).tolist() if self.shuffle else list(range(n))  # (2)
        if self.shuffle:
            torch.randperm(n, generator=self.gen)  # (3)
        for start in range(0, len(self) * self.batch_size, self.batch_size):  # a new order every epoch
            yield collate([self.ds[i] for i in order[start : start + self.batch_size]])


mine_loader = SimpleLoader(wine_train_ds, 32, shuffle=True, drop_last=False, generator=torch.Generator().manual_seed(SEED))
torch_loader = DataLoader(wine_train_ds, batch_size=32, shuffle=True, drop_last=False, generator=torch.Generator().manual_seed(SEED))
print(f"len: ours {len(mine_loader)}  DataLoader {len(torch_loader)}   (128 rows / 32)")
for epoch in range(2):
    sizes = []
    for (xa, ya), (xb, yb) in zip(mine_loader, torch_loader, strict=True):
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
        sizes.append(len(ya))
    print(f"epoch {epoch}: {len(sizes)} batches of sizes {sizes}, identical to DataLoader: OK")
mine_odd = SimpleLoader(wine_val_ds, 16, shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(SEED))
torch_odd = DataLoader(wine_val_ds, batch_size=16, shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(SEED))
for (xa, ya), (xb, yb) in zip(mine_odd, torch_odd, strict=True):
    assert torch.equal(xa, xb) and torch.equal(ya, yb)
print(f"val set, 50 rows, batch 16, drop_last=True: {len(mine_odd)} batches, 2 rows dropped; identical to DataLoader: OK")

# %%
# Data 2: Fashion-MNIST through torchvision. download=True is a no-op once the files are in data/.
section("data: Fashion-MNIST")
fm_root = DATA / "fashion_mnist"
to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])  # uint8 PIL -> float32 in [0, 1]
fm_train_full = torchvision.datasets.FashionMNIST(fm_root, train=True, download=True, transform=to_tensor)
fm_test_full = torchvision.datasets.FashionMNIST(fm_root, train=False, download=True, transform=to_tensor)
print(f"source: torchvision.datasets.FashionMNIST -> {fm_root.relative_to(ROOT).as_posix()}")
split_gen = torch.Generator().manual_seed(SEED)
idx = torch.randperm(len(fm_train_full), generator=split_gen)
train_ds = Subset(fm_train_full, idx[:N_TRAIN].tolist())
val_ds = Subset(fm_train_full, idx[N_TRAIN : N_TRAIN + N_VAL].tolist())
test_ds = Subset(fm_test_full, torch.randperm(len(fm_test_full), generator=split_gen)[:N_TEST].tolist())
img, label = train_ds[0]
print(f"full splits: train {len(fm_train_full)}, test {len(fm_test_full)}; used: train {len(train_ds)}, val {len(val_ds)}, test {len(test_ds)}")
print(f"one example: x {tuple(img.shape)} {img.dtype} in [{img.min().item():.1f}, {img.max().item():.1f}], y {label} ({fm_train_full.classes[label]})")
train_labels = fm_train_full.targets[idx[:N_TRAIN]]
print(f"train class counts: {torch.bincount(train_labels, minlength=10).tolist()}")

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                          generator=torch.Generator().manual_seed(SEED))
val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=NUM_WORKERS)
test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=NUM_WORKERS)
Xb, yb = next(iter(train_loader))
print(f"one batch: X {tuple(Xb.shape)} {Xb.dtype}, y {tuple(yb.shape)} {yb.dtype}; {len(train_loader)} batches per epoch")


# %%
# The two loops every later lab reuses. Nothing in them depends on the model, the data or the loss.
section("the training and evaluation loops")


def train_one_epoch(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, optimizer: torch.optim.Optimizer,
                    device: str) -> float:
    """Run one pass over loader, updating model; return the mean per-example training loss."""
    model.train()  # dropout and batch norm in training behaviour
    total, count = 0.0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(X), y)  # mean over the batch
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)  # .item(): a Python float, so no graph is kept
        count += len(y)
    return total / count


@torch.no_grad()  # no graph, no saved activations
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: str) -> tuple[float, float]:
    """Return (mean per-example loss, accuracy) of model on loader, in eval mode."""
    model.eval()  # dropout off, batch norm uses its running statistics
    total, correct, count = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        total += loss_fn(logits, y).item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        count += len(y)
    return total / count, correct / count


# The loops do not care what the model is. First: multinomial logistic regression on the wine CSV.
torch.manual_seed(SEED)
wine_model = nn.Linear(13, 3)
wine_opt = torch.optim.SGD(wine_model.parameters(), lr=0.1)
wine_tr_loader = DataLoader(wine_train_ds, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(SEED))
wine_va_loader = DataLoader(wine_val_ds, batch_size=64)
for epoch in range(20):
    wine_loss = train_one_epoch(wine_model, wine_tr_loader, nn.CrossEntropyLoss(), wine_opt, DEVICE)
va_loss, va_acc = evaluate(wine_model, wine_va_loader, nn.CrossEntropyLoss(), DEVICE)
print(f"wine, logistic regression, 20 epochs: train loss {wine_loss:.4f}  val loss {va_loss:.4f}  val accuracy {va_acc:.4f}")

# %%
# Then an MLP on Fashion-MNIST with the same two functions.
section("training an MLP on Fashion-MNIST")
torch.manual_seed(SEED)
model = nn.Sequential(
    nn.Flatten(),  # (B, 1, 28, 28) -> (B, 784)
    nn.Linear(28 * 28, HIDDEN),
    nn.ReLU(),
    nn.Dropout(p=0.2),  # taught in C3.5; here it shows what train and eval mode change
    nn.Linear(HIDDEN, 10),  # logits; CrossEntropyLoss applies log-softmax itself (C1.4)
).to(DEVICE)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=LR)
print(f"parameters: {sum(p.numel() for p in model.parameters())}")
history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}
for epoch in range(1, EPOCHS + 1):
    t_ep = time.perf_counter()
    tr_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, DEVICE)
    va_loss, va_acc = evaluate(model, val_loader, loss_fn, DEVICE)
    for key, val in zip(history, (tr_loss, va_loss, va_acc)):
        history[key].append(val)
    print(f"epoch {epoch}: train loss {tr_loss:.4f}  val loss {va_loss:.4f}  val accuracy {va_acc:.4f}")
    print(f"~ epoch {epoch} took {time.perf_counter() - t_ep:.1f} s")

# %%
# Train versus eval mode: dropout is random in train mode and switched off in eval mode.
section("train versus eval mode")
x_one = Xb[:1].to(DEVICE)
model.train()
with torch.no_grad():
    a1, a2 = model(x_one), model(x_one)
print(f"train mode: model.training = {model.training}, dropout child training = {model[3].training}")
print(f"  two forward passes, same input: max |difference| = {(a1 - a2).abs().max().item():.4f}")
model.eval()
with torch.no_grad():
    b1, b2 = model(x_one), model(x_one)
print(f"eval mode:  model.training = {model.training}, dropout child training = {model[3].training}")
print(f"  two forward passes, same input: max |difference| = {(b1 - b2).abs().max().item():.4f}")


@torch.no_grad()
def accuracy_in_train_mode(model: nn.Module, loader: DataLoader, device: str) -> float:
    """The bug: measure accuracy without calling model.eval()."""
    model.train()
    correct = sum((model(X.to(device)).argmax(1) == y.to(device)).sum().item() for X, y in loader)
    return correct / len(loader.dataset)


torch.manual_seed(SEED)
wrong = [accuracy_in_train_mode(model, val_loader, DEVICE) for _ in range(3)]
right = [evaluate(model, val_loader, loss_fn, DEVICE)[1] for _ in range(3)]
print(f"val accuracy, forgot model.eval(), 3 runs: {[round(a, 4) for a in wrong]}")
print(f"val accuracy, with model.eval(),   3 runs: {[round(a, 4) for a in right]}")
with torch.no_grad():
    out_ng = model(x_one)
out_g = model(x_one)
print(f"output under no_grad: requires_grad = {out_ng.requires_grad}; without: requires_grad = {out_g.requires_grad}, grad_fn = {type(out_g.grad_fn).__name__}")

# %%
# The test set, once, at the end (B1.1).
section("test set, once")
te_loss, te_acc = evaluate(model, test_loader, loss_fn, DEVICE)
print(f"test loss {te_loss:.4f}  test accuracy {te_acc:.4f}  ({len(test_ds)} images from the official test split)")

# %%
# Key plot: per-epoch training and validation loss, and validation accuracy.
section("key plot")
epochs = range(1, EPOCHS + 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=120)
axes[0].plot(epochs, history["train_loss"], "o-", label="train (running mean, train mode)")
axes[0].plot(epochs, history["val_loss"], "s--", label="validation (eval mode)")
axes[0].set(title="Both losses fall; train is measured on a moving, dropout-noisy model",
            xlabel="epoch", ylabel="cross-entropy (nats per example)")
axes[0].legend(loc="best")
axes[1].plot(epochs, history["val_acc"], "s--", color="tab:orange")
axes[1].set(title=f"Validation accuracy reaches {history['val_acc'][-1]:.1%} in {EPOCHS} epochs",
            xlabel="epoch", ylabel="validation accuracy (fraction)")
fig.tight_layout()
key_path = IMG / "c2_2_fashion_mnist_curves.png"
fig.savefig(key_path, dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Remove `optimizer.zero_grad()` from train_one_epoch and watch the loss (C2.1's key plot, on images).
# - Set NUM_WORKERS = 2. Under `uv run` on Windows the workers start fresh Python processes that
#   re-import this file, which is why scripts using workers need an `if __name__ == "__main__":` guard.
# - Replace `total += loss.item() * len(y)` with `total += loss * len(y)` and watch memory grow
#   (Task Manager): every batch's graph stays alive until the epoch ends.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
