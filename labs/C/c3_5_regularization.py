# %% [markdown]
# # C3.5 Regularization: dropout, weight decay, early stopping — lab
# Lesson: lessons/C/c3_5_regularization.md
# Run: uv run python labs/C/c3_5_regularization.py   (CPU, defaults: ~60 s; uses the Fashion-MNIST files
#      in data/fashion_mnist/, downloading them if they are missing)
# GPU: no

# %%
from __future__ import annotations

import os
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
import numpy.typing as npt
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import v2

FloatArray = npt.NDArray[np.float64]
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
OUT = ROOT / "outputs" / "c3_5"  # scratch figures and checkpoints, gitignored
IMG = ROOT / "lessons" / "C" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min. The point of this lab is a *small* training set, so GPU_SCALE only lengthens training
# and enlarges the validation and test sets; N_TRAIN stays at 1,000 on purpose.
GPU_SCALE = False
N_TRAIN = 1_000  # deliberately small: the model must be able to memorize it
N_VAL = 5_000 if GPU_SCALE else 1_000
N_TEST = 10_000 if GPU_SCALE else 2_000
EPOCHS = 100 if GPU_SCALE else 60
HIDDEN = 512
BATCH_SIZE = 64
LR = 1e-3
P_DROP = 0.5
WD_GRID = (0.3, 1.0, 3.0, 10.0, 30.0)  # AdamW weight_decay values tried on the validation set
PATIENCE = 5
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand: inverted dropout on 4 activations, one weight-decay step, early stopping.
section("worked example: by hand")
x_hand = np.array([2.0, 4.0, 6.0, 8.0])
keep = np.array([1.0, 0.0, 1.0, 1.0])  # one draw of the mask: unit 2 dropped
p_hand = 0.5
print(f"x {x_hand.tolist()}, mask {keep.astype(int).tolist()}, p {p_hand}: output {(x_hand * keep / (1 - p_hand)).tolist()}")
print(f"expected output (1 - p) * x / (1 - p) = {x_hand.tolist()}; variance x^2 p / (1 - p) = {(x_hand**2 * p_hand / (1 - p_hand)).tolist()}")
theta, g, eta, lam = 1.0, 0.2, 0.1, 0.01
print(f"SGD step, L2 in the gradient: {theta - eta * (g + lam * theta):.4f};  decay then step: {(1 - eta * lam) * theta - eta * g:.4f}")
val_seq = [0.90, 0.70, 0.60, 0.62, 0.58, 0.61, 0.63, 0.65]
best, best_ep, wait = np.inf, 0, 0
for ep, v in enumerate(val_seq, start=1):
    if v < best:
        best, best_ep, wait = v, ep, 0
    else:
        wait += 1
    if wait == 2:
        break
print(f"val losses {val_seq}, patience 2: stop after epoch {ep}, restore epoch {best_ep} (val loss {best})")

# %%
# From scratch: inverted dropout in NumPy. Zero each unit with probability p, scale survivors by 1/(1-p).
section("from scratch: inverted dropout")


def dropout(X: FloatArray, p: float, rng: np.random.Generator, training: bool) -> FloatArray:
    """Inverted dropout. X any shape -> same shape. Identity in eval mode or when p == 0."""
    if not training or p == 0.0:
        return X
    mask = rng.random(X.shape) >= p  # True with probability 1 - p: the units that survive
    return X * mask / (1 - p)


N_DRAWS = 200_000
X_rep = np.tile(x_hand, (N_DRAWS, 1))  # (N_DRAWS, 4): the same activations, many independent masks
out = dropout(X_rep, P_DROP, rng, training=True)
print(f"{N_DRAWS} masks: mean output {np.round(out.mean(axis=0), 3).tolist()} (input {x_hand.tolist()})")
print(f"  variance {np.round(out.var(axis=0), 2).tolist()} (predicted {(x_hand**2 * P_DROP / (1 - P_DROP)).tolist()}); "
      f"fraction zeroed {np.mean(out == 0):.4f}")
# the mean of 200,000 draws has standard error sqrt(var / N) <= 8 / 447 = 0.018; 0.1 is a safe tolerance
np.testing.assert_allclose(out.mean(axis=0), x_hand, atol=0.1)
print("expected activation unchanged: OK")
assert np.array_equal(dropout(X_rep, P_DROP, rng, training=False), X_rep)
print("eval mode is the identity: OK")

drop = nn.Dropout(P_DROP)
X_t = torch.from_numpy(X_rep)
drop.train()
out_t = drop(X_t).numpy()
survivors = out_t != 0
np.testing.assert_allclose(out_t[survivors], (X_rep / (1 - P_DROP))[survivors])  # same scaling, exactly
print(f"nn.Dropout(p={P_DROP}), train mode: fraction zeroed {1 - survivors.mean():.4f}, survivors = x / (1 - p): OK; "
      f"mean output {np.round(out_t.mean(axis=0), 3).tolist()}")
drop.eval()
assert torch.equal(drop(X_t), X_t)
print("nn.Dropout, eval mode: identity: OK")

# %%
# Data: only 1,000 training images, so a 784-512-512-10 MLP (670k parameters) can memorize them.
section("data: 1,000 Fashion-MNIST training images")
fm_root = DATA / "fashion_mnist"
to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
fm_train_full = torchvision.datasets.FashionMNIST(fm_root, train=True, download=True, transform=to_tensor)
fm_test_full = torchvision.datasets.FashionMNIST(fm_root, train=False, download=True, transform=to_tensor)
idx = torch.randperm(len(fm_train_full), generator=torch.Generator().manual_seed(SEED))
test_idx = torch.randperm(len(fm_test_full), generator=torch.Generator().manual_seed(SEED))[:N_TEST]


def tensors(ds: torchvision.datasets.FashionMNIST, ids: torch.Tensor) -> TensorDataset:
    """Materialize a subset as (X (n, 1, 28, 28) float32 in [0, 1], y (n,) int64)."""
    X = ds.data[ids].unsqueeze(1).float() / 255
    return TensorDataset(X, ds.targets[ids])


train_ds = tensors(fm_train_full, idx[:N_TRAIN])  # the first 1,000 of C2.2's training subset
val_ds = tensors(fm_train_full, idx[6_000 : 6_000 + N_VAL])  # C2.2's validation images
test_ds = tensors(fm_test_full, test_idx)
train_eval_loader = DataLoader(train_ds, batch_size=500)  # for measuring training loss in eval mode
val_loader, test_loader = DataLoader(val_ds, batch_size=500), DataLoader(test_ds, batch_size=500)
print(f"train {len(train_ds)}, val {len(val_ds)}, test {len(test_ds)}; "
      f"train class counts {torch.bincount(train_ds.tensors[1], minlength=10).tolist()}")


# %%
# Training with any combination of dropout, weight decay and early stopping. The loops are C2.2's.
def train_one_epoch(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, optimizer: torch.optim.Optimizer,
                    device: str) -> float:
    """C2.2's loop (copied from labs/C/c2_2_dataset_dataloader_training_loop.py)."""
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
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: str) -> tuple[float, float]:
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


def save_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int) -> None:
    """C2.3's atomic save (copied from labs/C/c2_3_saving_reproducibility_devices.py), without the RNG
    states: this checkpoint is only ever restored to *use* the best model, never to resume training."""
    tmp = path.with_suffix(".tmp")
    torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer) -> int:
    """C2.3's load: restore model and optimizer, return the epoch."""
    state = torch.load(path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return state["epoch"]


def make_mlp(p: float) -> nn.Module:
    """784-512-512-10 MLP with dropout p after each hidden ReLU; seeded so every run starts identically."""
    torch.manual_seed(SEED)
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, HIDDEN), nn.ReLU(), nn.Dropout(p),
        nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Dropout(p),
        nn.Linear(HIDDEN, 10),
    ).to(DEVICE)


History = dict[str, list[float]]


def fit(p: float, wd: float, patience: int | None, name: str) -> tuple[nn.Module, History, int]:
    """Train with dropout p and AdamW weight decay wd; with patience, stop early and restore the best epoch.
    Returns (model, per-epoch history, the epoch whose weights the returned model has)."""
    model, loss_fn = make_mlp(p), nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=wd)
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    hist: History = {"train": [], "val": [], "val_acc": []}
    best_val, best_epoch, wait = float("inf"), 0, 0
    ckpt = OUT / f"best_{name}.pt"
    for epoch in range(1, EPOCHS + 1):
        train_one_epoch(model, loader, loss_fn, opt, DEVICE)
        tr_loss, _ = evaluate(model, train_eval_loader, loss_fn, DEVICE)  # eval mode: dropout off, comparable to val
        va_loss, va_acc = evaluate(model, val_loader, loss_fn, DEVICE)
        for key, v in zip(hist, (tr_loss, va_loss, va_acc), strict=True):
            hist[key].append(v)
        if va_loss < best_val:
            best_val, best_epoch, wait = va_loss, epoch, 0
            if patience is not None:
                save_checkpoint(ckpt, model, opt, epoch)
        else:
            wait += 1
        if patience is not None and wait >= patience:
            break
    if patience is None:
        return model, hist, len(hist["val"])
    restored = load_checkpoint(ckpt, model, opt)
    return model, hist, restored


# %%
# The unregularized baseline, then each regularizer on its own. Weight decay's strength is chosen on the
# validation set from WD_GRID (a hyperparameter search, B4.3); the test set is not touched until the end.
section("overfitting and three regularizers")
runs: dict[str, tuple[nn.Module, History, int]] = {}
runs["baseline"] = fit(0.0, 0.0, None, "baseline")
runs[f"dropout {P_DROP}"] = fit(P_DROP, 0.0, None, "dropout")
wd_results = {}
for wd in WD_GRID:
    wd_results[wd] = fit(0.0, wd, None, f"wd{wd}")
    print(f"~ weight decay {wd}: final val loss {wd_results[wd][1]['val'][-1]:.4f}")
best_wd = min(WD_GRID, key=lambda w: wd_results[w][1]["val"][-1])
print(f"weight decay grid {list(WD_GRID)}: final val losses "
      f"{[round(wd_results[w][1]['val'][-1], 4) for w in WD_GRID]} -> chosen {best_wd}")
runs[f"weight decay {best_wd}"] = wd_results[best_wd]
runs[f"early stopping, patience {PATIENCE}"] = fit(0.0, 0.0, PATIENCE, "early")
runs["all three"] = fit(P_DROP, best_wd, PATIENCE, "all")

for name, (model, hist, used) in runs.items():
    gap = hist["val"][used - 1] - hist["train"][used - 1]
    print(f"{name:<26} epochs run {len(hist['val']):>2}, weights from epoch {used:>2}: "
          f"train loss {hist['train'][used - 1]:.4f}  val loss {hist['val'][used - 1]:.4f}  "
          f"gap {gap:.4f}  val acc {hist['val_acc'][used - 1]:.4f}")
base_hist = runs["baseline"][1]
b = int(np.argmin(base_hist["val"]))
print(f"baseline: lowest val loss {base_hist['val'][b]:.4f} at epoch {b + 1} (val acc {base_hist['val_acc'][b]:.4f}); "
      f"at epoch {EPOCHS}: val loss {base_hist['val'][-1]:.4f}, val acc {base_hist['val_acc'][-1]:.4f}")

# %%
# The test set, once, for the models as used.
section("test set, once")
loss_fn = nn.CrossEntropyLoss()
for name, (model, _, used) in runs.items():
    te_loss, te_acc = evaluate(model, test_loader, loss_fn, DEVICE)
    print(f"{name:<26} test loss {te_loss:.4f}  test acc {te_acc:.4f}")

# %%
# Key plot: train and validation loss for the baseline and for each regularizer alone.
section("key plot")
panels = ["baseline", f"dropout {P_DROP}", f"weight decay {best_wd}", f"early stopping, patience {PATIENCE}"]
fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), dpi=110, sharey=True)
for ax, name in zip(axes, panels, strict=True):
    _, hist, used = runs[name]
    ep = np.arange(1, len(hist["val"]) + 1)
    ax.plot(ep, hist["train"], "-", label="train (eval mode)")
    ax.plot(ep, hist["val"], "--", label="validation")
    ax.axvline(used, color="0.5", ls=":", label=f"weights used: epoch {used}")
    ax.set(title=f"{name}: val {hist['val'][used - 1]:.2f}, gap {hist['val'][used - 1] - hist['train'][used - 1]:.2f}",
           xlabel="epoch", xlim=(0, EPOCHS + 1))
    ax.legend(loc="center right", fontsize=8)
axes[0].set(ylabel="cross-entropy (nats per example)")
fig.suptitle("1,000 training images: the baseline memorizes them; each regularizer narrows the train-validation gap")
fig.tight_layout()
key_path = IMG / "c3_5_regularization_curves.png"
fig.savefig(key_path, dpi=110, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Set N_TRAIN = 6_000: the baseline overfits much less, and every regularizer matters less.
# - Use nn.CrossEntropyLoss(label_smoothing=0.1) in fit(): the validation loss stops exploding even
#   without dropout, because the model is never pushed to put probability 1 on a class.
# - Put dropout on the *input* pixels (p = 0.2) as well as on the hidden layers.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
