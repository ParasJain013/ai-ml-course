# %% [markdown]
# # C3.4 Normalization: BatchNorm and LayerNorm — lab
# Lesson: lessons/C/c3_4_normalization.md
# Run: uv run python labs/C/c3_4_normalization.py   (CPU, defaults: ~60 s; uses the Fashion-MNIST files
#      in data/fashion_mnist/, downloading them if they are missing)
# GPU: no

# %%
from __future__ import annotations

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
from torch.utils.data import DataLoader, Subset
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
OUT = ROOT / "outputs" / "c3_4"  # scratch figures, gitignored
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
N_VAL = 10_000 if GPU_SCALE else 1_000
EPOCHS = 10 if GPU_SCALE else 3
DEPTH, WIDTH = 20, 256  # the deep MLP of C3.3
BATCH_SIZE = 64
LRS, MOMENTUM = (0.01, 0.1), 0.9
EPS, BN_MOMENTUM = 1e-5, 0.1  # PyTorch's defaults for BatchNorm1d and LayerNorm
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand: a batch of 4 examples with 3 features.
section("worked example: BatchNorm and LayerNorm by hand")
X_hand = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [3.0, 6.0, 1.0], [9.0, 6.0, 3.0]])  # (B, d) = (4, 3)
print(f"batch mean per feature {X_hand.mean(axis=0).tolist()}, biased variance {X_hand.var(axis=0).tolist()}")
print("BatchNorm output (gamma 1, beta 0, eps 1e-5):")
print(np.round((X_hand - X_hand.mean(axis=0)) / np.sqrt(X_hand.var(axis=0) + EPS), 4))
print("LayerNorm output (gamma 1, beta 0, eps 1e-5):")
print(np.round((X_hand - X_hand.mean(axis=1, keepdims=True)) / np.sqrt(X_hand.var(axis=1, keepdims=True) + EPS), 4))
unbiased = X_hand.var(axis=0, ddof=1)
print(f"running mean after one step: {np.round(0.9 * 0 + 0.1 * X_hand.mean(axis=0), 4).tolist()}")
print(f"running var after one step:  {np.round(0.9 * 1 + 0.1 * unbiased, 4).tolist()}  (unbiased batch var {np.round(unbiased, 4).tolist()})")
g_hand = np.array([1.0, 0.0, 0.0, 0.0])  # upstream gradient on feature 2's outputs
xh2 = (X_hand[:, 1] - 4) / 2  # feature 2: mean 4, sigma 2 (eps ignored), x_hat = (-1, -1, 1, 1)
dx2 = (g_hand - g_hand.mean() - xh2 * (g_hand * xh2).mean()) / 2
print(f"backward, feature 2, dL/dy = {g_hand.tolist()}: dL/dx = {dx2.tolist()} (sum {dx2.sum():.1f})")

# %%
# From scratch: BatchNorm forward (train and eval mode) and backward, and LayerNorm, in NumPy.
section("from scratch: BatchNorm and LayerNorm")


def batchnorm_forward(X: FloatArray, gamma: FloatArray, beta: FloatArray, running: dict[str, FloatArray],
                      training: bool) -> tuple[FloatArray, tuple[FloatArray, FloatArray, FloatArray]]:
    """BatchNorm over the batch axis. X (B, d), gamma/beta (d,) -> Y (B, d). Updates `running` in training."""
    if training:
        mu = X.mean(axis=0)  # (d,)
        var = X.var(axis=0)  # (d,) biased (divide by B): used to normalize
        B = X.shape[0]
        running["mean"] = (1 - BN_MOMENTUM) * running["mean"] + BN_MOMENTUM * mu
        running["var"] = (1 - BN_MOMENTUM) * running["var"] + BN_MOMENTUM * var * B / (B - 1)  # unbiased
    else:
        mu, var = running["mean"], running["var"]  # eval: fixed statistics, no dependence on the batch
    sigma = np.sqrt(var + EPS)  # (d,)
    X_hat = (X - mu) / sigma  # (B, d)
    return gamma * X_hat + beta, (X_hat, sigma, gamma)


def norm_backward(dY: FloatArray, cache: tuple[FloatArray, FloatArray, FloatArray],
                  axis: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Backward of y = gamma * x_hat + beta, x_hat normalized along `axis` (0: BatchNorm, 1: LayerNorm).
    Returns dX (B, d), dgamma (d,), dbeta (d,)."""
    X_hat, sigma, gamma = cache
    G = dY * gamma  # (B, d) gradient with respect to x_hat
    dX = (G - G.mean(axis=axis, keepdims=True) - X_hat * (G * X_hat).mean(axis=axis, keepdims=True)) / sigma
    return dX, (dY * X_hat).sum(axis=0), dY.sum(axis=0)


def layernorm_forward(X: FloatArray, gamma: FloatArray, beta: FloatArray
                      ) -> tuple[FloatArray, tuple[FloatArray, FloatArray, FloatArray]]:
    """LayerNorm over the feature axis of each example. X (B, d), gamma/beta (d,) -> Y (B, d)."""
    mu = X.mean(axis=1, keepdims=True)  # (B, 1)
    sigma = np.sqrt(X.var(axis=1, keepdims=True) + EPS)  # (B, 1)
    X_hat = (X - mu) / sigma
    return gamma * X_hat + beta, (X_hat, sigma, gamma)


# BatchNorm against nn.BatchNorm1d, float64: 3 training steps on different batches, then eval mode.
B_TEST, D_TEST = 32, 5
bn = nn.BatchNorm1d(D_TEST).double()
with torch.no_grad():
    bn.weight.copy_(torch.from_numpy(rng.normal(1.0, 0.2, D_TEST)))
    bn.bias.copy_(torch.from_numpy(rng.normal(0.0, 0.2, D_TEST)))
gamma, beta = bn.weight.detach().numpy().copy(), bn.bias.detach().numpy().copy()
running = {"mean": np.zeros(D_TEST), "var": np.ones(D_TEST)}
bn.train()
for step in range(3):
    X_np = rng.normal(loc=3.0, scale=2.0, size=(B_TEST, D_TEST))  # a batch far from mean 0, std 1
    dY_np = rng.normal(size=(B_TEST, D_TEST))  # an arbitrary upstream gradient
    Y_mine, cache = batchnorm_forward(X_np, gamma, beta, running, training=True)
    dX_mine, dg_mine, db_mine = norm_backward(dY_np, cache, axis=0)
    X_t = torch.tensor(X_np, requires_grad=True)
    bn.zero_grad()
    Y_t = bn(X_t)
    Y_t.backward(torch.from_numpy(dY_np))
    for a, b in [(Y_mine, Y_t), (dX_mine, X_t.grad), (dg_mine, bn.weight.grad), (db_mine, bn.bias.grad),
                 (running["mean"], bn.running_mean), (running["var"], bn.running_var)]:
        np.testing.assert_allclose(a, b.detach().numpy(), rtol=1e-10, atol=1e-12)
print(f"BatchNorm1d, train mode, 3 steps: output, dX, dgamma, dbeta, running mean and var match: OK")
print(f"  running mean after 3 steps {np.round(running['mean'], 4).tolist()}")
print(f"  running var after 3 steps  {np.round(running['var'], 4).tolist()}")
bn.eval()
X_np = rng.normal(loc=3.0, scale=2.0, size=(4, D_TEST))
Y_mine, _ = batchnorm_forward(X_np, gamma, beta, running, training=False)
np.testing.assert_allclose(Y_mine, bn(torch.from_numpy(X_np)).detach().numpy(), rtol=1e-10, atol=1e-12)
print("BatchNorm1d, eval mode: output uses the running statistics and matches: OK")
single = batchnorm_forward(X_np[:1], gamma, beta, running, training=False)[0]
print(f"  eval mode, example 0 alone or in the batch of 4: identical = {np.allclose(single, Y_mine[:1])}")

# LayerNorm against nn.LayerNorm, float64.
ln = nn.LayerNorm(D_TEST).double()
with torch.no_grad():
    ln.weight.copy_(torch.from_numpy(rng.normal(1.0, 0.2, D_TEST)))
    ln.bias.copy_(torch.from_numpy(rng.normal(0.0, 0.2, D_TEST)))
X_np = rng.normal(loc=3.0, scale=2.0, size=(8, D_TEST))
dY_np = rng.normal(size=(8, D_TEST))
Y_mine, cache = layernorm_forward(X_np, ln.weight.detach().numpy(), ln.bias.detach().numpy())
dX_mine, dg_mine, db_mine = norm_backward(dY_np, cache, axis=1)
X_t = torch.tensor(X_np, requires_grad=True)
ln(X_t).backward(torch.from_numpy(dY_np))
for a, b in [(Y_mine, ln(X_t)), (dX_mine, X_t.grad), (dg_mine, ln.weight.grad), (db_mine, ln.bias.grad)]:
    np.testing.assert_allclose(a, b.detach().numpy(), rtol=1e-10, atol=1e-12)
print("LayerNorm: output, dX, dgamma, dbeta match nn.LayerNorm: OK")
print(f"  each row of x_hat: mean {np.abs(cache[0].mean(axis=1)).max():.1e}, std {cache[0].std(axis=1).mean():.4f}")

# %%
# Data: Fashion-MNIST, the C2.2 subsets, standardized inside the model.
section("data: Fashion-MNIST")
fm_root = DATA / "fashion_mnist"
to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
fm_train_full = torchvision.datasets.FashionMNIST(fm_root, train=True, download=True, transform=to_tensor)
idx = torch.randperm(len(fm_train_full), generator=torch.Generator().manual_seed(SEED))
train_ds = Subset(fm_train_full, idx[:N_TRAIN].tolist())
val_ds = Subset(fm_train_full, idx[N_TRAIN : N_TRAIN + N_VAL].tolist())
pixels = fm_train_full.data[idx[:N_TRAIN]].float() / 255
PIX_MEAN, PIX_STD = pixels.mean().item(), pixels.std().item()
val_loader = DataLoader(val_ds, batch_size=256)
print(f"train {len(train_ds)}, val {len(val_ds)}; pixel mean {PIX_MEAN:.4f}, std {PIX_STD:.4f}")


class Standardize(nn.Module):
    """Fixed preprocessing: flatten and standardize with the training-set pixel statistics."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.flatten(1) - PIX_MEAN) / PIX_STD


def make_deep_mlp(norm: bool, he: bool) -> nn.Sequential:
    """784 -> 256 x DEPTH -> 10 ReLU MLP. norm: Linear(bias=False) -> BatchNorm1d -> ReLU in each block."""
    torch.manual_seed(SEED)
    layers: list[nn.Module] = [Standardize()]
    sizes = [784] + [WIDTH] * DEPTH
    for a, b in zip(sizes[:-1], sizes[1:], strict=True):
        layers += [nn.Linear(a, b, bias=not norm), *([nn.BatchNorm1d(b)] if norm else []), nn.ReLU()]
    layers.append(nn.Linear(WIDTH, 10))
    model = nn.Sequential(*layers).to(DEVICE)
    if he:
        for m in model:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    return model


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> float:
    """Accuracy in eval mode (C2.2's loop, accuracy only)."""
    model.eval()
    correct = sum((model(X.to(DEVICE)).argmax(1) == y.to(DEVICE)).sum().item() for X, y in loader)
    return correct / len(loader.dataset)


# %%
# The deep MLP from C3.3, with and without BatchNorm, from the PyTorch default and from He initialization.
section("deep MLP with and without BatchNorm")


@torch.no_grad()
def act_stds(model: nn.Sequential, X: torch.Tensor) -> list[float]:
    """Std of each ReLU's output on X, in train mode (batch statistics), without updating anything that matters."""
    acts: list[torch.Tensor] = []
    hooks = [m.register_forward_hook(lambda mod, i, out: acts.append(out)) for m in model if isinstance(m, nn.ReLU)]
    model(X)
    for h in hooks:
        h.remove()
    return [a.std().item() for a in acts]


X_probe = torch.stack([train_ds[i][0] for i in range(512)]).to(DEVICE)  # (512, 1, 28, 28)
curves: dict[str, list[float]] = {}
init_stds: dict[str, list[float]] = {}
CONFIGS = [(norm, he, lr) for lr in LRS for norm in (False, True) for he in (False, True)]


def config_name(norm: bool, he: bool, lr: float) -> str:
    return f"{'BatchNorm' if norm else 'no norm'}, {'He' if he else 'default'} init, lr {lr}"


for norm, he, lr in CONFIGS:
    name = config_name(norm, he, lr)
    model = make_deep_mlp(norm, he)
    init_stds[name] = act_stds(make_deep_mlp(norm, he).train(), X_probe)  # a throwaway copy: same weights
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM)
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(SEED))
    losses, t_run = [], time.perf_counter()
    for _ in range(EPOCHS):
        model.train()
        for X, y in loader:
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(X.to(DEVICE)), y.to(DEVICE))
            loss.backward()
            opt.step()
            losses.append(loss.item())
    curves[name] = losses
    print(f"{name:<35} layer-20 act std at init {init_stds[name][-1]:.3g}  "
          f"train loss (last 50 steps) {np.mean(losses[-50:]):.4f}  val acc {evaluate(model, val_loader):.4f}")
    print(f"~ {name}: {time.perf_counter() - t_run:.1f} s")
    if (norm, he, lr) == (True, True, LRS[0]):
        bn_model = model  # kept for the eval-mode experiment below

# %%
# The classic bug: forget model.eval() before predicting.
section("the bug: predicting in train mode")
X_val = torch.stack([val_ds[i][0] for i in range(256)]).to(DEVICE)
y_val = torch.tensor([val_ds[i][1] for i in range(256)], device=DEVICE)
saved_state = {k: v.clone() for k, v in bn_model.state_dict().items()}  # to undo the damage afterwards


@torch.no_grad()
def eval_accuracy(model: nn.Module) -> float:
    """Accuracy on the 256 images in eval mode (running statistics)."""
    model.eval()
    return (model(X_val).argmax(1) == y_val).float().mean().item()


bn_model.eval()
with torch.no_grad():
    one_by_one = torch.cat([bn_model(X_val[i : i + 1]).argmax(1) for i in range(256)])
    same = torch.equal(one_by_one, bn_model(X_val).argmax(1))
print(f"eval mode: accuracy on 256 val images {eval_accuracy(bn_model):.4f}; one example at a time gives "
      f"identical predictions: {same}")
bn_model.train()  # the bug
try:
    with torch.no_grad():
        bn_model(X_val[:1])
except ValueError as err:
    print(f"train mode, one example -> ValueError: {err}")
first_bn = next(m for m in bn_model if isinstance(m, nn.BatchNorm1d))
before = first_bn.running_mean.clone()
for size in (2, 8, 256):
    with torch.no_grad():
        preds = torch.cat([bn_model(X_val[i : i + size]).argmax(1) for i in range(0, 256, size)])
    print(f"train mode, batches of {size:>3}: accuracy {(preds == y_val).float().mean().item():.4f}")
print(f"those 'predictions' moved the first BatchNorm's running_mean by up to "
      f"{(first_bn.running_mean - before).abs().max().item():.4f} (under no_grad!)")
print(f"eval mode afterwards: accuracy {eval_accuracy(bn_model):.4f}  (the stored statistics are damaged)")
bn_model.load_state_dict(saved_state)
print(f"after restoring the saved state_dict: accuracy {eval_accuracy(bn_model):.4f}")

# %%
# Key plot: activation scale at initialization, and training loss, with and without BatchNorm.
section("key plot")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=120)
for norm, he, st in [(False, False, "o--"), (False, True, "s--"), (True, False, "o-"), (True, True, "s-")]:
    name = config_name(norm, he, LRS[0])
    axes[0].plot(range(1, DEPTH + 1), init_stds[name], st, ms=4, label=name.rsplit(",", 1)[0])
shown = [(False, False, LRS[0], "--"), (False, True, LRS[0], "-."), (False, True, LRS[1], ":"),
         (True, False, LRS[0], "-"), (True, True, LRS[1], "-")]
for norm, he, lr, st in shown:
    name = config_name(norm, he, lr)
    capped = np.minimum(np.nan_to_num(curves[name], nan=3.0, posinf=3.0), 3.0)  # diverged (nan) drawn at the top
    smooth = np.convolve(capped, np.ones(20) / 20, mode="valid")  # 20-step moving average
    axes[1].plot(np.arange(len(smooth)) + 20, smooth, st, lw=1.5, label=name)
axes[0].set(title="At step 0, BatchNorm sets the scale whatever the init", xlabel="hidden layer",
            ylabel="std of ReLU outputs (log scale)", yscale="log")
axes[0].legend(loc="best", fontsize=8)
axes[1].set(title="Without norm: default init stalls, He at lr 0.1 diverges",
            xlabel="step", ylabel="training loss, 20-step average (nats; nan drawn as 3)", ylim=(0, 3.1))
axes[1].legend(loc="lower left", fontsize=8)
fig.tight_layout()
key_path = IMG / "c3_4_batchnorm_deep_mlp.png"
fig.savefig(key_path, dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Replace nn.BatchNorm1d with nn.LayerNorm in make_deep_mlp: it also trains, and its predictions
#   do not depend on the other examples in the batch even in train mode.
# - Train the BatchNorm model with BATCH_SIZE = 4: the batch statistics get noisy and training suffers.
# - Put BatchNorm after the ReLU instead of before it; both orders are used in practice.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
