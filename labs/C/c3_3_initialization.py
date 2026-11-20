# %% [markdown]
# # C3.3 Initialization: Xavier and He, vanishing and exploding gradients — lab
# Lesson: lessons/C/c3_3_initialization.md
# Run: uv run python labs/C/c3_3_initialization.py   (CPU, defaults: ~60 s; uses the Fashion-MNIST files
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
OUT = ROOT / "outputs" / "c3_3"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "C" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min.
GPU_SCALE = False
N_TRAIN = 50_000 if GPU_SCALE else 6_000  # Fashion-MNIST training images for the short training runs
N_VAL = 10_000 if GPU_SCALE else 1_000
EPOCHS = 5 if GPU_SCALE else 2
DEPTH = 20  # hidden layers
WIDTH = 256  # units per hidden layer
PROBE_BATCH = 512  # images used to measure activations and gradients
BATCH_SIZE = 64
LR, MOMENTUM = 0.01, 0.9
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand: one unit with d_in = 4 inputs, z = w . x. Inputs and weights independent,
# mean 0; Var[x_j] = 1, Var[w_j] = s^2. Then Var[z] = 4 s^2. Checked here by simulation.
section("worked example: variance through one layer")
D_IN, N_SIM = 4, 200_000
x_sim = rng.normal(size=(N_SIM, D_IN))  # (N_SIM, 4), variance 1
for name, var_w in [("N(0, 1)", 1.0), ("Xavier, d_out = 4", 2 / (D_IN + 4)), ("He", 2 / D_IN)]:
    w_sim = rng.normal(scale=math.sqrt(var_w), size=(N_SIM, D_IN))  # a fresh weight vector per draw
    z = (w_sim * x_sim).sum(axis=1)  # (N_SIM,)
    relu_sq = np.mean(np.maximum(z, 0.0) ** 2)
    print(f"{name:<18} Var[w] {var_w:.4f}  predicted Var[z] {D_IN * var_w:.4f}  simulated {z.var():.4f}  "
          f"E[relu(z)^2] {relu_sq:.4f} (predicted {D_IN * var_w / 2:.4f})")
x_one = np.array([1.0, -2.0, 0.5, 1.5])
w_one = np.array([0.5, 0.25, -1.0, 0.5])
print(f"one concrete unit: x {x_one.tolist()}, w {w_one.tolist()} -> z = {x_one @ w_one:.4f}")

# %%
# From scratch: Xavier and He initializers in NumPy (normal and uniform), compared with nn.init.
# PyTorch stores Linear weights as (out, in), so fan_in = shape[1], fan_out = shape[0].
section("from scratch: Xavier and He versus nn.init")


def xavier_normal(fan_in: int, fan_out: int, rng: np.random.Generator) -> FloatArray:
    """Glorot normal: Var[w] = 2 / (fan_in + fan_out). Returns (fan_out, fan_in) like nn.Linear.weight."""
    return rng.normal(scale=math.sqrt(2 / (fan_in + fan_out)), size=(fan_out, fan_in))


def xavier_uniform(fan_in: int, fan_out: int, rng: np.random.Generator) -> FloatArray:
    """Glorot uniform: U(-a, a) with a = sqrt(6 / (fan_in + fan_out)), so Var[w] = a^2 / 3 = 2 / (fan_in + fan_out)."""
    a = math.sqrt(6 / (fan_in + fan_out))
    return rng.uniform(-a, a, size=(fan_out, fan_in))


def he_normal(fan_in: int, fan_out: int, rng: np.random.Generator) -> FloatArray:
    """He (Kaiming) normal for ReLU: Var[w] = 2 / fan_in. Returns (fan_out, fan_in)."""
    return rng.normal(scale=math.sqrt(2 / fan_in), size=(fan_out, fan_in))


def he_uniform(fan_in: int, fan_out: int, rng: np.random.Generator) -> FloatArray:
    """He uniform: U(-a, a) with a = sqrt(6 / fan_in), so Var[w] = 2 / fan_in."""
    a = math.sqrt(6 / fan_in)
    return rng.uniform(-a, a, size=(fan_out, fan_in))


fan_in, fan_out = 784, 256
ref = torch.empty(fan_out, fan_in)
pairs = {
    "xavier_normal": (xavier_normal, lambda t: nn.init.xavier_normal_(t), 2 / (fan_in + fan_out)),
    "xavier_uniform": (xavier_uniform, lambda t: nn.init.xavier_uniform_(t), 2 / (fan_in + fan_out)),
    "he_normal": (he_normal, lambda t: nn.init.kaiming_normal_(t, nonlinearity="relu"), 2 / fan_in),
    "he_uniform": (he_uniform, lambda t: nn.init.kaiming_uniform_(t, nonlinearity="relu"), 2 / fan_in),
}
torch.manual_seed(SEED)
print(f"weight shape ({fan_out}, {fan_in}): fan_in {fan_in}, fan_out {fan_out}")
for name, (mine_fn, torch_fn, var_theory) in pairs.items():
    mine = mine_fn(fan_in, fan_out, rng)
    theirs = torch_fn(ref).numpy()
    sd_theory = math.sqrt(var_theory)
    # 200,704 draws: the sample std has a relative standard error of about 0.16%, so 1% is a safe check
    assert abs(mine.std() / sd_theory - 1) < 0.01 and abs(theirs.std() / sd_theory - 1) < 0.01
    print(f"{name:<15} theory std {sd_theory:.5f}  mine {mine.std():.5f}  nn.init {theirs.std():.5f}  "
          f"max |w| mine {np.abs(mine).max():.4f} nn.init {np.abs(theirs).max():.4f}")
torch.manual_seed(SEED)
default_w = nn.Linear(fan_in, fan_out).weight.detach().numpy()
print(f"nn.Linear default    theory std {1 / math.sqrt(3 * fan_in):.5f}  measured {default_w.std():.5f}  "
      f"(U(-1/sqrt(fan_in), 1/sqrt(fan_in)): Var = 1 / (3 fan_in))")
print("all within 1% of the theoretical std: OK")

# %%
# Data: a probe batch of Fashion-MNIST images, standardized with training-set statistics.
section("data: Fashion-MNIST")
fm_root = DATA / "fashion_mnist"
to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
fm_train_full = torchvision.datasets.FashionMNIST(fm_root, train=True, download=True, transform=to_tensor)
idx = torch.randperm(len(fm_train_full), generator=torch.Generator().manual_seed(SEED))
train_idx, val_idx = idx[:N_TRAIN], idx[N_TRAIN : N_TRAIN + N_VAL]
pixels = fm_train_full.data[train_idx].float() / 255  # (n, 28, 28)
PIX_MEAN, PIX_STD = pixels.mean().item(), pixels.std().item()  # one mean and std for all pixels
X_probe = ((pixels[:PROBE_BATCH].reshape(PROBE_BATCH, -1) - PIX_MEAN) / PIX_STD).to(DEVICE)  # (512, 784)
y_probe = fm_train_full.targets[train_idx[:PROBE_BATCH]].to(DEVICE)
print(f"pixel mean {PIX_MEAN:.4f}, std {PIX_STD:.4f} (training images); probe batch X {tuple(X_probe.shape)}, "
      f"std after standardizing {X_probe.std().item():.4f}")


# %%
# The deep MLP: DEPTH hidden layers of WIDTH units, then a 10-way head. Activations and per-layer
# gradient norms are recorded for one forward and backward pass on the probe batch.
section("activations and gradients through 20 layers")


def make_deep_mlp(act: type[nn.Module], init: Callable[[torch.Tensor], None] | None) -> nn.Sequential:
    """784 -> WIDTH x DEPTH -> 10 with activation `act`; init(weight) for every Linear (None = PyTorch default)."""
    torch.manual_seed(SEED)
    layers: list[nn.Module] = [nn.Flatten()]
    sizes = [784] + [WIDTH] * DEPTH
    for a, b in zip(sizes[:-1], sizes[1:], strict=True):
        layers += [nn.Linear(a, b), act()]
    layers.append(nn.Linear(WIDTH, 10))
    model = nn.Sequential(*layers).to(DEVICE)
    if init is not None:
        for m in model:
            if isinstance(m, nn.Linear):
                init(m.weight)
                nn.init.zeros_(m.bias)
    return model


INITS: dict[str, Callable[[torch.Tensor], None] | None] = {
    "N(0, 1)": lambda w: nn.init.normal_(w, 0.0, 1.0),
    "N(0, 0.01^2)": lambda w: nn.init.normal_(w, 0.0, 0.01),
    "Xavier": lambda w: nn.init.xavier_normal_(w),
    "He": lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu"),
}


def probe(model: nn.Sequential) -> tuple[list[float], list[float]]:
    """Per hidden layer: std of its activations (forward) and norm of its weight gradient (backward)."""
    acts: list[torch.Tensor] = []
    hooks = [m.register_forward_hook(lambda mod, inp, out: acts.append(out.detach()))
             for m in model if isinstance(m, (nn.Tanh, nn.ReLU))]
    model.zero_grad()
    loss = nn.functional.cross_entropy(model(X_probe), y_probe)
    loss.backward()
    for h in hooks:
        h.remove()
    linears = [m for m in model if isinstance(m, nn.Linear)][:DEPTH]  # the hidden layers, not the head
    return [a.std().item() for a in acts], [m.weight.grad.norm().item() for m in linears]


stats: dict[tuple[str, str], tuple[list[float], list[float]]] = {}
for act_name, act in [("tanh", nn.Tanh), ("relu", nn.ReLU)]:
    for init_name, init in INITS.items():
        stats[(act_name, init_name)] = probe(make_deep_mlp(act, init))
    stats[(act_name, "PyTorch default")] = probe(make_deep_mlp(act, None))
for (act_name, init_name), (sds, gns) in stats.items():
    print(f"{act_name:<4} {init_name:<15} act std: layer 1 {sds[0]:.3g}, 10 {sds[9]:.3g}, 20 {sds[19]:.3g}   "
          f"grad norm: layer 1 {gns[0]:.3g}, 10 {gns[9]:.3g}, 20 {gns[19]:.3g}")

# %%
# Does it train? Two epochs of SGD with momentum from each initialization.
section("two epochs of training from each initialization")


class Standardize(nn.Module):
    """Fixed preprocessing layer: (x - mean) / std with the training-set pixel statistics."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - PIX_MEAN) / PIX_STD


train_loader = DataLoader(Subset(fm_train_full, train_idx.tolist()), batch_size=BATCH_SIZE, shuffle=True,
                          generator=torch.Generator().manual_seed(SEED))
val_loader = DataLoader(Subset(fm_train_full, val_idx.tolist()), batch_size=256)


def short_run(model: nn.Sequential) -> tuple[float, float]:
    """Train EPOCHS epochs; return (last epoch's mean training loss, validation accuracy)."""
    model = nn.Sequential(Standardize(), model)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(EPOCHS):
        model.train()
        total, count = 0.0, 0
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            opt.step()
            total, count = total + loss.item() * len(y), count + len(y)
    model.eval()
    with torch.no_grad():
        correct = sum((model(X.to(DEVICE)).argmax(1) == y.to(DEVICE)).sum().item() for X, y in val_loader)
    return total / count, correct / len(val_idx)


for act_name, act in [("tanh", nn.Tanh), ("relu", nn.ReLU)]:
    for init_name, init in [*INITS.items(), ("PyTorch default", None)]:
        t_run = time.perf_counter()
        tr_loss, va_acc = short_run(make_deep_mlp(act, init))
        print(f"{act_name:<4} {init_name:<15} train loss {tr_loss:.4f}  val acc {va_acc:.4f}")
        print(f"~ {act_name} {init_name} took {time.perf_counter() - t_run:.1f} s")

# %%
# Key plot: activation std and gradient norm per layer, tanh and ReLU, four initializations.
section("key plot")
fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=120)
layers = np.arange(1, DEPTH + 1)
styles = {"N(0, 1)": "o-", "N(0, 0.01^2)": "s-", "Xavier": "^-", "He": "D-"}
for row, act_name in enumerate(["tanh", "relu"]):
    for init_name, st in styles.items():
        sds, gns = stats[(act_name, init_name)]
        axes[row, 0].plot(layers, sds, st, ms=4, label=init_name)
        axes[row, 1].plot(layers, gns, st, ms=4, label=init_name)
    title = ("tanh: N(0, 1) saturates at +-1, N(0, 0.01^2) dies out" if act_name == "tanh"
             else "ReLU: only He keeps the activation scale steady")
    axes[row, 0].set(title=title,
                     xlabel="hidden layer", ylabel="std of activations (log scale)", yscale="log")
    axes[row, 1].set(title=f"{act_name}: gradient norm per layer (N(0, 1) ReLU overflows to inf)" if act_name == "relu"
                     else "tanh: N(0, 1) gradients explode towards layer 1", xlabel="hidden layer",
                     ylabel="weight-gradient norm (log scale)", yscale="log")
    axes[row, 0].legend(loc="best", fontsize=8)
fig.tight_layout()
key_path = IMG / "c3_3_activation_gradient_scale.png"
fig.savefig(key_path, dpi=100, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Initialize every weight to the same constant (nn.init.constant_(w, 0.01)) and print the weight
#   gradients of two units in the same layer: they are identical, forever (symmetry, C1.2).
# - Set DEPTH = 50 with He and ReLU, and look at layer 50's activation std: still about 1.
# - Use nn.GELU with He initialization: close to ReLU's behaviour, not exactly (its gain is not sqrt(2)).

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
