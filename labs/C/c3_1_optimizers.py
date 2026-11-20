# %% [markdown]
# # C3.1 Optimizers: SGD, momentum, Adam and AdamW from scratch — lab
# Lesson: lessons/C/c3_1_optimizers.md
# Run: uv run python labs/C/c3_1_optimizers.py   (CPU, defaults: ~40 s; uses the Fashion-MNIST files
#      that C2.2 downloaded into data/fashion_mnist/, and downloads them if they are missing)
# GPU: no

# %%
from __future__ import annotations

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
OUT = ROOT / "outputs" / "c3_1"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "C" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min. Only the Fashion-MNIST comparison of Adam + L2 and AdamW uses these knobs.
GPU_SCALE = False
N_TRAIN = 50_000 if GPU_SCALE else 6_000  # Fashion-MNIST training images
N_VAL = 10_000 if GPU_SCALE else 1_000  # validation images, held out from the training split
EPOCHS = 20 if GPU_SCALE else 8
BATCH_SIZE = 64
HIDDEN = 256
WEIGHT_DECAY = 0.01  # the same number given to Adam (as L2) and to AdamW
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand: two steps of SGD, momentum and Adam on f(theta) = theta^2 from theta = 1.
section("worked example: two steps by hand")


def grad_square(theta: float) -> float:
    """Derivative of f(theta) = theta^2."""
    return 2.0 * theta


def two_steps_sgd(theta: float, lr: float) -> list[float]:
    """Plain gradient descent, two steps."""
    out = []
    for _ in range(2):
        theta -= lr * grad_square(theta)
        out.append(theta)
    return out


def two_steps_momentum(theta: float, lr: float, mu: float) -> list[float]:
    """PyTorch-style momentum, v_1 = g_1, v_t = mu v_{t-1} + g_t, two steps."""
    out, v = [], 0.0
    for t in range(1, 3):
        g = grad_square(theta)
        v = g if t == 1 else mu * v + g
        theta -= lr * v
        out.append(theta)
    return out


def two_steps_adam(theta: float, lr: float, b1: float, b2: float, eps: float, correct: bool = True,
                   l2: float = 0.0, decoupled: float = 0.0) -> list[tuple[float, float, float, float]]:
    """Two Adam steps; return (g, m, v, theta) after each. l2 = Adam + L2, decoupled = AdamW."""
    out, m, v = [], 0.0, 0.0
    for t in range(1, 3):
        g = grad_square(theta) + l2 * theta
        theta -= lr * decoupled * theta  # AdamW: shrink the weight first, outside the moments
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        m_hat, v_hat = (m / (1 - b1**t), v / (1 - b2**t)) if correct else (m, v)
        theta -= lr * m_hat / (np.sqrt(v_hat) + eps)
        out.append((g, m, v, theta))
    return out


print(f"SGD      lr 0.1:          theta_1 {two_steps_sgd(1.0, 0.1)[0]:.4f}  theta_2 {two_steps_sgd(1.0, 0.1)[1]:.4f}")
mom = two_steps_momentum(1.0, 0.1, 0.9)
print(f"momentum lr 0.1, mu 0.9:  theta_1 {mom[0]:.4f}  theta_2 {mom[1]:.4f}")
adam = two_steps_adam(1.0, 0.1, 0.9, 0.999, 1e-8)
for t, (g, m, v, th) in enumerate(adam, start=1):
    print(f"Adam     lr 0.1, step {t}:   g {g:.4f}  m {m:.6f}  v {v:.6f}  theta {th:.6f}")
no_bc = two_steps_adam(1.0, 0.1, 0.9, 0.999, 1e-8, correct=False)
print(f"Adam without bias correction: theta_1 {no_bc[0][3]:.4f} (a step of {1 - no_bc[0][3]:.4f}, not 0.1)")
l2 = two_steps_adam(1.0, 0.1, 0.9, 0.999, 1e-8, l2=0.1)
aw = two_steps_adam(1.0, 0.1, 0.9, 0.999, 1e-8, decoupled=0.1)
print(f"Adam + L2 (lambda 0.1):  theta_1 {l2[0][3]:.4f}   AdamW (lambda 0.1): theta_1 {aw[0][3]:.4f}")

# %%
# From scratch: the four optimizers as small classes with a step() method, in NumPy, written the way
# torch.optim computes them. Each holds its own state (momentum buffer, Adam's two moments, step count).
section("from scratch: four optimizers")


class SGD:
    """theta <- theta - lr * (g + wd * theta). Optional momentum, PyTorch's form (no dampening)."""

    def __init__(self, params: list[FloatArray], lr: float, momentum: float = 0.0, weight_decay: float = 0.0) -> None:
        self.params, self.lr, self.mu, self.wd = params, lr, momentum, weight_decay
        self.v: list[FloatArray | None] = [None] * len(params)  # momentum buffers, created on the first step

    def step(self, grads: list[FloatArray]) -> None:
        for i, (p, g) in enumerate(zip(self.params, grads, strict=True)):
            g = g + self.wd * p  # L2 through the gradient
            if self.mu:
                self.v[i] = g.copy() if self.v[i] is None else self.mu * self.v[i] + g
                g = self.v[i]
            p -= self.lr * g  # in place: the caller's array changes, like a torch parameter


class Adam:
    """Adam; weight_decay is L2 added to the gradient (torch.optim.Adam). decoupled=True gives AdamW."""

    def __init__(self, params: list[FloatArray], lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0, decoupled: bool = False) -> None:
        self.params, self.lr, (self.b1, self.b2), self.eps = params, lr, betas, eps
        self.wd, self.decoupled, self.t = weight_decay, decoupled, 0
        self.m = [np.zeros_like(p) for p in params]  # first moment: running mean of g
        self.v = [np.zeros_like(p) for p in params]  # second moment: running mean of g^2

    def step(self, grads: list[FloatArray]) -> None:
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v, strict=True):
            if self.decoupled:
                p *= 1 - self.lr * self.wd  # AdamW: shrink every weight by the same factor
            else:
                g = g + self.wd * p  # Adam + L2: the decay term goes through the moments
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            m_hat = m / (1 - self.b1**self.t)  # bias correction (the moments start at 0)
            v_hat = v / (1 - self.b2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def AdamW(params: list[FloatArray], lr: float = 1e-3, weight_decay: float = 0.01, **kw: float) -> Adam:
    """AdamW = Adam with decoupled weight decay (torch's default weight_decay is 0.01)."""
    return Adam(params, lr=lr, weight_decay=weight_decay, decoupled=True, **kw)


# The test problem: a linear least-squares loss, so every step's gradient depends on where the
# parameters are. Both copies compute their gradient with the same NumPy function.
X_ls = rng.normal(size=(32, 5))  # (n, d)
Y_ls = rng.normal(size=(32, 3))  # (n, k)
W0, b0 = rng.normal(size=(5, 3)), rng.normal(size=3)


def ls_grads(W: FloatArray, b: FloatArray) -> list[FloatArray]:
    """Gradients of mean squared error ||X W + b - Y||^2 / n. W (5, 3), b (3,) -> same shapes."""
    resid = X_ls @ W + b - Y_ls  # (n, 3)
    return [2 * X_ls.T @ resid / len(X_ls), 2 * resid.mean(axis=0)]


cases: list[tuple[str, Callable, Callable]] = [
    ("SGD", lambda ps: SGD(ps, lr=0.05), lambda ps: torch.optim.SGD(ps, lr=0.05)),
    ("SGD + momentum 0.9", lambda ps: SGD(ps, lr=0.05, momentum=0.9),
     lambda ps: torch.optim.SGD(ps, lr=0.05, momentum=0.9)),
    ("Adam", lambda ps: Adam(ps, lr=0.05), lambda ps: torch.optim.Adam(ps, lr=0.05)),
    ("Adam + L2 0.1", lambda ps: Adam(ps, lr=0.05, weight_decay=0.1),
     lambda ps: torch.optim.Adam(ps, lr=0.05, weight_decay=0.1)),
    ("AdamW 0.1", lambda ps: AdamW(ps, lr=0.05, weight_decay=0.1),
     lambda ps: torch.optim.AdamW(ps, lr=0.05, weight_decay=0.1)),
]
for name, make_mine, make_torch in cases:
    mine = [W0.copy(), b0.copy()]
    theirs = [torch.tensor(W0, requires_grad=True), torch.tensor(b0, requires_grad=True)]  # float64
    opt_mine, opt_torch = make_mine(mine), make_torch(theirs)
    for _ in range(100):
        opt_mine.step(ls_grads(*mine))
        for p, g in zip(theirs, ls_grads(*(q.detach().numpy() for q in theirs)), strict=True):
            p.grad = torch.from_numpy(g)
        opt_torch.step()
    for a, b in zip(mine, theirs, strict=True):
        np.testing.assert_allclose(a, b.detach().numpy(), rtol=1e-10, atol=1e-12)  # float64, 100 steps
    loss = float(np.mean((X_ls @ mine[0] + mine[1] - Y_ls) ** 2))
    print(f"{name:<19} 100 steps, loss {loss:.4f}; matches torch.optim to 1e-10: OK")

# %%
# Paths on two 2-D surfaces: an ill-conditioned quadratic (the long valley of A4.4) and Rosenbrock.
section("paths on two surfaces")
H = np.diag([0.5, 25.0])  # Hessian of the quadratic: condition number 50


def quad(p: FloatArray) -> float:
    """f(p) = p^T H p / 2, minimum 0 at the origin."""
    return float(0.5 * p @ H @ p)


def quad_grad(p: FloatArray) -> FloatArray:
    """Gradient H p, shape (2,)."""
    return H @ p


def rosen(p: FloatArray) -> float:
    """Rosenbrock: (1 - x)^2 + 100 (y - x^2)^2, minimum 0 at (1, 1) at the end of a curved valley."""
    return float((1 - p[0]) ** 2 + 100 * (p[1] - p[0] ** 2) ** 2)


def rosen_grad(p: FloatArray) -> FloatArray:
    """Gradient of the Rosenbrock function, shape (2,)."""
    x, y = p
    return np.array([-2 * (1 - x) - 400 * x * (y - x**2), 200 * (y - x**2)])


def run_path(make_opt: Callable[[list[FloatArray]], object], grad: Callable, start: tuple[float, float],
             steps: int) -> FloatArray:
    """Run an optimizer from start; return every point visited, shape (steps + 1, 2)."""
    p = np.array(start, dtype=float)
    opt = make_opt([p])
    path = [p.copy()]
    for _ in range(steps):
        opt.step([grad(p)])
        path.append(p.copy())
    return np.array(path)


QUAD_START, QUAD_STEPS = (-4.0, 1.5), 60
quad_opts = {
    "SGD lr 0.075": lambda ps: SGD(ps, lr=0.075),  # just under the stability limit 2 / 25 = 0.08
    "momentum lr 0.04, 0.8": lambda ps: SGD(ps, lr=0.04, momentum=0.8),
    "Adam lr 0.1": lambda ps: Adam(ps, lr=0.1),
}
ROSEN_START, ROSEN_STEPS = (-1.5, 2.0), 2000
rosen_opts = {
    "SGD lr 0.0005": lambda ps: SGD(ps, lr=0.0005),
    "momentum lr 0.0005, 0.9": lambda ps: SGD(ps, lr=0.0005, momentum=0.9),
    "Adam lr 0.02": lambda ps: Adam(ps, lr=0.02),
}
quad_paths = {k: run_path(f, quad_grad, QUAD_START, QUAD_STEPS) for k, f in quad_opts.items()}
rosen_paths = {k: run_path(f, rosen_grad, ROSEN_START, ROSEN_STEPS) for k, f in rosen_opts.items()}
print(f"quadratic, H = diag(0.5, 25), start {QUAD_START}, {QUAD_STEPS} steps:")
for k, path in quad_paths.items():
    print(f"  {k:<24} final f {quad(path[-1]):.2e}  final point ({path[-1][0]:+.4f}, {path[-1][1]:+.4f})")
print(f"Rosenbrock, start {ROSEN_START}, {ROSEN_STEPS} steps (minimum at (1, 1)):")
for k, path in rosen_paths.items():
    print(f"  {k:<24} final f {rosen(path[-1]):.2e}  final point ({path[-1][0]:+.4f}, {path[-1][1]:+.4f})")

# %%
# Bias correction off: with a constant gradient, corrected Adam's step is exactly lr from step 1.
# Without the correction both moments are too small early, and v (beta2 = 0.999) far more so.
section("bias correction")
p_bc, p_raw = [np.zeros(1)], [np.zeros(1)]
opt_bc = Adam(p_bc, lr=1e-3)


class AdamNoCorrection(Adam):
    """Adam with the bias correction removed (for the experiment only)."""

    def step(self, grads: list[FloatArray]) -> None:
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v, strict=True):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= self.lr * m / (np.sqrt(v) + self.eps)


opt_raw = AdamNoCorrection(p_raw, lr=1e-3)
steps_bc, steps_raw = [], []
for t in range(1, 1001):
    before_bc, before_raw = p_bc[0].item(), p_raw[0].item()
    opt_bc.step([np.ones(1)])  # constant gradient 1
    opt_raw.step([np.ones(1)])
    steps_bc.append(before_bc - p_bc[0].item())
    steps_raw.append(before_raw - p_raw[0].item())
print("constant gradient g = 1, lr 0.001; step size divided by lr:")
for t in (1, 2, 5, 10, 20, 50, 100, 1000):
    print(f"  step {t:>4}: corrected {steps_bc[t - 1] / 1e-3:.3f}   uncorrected {steps_raw[t - 1] / 1e-3:.3f}")
fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
ax.plot(range(1, 201), np.array(steps_raw[:200]) / 1e-3, "-", label="no bias correction")
ax.plot(range(1, 201), np.array(steps_bc[:200]) / 1e-3, "--", label="with bias correction")
ax.set(title="Without bias correction, Adam's first steps are up to 6.5x too big",
       xlabel="step", ylabel="step size / learning rate")
ax.legend(loc="best")
fig.tight_layout()
fig.savefig(OUT / "bias_correction.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)

# %%
# Data: Fashion-MNIST, the same subsets as C2.2 (download=True is a no-op once the files are there).
section("data: Fashion-MNIST")
fm_root = DATA / "fashion_mnist"
to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
fm_train_full = torchvision.datasets.FashionMNIST(fm_root, train=True, download=True, transform=to_tensor)
idx = torch.randperm(len(fm_train_full), generator=torch.Generator().manual_seed(SEED))
train_ds = Subset(fm_train_full, idx[:N_TRAIN].tolist())
val_ds = Subset(fm_train_full, idx[N_TRAIN : N_TRAIN + N_VAL].tolist())
train_pixels = fm_train_full.data[idx[:N_TRAIN]].reshape(N_TRAIN, -1).float() / 255  # (n, 784) in [0, 1]
pixel_mean = train_pixels.mean(dim=0)  # (784,)
dim = pixel_mean <= pixel_mean.quantile(0.10)  # (784,) bool: the 10% of pixels that are almost always dark
print(f"train {len(train_ds)}, val {len(val_ds)}; pixels that are 0 in every training image: "
      f"{int((train_pixels == 0).all(dim=0).sum())} of 784")
print(f"the 10% dimmest pixels ({int(dim.sum())}): mean intensity {pixel_mean[dim].mean():.4f}, "
      f"the others {pixel_mean[~dim].mean():.4f}")


# %%
# Adam + L2 versus AdamW on the same MLP, with the same weight_decay number. The C2.2 loops, unchanged.
section("Adam + L2 versus AdamW")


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


def make_mlp() -> nn.Module:
    """784-256-10 MLP, seeded so every optimizer starts from the same weights."""
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Flatten(), nn.Linear(784, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 10)).to(DEVICE)


loss_fn = nn.CrossEntropyLoss()
val_loader = DataLoader(val_ds, batch_size=256)
init_W1 = make_mlp()[1].weight.detach().clone()
runs = {
    "Adam (no decay)": lambda ps: torch.optim.Adam(ps, lr=1e-3),
    f"Adam + L2 {WEIGHT_DECAY}": lambda ps: torch.optim.Adam(ps, lr=1e-3, weight_decay=WEIGHT_DECAY),
    f"AdamW {WEIGHT_DECAY}": lambda ps: torch.optim.AdamW(ps, lr=1e-3, weight_decay=WEIGHT_DECAY),
}
init_dim, init_rest = init_W1[:, dim].norm().item(), init_W1[:, ~dim].norm().item()
print(f"first-layer weight norm at initialization: on the dim pixels {init_dim:.3f}, on the others {init_rest:.2f}")
results = {}
for name, make_opt in runs.items():
    model = make_mlp()
    opt = make_opt(model.parameters())
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    for _ in range(EPOCHS):
        tr_loss = train_one_epoch(model, loader, loss_fn, opt, DEVICE)
    va_loss, va_acc = evaluate(model, val_loader, loss_fn, DEVICE)
    W1 = model[1].weight.detach()  # (256, 784)
    results[name] = (W1[:, dim].norm().item() / init_dim, W1[:, ~dim].norm().item() / init_rest)
    print(f"{name:<16} train {tr_loss:.4f}  val loss {va_loss:.4f}  val acc {va_acc:.4f}")
    print(f"{'':<16} |W1| / |W1 at init|: dim pixels {results[name][0]:.3f}, the others {results[name][1]:.3f}")

# %%
# Key plot: optimizer paths on the quadratic and on Rosenbrock.
section("key plot")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=120)
styles = ["o-", "s-", "^-"]
gx, gy = np.meshgrid(np.linspace(-4.5, 1.5, 200), np.linspace(-1.8, 1.8, 200))
axes[0].contour(gx, gy, 0.5 * (0.5 * gx**2 + 25 * gy**2), levels=np.geomspace(0.01, 60, 14), colors="0.8", linewidths=0.8)
for (k, path), st in zip(quad_paths.items(), styles, strict=True):
    axes[0].plot(path[:, 0], path[:, 1], st, ms=3, lw=1, label=k)
axes[0].plot(0, 0, "k*", ms=12)
axes[0].set(title=f"Long valley, {QUAD_STEPS} steps: SGD bounces and stops short",
            xlabel="$\\theta_1$ (flat direction, curvature 0.5)", ylabel="$\\theta_2$ (steep, curvature 25)")
axes[0].legend(loc="lower right", fontsize=8)
for (k, path), st in zip(rosen_paths.items(), styles, strict=True):
    f_vals = np.array([rosen(q) for q in path])
    axes[1].plot(np.arange(len(path))[::50], f_vals[::50], st, ms=3, lw=1, label=k)
axes[1].set_yscale("log")
axes[1].set(title="Rosenbrock: momentum and Adam reach 1e-4, SGD stalls near 3",
            xlabel="step", ylabel="f($\\theta$) (log scale)")
axes[1].legend(loc="lower left", fontsize=8)
fig.tight_layout()
key_path = IMG / "c3_1_optimizer_paths.png"
fig.savefig(key_path, dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Raise the SGD learning rate on the quadratic to 0.081 (just above 2 / 25): it diverges (A4.4).
# - Run Adam on the quadratic with lr 0.03 and 300 steps: watch it slow to a crawl at the end, then
#   oscillate in a small box of size about lr around the minimum.
# - Set betas=(0.9, 0.99) in the bias-correction experiment and see how much smaller the overshoot is.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
