# %% [markdown]
# # G1.3 GANs: the generator/discriminator game, mode collapse, DCGAN — lab
# Lesson: lessons/G/g1_3_gans.md
# Run: uv run python labs/G/g1_3_gans.py   (CPU, defaults: ~4.5 min; needs MNIST, ~30 MB, downloaded into data/mnist
#      if missing)
# GPU: helpful (GPU_SCALE: DCGAN on all 60,000 images for 25 epochs)

# %%
from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

# OpenBLAS's default thread count oversubscribes this hybrid laptop CPU (an SVD ran 50x slower, measured 2026-12);
# four threads avoid it. Must be set before NumPy is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
import torchvision
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from torch import nn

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
OUT = ROOT / "outputs" / "g1_3"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "G" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min.
GPU_SCALE = False
TOY_STEPS = 3_000  # alternating D and G steps on the 2-D ring
TOY_SEEDS = (0, 1, 2)
TOY_BATCH = 512
N_IMAGES = 60_000 if GPU_SCALE else 10_000  # MNIST images for the DCGAN
DCGAN_EPOCHS = 25 if GPU_SCALE else 5
Z_DIM_IMG = 64
torch.set_num_threads(min(8, torch.get_num_threads()))
print(f"~ torch {torch.__version__}, torchvision {torchvision.__version__}, device {DEVICE}")


# %%
# Worked example by hand: the discriminator's loss, the optimal discriminator, the value at the optimum, and the two
# generator losses' gradients.
section("worked example by hand")
d_real, d_fake = 0.8, 0.3
print(f"D(x) = {d_real} on a real point, D(G(z)) = {d_fake} on a fake: discriminator loss "
      f"-[log {d_real} + log(1 - {d_fake})] = {-(np.log(d_real) + np.log(1 - d_fake)):.4f}")
p_data = np.array([0.5, 0.5, 0.0])  # a 3-point world: real data at points 1 and 2
p_g = np.array([0.5, 0.0, 0.5])  # the generator at points 1 and 3
with np.errstate(divide="ignore", invalid="ignore"):
    d_star = np.where(p_data + p_g > 0, p_data / (p_data + p_g), 0.0)
print(f"p_data = {p_data.tolist()}, p_g = {p_g.tolist()} -> D* = p_data / (p_data + p_g) = {d_star.tolist()}")


def xlogy(x: FloatArray, y: FloatArray) -> FloatArray:
    """x * log(y) with 0 * log(0) = 0. Elementwise."""
    out = np.zeros_like(x)
    m = x > 0
    out[m] = x[m] * np.log(y[m])
    return out


value = np.sum(xlogy(p_data, d_star)) + np.sum(xlogy(p_g, 1 - d_star))
m_mix = 0.5 * (p_data + p_g)
jsd = 0.5 * np.sum(xlogy(p_data, p_data / np.where(m_mix > 0, m_mix, 1))) + \
    0.5 * np.sum(xlogy(p_g, p_g / np.where(m_mix > 0, m_mix, 1)))
print(f"V(D*, G) = E_data[log D*] + E_g[log(1 - D*)] = {value:.4f}; -log 4 + 2 JSD = {-np.log(4) + 2 * jsd:.4f} "
      f"(JSD = {jsd:.4f} = ln(2)/2 = {np.log(2) / 2:.4f})")
print("generator gradients with respect to the discriminator's logit a, where D = sigmoid(a):")
for d in (0.01, 0.1, 0.5, 0.9):
    print(f"  D(G(z)) = {d:4.2f}: minimax  d/da log(1 - D) = -D = {-d:+.2f}   "
          f"non-saturating  d/da -log D = -(1 - D) = {-(1 - d):+.2f}")

# %%
# From scratch: both generator losses and their gradients in NumPy, checked against PyTorch autograd.
section("generator losses from scratch, checked against autograd")


def sigmoid(a: FloatArray) -> FloatArray:
    """Logistic function, elementwise."""
    return 1 / (1 + np.exp(-a))


logits = np.linspace(-6, 6, 13)  # (13,): discriminator logits on fake points
g_minimax = -sigmoid(logits)  # d/da of log(1 - sigmoid(a)), the term the generator minimizes in the minimax game
g_nonsat = -(1 - sigmoid(logits))  # d/da of -log(sigmoid(a)), the non-saturating loss
a_t = torch.tensor(logits, requires_grad=True)
torch.log1p(-torch.sigmoid(a_t)).sum().backward()  # the minimax generator loss: minimize log(1 - D)
np.testing.assert_allclose(a_t.grad.numpy(), g_minimax, rtol=1e-10)
a_t.grad = None
(-F.logsigmoid(a_t)).sum().backward()  # the non-saturating loss: minimize -log D
np.testing.assert_allclose(a_t.grad.numpy(), g_nonsat, rtol=1e-10)
print("gradient of both losses with respect to the logit matches autograd: OK")
for a, gm, gn in zip(logits[::3], g_minimax[::3], g_nonsat[::3]):
    print(f"  logit {a:+.0f} (D = {sigmoid(a):.4f}): |minimax grad| {abs(gm):.4f}   |non-saturating grad| {abs(gn):.4f}")
fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=120)
dd = np.linspace(0.001, 0.999, 200)
ax.plot(dd, dd, label="minimax: |d/da log(1 - D)| = D")
ax.plot(dd, 1 - dd, "--", label="non-saturating: |d/da (-log D)| = 1 - D")
ax.set(xlabel="D(G(z)): discriminator's belief that a fake is real", ylabel="gradient size for the generator",
       title="Early in training (D(G(z)) near 0) only the\nnon-saturating loss gives the generator a signal")
ax.legend(loc="best", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "generator_loss_gradients.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)

# %%
# Data 1: a ring of 8 Gaussians in 2-D.
section("data: a ring of 8 Gaussians")
RADIUS, STD = 2.0, 0.05
centers = np.c_[RADIUS * np.cos(np.arange(8) * np.pi / 4), RADIUS * np.sin(np.arange(8) * np.pi / 4)]  # (8, 2)
centers_t = torch.tensor(centers, dtype=torch.float32)


def real_batch(n: int, gen: torch.Generator) -> torch.Tensor:
    """n points: a random mode each, plus N(0, STD^2) noise. -> (n, 2)."""
    idx = torch.randint(0, 8, (n,), generator=gen)
    return centers_t[idx] + STD * torch.randn(n, 2, generator=gen)


def coverage(x: FloatArray) -> tuple[int, float]:
    """Modes with at least 2% of the samples within 4 STD, and the share of samples within 4 STD of any mode."""
    dist = np.linalg.norm(x[:, None, :] - centers[None], axis=2)  # (n, 8)
    near = dist.min(axis=1) < 4 * STD
    counts = np.bincount(dist.argmin(axis=1)[near], minlength=8)
    return int((counts >= 0.02 * len(x)).sum()), float(near.mean())


xr = real_batch(2000, torch.Generator().manual_seed(SEED)).numpy()
print(f"8 modes on a circle of radius {RADIUS}, std {STD}; 2,000 real points cover {coverage(xr)[0]} modes, "
      f"{coverage(xr)[1]:.1%} within 4 std of a mode")

# %%
# The toy GAN in PyTorch: an MLP generator and discriminator, alternating steps, non-saturating loss.
section("a GAN on the ring: mode collapse and a fix")


class MinibatchStd(nn.Module):
    """Append the batch's average feature standard deviation as one extra feature. (B, h) -> (B, h + 1)."""

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        s = h.std(dim=0).mean().expand(h.shape[0], 1)
        return torch.cat([h, s], dim=1)


def make_gan(minibatch_std: bool, z_dim: int = 8, hidden: int = 128) -> tuple[nn.Module, nn.Module]:
    """Generator z (B, z_dim) -> (B, 2); discriminator (B, 2) -> logit (B, 1)."""
    G = nn.Sequential(nn.Linear(z_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))
    mid = [MinibatchStd(), nn.Linear(hidden + 1, hidden)] if minibatch_std else [nn.Linear(hidden, hidden)]
    D = nn.Sequential(nn.Linear(2, hidden), nn.LeakyReLU(0.2), *mid, nn.LeakyReLU(0.2), nn.Linear(hidden, 1))
    return G, D


def train_toy(lr_g: float, lr_d: float, minibatch_std: bool, seed: int, batch: int = TOY_BATCH,
              snapshots: tuple[int, ...] = ()) -> tuple[nn.Module, dict[int, FloatArray]]:
    """Alternate one discriminator step and one generator step (non-saturating loss), Adam with beta1 = 0.5."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    G, D = make_gan(minibatch_std)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr_d, betas=(0.5, 0.999))
    ones, zeros = torch.ones(batch, 1), torch.zeros(batch, 1)
    snaps = {}
    for step in range(1, TOY_STEPS + 1):
        x_real, x_fake = real_batch(batch, gen), G(torch.randn(batch, 8))
        loss_d = F.binary_cross_entropy_with_logits(D(x_real), ones) + \
            F.binary_cross_entropy_with_logits(D(x_fake.detach()), zeros)  # detach: this step trains D only
        opt_d.zero_grad()
        loss_d.backward()
        opt_d.step()
        loss_g = F.binary_cross_entropy_with_logits(D(G(torch.randn(batch, 8))), ones)  # -log D(G(z))
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
        if step in snapshots:
            with torch.no_grad():
                snaps[step] = G(torch.randn(2000, 8, generator=torch.Generator().manual_seed(99))).numpy()
    return G, snaps


configs = [("equal rates (G 1e-3, D 1e-3)", 1e-3, 1e-3, False),
           ("fast D (G 1e-3, D 5e-3)", 1e-3, 5e-3, False),
           ("fast D + minibatch std", 1e-3, 5e-3, True)]
SNAPS = (250, 1000, 2000, 3000)
snapshots: dict[str, dict[int, FloatArray]] = {}
t_toy = time.perf_counter()
for name, lr_g, lr_d, mbs in configs:
    results = []
    for seed in TOY_SEEDS:
        G, snaps = train_toy(lr_g, lr_d, mbs, seed, snapshots=SNAPS if seed == SEED else ())
        if seed == SEED:
            snapshots[name] = snaps
        with torch.no_grad():
            results.append(coverage(G(torch.randn(2000, 8)).numpy()))
    modes = " ".join(f"{m}" for m, _ in results)
    quality = " ".join(f"{q:.2f}" for _, q in results)
    print(f"{name:30s} modes covered (seeds {TOY_SEEDS}): {modes}   share near a mode: {quality}")
print(f"~ {len(configs) * len(TOY_SEEDS)} toy GANs trained in {time.perf_counter() - t_toy:.1f} s")
for name, *_ in configs:
    traj = ", ".join(f"step {s}: {coverage(x)[0]} modes" for s, x in snapshots[name].items())
    print(f"seed 0, {name}: {traj}")

# %%
# Key plot: generated points over training for the three configurations (seed 0).
fig, axes = plt.subplots(len(configs), len(SNAPS), figsize=(11, 8.2), dpi=100, sharex=True, sharey=True)
styles = [("tab:green", "o"), ("tab:blue", "x"), ("tab:orange", "+")]
for r, (name, *_) in enumerate(configs):
    for c, step in enumerate(SNAPS):
        ax = axes[r, c]
        x = snapshots[name][step]
        ax.scatter(xr[:, 0], xr[:, 1], s=3, c="lightgray", marker="o", label="real")
        ax.scatter(x[:, 0], x[:, 1], s=3, c=styles[r][0], marker=styles[r][1], alpha=0.5, label="generated")
        ax.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal")
        ax.set_title(f"step {step}: {coverage(x)[0]} of 8 modes", fontsize=9)
        if c == 0:
            ax.set_ylabel(name, fontsize=9)
axes[0, 0].legend(loc="center", fontsize=7, markerscale=3)
n_collapsed = coverage(snapshots[configs[1][0]][SNAPS[-1]])[0]
fig.suptitle(f"Seed 0. A discriminator that learns 5x faster drives the generator onto {n_collapsed} modes (middle);\n"
             "balanced rates (top) or a minibatch-std feature in the discriminator (bottom) keep the variety",
             fontsize=10)
fig.tight_layout()
key_path = IMG / "g1_3_mode_collapse_ring.png"
fig.savefig(key_path, dpi=72, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Data 2: MNIST scaled to [-1, 1] (the generator ends in tanh).
section("data: MNIST for the DCGAN")
mn_tr = torchvision.datasets.MNIST(DATA / "mnist", train=True, download=True)
idx = rng.permutation(len(mn_tr))[:N_IMAGES]
X_img = (mn_tr.data[idx].float() / 255 * 2 - 1).unsqueeze(1)  # (N, 1, 28, 28) in [-1, 1]
y_img = mn_tr.targets[idx].numpy()
print(f"source: torchvision.datasets.MNIST -> data/mnist; images {tuple(X_img.shape)}, range "
      f"[{X_img.min():.0f}, {X_img.max():.0f}], class counts {np.bincount(y_img, minlength=10).tolist()}")
with warnings.catch_warnings():  # lbfgs stops at 300 iterations before full convergence; fine for a judge
    warnings.simplefilter("ignore", ConvergenceWarning)
    judge = LogisticRegression(max_iter=300).fit(((X_img.view(-1, 784) + 1) / 2).numpy(), y_img)
mn_te = torchvision.datasets.MNIST(DATA / "mnist", train=False, download=True)
X_te = (mn_te.data[:2000].float() / 255).view(-1, 784).numpy()
print(f"judge: logistic regression on pixels, test accuracy {judge.score(X_te, mn_te.targets[:2000].numpy()):.4f}")


def judge_report(imgs01: FloatArray) -> str:
    """Judge confidence and predicted-class histogram for images in [0, 1], shape (n, 784)."""
    proba = judge.predict_proba(imgs01)
    counts = np.bincount(proba.argmax(axis=1), minlength=10)
    return (f"confidence mean {proba.max(axis=1).mean():.3f}; predicted classes {counts.tolist()} "
            f"(largest share {counts.max() / counts.sum():.1%})")


print(f"real test digits: {judge_report(X_te)}")

# %%
# DCGAN: transposed-convolution generator, strided-convolution discriminator, BatchNorm, LeakyReLU, Adam beta1 = 0.5.
section("a DCGAN on MNIST")


class Generator(nn.Module):
    """z (B, Z) -> image (B, 1, 28, 28) in [-1, 1]."""

    def __init__(self, z_dim: int = Z_DIM_IMG) -> None:
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(z_dim, 128 * 7 * 7, bias=False), nn.BatchNorm1d(128 * 7 * 7), nn.ReLU())
        self.net = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(),  # 14x14
            nn.ConvTranspose2d(64, 1, 4, stride=2, padding=1), nn.Tanh(),  # (B, 1, 28, 28)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(self.fc(z).view(-1, 128, 7, 7))


class Discriminator(nn.Module):
    """image (B, 1, 28, 28) -> logit (B, 1)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, stride=2, padding=1), nn.LeakyReLU(0.2),  # (B, 64, 14, 14); no BatchNorm on the input
            nn.Conv2d(64, 128, 4, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),  # 7x7
            nn.Flatten(), nn.Linear(128 * 7 * 7, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def init_dcgan(m: nn.Module) -> None:
    """DCGAN initialization: N(0, 0.02) weights; BatchNorm scale N(1, 0.02), shift 0."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


torch.manual_seed(SEED)
G_img, D_img = Generator().to(DEVICE), Discriminator().to(DEVICE)
G_img.apply(init_dcgan)
D_img.apply(init_dcgan)
with torch.no_grad():
    assert G_img(torch.randn(2, Z_DIM_IMG)).shape == (2, 1, 28, 28)
    assert D_img(torch.zeros(2, 1, 28, 28)).shape == (2, 1)
print(f"parameters: generator {sum(p.numel() for p in G_img.parameters()):,}, "
      f"discriminator {sum(p.numel() for p in D_img.parameters()):,}")
opt_g = torch.optim.Adam(G_img.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(D_img.parameters(), lr=2e-4, betas=(0.5, 0.999))
z_fixed = torch.randn(64, Z_DIM_IMG, generator=torch.Generator().manual_seed(SEED))  # same z every epoch
gen = torch.Generator().manual_seed(SEED)
t_dc = time.perf_counter()
grids = []
for epoch in range(1, DCGAN_EPOCHS + 1):
    perm = torch.randperm(N_IMAGES, generator=gen)
    sums = np.zeros(4)  # loss_d, loss_g, mean D(x), mean D(G(z))
    n_batches = 0
    G_img.train()
    for i in range(0, N_IMAGES - 127, 128):
        xb = X_img[perm[i : i + 128]].to(DEVICE)
        fake = G_img(torch.randn(len(xb), Z_DIM_IMG, device=DEVICE))
        out_real, out_fake = D_img(xb), D_img(fake.detach())
        loss_d = F.binary_cross_entropy_with_logits(out_real, torch.ones_like(out_real)) + \
            F.binary_cross_entropy_with_logits(out_fake, torch.zeros_like(out_fake))
        opt_d.zero_grad()
        loss_d.backward()
        opt_d.step()
        out_g = D_img(fake)  # the same fakes, scored by the just-updated discriminator
        loss_g = F.binary_cross_entropy_with_logits(out_g, torch.ones_like(out_g))  # non-saturating
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
        sums += [loss_d.item(), loss_g.item(), torch.sigmoid(out_real).mean().item(),
                 torch.sigmoid(out_fake).mean().item()]
        n_batches += 1
    G_img.eval()
    with torch.no_grad():
        grids.append(((G_img(z_fixed) + 1) / 2).cpu())
        samples = ((G_img(torch.randn(2000, Z_DIM_IMG, generator=gen)) + 1) / 2).view(-1, 784).cpu().numpy()
    m = sums / n_batches
    print(f"epoch {epoch}: loss D {m[0]:.3f}, loss G {m[1]:.3f}, mean D(x) {m[2]:.3f}, mean D(G(z)) {m[3]:.3f} | "
          f"samples: {judge_report(samples)}")
print(f"~ DCGAN trained in {time.perf_counter() - t_dc:.1f} s")
fig, axes = plt.subplots(1, len(grids), figsize=(2.4 * len(grids), 2.6), dpi=100)
for e, (ax, grid) in enumerate(zip(np.atleast_1d(axes), grids), start=1):
    ax.imshow(grid[:36].view(6, 6, 28, 28).permute(0, 2, 1, 3).reshape(168, 168), cmap="gray")
    ax.set(title=f"epoch {e}", xticks=[], yticks=[])
fig.suptitle("DCGAN samples from the same 36 noise vectors after each epoch", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "dcgan_epochs.png", dpi=100, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {(OUT / 'dcgan_epochs.png').relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Train the toy GAN with the minimax generator loss (minimize log(1 - D(G(z)))). How long does it stay stuck?
# - Remove BatchNorm from the DCGAN generator. Do samples get worse, or does training diverge?
# - Give the toy discriminator 2 hidden units instead of 128. What happens to the generated points?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
