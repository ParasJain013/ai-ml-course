# %% [markdown]
# # G1.4 Diffusion models: forward noising, the denoising objective, a tiny DDPM sampler — lab
# Lesson: lessons/G/g1_4_diffusion_ddpm.md
# Run: uv run python labs/G/g1_4_diffusion_ddpm.py   (CPU, defaults: ~3 min on mains power, up to twice that on battery when
#      the laptop throttles; needs MNIST, ~30 MB, downloaded into
#      data/mnist if missing)
# GPU: helpful (GPU_SCALE: a wider U-Net, 30,000 steps, fp16 autocast and an EMA of the weights; ~30 min on a T4)

# %%
from __future__ import annotations

import math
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
from diffusers import DDPMScheduler
from sklearn.datasets import make_moons
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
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
OUT = ROOT / "outputs" / "g1_4"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "G" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min.
GPU_SCALE = False
T_STEPS = 1000  # diffusion steps T (in this lesson only, T is the number of diffusion steps, not a sequence length)
BETA_1, BETA_T = 1e-4, 0.02  # the linear schedule of the DDPM paper
TOY_TRAIN_STEPS = 6_000
N_IMAGES = 60_000 if GPU_SCALE else 20_000
IMG_TRAIN_STEPS = 30_000 if GPU_SCALE else 1_500
IMG_BATCH = 128 if GPU_SCALE else 64
BASE_CH = 64 if GPU_SCALE else 16  # U-Net width
USE_AMP = GPU_SCALE and DEVICE == "cuda"  # fp16 autocast + gradient scaler (C4.2), GPU only
EMA_DECAY = 0.999 if GPU_SCALE else 0.0  # exponential moving average of the weights for sampling (0 = off)
print(f"~ torch {torch.__version__}, torchvision {torchvision.__version__}, device {DEVICE}")


# %%
# Worked example by hand: the first steps of the linear schedule, one forward noising, one reverse step.
section("worked example by hand")


def linear_schedule(T: int, beta_1: float = BETA_1, beta_T: float = BETA_T) -> tuple[FloatArray, FloatArray, FloatArray]:
    """beta_t, alpha_t = 1 - beta_t, alpha_bar_t = prod_{s <= t} alpha_s, for t = 1..T stored at index t - 1."""
    betas = np.linspace(beta_1, beta_T, T)  # (T,)
    alphas = 1.0 - betas
    return betas, alphas, np.cumprod(alphas)


betas, alphas, alpha_bars = linear_schedule(T_STEPS)
for t in (1, 2, 3):
    print(f"t = {t}: beta = {betas[t - 1]:.8f}, alpha = {alphas[t - 1]:.8f}, alpha_bar = {alpha_bars[t - 1]:.8f}")
for t in (100, 500, 1000):
    print(f"t = {t:4d}: alpha_bar = {alpha_bars[t - 1]:.6f}, signal weight sqrt(alpha_bar) = "
          f"{np.sqrt(alpha_bars[t - 1]):.4f}, noise weight sqrt(1 - alpha_bar) = {np.sqrt(1 - alpha_bars[t - 1]):.4f}")
x0_h, eps_h, ab_h = np.array([1.0, -0.5]), np.array([0.3, -1.2]), 0.64
xt_h = np.sqrt(ab_h) * x0_h + np.sqrt(1 - ab_h) * eps_h
print(f"forward: x0 = {x0_h.tolist()}, eps = {eps_h.tolist()}, alpha_bar = {ab_h}: "
      f"x_t = 0.8 x0 + 0.6 eps = {xt_h.round(4).tolist()}")
x0_back = (xt_h - np.sqrt(1 - ab_h) * eps_h) / np.sqrt(ab_h)
print(f"if the network predicts eps exactly: x0_hat = (x_t - 0.6 eps_hat) / 0.8 = {x0_back.round(4).tolist()}")
beta_h, alpha_h = 0.02, 0.98
mean_h = (xt_h - beta_h / np.sqrt(1 - ab_h) * eps_h) / np.sqrt(alpha_h)
print(f"reverse step mean with beta_t = {beta_h}: (x_t - (0.02 / 0.6) eps_hat) / sqrt(0.98) = {mean_h.round(4).tolist()}")

# %%
# From scratch: the schedule and one sampler step, checked against diffusers' DDPMScheduler.
section("schedule and sampler step, checked against diffusers")
sched = DDPMScheduler(num_train_timesteps=T_STEPS, beta_start=BETA_1, beta_end=BETA_T, beta_schedule="linear",
                      clip_sample=False, variance_type="fixed_small")
np.testing.assert_allclose(sched.betas.numpy(), betas, rtol=1e-5)  # diffusers stores float32
np.testing.assert_allclose(sched.alphas_cumprod.numpy(), alpha_bars, rtol=1e-4)
print(f"betas and alpha_bars match DDPMScheduler (float32): OK; alpha_bar_T = {alpha_bars[-1]:.2e}")


def posterior_var(t_idx: int, ab: FloatArray, prev_idx: int | None = None) -> float:
    """sigma_t^2 = beta_tilde = (1 - alpha_bar_prev) / (1 - alpha_bar_t) * beta_t, with beta_t = 1 - ab_t / ab_prev."""
    prev = t_idx - 1 if prev_idx is None else prev_idx
    ab_prev = ab[prev] if prev >= 0 else 1.0
    beta_t = 1 - ab[t_idx] / ab_prev
    return (1 - ab_prev) / (1 - ab[t_idx]) * beta_t


def ddpm_step(x_t: FloatArray, eps_hat: FloatArray, t_idx: int, prev_idx: int, ab: FloatArray,
              z: FloatArray) -> FloatArray:
    """One ancestral step from index t_idx to prev_idx (prev_idx = t_idx - 1 for the full chain; -1 means x_0)."""
    ab_prev = ab[prev_idx] if prev_idx >= 0 else 1.0
    alpha_t = ab[t_idx] / ab_prev  # the effective alpha of this (possibly strided) step
    beta_t = 1 - alpha_t
    mean = (x_t - beta_t / np.sqrt(1 - ab[t_idx]) * eps_hat) / np.sqrt(alpha_t)
    sigma = np.sqrt(posterior_var(t_idx, ab, prev_idx)) if prev_idx >= 0 else 0.0
    return mean + sigma * z


x_t_chk = rng.normal(size=(4, 2))
eps_chk = rng.normal(size=(4, 2))
for t_idx, prev_idx, n_inf in [(500, 499, T_STEPS), (990, 980, 100), (10, 0, 100)]:
    if n_inf != T_STEPS:
        sched.set_timesteps(n_inf)  # "leading" spacing: 990, 980, ..., 0
    gen = torch.Generator().manual_seed(7)
    theirs = sched.step(torch.tensor(eps_chk, dtype=torch.float32), t_idx, torch.tensor(x_t_chk, dtype=torch.float32),
                        generator=gen).prev_sample.numpy()
    z = torch.randn((4, 2), generator=torch.Generator().manual_seed(7)).numpy()  # the noise diffusers drew
    mine = ddpm_step(x_t_chk, eps_chk, t_idx, prev_idx, alpha_bars, z)
    np.testing.assert_allclose(mine, theirs, rtol=1e-4, atol=1e-5)  # float32 inside diffusers
    print(f"step t index {t_idx} -> {prev_idx} ({n_inf} sampling steps): my step matches DDPMScheduler.step: OK")

# %%
# The forward process in closed form equals running the one-step noising t times.
section("forward process: closed form versus t single steps")
x0_vec = np.array([1.5, -0.5])
n_chains = 20_000
x = np.tile(x0_vec, (n_chains, 1))  # (n_chains, 2)
checks = {}
for t in range(1, T_STEPS + 1):
    x = np.sqrt(alphas[t - 1]) * x + np.sqrt(betas[t - 1]) * rng.normal(size=x.shape)  # q(x_t | x_{t-1})
    if t in (10, 100, 500, 1000):
        checks[t] = (x.mean(axis=0), x.var(axis=0))
for t, (m, v) in checks.items():
    print(f"t = {t:4d}: iterated mean {m.round(3).tolist()} vs sqrt(alpha_bar) x0 "
          f"{(np.sqrt(alpha_bars[t - 1]) * x0_vec).round(3).tolist()}; variance {v.round(3).tolist()} vs "
          f"1 - alpha_bar {1 - alpha_bars[t - 1]:.3f}")

# %%
# Stage 1 data: two moons, standardized so each coordinate has mean 0 and variance 1 (the scale of the noise).
section("stage 1: data, two moons")
X_moons, _ = make_moons(n_samples=20_000, noise=0.05, random_state=SEED)
m_mu, m_sd = X_moons.mean(axis=0), X_moons.std(axis=0)
X_moons = (X_moons - m_mu) / m_sd
X_ref, _ = make_moons(n_samples=4_000, noise=0.05, random_state=SEED + 1)  # a fresh sample to measure against
X_ref = (X_ref - m_mu) / m_sd
print(f"training points {X_moons.shape}, mean {X_moons.mean(0).round(3).tolist()}, std {X_moons.std(0).round(3).tolist()}")


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of integer timesteps (F1.2's positional encoding, with t as the position). (B,) -> (B, dim)."""
    half = dim // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)  # (half,)
    angles = t.float()[:, None] * freq[None, :]  # (B, half)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class ToyDenoiser(nn.Module):
    """eps_theta(x_t, t): x_t (B, 2), t (B,) integer index -> predicted noise (B, 2)."""

    def __init__(self, hidden: int = 128, t_dim: int = 32) -> None:
        super().__init__()
        self.t_dim = t_dim
        self.net = nn.Sequential(nn.Linear(2 + t_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, time_embedding(t, self.t_dim)], dim=1))


def train_denoiser(model: nn.Module, data: torch.Tensor, T: int, steps: int, batch: int, lr: float,
                   log_every: int = 0) -> list[float]:
    """DDPM training (Algorithm 1): random t, closed-form x_t, MSE between true and predicted noise."""
    ab = torch.tensor(linear_schedule(T)[2], dtype=torch.float32)  # (T,)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(SEED)
    losses, run = [], 0.0
    for step in range(1, steps + 1):
        x0 = data[torch.randint(0, len(data), (batch,), generator=gen)]
        t = torch.randint(0, T, (batch,), generator=gen)  # index t - 1 for math t = 1..T
        eps = torch.randn(x0.shape, generator=gen)
        ab_t = ab[t].view(-1, *([1] * (x0.dim() - 1)))  # broadcast over the data dimensions
        x_t = ab_t.sqrt() * x0 + (1 - ab_t).sqrt() * eps
        loss = F.mse_loss(model(x_t, t), eps)
        opt.zero_grad()
        loss.backward()
        opt.step()
        run += loss.item()
        if log_every and step % log_every == 0:
            losses.append(run / log_every)
            run = 0.0
    return losses


@torch.no_grad()
def sample(model: nn.Module, shape: tuple[int, ...], T: int, n_steps: int | None = None, seed: int = SEED,
           keep: tuple[int, ...] = ()) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Ancestral sampling (Algorithm 2), optionally on an evenly strided subset of n_steps of the T timesteps."""
    ab = linear_schedule(T)[2]
    n_steps = n_steps or T
    stride = T // n_steps
    idxs = list(range(0, T, stride))[::-1]  # e.g. 990, 980, ..., 0 for T = 1000, n_steps = 100
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=gen)  # x_T ~ N(0, I)
    trajectory = {}
    for i, t_idx in enumerate(idxs):
        prev_idx = idxs[i + 1] if i + 1 < len(idxs) else -1
        eps_hat = model(x, torch.full((shape[0],), t_idx, dtype=torch.long))
        z = torch.randn(shape, generator=gen) if prev_idx >= 0 else torch.zeros(shape)
        x = torch.tensor(ddpm_step(x.numpy().astype(np.float64), eps_hat.numpy().astype(np.float64), t_idx, prev_idx,
                                   ab, z.numpy().astype(np.float64)), dtype=torch.float32)
        if t_idx in keep:
            trajectory[t_idx] = x.clone()
    return x, trajectory


def moons_quality(x: FloatArray) -> str:
    """Distances in standardized units: samples to the nearest real point (precision), real to nearest sample (recall)."""
    d_prec = NearestNeighbors(n_neighbors=1).fit(X_ref).kneighbors(x)[0].mean()
    d_rec = NearestNeighbors(n_neighbors=1).fit(x).kneighbors(X_ref[:len(x)])[0].mean()
    return f"sample->real {d_prec:.4f}, real->sample {d_rec:.4f}"


# %%
section("stage 1: a DDPM on two moons")
data_moons = torch.tensor(X_moons, dtype=torch.float32)
print(f"baselines (2,000 points): real vs real {moons_quality(X_moons[:2000])}; "
      f"Gaussian noise {moons_quality(rng.normal(size=(2000, 2)))}")
toy_models = {}
for T in (1000, 100):
    torch.manual_seed(SEED)
    toy = ToyDenoiser()
    t_fit = time.perf_counter()
    curve = train_denoiser(toy, data_moons, T, TOY_TRAIN_STEPS, batch=512, lr=2e-3, log_every=1000)
    toy_models[T] = toy.eval()
    print(f"T = {T:4d}: trained {TOY_TRAIN_STEPS} steps, loss every 1,000 steps {' '.join(f'{v:.3f}' for v in curve)}")
    print(f"~ trained in {time.perf_counter() - t_fit:.0f} s")
print(f"parameters: {sum(p.numel() for p in toy_models[1000].parameters()):,}")
for T in (1000, 100):  # the same beta range over fewer steps destroys less of the signal
    ab_last = linear_schedule(T)[2][-1]
    print(f"T = {T:4d}: alpha_bar_T = {ab_last:.2e}, signal weight at the last step {np.sqrt(ab_last):.3f}")
keep_toy = (999, 750, 500, 250, 100, 0)
for T, n_steps in [(1000, None), (1000, 100), (1000, 10), (100, None)]:
    t_s = time.perf_counter()
    xs, traj_toy = sample(toy_models[T], (2000, 2), T, n_steps, keep=keep_toy if (T, n_steps) == (1000, None) else ())
    if (T, n_steps) == (1000, None):
        traj_moons = traj_toy
    print(f"trained with T = {T:4d}, sampled with {n_steps or T:4d} network calls: {moons_quality(xs.numpy())}")
    print(f"~ sampled in {time.perf_counter() - t_s:.1f} s")

# %%
# Stage 2 data: MNIST in [-1, 1].
section("stage 2: data, MNIST")
mn_tr = torchvision.datasets.MNIST(DATA / "mnist", train=True, download=True)
mn_te = torchvision.datasets.MNIST(DATA / "mnist", train=False, download=True)
idx = rng.permutation(len(mn_tr))[:N_IMAGES]
X_img = (mn_tr.data[idx].float() / 255 * 2 - 1).unsqueeze(1)  # (N, 1, 28, 28) in [-1, 1]
print(f"source: torchvision.datasets.MNIST -> data/mnist; images {tuple(X_img.shape)} in "
      f"[{X_img.min():.0f}, {X_img.max():.0f}]")

# %%
# A small U-Net: D2.4's encoder-decoder with skips, plus a timestep embedding added inside every block.
section("stage 2: a small U-Net denoiser")


class ResBlock(nn.Module):
    """Two 3x3 convs with GroupNorm and SiLU; the time embedding is added after the first. (B, c_in, H, W) -> (B, c_out, H, W)."""

    def __init__(self, c_in: int, c_out: int, t_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, c_out)
        self.t_proj = nn.Linear(t_dim, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, c_out)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.t_proj(temb)[:, :, None, None]  # (B, c_out, 1, 1): the same shift at every pixel
        h = F.silu(self.norm2(self.conv2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """eps_theta(x_t, t): x_t (B, 1, 28, 28), t (B,) -> predicted noise (B, 1, 28, 28)."""

    def __init__(self, c: int = BASE_CH, t_dim: int = 128) -> None:
        super().__init__()
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.inc = nn.Conv2d(1, c, 3, padding=1)
        self.down1 = ResBlock(c, c, t_dim)  # 28x28
        self.pool1 = nn.Conv2d(c, c, 3, stride=2, padding=1)  # -> 14x14
        self.down2 = ResBlock(c, 2 * c, t_dim)  # 14x14
        self.pool2 = nn.Conv2d(2 * c, 2 * c, 3, stride=2, padding=1)  # -> 7x7
        self.mid = ResBlock(2 * c, 2 * c, t_dim)  # 7x7
        self.up2 = nn.ConvTranspose2d(2 * c, 2 * c, 4, stride=2, padding=1)  # -> 14x14
        self.dec2 = ResBlock(4 * c, 2 * c, t_dim)  # after concatenating down2's output
        self.up1 = nn.ConvTranspose2d(2 * c, c, 4, stride=2, padding=1)  # -> 28x28
        self.dec1 = ResBlock(2 * c, c, t_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.t_mlp(time_embedding(t, self.t_dim))  # (B, t_dim)
        s1 = self.down1(self.inc(x), temb)  # (B, c, 28, 28)
        s2 = self.down2(self.pool1(s1), temb)  # (B, 2c, 14, 14)
        h = self.mid(self.pool2(s2), temb)  # (B, 2c, 7, 7)
        h = self.dec2(torch.cat([self.up2(h), s2], dim=1), temb)  # (B, 2c, 14, 14)
        h = self.dec1(torch.cat([self.up1(h), s1], dim=1), temb)  # (B, c, 28, 28)
        return self.out(h)  # (B, 1, 28, 28)


torch.manual_seed(SEED)
unet = UNet().to(DEVICE)
with torch.no_grad():
    probe = unet(torch.zeros(2, 1, 28, 28), torch.tensor([0, 999]))
assert probe.shape == (2, 1, 28, 28), probe.shape
print(f"U-Net parameters: {sum(p.numel() for p in unet.parameters()):,}; output shape {tuple(probe.shape)}")


def train_unet(model: UNet, steps: int) -> list[float]:
    """Algorithm 1 on images, with optional fp16 autocast and an EMA copy on the GPU (GPU_SCALE)."""
    ab = torch.tensor(alpha_bars, dtype=torch.float32, device=DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3 if not GPU_SCALE else 2e-4)
    sched_lr = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]["lr"], total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=USE_AMP)
    gen = torch.Generator().manual_seed(SEED)
    log, run = [], 0.0
    for step in range(1, steps + 1):
        x0 = X_img[torch.randint(0, len(X_img), (IMG_BATCH,), generator=gen)].to(DEVICE)
        t = torch.randint(0, T_STEPS, (IMG_BATCH,), generator=gen).to(DEVICE)
        eps = torch.randn(x0.shape, generator=gen).to(DEVICE)
        ab_t = ab[t].view(-1, 1, 1, 1)
        x_t = ab_t.sqrt() * x0 + (1 - ab_t).sqrt() * eps
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
            loss = F.mse_loss(model(x_t, t), eps)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched_lr.step()
        if EMA_DECAY > 0:
            with torch.no_grad():
                for p_ema, p in zip(ema.parameters(), model.parameters()):
                    p_ema.mul_(EMA_DECAY).add_(p, alpha=1 - EMA_DECAY)
        run += loss.item()
        if step % 200 == 0:
            log.append(run / 200)
            run = 0.0
    return log


ema = UNet().to(DEVICE)
ema.load_state_dict(unet.state_dict())
t_fit = time.perf_counter()
img_curve = train_unet(unet, IMG_TRAIN_STEPS)
print(f"~ trained {IMG_TRAIN_STEPS} steps of batch {IMG_BATCH} in {time.perf_counter() - t_fit:.0f} s")
print(f"training loss (mean of each 200 steps): {' '.join(f'{v:.4f}' for v in img_curve)}")
sampler_model = (ema if EMA_DECAY > 0 else unet).eval().cpu()

# %%
# Sampling: the full 1,000-step chain and strided chains, judged by a pixel classifier.
section("stage 2: sampling, full and strided")
with warnings.catch_warnings():  # lbfgs stops at 300 iterations before full convergence; fine for a judge
    warnings.simplefilter("ignore", ConvergenceWarning)
    judge = LogisticRegression(max_iter=300).fit(((X_img.view(-1, 784) + 1) / 2).numpy(), mn_tr.targets[idx].numpy())
X_te01 = (mn_te.data[:2000].float() / 255).view(-1, 784).numpy()


def judge_report(imgs01: FloatArray) -> str:
    """Judge confidence and predicted-class histogram for images in [0, 1], shape (n, 784)."""
    proba = judge.predict_proba(imgs01)
    counts = np.bincount(proba.argmax(axis=1), minlength=10)
    return f"confidence mean {proba.max(axis=1).mean():.3f}, predicted classes {counts.tolist()}"


print(f"judge (logistic regression) test accuracy {judge.score(X_te01, mn_te.targets[:2000].numpy()):.4f}; "
      f"real test digits: {judge_report(X_te01)}")
N_SAMPLES = 64
keep_img = (999, 899, 799, 699, 599, 499, 399, 299, 199, 99, 0)
results = {}
for n_steps in (1000, 100, 20):
    t_s = time.perf_counter()
    imgs, traj = sample(sampler_model, (N_SAMPLES, 1, 28, 28), T_STEPS, n_steps,
                        keep=keep_img if n_steps == 1000 else ())
    secs = time.perf_counter() - t_s
    imgs01 = ((imgs.clamp(-1, 1) + 1) / 2).view(-1, 784).numpy()
    results[n_steps] = (imgs, traj)
    print(f"{n_steps:4d} network calls: {judge_report(imgs01)}; pixels outside [-1, 1] before clipping "
          f"{(imgs.abs() > 1).float().mean():.1%}")
    print(f"~ sampled {N_SAMPLES} images in {secs:.1f} s ({secs / N_SAMPLES * 1000:.0f} ms per image)")

# %%
# Key plot: two moons forward and reverse (top), image denoising trajectories (bottom).
fig = plt.figure(figsize=(12, 7.6), dpi=100)
gs = fig.add_gridspec(3, len(keep_img))
shows = [(0, "x_0 data"), (99, "t = 100"), (249, "t = 250"), (499, "t = 500"), (999, "t = 1000")]
x0_t = torch.tensor(X_moons[:2000], dtype=torch.float32)
for c, (t_idx, title) in enumerate(shows):
    ax = fig.add_subplot(gs[0, 2 * c : 2 * c + 2])
    if t_idx == 0:
        pts = X_moons[:2000]
    else:
        noise = torch.randn(x0_t.shape, generator=torch.Generator().manual_seed(1))
        pts = (math.sqrt(alpha_bars[t_idx]) * x0_t + math.sqrt(1 - alpha_bars[t_idx]) * noise).numpy()
    ax.scatter(pts[:, 0], pts[:, 1], s=2, c="tab:blue", marker="o")
    ax.set(xlim=(-3.5, 3.5), ylim=(-3.5, 3.5), xticks=[], yticks=[], aspect="equal",
           title=f"forward: {title}" if c else "data")
rev = [(999, "t = 999"), (500, "t = 500"), (250, "t = 250"), (100, "t = 100"), (0, "sample")]
for c, (t_idx, title) in enumerate(rev):
    ax = fig.add_subplot(gs[1, 2 * c : 2 * c + 2])
    pts = traj_moons[min(traj_moons, key=lambda k: abs(k - t_idx))].numpy()
    ax.scatter(pts[:, 0], pts[:, 1], s=2, c="tab:orange", marker="x")
    ax.set(xlim=(-3.5, 3.5), ylim=(-3.5, 3.5), xticks=[], yticks=[], aspect="equal", title=f"reverse: {title}")
traj_img = results[1000][1]
inner = gs[2, :].subgridspec(4, len(keep_img), wspace=0.02, hspace=0.02)
for r in range(4):
    for c, t_idx in enumerate(keep_img):
        ax = fig.add_subplot(inner[r, c])
        ax.imshow(traj_img[t_idx][r, 0].clamp(-1, 1).numpy(), cmap="gray", vmin=-1, vmax=1)
        ax.set(xticks=[], yticks=[])
        if r == 0:
            ax.set_title(f"t={t_idx}", fontsize=7)  # x_t after the step that produced it
fig.suptitle("Forward: data dissolves into a Gaussian. Reverse: the trained denoiser walks noise back to data,\n"
             "on 2-D points (middle) and on 28x28 digits (bottom, 1,000 network calls per image)", fontsize=10)
key_path = IMG / "g1_4_forward_reverse_trajectory.png"
fig.savefig(key_path, dpi=70, bbox_inches="tight")
plt.show()
plt.close(fig)
grid = torch.cat([results[n][0][:16] for n in (1000, 100, 20)])
fig, axes = plt.subplots(3, 16, figsize=(12, 2.6), dpi=100)
for i, ax in enumerate(axes.ravel()):
    ax.imshow(grid[i, 0].clamp(-1, 1).numpy(), cmap="gray", vmin=-1, vmax=1)
    ax.set(xticks=[], yticks=[])
for r, n in enumerate((1000, 100, 20)):
    axes[r, 0].set_ylabel(f"{n} steps", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "samples_by_steps.png", dpi=100, bbox_inches="tight")
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()} and {(OUT / 'samples_by_steps.png').relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Train the U-Net to predict x_0 instead of eps (loss ||x_0 - x0_hat||^2) and sample with x_0-parameterized steps.
# - Use sigma_t^2 = beta_t instead of beta_tilde in the sampler. Do samples change on the moons?
# - Replace the linear schedule by the cosine schedule (Nichol and Dhariwal 2021) and plot alpha_bar_t for both.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
