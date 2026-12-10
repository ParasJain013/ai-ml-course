# %% [markdown]
# # G2.4 Latent diffusion, text conditioning and classifier-free guidance; [RAI] deepfakes and watermarking — lab
# Lesson: lessons/G/g2_4_latent_diffusion_guidance.md
# Run: uv run python labs/G/g2_4_latent_diffusion_guidance.py   (CPU, defaults: ~4.5 min; needs MNIST, ~30 MB,
#      downloaded into data/mnist if missing; no pretrained weights)
# GPU: helpful (GPU_SCALE: a wider U-Net trained 20,000 steps; the optional Stable Diffusion sweep is in the lesson)

# %%
from __future__ import annotations

import io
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
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from diffusers.utils import logging as diffusers_logging
from PIL import Image
from scipy.fft import dctn, idctn
from scipy.ndimage import median_filter
from torch import nn

diffusers_logging.set_verbosity_error()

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
OUT = ROOT / "outputs" / "g2_4"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "G" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min.
GPU_SCALE = False
T_STEPS = 1000  # diffusion steps (in this lesson only, T is the number of diffusion steps, not a sequence length)
BETA_1, BETA_T = 1e-4, 0.02
N_IMAGES = 60_000 if GPU_SCALE else 20_000
PIX_TRAIN_STEPS = 20_000 if GPU_SCALE else 2_000
PIX_BATCH = 128 if GPU_SCALE else 64
BASE_CH = 64 if GPU_SCALE else 16
P_UNCOND = 0.1  # share of training examples whose label is replaced by the null class
NULL = 10  # the null ("no condition") class id
SAMPLE_STEPS = 50  # strided ancestral sampler (G1.4); 100 or more on a GPU
N_PER_CLASS = 10  # samples per class for each guidance weight
GUIDANCE = (0.0, 1.0, 3.0, 7.0)
VAE_EPOCHS = 30 if GPU_SCALE else 8
LAT_TRAIN_STEPS = 20_000 if GPU_SCALE else 4_000
torch.set_num_threads(8)
print(f"~ torch {torch.__version__}, torchvision {torchvision.__version__}, device {DEVICE}")

# %%
# Worked example by hand: one guided noise prediction, the compression of a latent space, cross-attention shapes.
section("worked example by hand")


def cfg(eps_uncond: FloatArray, eps_cond: FloatArray, w: float) -> FloatArray:
    """Classifier-free guidance: eps_hat = eps(x, null) + w * (eps(x, c) - eps(x, null)). Any shape -> same shape."""
    return eps_uncond + w * (eps_cond - eps_uncond)


e_u, e_c = np.array([0.2, -0.1]), np.array([0.5, 0.3])
print(f"eps_uncond = {e_u.tolist()}, eps_cond = {e_c.tolist()}, difference (the 'condition direction') = "
      f"{(e_c - e_u).round(2).tolist()}")
for w in GUIDANCE:
    g = cfg(e_u, e_c, w)
    print(f"w = {w:3.0f}: eps_hat = {g.round(2).tolist()}  (length {np.linalg.norm(g):.3f})")
print(f"Stable-Diffusion-style VAE: 512x512x3 = {512 * 512 * 3:,} values -> latent 64x64x4 = {64 * 64 * 4:,}: "
      f"{512 * 512 * 3 / (64 * 64 * 4):.0f}x fewer")
print(f"this lab's VAE: 28x28x1 = 784 values -> 16 latent values: {784 / 16:.0f}x fewer")
print(f"cross-attention at a 64x64 latent: queries (4096, d) from the image, keys/values (77, d) from the text -> "
      f"score matrix (4096, 77) = {4096 * 77:,} entries per head")
print(f"guided sampling with 50 steps: 50 x 2 = {50 * 2} network calls (conditional + unconditional each step)")

# %%
# A real latent-diffusion pipeline's parts, built from small configs (random weights, no download), to read the shapes.
section("a latent-diffusion pipeline's components, in diffusers")
torch.manual_seed(SEED)
vae_sd = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, layers_per_block=1,
                       down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
                       block_out_channels=(32, 32, 64, 64), norm_num_groups=32).eval()
unet_sd = UNet2DConditionModel(sample_size=32, in_channels=4, out_channels=4, layers_per_block=1,
                               block_out_channels=(32, 64), down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                               up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=64,
                               attention_head_dim=8, norm_num_groups=32).eval()
ddim = DDIMScheduler(num_train_timesteps=1000, beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012)
ddim.set_timesteps(50)
with torch.no_grad():
    image = torch.randn(1, 3, 256, 256)
    latent = vae_sd.encode(image).latent_dist.sample()  # (1, 4, 32, 32)
    text_states = torch.randn(1, 77, 64)  # what a text encoder outputs: one vector per prompt token
    eps = unet_sd(latent, 999, encoder_hidden_states=text_states).sample
    decoded = vae_sd.decode(latent).sample
print(f"VAE (AutoencoderKL): image {tuple(image.shape)} -> latent {tuple(latent.shape)} (8x smaller per side) -> "
      f"decoded {tuple(decoded.shape)}")
print(f"denoiser (UNet2DConditionModel): latent {tuple(latent.shape)} + timestep + text states "
      f"{tuple(text_states.shape)} -> predicted noise {tuple(eps.shape)}")
n_xattn = sum(1 for n, _ in unet_sd.named_modules() if n.endswith("attn2"))
print(f"cross-attention layers (attn2) in this small U-Net: {n_xattn}; scheduler: DDIM, 50 of 1000 steps, first "
      f"timesteps {ddim.timesteps[:3].tolist()}")

# %%
# Data: MNIST in [-1, 1] for the pixel model, [0, 1] for the VAE.
section("data: MNIST")
mn_tr = torchvision.datasets.MNIST(DATA / "mnist", train=True, download=True)
mn_te = torchvision.datasets.MNIST(DATA / "mnist", train=False, download=True)
print("source: torchvision.datasets.MNIST -> data/mnist")
idx = rng.permutation(len(mn_tr))[:N_IMAGES]
X01 = (mn_tr.data[idx].float() / 255).unsqueeze(1)  # (N, 1, 28, 28) in [0, 1]
X_pm = X01 * 2 - 1  # (N, 1, 28, 28) in [-1, 1]
y_img = mn_tr.targets[idx]
X01_te = (mn_te.data[:2000].float() / 255).unsqueeze(1)
y_te = mn_te.targets[:2000]
print(f"train images {tuple(X_pm.shape)}, class counts {torch.bincount(y_img).tolist()}")

# %%
# The judge: a small CNN classifier trained on real digits (the role of your P10 classifier).
section("the judge: a CNN classifier on real digits")
torch.manual_seed(SEED)
judge = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                      nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                      nn.Linear(64 * 7 * 7, 10))
j_opt = torch.optim.Adam(judge.parameters(), lr=1e-3)
g_j = torch.Generator().manual_seed(SEED)
for _ in range(2):
    perm = torch.randperm(N_IMAGES, generator=g_j)
    for b in range(0, N_IMAGES, 128):
        bi = perm[b : b + 128]
        loss = F.cross_entropy(judge(X01[bi]), y_img[bi])
        j_opt.zero_grad()
        loss.backward()
        j_opt.step()
judge.eval()


@torch.no_grad()
def judge_scores(imgs01: torch.Tensor, labels: torch.Tensor) -> tuple[float, float, float]:
    """(on-class accuracy, mean prediction entropy in nats, within-class diversity) for images in [0, 1]."""
    p = F.softmax(judge(imgs01), dim=1)
    acc = (p.argmax(1) == labels).float().mean().item()
    ent = -(p * p.clamp_min(1e-12).log()).sum(1).mean().item()
    flat = imgs01.view(len(imgs01), -1)
    div = np.mean([torch.pdist(flat[labels == c]).mean().item() for c in labels.unique()])  # mean pixel L2 distance
    return acc, ent, div


ref = torch.cat([torch.nonzero(y_te == c).flatten()[:N_PER_CLASS] for c in range(10)])
acc_r, ent_r, div_r = judge_scores(X01_te[ref], y_te[ref])
print(f"judge accuracy on 2,000 test digits {judge_scores(X01_te, y_te)[0]:.4f}")
print(f"real test digits, {N_PER_CLASS} per class: on-class accuracy {acc_r:.3f}, entropy {ent_r:.3f} nats, "
      f"within-class diversity {div_r:.2f}")

# %%
# Classifier-free guidance on our own model: G1.4's U-Net plus a class embedding, label dropped 10% of the time.
section("a class-conditional pixel DDPM with label dropout")


def linear_schedule(T: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """beta_t, alpha_t, alpha_bar_t for t = 1..T at index t - 1 (from labs/G/g1_4_diffusion_ddpm.py)."""
    betas = np.linspace(BETA_1, BETA_T, T)
    return betas, 1 - betas, np.cumprod(1 - betas)


ALPHA_BARS = linear_schedule(T_STEPS)[2]


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of integer timesteps (from labs/G/g1_4_diffusion_ddpm.py). (B,) -> (B, dim)."""
    half = dim // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    angles = t.float()[:, None] * freq[None, :]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class ResBlock(nn.Module):
    """From labs/G/g1_4_diffusion_ddpm.py. (B, c_in, H, W), cond (B, t_dim) -> (B, c_out, H, W)."""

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
        h = h + self.t_proj(temb)[:, :, None, None]
        h = F.silu(self.norm2(self.conv2(h)))
        return h + self.skip(x)


class CondUNet(nn.Module):
    """eps_theta(x_t, t, c): x_t (B, 1, 28, 28), t (B,), c (B,) class id with 10 = null -> (B, 1, 28, 28)."""

    def __init__(self, c: int = BASE_CH, t_dim: int = 128) -> None:
        super().__init__()
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.class_emb = nn.Embedding(11, t_dim)  # 10 digits + the null class: the only change from G1.4
        self.inc = nn.Conv2d(1, c, 3, padding=1)
        self.down1, self.pool1 = ResBlock(c, c, t_dim), nn.Conv2d(c, c, 3, stride=2, padding=1)
        self.down2, self.pool2 = ResBlock(c, 2 * c, t_dim), nn.Conv2d(2 * c, 2 * c, 3, stride=2, padding=1)
        self.mid = ResBlock(2 * c, 2 * c, t_dim)
        self.up2, self.dec2 = nn.ConvTranspose2d(2 * c, 2 * c, 4, stride=2, padding=1), ResBlock(4 * c, 2 * c, t_dim)
        self.up1, self.dec1 = nn.ConvTranspose2d(2 * c, c, 4, stride=2, padding=1), ResBlock(2 * c, c, t_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, x: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        emb = self.t_mlp(time_embedding(t, self.t_dim)) + self.class_emb(c)  # (B, t_dim): "when" + "what"
        s1 = self.down1(self.inc(x), emb)
        s2 = self.down2(self.pool1(s1), emb)
        h = self.mid(self.pool2(s2), emb)
        h = self.dec2(torch.cat([self.up2(h), s2], dim=1), emb)
        h = self.dec1(torch.cat([self.up1(h), s1], dim=1), emb)
        return self.out(h)


def train_conditional(model: nn.Module, data: torch.Tensor, labels: torch.Tensor, steps: int, batch: int,
                      lr: float, log_every: int) -> list[float]:
    """Algorithm 1 of DDPM with the label replaced by NULL with probability P_UNCOND (the CFG training trick)."""
    ab = torch.tensor(ALPHA_BARS, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    gen = torch.Generator().manual_seed(SEED)
    log, run = [], 0.0
    for step in range(1, steps + 1):
        bi = torch.randint(0, len(data), (batch,), generator=gen)
        x0, c = data[bi], labels[bi].clone()
        c[torch.rand(batch, generator=gen) < P_UNCOND] = NULL  # one model learns both p(x | c) and p(x)
        t = torch.randint(0, T_STEPS, (batch,), generator=gen)
        eps = torch.randn(x0.shape, generator=gen)
        ab_t = ab[t].view(-1, *([1] * (x0.dim() - 1)))
        loss = F.mse_loss(model(ab_t.sqrt() * x0 + (1 - ab_t).sqrt() * eps, t, c), eps)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run += loss.item()
        if step % log_every == 0:
            log.append(run / log_every)
            run = 0.0
    return log


@torch.no_grad()
def sample_cfg(model: nn.Module, labels: torch.Tensor, shape: tuple[int, ...], w: float, n_steps: int = SAMPLE_STEPS,
               seed: int = SEED) -> torch.Tensor:
    """Strided ancestral sampling (G1.4) with the guided noise estimate; one batched call for cond and uncond."""
    stride = T_STEPS // n_steps
    idxs = list(range(0, T_STEPS, stride))[::-1]
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=gen)
    null = torch.full_like(labels, NULL)
    for i, t_idx in enumerate(idxs):
        prev = idxs[i + 1] if i + 1 < len(idxs) else -1
        tt = torch.full((2 * len(labels),), t_idx, dtype=torch.long)
        e_c, e_u = model(torch.cat([x, x]), tt, torch.cat([labels, null])).chunk(2)
        eps_hat = e_u + w * (e_c - e_u)  # the cfg() formula, on tensors
        ab_t = ALPHA_BARS[t_idx]
        ab_p = ALPHA_BARS[prev] if prev >= 0 else 1.0
        alpha = ab_t / ab_p  # effective alpha of the strided step
        mean = (x - (1 - alpha) / math.sqrt(1 - ab_t) * eps_hat) / math.sqrt(alpha)
        if prev >= 0:
            sigma = math.sqrt((1 - ab_p) / (1 - ab_t) * (1 - alpha))
            x = mean + sigma * torch.randn(shape, generator=gen)
        else:
            x = mean
    return x


torch.manual_seed(SEED)
unet = CondUNet()
print(f"conditional U-Net parameters {sum(p.numel() for p in unet.parameters()):,} "
      f"(class embedding {unet.class_emb.weight.numel():,})")
t_fit = time.perf_counter()
pix_log = train_conditional(unet, X_pm, y_img, PIX_TRAIN_STEPS, PIX_BATCH, lr=2e-3, log_every=PIX_TRAIN_STEPS // 5)
pix_train_s = time.perf_counter() - t_fit
unet.eval()
print(f"~ trained {PIX_TRAIN_STEPS} steps of batch {PIX_BATCH} in {pix_train_s:.0f} s")
print(f"training loss (mean of each fifth of training): {' '.join(f'{v:.4f}' for v in pix_log)}")

# %%
section("guidance weight sweep")
labels = torch.arange(10).repeat_interleave(N_PER_CLASS)  # (100,)
with torch.no_grad():
    x_a = torch.randn(3, 1, 28, 28)
    t_a, c_a = torch.tensor([500, 500, 500]), torch.tensor([3, 3, 3])
    e_c_chk, e_u_chk = unet(x_a, t_a, c_a), unet(x_a, t_a, torch.full_like(c_a, NULL))
torch.testing.assert_close(cfg(e_u_chk, e_c_chk, 1.0), e_c_chk)
torch.testing.assert_close(cfg(e_u_chk, e_c_chk, 0.0), e_u_chk)
print("checks: w = 1 gives the conditional prediction, w = 0 the unconditional one: OK")
grids = {}
pix_sample_s = 0.0
for w in GUIDANCE:
    t_s = time.perf_counter()
    imgs = sample_cfg(unet, labels, (len(labels), 1, 28, 28), w)  # same seed, so the same starting noise for every w
    pix_sample_s = time.perf_counter() - t_s
    imgs01 = (imgs.clamp(-1, 1) + 1) / 2
    grids[w] = imgs01
    acc, ent, div = judge_scores(imgs01, labels)
    print(f"w = {w:3.0f}: on-class accuracy {acc:.3f}, entropy {ent:.3f} nats, within-class diversity {div:.2f}; "
          f"pixels outside [-1, 1] before clipping {(imgs.abs() > 1).float().mean():.1%}")
    print(f"~ {len(labels)} samples, {SAMPLE_STEPS} steps x 2 network calls, in {pix_sample_s:.1f} s")

# %%
# A tiny latent diffusion: G1.2's VAE compresses digits to 16 numbers; a small MLP denoises in that space.
section("a tiny latent diffusion")


class VAE(nn.Module):
    """From labs/G/g1_2_vae.py: x (B, 784) -> mu, log_var (B, k) -> z -> logits (B, 784)."""

    def __init__(self, k: int = 16, hidden: int = 400) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(784, hidden), nn.ReLU())
        self.mu, self.log_var = nn.Linear(hidden, k), nn.Linear(hidden, k)
        self.dec = nn.Sequential(nn.Linear(k, hidden), nn.ReLU(), nn.Linear(hidden, 784))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        mu, log_var = self.mu(h), self.log_var(h)
        z = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)
        return self.dec(z), mu, log_var


torch.manual_seed(SEED)
vae = VAE()
v_opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
X_flat = X01.view(-1, 784)
g_v = torch.Generator().manual_seed(SEED)
t_fit = time.perf_counter()
for _ in range(VAE_EPOCHS):
    perm = torch.randperm(N_IMAGES, generator=g_v)
    for b in range(0, N_IMAGES, 128):
        xb = X_flat[perm[b : b + 128]]
        logits, mu, lv = vae(xb)
        rec = F.binary_cross_entropy_with_logits(logits, xb, reduction="none").sum(1)
        kl = 0.5 * (mu**2 + lv.exp() - lv - 1).sum(1)
        loss = (rec + kl).mean()
        v_opt.zero_grad()
        loss.backward()
        v_opt.step()
vae_train_s = time.perf_counter() - t_fit
vae.eval()
with torch.no_grad():
    Z = vae.mu(vae.enc(X_flat))  # (N, 16): the latent "images" the denoiser is trained on (posterior means)
    z_scale = Z.std().item()
    Z_s = Z / z_scale  # one global scale, like Stable Diffusion's latent scaling factor, so the latents have std 1
    rec_te = torch.sigmoid(vae.dec(vae.mu(vae.enc(X01_te[ref].view(-1, 784))))).view(-1, 1, 28, 28)
print(f"~ VAE trained {VAE_EPOCHS} epochs in {vae_train_s:.0f} s")
print(f"latents {tuple(Z.shape)}, global std {z_scale:.3f} -> scaled to std {Z_s.std():.3f}; "
      f"per-dimension mean |mu| {Z_s.mean(0).abs().mean():.3f}")
acc_v, ent_v, div_v = judge_scores(rec_te, y_te[ref])
print(f"VAE reconstructions of real test digits (the ceiling for latent samples): on-class accuracy {acc_v:.3f}, "
      f"entropy {ent_v:.3f}, diversity {div_v:.2f}")


class LatentDenoiser(nn.Module):
    """eps_theta(z_t, t, c) on 16-d latents: z_t (B, 16), t (B,), c (B,) -> (B, 16). An MLP, not a U-Net."""

    def __init__(self, k: int = 16, hidden: int = 256, t_dim: int = 64) -> None:
        super().__init__()
        self.t_dim = t_dim
        self.class_emb = nn.Embedding(11, t_dim)
        self.net = nn.Sequential(nn.Linear(k + t_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, k))

    def forward(self, z: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, time_embedding(t, self.t_dim) + self.class_emb(c)], dim=1))


torch.manual_seed(SEED)
lat = LatentDenoiser()
t_fit = time.perf_counter()
lat_log = train_conditional(lat, Z_s, y_img, LAT_TRAIN_STEPS, 512, lr=2e-3, log_every=LAT_TRAIN_STEPS // 5)
lat_train_s = time.perf_counter() - t_fit
lat.eval()
print(f"latent denoiser parameters {sum(p.numel() for p in lat.parameters()):,}")
print(f"~ trained {LAT_TRAIN_STEPS} steps of batch 512 in {lat_train_s:.0f} s")
print(f"training loss (mean of each fifth of training): {' '.join(f'{v:.4f}' for v in lat_log)}")
lat_grids = {}
for w in (0.0, 3.0):
    t_s = time.perf_counter()
    with torch.no_grad():
        z0 = sample_cfg(lat, labels, (len(labels), 16), w) * z_scale  # undo the scaling before decoding
        imgs01 = torch.sigmoid(vae.dec(z0)).view(-1, 1, 28, 28)
    secs = time.perf_counter() - t_s
    lat_grids[w] = imgs01
    acc, ent, div = judge_scores(imgs01, labels)
    print(f"latent model, w = {w:.0f}: on-class accuracy {acc:.3f}, entropy {ent:.3f} nats, within-class diversity "
          f"{div:.2f}")
    print(f"~ {len(labels)} samples in {secs:.2f} s, including the VAE decoder")
print(f"~ training time: pixel U-Net {pix_train_s:.0f} s; latent route VAE {vae_train_s:.0f} s + denoiser "
      f"{lat_train_s:.0f} s; last pixel sampling run {pix_sample_s:.1f} s")
print(f"values the denoiser works on per image: pixel space 784, latent space 16 ({784 // 16}x fewer)")

# %%
# [RAI] Invisible watermarks on a generated image, and how they fail under everyday edits.
section("[RAI] watermarking a generated image")
tile = grids[3.0][:64].view(8, 8, 28, 28).permute(0, 2, 1, 3).reshape(224, 224)  # 8 x 8 grid of guided samples
# Rendered on a grey-to-light range, not pure black and white: with 0 and 255 everywhere, clipping would cut off
# half of any +- watermark (try it).
base = np.round(32 + tile.numpy() * 190).astype(np.uint8)  # (224, 224) uint8, a "generated image"
KEY = 1234  # the secret shared by the embedder and the detector
key_rng = np.random.default_rng(KEY)
PAYLOAD = key_rng.integers(0, 2, 64)  # 64 bits, e.g. a model id
PATTERN = key_rng.choice([-1.0, 1.0], size=base.shape)  # spread-spectrum carrier
u, v = np.meshgrid(np.arange(224), np.arange(224), indexing="ij")
BAND = (u + v >= 30) & (u + v <= 200)  # mid frequencies: invisible, and not the first to go in JPEG or resizing
ALPHA = 2.0  # strength in DCT units


def lsb_embed(img: np.ndarray) -> np.ndarray:
    """Write the payload, tiled over the image, into every pixel's least significant bit."""
    bits = PAYLOAD[np.arange(img.size).reshape(img.shape) % 64]
    return (img & 0xFE) | bits.astype(np.uint8)


def lsb_detect(img: np.ndarray) -> float:
    """Majority vote per payload bit over its copies -> share of the 64 bits recovered (0.5 = chance)."""
    pos = np.arange(img.size).reshape(img.shape) % 64
    votes = np.array([(img[pos == i] & 1).mean() for i in range(64)])
    return float(np.mean((votes > 0.5) == PAYLOAD))


def ss_embed(img: np.ndarray) -> np.ndarray:
    """Add +-ALPHA to the mid-frequency DCT coefficients, following the secret pattern (spread spectrum)."""
    D = dctn(img.astype(np.float64), norm="ortho")
    return np.clip(np.round(idctn(D + ALPHA * PATTERN * BAND, norm="ortho")), 0, 255).astype(np.uint8)


CARRIER = idctn(PATTERN * BAND, norm="ortho")  # the watermark's shape in pixel space, (224, 224)


def ss_detect(img: np.ndarray) -> float:
    """Blind detection: correlate the image's noise residual with the carrier -> z-score, about N(0, 1) if unmarked."""
    x = img.astype(np.float64)
    R = x - median_filter(x, size=3)  # remove most of the image content, keep fine texture (and the mark)
    return float((R * CARRIER).sum() / (R.std() * np.sqrt((CARRIER**2).sum())))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255**2 / mse))


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())))


def resize_half(img: np.ndarray) -> np.ndarray:
    small = Image.fromarray(img).resize((112, 112), Image.BILINEAR)
    return np.asarray(small.resize((224, 224), Image.BILINEAR))


def crop_shift(img: np.ndarray) -> np.ndarray:
    """Crop 8 pixels off the top and left, pad back to 224 x 224 (a small crop the detector does not know about)."""
    return np.pad(img[8:, 8:], ((0, 8), (0, 8)), mode="edge")


marked_lsb, marked_ss = lsb_embed(base), ss_embed(base)
print(f"PSNR of the marked images against the original: LSB {psnr(base, marked_lsb):.1f} dB, "
      f"spread spectrum {psnr(base, marked_ss):.1f} dB (above ~40 dB is invisible to the eye)")
null_z = [ss_detect(np.round(32 + mn_te.data[64 * i : 64 * i + 64].float().div(255).view(8, 8, 28, 28)
                               .permute(0, 2, 1, 3).reshape(224, 224).numpy() * 190).astype(np.uint8))
          for i in range(20)]  # 20 unmarked images (tiles of real test digits): the detector's false-alarm check
print(f"unmarked image: LSB bits recovered {lsb_detect(base):.3f}, spread-spectrum z {ss_detect(base):+.2f}; "
      f"20 other unmarked images: z from {min(null_z):+.2f} to {max(null_z):+.2f}")
print("detection rule: LSB bits >= 0.9 (chance is 0.5); spread-spectrum z >= 4")
EDITS = {"no edit": lambda im: im, "JPEG quality 90": lambda im: jpeg(im, 90), "JPEG quality 50": lambda im: jpeg(im, 50),
         "resize to half and back": resize_half, "crop 8 px and pad": crop_shift,
         "noise std 2": lambda im: np.clip(np.round(im + rng.normal(0, 2, im.shape)), 0, 255).astype(np.uint8)}
for name, edit in EDITS.items():
    b_lsb, z_ss = lsb_detect(edit(marked_lsb)), ss_detect(edit(marked_ss))
    print(f"{name:24s}: LSB bits {b_lsb:.3f} ({'detected' if b_lsb >= 0.9 else 'lost'}) | spread spectrum z "
          f"{z_ss:+6.2f} ({'detected' if z_ss >= 4 else 'lost'})")

# %%
# Key plot: the same starting noise sampled at four guidance weights, and the trade-off they show.
fig = plt.figure(figsize=(13, 5.4), dpi=100)
gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.5])
show = torch.cat([torch.arange(c * N_PER_CLASS, c * N_PER_CLASS + 4) for c in range(10)])  # 4 per class
for i, w in enumerate(GUIDANCE):
    ax = fig.add_subplot(gs[i])
    grid = grids[w][show].view(10, 4, 28, 28).permute(0, 2, 1, 3).reshape(280, 112)
    ax.imshow(grid.numpy(), cmap="gray", vmin=0, vmax=1)
    ax.set(xticks=[], yticks=np.arange(14, 280, 28), yticklabels=[str(c) for c in range(10)] if i == 0 else [],
           title=f"w = {w:.0f}")
    if i == 0:
        ax.set_ylabel("requested digit")
metrics = np.array([judge_scores(grids[w], labels) for w in GUIDANCE])
ax = fig.add_subplot(gs[4])
ax.plot(GUIDANCE, metrics[:, 0], "o-", label="on-class accuracy (judge)")
ax.plot(GUIDANCE, metrics[:, 1], "s--", label="prediction entropy (nats)")
ax.plot(GUIDANCE, metrics[:, 2] / div_r, "^:", label="diversity / real-data diversity")
ax.axhline(acc_r, color="gray", lw=0.8)
ax.set(xlabel="guidance weight w", ylabel="score", ylim=(0, 1.15),
       title="Higher w: more on-class and more confident,\nless varied")
ax.legend(loc="center right", fontsize=8)
ax.grid(alpha=0.3)
fig.suptitle("Classifier-free guidance on a CPU-trained class-conditional DDPM (same starting noise in every panel)",
             fontsize=11)
fig.tight_layout()
key_path = IMG / "g2_4_guidance_sweep.png"
fig.savefig(key_path, dpi=75, bbox_inches="tight")
plt.show()
plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(8, 4), dpi=100)
for ax, (name, g) in zip(axes, [("pixel DDPM, w = 3", grids[3.0]), ("latent DDPM + VAE decoder, w = 3", lat_grids[3.0])]):
    ax.imshow(g[show].view(10, 4, 28, 28).permute(0, 2, 1, 3).reshape(280, 112).numpy(), cmap="gray")
    ax.set(xticks=[], yticks=[], title=name)
fig.tight_layout()
fig.savefig(OUT / "pixel_vs_latent.png", dpi=100, bbox_inches="tight")
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()} and {(OUT / 'pixel_vs_latent.png').relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Train with P_UNCOND = 0 and sample with w = 3: what does the null class predict, and what do samples look like?
# - Guidance with a negative w, or "negative prompting": eps(x, c_bad) in place of eps(x, null).
# - Raise ALPHA until the spread-spectrum mark survives the crop. What PSNR does that cost? (It still fails: why?)

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
