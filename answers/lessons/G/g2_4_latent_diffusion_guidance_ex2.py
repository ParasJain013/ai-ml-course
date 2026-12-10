# %% [markdown]
# # G2.4 exercise 2 — solution: guidance sweep and label-dropout rate on the lab's tiny latent diffusion
# Run: uv run python answers/lessons/G/g2_4_latent_diffusion_guidance_ex2.py   (CPU: ~2-3 min; MNIST in data/mnist)
# Same data, seeds and recipe as labs/G/g2_4_latent_diffusion_guidance.py, so the p_uncond = 0.1 rows at w = 0 and 3
# reproduce the lab's "latent model" lines.

# %%
from __future__ import annotations

import math
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

SEED = 0
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(8)
T0 = time.perf_counter()


def repo_root() -> Path:
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run from inside the ai-ml-course folder.")


ROOT = repo_root()
OUT = ROOT / "outputs" / "g2_4_ex2"
OUT.mkdir(parents=True, exist_ok=True)
T_STEPS, BETA_1, BETA_T = 1000, 1e-4, 0.02
N_IMAGES, VAE_EPOCHS, LAT_TRAIN_STEPS, SAMPLE_STEPS, N_PER_CLASS, NULL = 20_000, 8, 4_000, 50, 10, 10
SWEEP = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0)
P_UNCONDS = (0.0, 0.1, 0.5)
ALPHA_BARS = np.cumprod(1 - np.linspace(BETA_1, BETA_T, T_STEPS))

mn_tr = torchvision.datasets.MNIST(ROOT / "data" / "mnist", train=True, download=True)
mn_te = torchvision.datasets.MNIST(ROOT / "data" / "mnist", train=False, download=True)
idx = rng.permutation(len(mn_tr))[:N_IMAGES]
X01 = (mn_tr.data[idx].float() / 255).unsqueeze(1)
y_img = mn_tr.targets[idx]
X01_te, y_te = (mn_te.data[:2000].float() / 255).unsqueeze(1), mn_te.targets[:2000]

# The judge, exactly as in the lab.
torch.manual_seed(SEED)
judge = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                      nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64 * 7 * 7, 10))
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
    p = F.softmax(judge(imgs01), dim=1)
    acc = (p.argmax(1) == labels).float().mean().item()
    ent = -(p * p.clamp_min(1e-12).log()).sum(1).mean().item()
    flat = imgs01.view(len(imgs01), -1)
    div = np.mean([torch.pdist(flat[labels == c]).mean().item() for c in labels.unique()])
    return acc, ent, div


ref = torch.cat([torch.nonzero(y_te == c).flatten()[:N_PER_CLASS] for c in range(10)])
div_real = judge_scores(X01_te[ref], y_te[ref])[2]


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    angles = t.float()[:, None] * freq[None, :]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class VAE(nn.Module):
    def __init__(self, k: int = 16, hidden: int = 400) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(784, hidden), nn.ReLU())
        self.mu, self.log_var = nn.Linear(hidden, k), nn.Linear(hidden, k)
        self.dec = nn.Sequential(nn.Linear(k, hidden), nn.ReLU(), nn.Linear(hidden, 784))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        mu, log_var = self.mu(h), self.log_var(h)
        return self.dec(mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)), mu, log_var


torch.manual_seed(SEED)
vae = VAE()
v_opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
X_flat = X01.view(-1, 784)
g_v = torch.Generator().manual_seed(SEED)
for _ in range(VAE_EPOCHS):
    perm = torch.randperm(N_IMAGES, generator=g_v)
    for b in range(0, N_IMAGES, 128):
        xb = X_flat[perm[b : b + 128]]
        logits, mu, lv = vae(xb)
        loss = (F.binary_cross_entropy_with_logits(logits, xb, reduction="none").sum(1)
                + 0.5 * (mu**2 + lv.exp() - lv - 1).sum(1)).mean()
        v_opt.zero_grad()
        loss.backward()
        v_opt.step()
vae.eval()
with torch.no_grad():
    Z = vae.mu(vae.enc(X_flat))
    z_scale = Z.std().item()
    Z_s = Z / z_scale


class LatentDenoiser(nn.Module):
    def __init__(self, k: int = 16, hidden: int = 256, t_dim: int = 64) -> None:
        super().__init__()
        self.t_dim = t_dim
        self.class_emb = nn.Embedding(11, t_dim)
        self.net = nn.Sequential(nn.Linear(k + t_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, k))

    def forward(self, z: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, time_embedding(t, self.t_dim) + self.class_emb(c)], dim=1))


def train(p_uncond: float) -> LatentDenoiser:
    """The lab's train_conditional with p_uncond as an argument (lr 2e-3, one-cycle, batch 512, 4,000 steps)."""
    torch.manual_seed(SEED)
    model = LatentDenoiser()
    ab = torch.tensor(ALPHA_BARS, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=LAT_TRAIN_STEPS)
    gen = torch.Generator().manual_seed(SEED)
    for _ in range(LAT_TRAIN_STEPS):
        bi = torch.randint(0, len(Z_s), (512,), generator=gen)
        x0, c = Z_s[bi], y_img[bi].clone()
        c[torch.rand(512, generator=gen) < p_uncond] = NULL
        t = torch.randint(0, T_STEPS, (512,), generator=gen)
        eps = torch.randn(x0.shape, generator=gen)
        ab_t = ab[t].view(-1, 1)
        loss = F.mse_loss(model(ab_t.sqrt() * x0 + (1 - ab_t).sqrt() * eps, t, c), eps)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model.eval()


@torch.no_grad()
def sample(model: nn.Module, labels: torch.Tensor, w: float) -> torch.Tensor:
    """The lab's sample_cfg on (B, 16) latents, decoded to images in [0, 1]."""
    stride = T_STEPS // SAMPLE_STEPS
    idxs = list(range(0, T_STEPS, stride))[::-1]
    gen = torch.Generator().manual_seed(SEED)
    shape = (len(labels), 16)
    x = torch.randn(shape, generator=gen)
    null = torch.full_like(labels, NULL)
    for i, t_idx in enumerate(idxs):
        prev = idxs[i + 1] if i + 1 < len(idxs) else -1
        tt = torch.full((2 * len(labels),), t_idx, dtype=torch.long)
        e_c, e_u = model(torch.cat([x, x]), tt, torch.cat([labels, null])).chunk(2)
        eps_hat = e_u + w * (e_c - e_u)
        ab_t, ab_p = ALPHA_BARS[t_idx], (ALPHA_BARS[prev] if prev >= 0 else 1.0)
        alpha = ab_t / ab_p
        mean = (x - (1 - alpha) / math.sqrt(1 - ab_t) * eps_hat) / math.sqrt(alpha)
        x = mean + math.sqrt((1 - ab_p) / (1 - ab_t) * (1 - alpha)) * torch.randn(shape, generator=gen) if prev >= 0 else mean
    return torch.sigmoid(vae.dec(x * z_scale)).view(-1, 1, 28, 28)


labels = torch.arange(10).repeat_interleave(N_PER_CLASS)
models = {}
for p in P_UNCONDS:
    t_fit = time.perf_counter()
    models[p] = train(p)
    print(f"~ p_uncond {p}: trained in {time.perf_counter() - t_fit:.0f} s")

# %%
print("== (a) guidance sweep, p_uncond = 0.1 ==")
rows = []
for w in SWEEP:
    acc, ent, div = judge_scores(sample(models[0.1], labels, w), labels)
    rows.append((acc, ent, div / div_real))
    print(f"w = {w:3.0f}: on-class accuracy {acc:.3f}, entropy {ent:.3f} nats, diversity / real {div / div_real:.2f}")
rows_a = np.array(rows)
fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
ax.plot(SWEEP, rows_a[:, 0], "o-", label="on-class accuracy")
ax.plot(SWEEP, rows_a[:, 1], "s--", label="entropy (nats)")
ax.plot(SWEEP, rows_a[:, 2], "^:", label="diversity / real")
ax.set(xlabel="guidance weight w", ylabel="score", title="Latent diffusion: guidance sweep")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "latent_sweep.png")
plt.close(fig)

print("== (b) label-dropout rate ==")
for p in P_UNCONDS:
    for w in (0.0, 1.0, 3.0):
        acc, ent, div = judge_scores(sample(models[p], labels, w), labels)
        print(f"p_uncond {p:.1f}, w = {w:.0f}: on-class accuracy {acc:.3f}, entropy {ent:.3f}, diversity / real "
              f"{div / div_real:.2f}")
torch.manual_seed(SEED)
null_init = LatentDenoiser().class_emb.weight[NULL].detach()  # every model starts from these same weights
for p in P_UNCONDS:
    moved = (models[p].class_emb.weight[NULL].detach() - null_init).norm().item()
    print(f"p_uncond {p:.1f}: the null-class embedding moved {moved:.3f} from its random initial value in training")
print(f"saved {(OUT / 'latent_sweep.png').relative_to(ROOT).as_posix()}")
print(f"~ elapsed {time.perf_counter() - T0:.1f} s")
