# G1.4 Exercise 2 (answer key): cosine versus linear noise schedule on the two-moons DDPM.
# Run: uv run python answers/lessons/G/g1_4_diffusion_ddpm_ex2.py   (CPU, about 1-2 minutes on mains power)
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")  # OpenBLAS oversubscribes threads on this hybrid CPU

import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import make_moons
from sklearn.neighbors import NearestNeighbors
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "g1_4_ex2"
OUT.mkdir(parents=True, exist_ok=True)
SEED, T, STEPS, BATCH, LR = 0, 1000, 6000, 512, 2e-3  # the lab's toy settings
T0 = time.perf_counter()


def linear_alpha_bars(T: int) -> np.ndarray:
    return np.cumprod(1 - np.linspace(1e-4, 0.02, T))


def cosine_alpha_bars(T: int, s: float = 0.008) -> np.ndarray:
    """Nichol and Dhariwal (2021): alpha_bar_t = f(t) / f(0), with betas clipped at 0.999. Index t - 1 holds step t."""
    f = np.cos((np.arange(T + 1) / T + s) / (1 + s) * np.pi / 2) ** 2
    ab = f / f[0]
    betas = np.clip(1 - ab[1:] / ab[:-1], 0, 0.999)
    return np.cumprod(1 - betas)


schedules = {"linear": linear_alpha_bars(T), "cosine": cosine_alpha_bars(T)}
for name, ab in schedules.items():
    marks = ", ".join(f"t={t}: {ab[t - 1]:.4f}" for t in (1, 100, 250, 500, 750, 900, 1000))
    print(f"{name:6s} alpha_bar  {marks}")

fig, ax = plt.subplots(figsize=(6, 3.5))
for name, ab in schedules.items():
    ax.plot(np.arange(1, T + 1), ab, label=name)
ax.set(xlabel="t", ylabel="alpha_bar_t", title="Signal variance left after t steps")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "alpha_bar_linear_vs_cosine.png", dpi=100)

# Data and model exactly as in the lab.
X, _ = make_moons(n_samples=20_000, noise=0.05, random_state=SEED)
mu, sd = X.mean(0), X.std(0)
X = (X - mu) / sd
X_ref, _ = make_moons(n_samples=4_000, noise=0.05, random_state=SEED + 1)
X_ref = (X_ref - mu) / sd
data = torch.tensor(X, dtype=torch.float32)


def time_embedding(t, dim):
    half = dim // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    ang = t.float()[:, None] * freq[None, :]
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)


class ToyDenoiser(nn.Module):
    def __init__(self, hidden=128, t_dim=32):
        super().__init__()
        self.t_dim = t_dim
        self.net = nn.Sequential(nn.Linear(2 + t_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))

    def forward(self, x, t):
        return self.net(torch.cat([x, time_embedding(t, self.t_dim)], dim=1))


def train(ab_np):
    torch.manual_seed(SEED)
    model = ToyDenoiser()
    ab = torch.tensor(ab_np, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    gen = torch.Generator().manual_seed(SEED)
    for _ in range(STEPS):
        x0 = data[torch.randint(0, len(data), (BATCH,), generator=gen)]
        t = torch.randint(0, T, (BATCH,), generator=gen)
        eps = torch.randn(x0.shape, generator=gen)
        a = ab[t].view(-1, 1)
        loss = F.mse_loss(model(a.sqrt() * x0 + (1 - a).sqrt() * eps, t), eps)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def sample(model, ab, n_steps, n=2000):
    idxs = list(range(0, T, T // n_steps))[::-1]
    gen = torch.Generator().manual_seed(SEED)
    x = torch.randn(n, 2, generator=gen).double()
    for i, ti in enumerate(idxs):
        prev = idxs[i + 1] if i + 1 < len(idxs) else -1
        ab_prev = ab[prev] if prev >= 0 else 1.0
        alpha = ab[ti] / ab_prev
        eps_hat = model(x.float(), torch.full((n,), ti)).double()
        x = (x - (1 - alpha) / math.sqrt(1 - ab[ti]) * eps_hat) / math.sqrt(alpha)
        if prev >= 0:
            x = x + math.sqrt((1 - ab_prev) / (1 - ab[ti]) * (1 - alpha)) * torch.randn(n, 2, generator=gen).double()
    return x.numpy()


def quality(x):
    d1 = NearestNeighbors(n_neighbors=1).fit(X_ref).kneighbors(x)[0].mean()
    d2 = NearestNeighbors(n_neighbors=1).fit(x).kneighbors(X_ref[:len(x)])[0].mean()
    return f"sample->real {d1:.4f}, real->sample {d2:.4f}"


for name, ab in schedules.items():
    model = train(ab)
    for n_steps in (1000, 100, 20):
        print(f"{name:6s} schedule, {n_steps:4d} sampling steps: {quality(sample(model, ab, n_steps))}")
print(f"~ elapsed {time.perf_counter() - T0:.0f} s")
