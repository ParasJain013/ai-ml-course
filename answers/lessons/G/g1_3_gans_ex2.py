# G1.3 Exercise 2 (answer key): minimax versus non-saturating generator loss on the ring of 8 Gaussians.
# Run: uv run python answers/lessons/G/g1_3_gans_ex2.py   (CPU, about 4 minutes)
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")  # OpenBLAS oversubscribes threads on this hybrid CPU

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "g1_3_ex2"
OUT.mkdir(parents=True, exist_ok=True)

# Same data, coverage measure and networks as the lab (labs/G/g1_3_gans.py).
RADIUS, STD, STEPS, BATCH, EVERY = 2.0, 0.05, 3_000, 512, 250
centers = np.c_[RADIUS * np.cos(np.arange(8) * np.pi / 4), RADIUS * np.sin(np.arange(8) * np.pi / 4)]
centers_t = torch.tensor(centers, dtype=torch.float32)


def real_batch(n, gen):
    idx = torch.randint(0, 8, (n,), generator=gen)
    return centers_t[idx] + STD * torch.randn(n, 2, generator=gen)


def coverage(x):
    dist = np.linalg.norm(x[:, None, :] - centers[None], axis=2)
    near = dist.min(axis=1) < 4 * STD
    counts = np.bincount(dist.argmin(axis=1)[near], minlength=8)
    return int((counts >= 0.02 * len(x)).sum())


def train(loss: str, d_hidden: int, seed: int):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    G = nn.Sequential(nn.Linear(8, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
    D = nn.Sequential(nn.Linear(2, d_hidden), nn.LeakyReLU(0.2), nn.Linear(d_hidden, d_hidden), nn.LeakyReLU(0.2),
                      nn.Linear(d_hidden, 1))
    opt_g = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=1e-3, betas=(0.5, 0.999))
    ones, zeros = torch.ones(BATCH, 1), torch.zeros(BATCH, 1)
    z_eval = torch.randn(2000, 8, generator=torch.Generator().manual_seed(99))
    modes, d_fake = [], []
    for step in range(1, STEPS + 1):
        x_real, x_fake = real_batch(BATCH, gen), G(torch.randn(BATCH, 8))
        loss_d = F.binary_cross_entropy_with_logits(D(x_real), ones) + \
            F.binary_cross_entropy_with_logits(D(x_fake.detach()), zeros)
        opt_d.zero_grad()
        loss_d.backward()
        opt_d.step()
        logits = D(G(torch.randn(BATCH, 8)))
        if loss == "non-saturating":
            loss_g = F.binary_cross_entropy_with_logits(logits, ones)  # -log D(G(z))
        else:
            loss_g = -F.binary_cross_entropy_with_logits(logits, zeros)  # log(1 - D(G(z))), minimized
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
        if step % EVERY == 0:
            with torch.no_grad():
                xs = G(z_eval)
                modes.append(coverage(xs.numpy()))
                d_fake.append(torch.sigmoid(D(xs)).mean().item())
    return modes, d_fake


steps = np.arange(EVERY, STEPS + 1, EVERY)
results = {}
t0 = time.perf_counter()
for d_hidden in (128, 512):
    for loss in ("non-saturating", "minimax"):
        runs = [train(loss, d_hidden, s) for s in (0, 1, 2)]
        results[(d_hidden, loss)] = runs
        print(f"D width {d_hidden}, {loss:14s}")
        for s, (m, d) in enumerate(runs):
            print(f"  seed {s}: modes  " + " ".join(f"{v}" for v in m))
            print(f"          D(G(z)) " + " ".join(f"{v:.2f}" for v in d))
print(f"~ trained 12 GANs in {time.perf_counter() - t0:.0f} s")

fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
for col, d_hidden in enumerate((128, 512)):
    for loss, color in (("non-saturating", "tab:green"), ("minimax", "tab:red")):
        for s, (m, d) in enumerate(results[(d_hidden, loss)]):
            lab = loss if s == 0 else None
            axes[0, col].plot(steps, m, color=color, alpha=0.7, label=lab)
            axes[1, col].plot(steps, d, color=color, alpha=0.7, label=lab)
    axes[0, col].set_title(f"discriminator width {d_hidden}")
    axes[0, col].set_ylabel("modes covered")
    axes[1, col].set_ylabel("mean D(G(z))")
    axes[1, col].set_xlabel("step")
    axes[0, col].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "minimax_vs_nonsat.png", dpi=90)
print(f"saved {OUT.relative_to(ROOT).as_posix()}/minimax_vs_nonsat.png")
