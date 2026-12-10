# %% [markdown]
# # G1.2 exercise 2 — KL annealing and free bits against posterior collapse (answer key)
# Run: uv run python answers/lessons/G/g1_2_vae_ex2.py   (CPU, ~2 min)

# %%
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")  # see labs/G/g1_2_vae.py
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 0
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
T0 = time.perf_counter()


def repo_root() -> Path:
    """Find the course folder."""
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run from inside the ai-ml-course folder.")


DATA = repo_root() / "data"
N_TRAIN, N_TEST, EPOCHS, HIDDEN, BATCH_SIZE, LR, K = 20_000, 2_000, 12, 400, 128, 1e-3, 16
torch.set_num_threads(min(8, torch.get_num_threads()))

# Same data and split as the lab: the lab draws 3 normal vectors (KL check) and runs the gradient experiment with rng
# before the split, so reproduce those draws to land on the same indices.
rng.normal(size=(100_000, 3))
for n_s in (1, 10, 100):
    for _ in range(2 * 1_000):
        rng.normal(size=n_s)
rng.normal(size=10)
mn_tr = torchvision.datasets.MNIST(DATA / "mnist", train=True, download=True)
mn_te = torchvision.datasets.MNIST(DATA / "mnist", train=False, download=True)
idx_tr = rng.permutation(len(mn_tr))[:N_TRAIN]
idx_te = rng.permutation(len(mn_te))[:N_TEST]
X_tr = mn_tr.data[idx_tr].view(-1, 784).float() / 255
X_te = mn_te.data[idx_te].view(-1, 784).float() / 255


class VAE(nn.Module):
    """The lab's VAE; the decoder also receives a 14x14 pooled copy of x (the shortcut that causes collapse)."""

    def __init__(self) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(784, HIDDEN), nn.ReLU())
        self.mu = nn.Linear(HIDDEN, K)
        self.log_var = nn.Linear(HIDDEN, K)
        self.dec = nn.Sequential(nn.Linear(K + 196, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 784))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        mu, log_var = self.mu(h), self.log_var(h)
        z = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)
        hint = F.avg_pool2d(x.view(-1, 1, 28, 28), 2).view(-1, 196)
        return self.dec(torch.cat([z, hint], dim=1)), mu, log_var


def kl_per_dim(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """KL of each code dimension to N(0, 1). (B, k) -> (B, k)."""
    return 0.5 * (mu**2 + log_var.exp() - log_var - 1)


def train(warm_steps: int = 0, free_bits: float = 0.0) -> VAE:
    """Train with beta_t = min(1, t / warm_steps) and optional free bits per dimension (nats)."""
    torch.manual_seed(SEED)
    model = VAE()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loader = DataLoader(TensorDataset(X_tr), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    step = 0
    for _ in range(EPOCHS):
        for (xb,) in loader:
            logits, mu, log_var = model(xb)
            rec = F.binary_cross_entropy_with_logits(logits, xb, reduction="none").sum(1).mean()
            kl_dims = kl_per_dim(mu, log_var).mean(0)  # (k,): batch-average KL of each dimension
            kl_term = torch.clamp(kl_dims, min=free_bits).sum() if free_bits > 0 else kl_dims.sum()
            beta = min(1.0, step / warm_steps) if warm_steps > 0 else 1.0
            loss = rec + beta * kl_term
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    return model.eval()


@torch.no_grad()
def evaluate(model: VAE) -> str:
    """Test reconstruction, KL and -ELBO at beta = 1 (nats per image), active units."""
    torch.manual_seed(SEED)
    logits, mu, log_var = model(X_te)
    rec = F.binary_cross_entropy_with_logits(logits, X_te, reduction="none").sum(1)
    kld = kl_per_dim(mu, log_var)
    active = int((mu.var(0) > 0.01).sum())
    per_dim = " ".join(f"{v:.2f}" for v in kld.mean(0).sort(descending=True).values[:6])
    return (f"rec {rec.mean():6.2f}  KL {kld.sum(1).mean():5.2f}  -ELBO {(rec + kld.sum(1)).mean():6.2f}  "
            f"active units {active:2d} of 16  | largest per-dimension KLs {per_dim}")


print(f"steps per epoch {len(range(0, N_TRAIN, BATCH_SIZE))}, total steps {EPOCHS * len(range(0, N_TRAIN, BATCH_SIZE))}")
for name, kwargs in [("no fix (the lab's collapse run)", {}),
                     ("KL annealing, 1000 warm-up steps", {"warm_steps": 1000}),
                     ("free bits, 0.5 nats per dimension", {"free_bits": 0.5}),
                     ("annealing + free bits", {"warm_steps": 1000, "free_bits": 0.5})]:
    print(f"{name:34s} {evaluate(train(**kwargs))}")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
