# P10 reference run (answer key): evaluation harness, its validation, a VAE and a CPU DDPM on Fashion-MNIST.
# Run: uv run python answers/projects/P10/reference_p10.py   (CPU, about 8 minutes on battery; downloads Fashion-MNIST into
#      data/fashion_mnist if missing). Prints the numbers quoted in REFERENCE.md.
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")  # OpenBLAS oversubscribes threads on this hybrid CPU

import math
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
SEED = 0
N_TRAIN = 20_000  # training images for the classifier and both generators (CPU budget)
N_GEN = 2_000  # images per Fréchet estimate, the same for every row
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
T0 = time.perf_counter()

# ---- fixed split -----------------------------------------------------------------------------------------------
tr = torchvision.datasets.FashionMNIST(ROOT / "data" / "fashion_mnist", train=True, download=True)
te = torchvision.datasets.FashionMNIST(ROOT / "data" / "fashion_mnist", train=False, download=True)
idx = rng.permutation(len(tr))[:N_TRAIN]
X_tr = (tr.data[idx].float() / 255).unsqueeze(1)  # (N, 1, 28, 28) in [0, 1]
y_tr = tr.targets[idx]
perm_te = rng.permutation(len(te))
X_te = (te.data.float() / 255).unsqueeze(1)
y_te = te.targets
ref_idx, half_idx = perm_te[:5000], perm_te[5000:]  # reference statistics, and a disjoint real half
print(f"split: train {N_TRAIN} (class counts {np.bincount(y_tr.numpy()).tolist()}), test 10000 "
      f"(reference half 5000, other half 5000)")


# ---- judge classifier --------------------------------------------------------------------------------------------
class Judge(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                                  nn.Linear(64 * 7 * 7, 128), nn.ReLU())  # penultimate features (B, 128)
        self.head = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


judge = Judge()
opt = torch.optim.Adam(judge.parameters(), lr=1e-3)
gen = torch.Generator().manual_seed(SEED)
for epoch in range(3):
    p = torch.randperm(N_TRAIN, generator=gen)
    for i in range(0, N_TRAIN, 128):
        b = p[i : i + 128]
        loss = F.cross_entropy(judge(X_tr[b]), y_tr[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
judge.eval()


@torch.no_grad()
def judge_out(x01: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Penultimate features (n, 128) and class probabilities (n, 10) for images in [0, 1]."""
    feats, probs = [], []
    for i in range(0, len(x01), 500):
        h = judge.body(x01[i : i + 500])
        feats.append(h.numpy().astype(np.float64))
        probs.append(F.softmax(judge.head(h), dim=1).numpy().astype(np.float64))
    return np.concatenate(feats), np.concatenate(probs)


with torch.no_grad():
    acc = float((torch.cat([judge(X_te[i : i + 1000]).argmax(1) for i in range(0, 10000, 1000)]) == y_te)
                .float().mean())
print(f"judge CNN test accuracy {acc:.4f}")


def frechet_distance(f1: np.ndarray, f2: np.ndarray) -> float:
    """d^2 = |mu1 - mu2|^2 + Tr(S1 + S2 - 2 (S1 S2)^(1/2)); sqrtm's tiny imaginary part is dropped."""
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = scipy.linalg.sqrtm(s1 @ s2)
    covmean = covmean.real if np.iscomplexobj(covmean) else covmean
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


f_ref, _ = judge_out(X_te[ref_idx])


def score(x01: torch.Tensor, name: str) -> None:
    f, pr = judge_out(x01.clamp(0, 1))
    ent = float(-(pr * np.log(pr + 1e-12)).sum(1).mean())
    counts = np.bincount(pr.argmax(1), minlength=10)
    print(f"{name:34s} Fréchet {frechet_distance(f_ref, f):8.2f}   mean entropy {ent:.3f} nats   "
          f"largest class share {counts.max() / len(f):.1%}")


def blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    return torchvision.transforms.functional.gaussian_blur(x, kernel_size=2 * math.ceil(3 * sigma) + 1, sigma=sigma)


# ---- validation ---------------------------------------------------------------------------------------------------
print("\n== metric validation (each row: 2,000 images against the 5,000-image reference half) ==")
x_half = X_te[half_idx[:N_GEN]]
score(x_half, "real (other test half)")
score(X_tr[:N_GEN], "real (training images)")
score(blur(x_half, 1.0), "real, Gaussian blur sigma 1")
score(blur(x_half, 2.0), "real, Gaussian blur sigma 2")
score(torch.rand(N_GEN, 1, 28, 28, generator=gen), "uniform noise")
score(torch.full((N_GEN, 1, 28, 28), 0.5) + 0.25 * torch.randn(N_GEN, 1, 28, 28, generator=gen), "Gaussian noise")
score(X_tr[y_tr == 1][:N_GEN], "real, one class only (trousers)")
print(f"~ harness ready at {time.perf_counter() - T0:.0f} s")


# ---- VAE (G1.2) ---------------------------------------------------------------------------------------------------
class VAE(nn.Module):
    def __init__(self, k: int = 16, h: int = 400) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(784, h), nn.ReLU())
        self.mu, self.logvar = nn.Linear(h, k), nn.Linear(h, k)
        self.dec = nn.Sequential(nn.Linear(k, h), nn.ReLU(), nn.Linear(h, 784))
        self.k = k

    def forward(self, x):
        hid = self.enc(x)
        mu, logvar = self.mu(hid), self.logvar(hid)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.dec(z), mu, logvar


def train_vae(beta: float, epochs: int = 15) -> VAE:
    torch.manual_seed(SEED)
    vae = VAE()
    o = torch.optim.Adam(vae.parameters(), lr=1e-3)
    xf = X_tr.view(-1, 784)
    g = torch.Generator().manual_seed(SEED)
    for _ in range(epochs):
        p = torch.randperm(N_TRAIN, generator=g)
        for i in range(0, N_TRAIN, 128):
            xb = xf[p[i : i + 128]]
            logits, mu, logvar = vae(xb)
            rec = F.binary_cross_entropy_with_logits(logits, xb, reduction="sum") / len(xb)
            kl = 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1).sum() / len(xb)
            loss = rec + beta * kl
            o.zero_grad()
            loss.backward()
            o.step()
    return vae.eval()


print("\n== VAE (k = 16, MLP 400, 15 epochs), samples from the prior ==")
for beta in (0.5, 1.0, 4.0):
    t_v = time.perf_counter()
    vae = train_vae(beta)
    t_train = time.perf_counter() - t_v
    with torch.no_grad():
        t_s = time.perf_counter()
        z = torch.randn(N_GEN, 16, generator=torch.Generator().manual_seed(1))
        xs = torch.sigmoid(vae.dec(z)).view(-1, 1, 28, 28)  # Bernoulli means
        t_samp = time.perf_counter() - t_s
    score(xs, f"VAE beta {beta}")
    print(f"~ VAE beta {beta}: trained in {t_train:.0f} s, {t_samp / N_GEN * 1000:.3f} ms per sample")
print(f"VAE parameters: {sum(p.numel() for p in vae.parameters()):,}")


# ---- DDPM (G1.4, the lab's CPU settings) --------------------------------------------------------------------------
T_STEPS = 1000
betas = np.linspace(1e-4, 0.02, T_STEPS)
alpha_bars = np.cumprod(1 - betas)


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    angles = t.float()[:, None] * freq[None, :]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, t_dim):
        super().__init__()
        self.conv1, self.norm1 = nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(8, c_out)
        self.t_proj = nn.Linear(t_dim, c_out)
        self.conv2, self.norm2 = nn.Conv2d(c_out, c_out, 3, padding=1), nn.GroupNorm(8, c_out)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, temb):
        h = F.silu(self.norm1(self.conv1(x))) + self.t_proj(temb)[:, :, None, None]
        return F.silu(self.norm2(self.conv2(h))) + self.skip(x)


class UNet(nn.Module):
    def __init__(self, c=16, t_dim=128):
        super().__init__()
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.inc = nn.Conv2d(1, c, 3, padding=1)
        self.down1, self.pool1 = ResBlock(c, c, t_dim), nn.Conv2d(c, c, 3, stride=2, padding=1)
        self.down2, self.pool2 = ResBlock(c, 2 * c, t_dim), nn.Conv2d(2 * c, 2 * c, 3, stride=2, padding=1)
        self.mid = ResBlock(2 * c, 2 * c, t_dim)
        self.up2, self.dec2 = nn.ConvTranspose2d(2 * c, 2 * c, 4, stride=2, padding=1), ResBlock(4 * c, 2 * c, t_dim)
        self.up1, self.dec1 = nn.ConvTranspose2d(2 * c, c, 4, stride=2, padding=1), ResBlock(2 * c, c, t_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, x, t):
        temb = self.t_mlp(time_embedding(t, self.t_dim))
        s1 = self.down1(self.inc(x), temb)
        s2 = self.down2(self.pool1(s1), temb)
        h = self.mid(self.pool2(s2), temb)
        h = self.dec2(torch.cat([self.up2(h), s2], 1), temb)
        return self.out(self.dec1(torch.cat([self.up1(h), s1], 1), temb))


print("\n== DDPM (the G1.4 lab's CPU U-Net, 1,500 steps of batch 64) ==")
torch.manual_seed(SEED)
unet = UNet()
ab_t_all = torch.tensor(alpha_bars, dtype=torch.float32)
o = torch.optim.Adam(unet.parameters(), lr=2e-3)
STEPS = 1500
sch = torch.optim.lr_scheduler.OneCycleLR(o, max_lr=2e-3, total_steps=STEPS)
g = torch.Generator().manual_seed(SEED)
X_m11 = X_tr * 2 - 1
t_d = time.perf_counter()
for step in range(STEPS):
    x0 = X_m11[torch.randint(0, N_TRAIN, (64,), generator=g)]
    t = torch.randint(0, T_STEPS, (64,), generator=g)
    eps = torch.randn(x0.shape, generator=g)
    ab = ab_t_all[t].view(-1, 1, 1, 1)
    loss = F.mse_loss(unet(ab.sqrt() * x0 + (1 - ab).sqrt() * eps, t), eps)
    o.zero_grad()
    loss.backward()
    o.step()
    sch.step()
t_train = time.perf_counter() - t_d
unet.eval()
print(f"DDPM parameters: {sum(p.numel() for p in unet.parameters()):,}; final loss {loss.item():.4f}")
print(f"~ DDPM trained in {t_train:.0f} s")


@torch.no_grad()
def ddpm_sample(n: int, n_steps: int) -> torch.Tensor:
    idxs = list(range(0, T_STEPS, T_STEPS // n_steps))[::-1]
    gs = torch.Generator().manual_seed(1)
    x = torch.randn(n, 1, 28, 28, generator=gs)
    ab = torch.tensor(alpha_bars, dtype=torch.float32)
    for i, ti in enumerate(idxs):
        prev = idxs[i + 1] if i + 1 < len(idxs) else -1
        ab_prev = ab[prev] if prev >= 0 else torch.tensor(1.0)
        alpha = ab[ti] / ab_prev
        eps_hat = torch.cat([unet(x[j : j + 500], torch.full((len(x[j : j + 500]),), ti)) for j in range(0, n, 500)])
        x = (x - (1 - alpha) / (1 - ab[ti]).sqrt() * eps_hat) / alpha.sqrt()
        if prev >= 0:
            var = (1 - ab_prev) / (1 - ab[ti]) * (1 - alpha)
            x = x + var.sqrt() * torch.randn(x.shape, generator=gs)
    return ((x.clamp(-1, 1) + 1) / 2)


for n_steps in (100, 20):
    t_s = time.perf_counter()
    xs = ddpm_sample(N_GEN, n_steps)
    t_samp = time.perf_counter() - t_s
    score(xs, f"DDPM, {n_steps} sampling steps")
    print(f"~ DDPM {n_steps} steps: {t_samp / N_GEN * 1000:.1f} ms per sample")
print(f"~ total {time.perf_counter() - T0:.0f} s")
