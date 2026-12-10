# %% [markdown]
# # G1.2 Variational autoencoders: the ELBO and the reparameterization trick — lab
# Lesson: lessons/G/g1_2_vae.md
# Run: uv run python labs/G/g1_2_vae.py   (CPU, defaults: ~2 min; needs MNIST, ~30 MB, downloaded into data/mnist
#      if missing)
# GPU: no (GPU_SCALE: all 60,000 training images, 30 epochs)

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
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.distributions import Normal, kl_divergence
from torch.utils.data import DataLoader, TensorDataset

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
OUT = ROOT / "outputs" / "g1_2"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "G" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min.
GPU_SCALE = False
N_TRAIN = 60_000 if GPU_SCALE else 20_000  # MNIST training images used
N_TEST = 10_000 if GPU_SCALE else 2_000
EPOCHS = 30 if GPU_SCALE else 12
HIDDEN = 400
BATCH_SIZE = 128
LR = 1e-3
N_MC = 100_000  # Monte Carlo samples for the KL check
N_REPEATS = 1_000  # repeats of each gradient estimate in the variance experiment
torch.set_num_threads(min(8, torch.get_num_threads()))
print(f"~ torch {torch.__version__}, torchvision {torchvision.__version__}, device {DEVICE}")


# %%
# Worked example by hand: the Gaussian KL, one reparameterized sample, a 3-pixel ELBO.
section("worked example by hand")


def kl_diag_gaussian(mu: FloatArray, log_var: FloatArray) -> FloatArray:
    """KL( N(mu, diag(exp(log_var))) || N(0, I) ), summed over the last axis. (..., k) -> (...)."""
    return 0.5 * np.sum(mu**2 + np.exp(log_var) - log_var - 1.0, axis=-1)


mu_h = np.array([0.5, -1.0])
sigma_h = np.array([1.0, 0.5])
lv_h = np.log(sigma_h**2)
per_dim = 0.5 * (mu_h**2 + sigma_h**2 - lv_h - 1)
print(f"mu = {mu_h.tolist()}, sigma = {sigma_h.tolist()}, log sigma^2 = {lv_h.round(4).tolist()}")
print(f"KL per dimension = {per_dim.round(4).tolist()}, total {kl_diag_gaussian(mu_h, lv_h):.4f}")
eps_h = np.array([0.2, -1.0])
z_h = mu_h + sigma_h * eps_h
print(f"reparameterized sample: eps = {eps_h.tolist()} -> z = mu + sigma * eps = {z_h.tolist()}")
x_h = np.array([1.0, 0.0, 1.0])
p_h = np.array([0.9, 0.2, 0.6])  # the decoder's pixel probabilities for this z
log_lik = np.sum(x_h * np.log(p_h) + (1 - x_h) * np.log(1 - p_h))
print(f"3-pixel Bernoulli decoder: x = {x_h.tolist()}, p = {p_h.tolist()}: log p(x | z) = {log_lik:.4f}")
print(f"one-sample ELBO = log p(x | z) - KL = {log_lik:.4f} - {kl_diag_gaussian(mu_h, lv_h):.4f} = "
      f"{log_lik - kl_diag_gaussian(mu_h, lv_h):.4f} nats")

# %%
# From scratch: the closed-form KL against a Monte Carlo estimate, then against torch.distributions.
section("closed-form KL versus Monte Carlo")
mu_3 = np.array([1.0, -0.5, 0.0])
lv_3 = np.log(np.array([0.5, 2.0, 1.0]) ** 2)
closed = kl_diag_gaussian(mu_3, lv_3)
sd_3 = np.exp(0.5 * lv_3)
z_mc = mu_3 + sd_3 * rng.normal(size=(N_MC, 3))  # (N_MC, 3) samples from q
log_q = np.sum(-0.5 * np.log(2 * np.pi) - np.log(sd_3) - 0.5 * ((z_mc - mu_3) / sd_3) ** 2, axis=1)  # (N_MC,)
log_p = np.sum(-0.5 * np.log(2 * np.pi) - 0.5 * z_mc**2, axis=1)
terms = log_q - log_p  # each sample's log-ratio; their mean estimates KL(q || p)
se = terms.std(ddof=1) / np.sqrt(N_MC)
print(f"q = N(mu = {mu_3.tolist()}, sigma = {sd_3.round(4).tolist()}) vs p = N(0, I)")
print(f"closed form {closed:.4f}; Monte Carlo with {N_MC:,} samples {terms.mean():.4f} +- {1.96 * se:.4f} (95%)")
print(f"one-sample estimates are noisy: std of a single log q - log p term {terms.std(ddof=1):.4f}, "
      f"and {np.mean(terms < 0):.1%} of them are negative although KL >= 0")
q_t = Normal(torch.tensor(mu_3), torch.tensor(sd_3))
p_t = Normal(torch.zeros(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64))
torch_kl = kl_divergence(q_t, p_t).sum().item()
np.testing.assert_allclose(closed, torch_kl, rtol=1e-10)
print(f"torch.distributions.kl_divergence {torch_kl:.4f}: matches the closed form: OK")

# %%
# The gradient-variance experiment: d/dmu E[f(z)], z ~ N(mu, sigma^2), f(z) = z^2. True value 2 mu.
section("reparameterization versus score-function gradients")
MU, SIGMA = 1.0, 1.0


def grad_reparam(n_samples: int) -> float:
    """Pathwise estimate: z = mu + sigma eps, d f(z) / d mu = f'(z) * dz/dmu = 2 z * 1."""
    eps = rng.normal(size=n_samples)
    z = MU + SIGMA * eps
    return float(np.mean(2 * z))


def grad_score(n_samples: int) -> float:
    """Score-function (REINFORCE) estimate: f(z) * d log q(z) / d mu = z^2 * (z - mu) / sigma^2."""
    z = MU + SIGMA * rng.normal(size=n_samples)
    return float(np.mean(z**2 * (z - MU) / SIGMA**2))


var_rows = []
print(f"true gradient d/dmu E[z^2] = 2 mu = {2 * MU:.1f}; each estimate repeated {N_REPEATS} times")
for n_s in (1, 10, 100):
    rp = np.array([grad_reparam(n_s) for _ in range(N_REPEATS)])
    sf = np.array([grad_score(n_s) for _ in range(N_REPEATS)])
    var_rows.append((n_s, rp.var(ddof=1), sf.var(ddof=1)))
    print(f"samples per estimate {n_s:3d}: reparameterization mean {rp.mean():.3f} var {rp.var(ddof=1):7.3f} | "
          f"score function mean {sf.mean():.3f} var {sf.var(ddof=1):7.3f} | ratio {sf.var(ddof=1) / rp.var(ddof=1):.1f}x")
print("per-sample variance in theory: reparameterization 4 sigma^2 = 4; score function "
      "E[z^4 (z - mu)^2] - 4 = 34 - 4 = 30 (for mu = sigma = 1)")
# Library check: PyTorch's rsample is the reparameterization; autograd gives the same number for the same eps.
eps_t = torch.tensor(rng.normal(size=10))
mu_t = torch.tensor(MU, dtype=torch.float64, requires_grad=True)
z_t = mu_t + SIGMA * eps_t  # what Normal(mu, sigma).rsample() computes internally
(z_t**2).mean().backward()
np.testing.assert_allclose(mu_t.grad.item(), np.mean(2 * (MU + SIGMA * eps_t.numpy())), rtol=1e-12)
print(f"autograd through z = mu + sigma * eps: {mu_t.grad.item():.4f} = mean of 2 z by hand: OK")
s_t = Normal(torch.tensor(0.0), torch.tensor(1.0))
print(f"Normal.has_rsample = {s_t.has_rsample}: rsample() keeps the graph, sample() does not "
      f"(sample().requires_grad = {Normal(mu_t, torch.tensor(1.0)).sample().requires_grad})")

# %%
# Data: MNIST, pixels in [0, 1], treated as Bernoulli probabilities by the loss.
section("data: MNIST")
mn_tr = torchvision.datasets.MNIST(DATA / "mnist", train=True, download=True)
mn_te = torchvision.datasets.MNIST(DATA / "mnist", train=False, download=True)
print("source: torchvision.datasets.MNIST -> data/mnist")
idx_tr = rng.permutation(len(mn_tr))[:N_TRAIN]
idx_te = rng.permutation(len(mn_te))[:N_TEST]
X_tr = mn_tr.data[idx_tr].view(-1, 784).float() / 255  # (N_TRAIN, 784)
X_te = mn_te.data[idx_te].view(-1, 784).float() / 255
y_te = mn_te.targets[idx_te].numpy()
print(f"train {tuple(X_tr.shape)}, test {tuple(X_te.shape)}; share of pixels exactly 0: {(X_tr == 0).float().mean():.3f}, "
      f"exactly 1: {(X_tr == 1).float().mean():.3f}")

# %%
# The VAE in PyTorch: MLP encoder -> (mu, log_var), reparameterized z, MLP decoder -> pixel logits.
section("a VAE on MNIST")


class VAE(nn.Module):
    """x (B, 784) -> mu, log_var (B, k) -> z (B, k) -> logits (B, 784). Optional shortcut input for the decoder."""

    def __init__(self, k: int, shortcut_dim: int = 0) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(784, HIDDEN), nn.ReLU())
        self.mu = nn.Linear(HIDDEN, k)
        self.log_var = nn.Linear(HIDDEN, k)
        self.dec = nn.Sequential(nn.Linear(k + shortcut_dim, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 784))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        return self.mu(h), self.log_var(h)

    def forward(self, x: torch.Tensor, hint: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_var = self.encode(x)
        z = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)  # the reparameterization trick
        dec_in = z if hint is None else torch.cat([z, hint], dim=1)
        return self.dec(dec_in), mu, log_var


def vae_terms(logits: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, log_var: torch.Tensor
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-example reconstruction term -log p(x | z) and KL, both (B,), in nats."""
    rec = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(dim=1)  # Bernoulli likelihood
    kl = 0.5 * (mu**2 + log_var.exp() - log_var - 1).sum(dim=1)
    return rec, kl


def hint_of(x: torch.Tensor) -> torch.Tensor:
    """The 'easy shortcut' for the collapse demo: a 14x14 average-pooled copy of the image. (B, 784) -> (B, 196)."""
    return F.avg_pool2d(x.view(-1, 1, 28, 28), 2).view(-1, 196)


def train_vae(k: int, beta: float = 1.0, shortcut: bool = False, seed: int = SEED) -> tuple[VAE, list[str]]:
    """Train on -ELBO_beta = rec + beta * KL, averaged over the batch."""
    torch.manual_seed(seed)
    model = VAE(k, shortcut_dim=196 if shortcut else 0).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loader = DataLoader(TensorDataset(X_tr), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    log = []
    for epoch in range(EPOCHS):
        tot_rec = tot_kl = 0.0
        for (xb,) in loader:
            xb = xb.to(DEVICE)
            logits, mu, log_var = model(xb, hint_of(xb) if shortcut else None)
            rec, kl = vae_terms(logits, xb, mu, log_var)
            loss = (rec + beta * kl).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_rec += rec.sum().item()
            tot_kl += kl.sum().item()
        if epoch in (0, 1, EPOCHS - 1):
            log.append(f"epoch {epoch + 1}: rec {tot_rec / N_TRAIN:.1f} KL {tot_kl / N_TRAIN:.1f}")
    return model.eval(), log


@torch.no_grad()
def evaluate(model: VAE, shortcut: bool = False) -> dict[str, float]:
    """Test reconstruction term, KL, -ELBO (nats per image) and active latent units."""
    torch.manual_seed(SEED)
    logits, mu, log_var = model(X_te, hint_of(X_te) if shortcut else None)
    rec, kl = vae_terms(logits, X_te, mu, log_var)
    active = int((mu.var(dim=0) > 0.01).sum())  # a unit is active if its mean moves with the input
    return {"rec": rec.mean().item(), "kl": kl.mean().item(), "neg_elbo": (rec + kl).mean().item(), "active": active}


t_fit = time.perf_counter()
vae2, log2 = train_vae(k=2)
ev2 = evaluate(vae2)
print(f"k = 2:  {'; '.join(log2)}")
print(f"        test: rec {ev2['rec']:.2f} + KL {ev2['kl']:.2f} = -ELBO {ev2['neg_elbo']:.2f} nats per image")
vae16, log16 = train_vae(k=16)
ev16 = evaluate(vae16)
print(f"k = 16: {'; '.join(log16)}")
print(f"        test: rec {ev16['rec']:.2f} + KL {ev16['kl']:.2f} = -ELBO {ev16['neg_elbo']:.2f} nats per image, "
      f"active units {ev16['active']} of 16")
print(f"~ two VAEs trained in {time.perf_counter() - t_fit:.1f} s")
print(f"parameters (k = 16): {sum(p.numel() for p in vae16.parameters()):,}")

# %%
# Library check: our KL inside the loss equals torch.distributions', and our sample equals rsample with the same noise.
section("checked against torch.distributions")
with torch.no_grad():
    mu_b, lv_b = vae16.encode(X_te[:256])
    sd_b = torch.exp(0.5 * lv_b)
    ours = 0.5 * (mu_b**2 + lv_b.exp() - lv_b - 1).sum(1)
    theirs = kl_divergence(Normal(mu_b, sd_b), Normal(torch.zeros_like(mu_b), torch.ones_like(mu_b))).sum(1)
    torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-5)  # float32
    torch.manual_seed(1)
    z_rs = Normal(mu_b, sd_b).rsample()
    torch.manual_seed(1)
    z_ours = mu_b + sd_b * torch.randn_like(mu_b)
    torch.testing.assert_close(z_rs, z_ours)
print("KL term = kl_divergence(Normal(mu, sigma), Normal(0, 1)).sum(-1): OK")
print("mu + sigma * randn = Normal(mu, sigma).rsample() with the same seed: OK")

# %%
# Sampling, interpolation and the beta sweep (k = 16).
section("samples, interpolation and beta")
with torch.no_grad():
    z_prior = torch.randn(64, 16)
    samples = torch.sigmoid(vae16.dec(z_prior))  # (64, 784): pixel means of p(x | z), z from the prior
    mu_a, _ = vae16.encode(X_te[:1])
    mu_b2, _ = vae16.encode(X_te[1:2])
    ts = torch.linspace(0, 1, 9).view(-1, 1)
    interp = torch.sigmoid(vae16.dec((1 - ts) * mu_a + ts * mu_b2))  # (9, 784)
    mu_all, _ = vae16.encode(X_te)
print(f"64 samples from N(0, I) decoded; mean pixel {samples.mean():.4f} (real test images {X_te.mean():.4f})")
print(f"interpolated digit {y_te[0]} -> digit {y_te[1]} in 9 steps; test-set code means: per-dimension mean of |mu| "
      f"{mu_all.mean(0).abs().mean():.3f}, mean variance {mu_all.var(0).mean():.3f} (the prior asks for 0 and about 1)")
with warnings.catch_warnings():  # lbfgs stops at 300 iterations before full convergence; fine for a judge
    warnings.simplefilter("ignore", ConvergenceWarning)
    judge = LogisticRegression(max_iter=300).fit(X_tr.numpy(), mn_tr.targets[idx_tr].numpy())
print(f"judge: a pixel classifier (logistic regression), test accuracy {judge.score(X_te.numpy(), y_te):.4f}")


def confidence(imgs: torch.Tensor) -> str:
    """Mean max-probability of the judge and the share above 0.9. imgs (n, 784)."""
    conf = judge.predict_proba(imgs.numpy()).max(axis=1)
    return f"confidence mean {conf.mean():.3f}, above 0.9 {np.mean(conf > 0.9):5.1%}"


print(f"real test images:          {confidence(X_te)}")
with torch.no_grad():
    print(f"reconstructions (k = 16):  {confidence(torch.sigmoid(vae16.dec(mu_all)))}  <- decoded test-image codes")
beta_rows = []
for beta in (0.1, 1.0, 4.0):
    model_b = vae16 if beta == 1.0 else train_vae(k=16, beta=beta)[0]
    ev = ev16 if beta == 1.0 else evaluate(model_b)
    beta_rows.append((beta, ev["rec"], ev["kl"], ev["active"]))
    with torch.no_grad():
        prior_samples = torch.sigmoid(model_b.dec(torch.randn(N_TEST, 16)))  # (N_TEST, 784)
    print(f"beta = {beta:3.1f}: test rec {ev['rec']:6.2f}  KL {ev['kl']:6.2f}  -ELBO (beta = 1) {ev['neg_elbo']:6.2f}  "
          f"active units {ev['active']:2d} of 16 | samples from N(0, I): {confidence(prior_samples)}")
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), dpi=100)
axes[0].imshow(samples[:64].view(8, 8, 28, 28).permute(0, 2, 1, 3).reshape(224, 224), cmap="gray")
axes[0].set(title="64 samples, z ~ N(0, I), k = 16", xticks=[], yticks=[])
axes[1].imshow(interp.view(9, 28, 28).permute(1, 0, 2).reshape(28, 9 * 28), cmap="gray")
axes[1].set(title="interpolation in latent space", xticks=[], yticks=[])
axes[2].plot([r[2] for r in beta_rows], [r[1] for r in beta_rows], "o-")
for b, rec_b, kl_b, _ in beta_rows:
    axes[2].annotate(f"β = {b}", (kl_b, rec_b), textcoords="offset points", xytext=(5, 5))
axes[2].set(xlabel="KL (nats per image)", ylabel="reconstruction term (nats per image)",
            title="β trades reconstruction for KL")
fig.tight_layout()
fig.savefig(OUT / "samples_interp_beta.png", dpi=100, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {(OUT / 'samples_interp_beta.png').relative_to(ROOT).as_posix()}")

# %%
# Posterior collapse: give the decoder a 14x14 copy of the image and watch the KL (and the active units) fall.
section("posterior collapse with a decoder shortcut")
vae_sc, log_sc = train_vae(k=16, shortcut=True)
ev_sc = evaluate(vae_sc, shortcut=True)
print(f"decoder also sees a 14x14 average-pooled copy of x: {'; '.join(log_sc)}")
print(f"test: rec {ev_sc['rec']:.2f}  KL {ev_sc['kl']:.2f}  active units {ev_sc['active']} of 16 "
      f"(without the shortcut: rec {ev16['rec']:.2f}, KL {ev16['kl']:.2f}, {ev16['active']} active)")
with torch.no_grad():
    mu_sc, lv_sc = vae_sc.encode(X_te)
    kl_dims = (0.5 * (mu_sc**2 + lv_sc.exp() - lv_sc - 1)).mean(0)
print(f"KL per latent dimension (nats), sorted: {' '.join(f'{v:.2f}' for v in kl_dims.sort(descending=True).values)}")

# %%
# Key plot: the 2-D latent space (test means, by digit) and the decoded 15 x 15 grid of latent points.
with torch.no_grad():
    mu2_te, _ = vae2.encode(X_te)
    q = norm.ppf(np.linspace(0.05, 0.95, 15))  # grid at Gaussian quantiles, so it covers the prior's mass evenly
    grid = torch.tensor([[a, b] for b in q[::-1] for a in q], dtype=torch.float32)  # (225, 2), rows top to bottom
    dec_grid = torch.sigmoid(vae2.dec(grid)).view(15, 15, 28, 28).permute(0, 2, 1, 3).reshape(420, 420)
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), dpi=100)
markers = "o^sDv<>pPX"
for c in range(10):
    sel = y_te == c
    axes[0].scatter(mu2_te[sel, 0], mu2_te[sel, 1], s=5, marker=markers[c], alpha=0.6, label=str(c))
    cx, cy = np.median(mu2_te[sel].numpy(), axis=0)
    axes[0].text(cx, cy, str(c), fontsize=13, weight="bold", ha="center", va="center",
                 bbox={"boxstyle": "round", "fc": "white", "alpha": 0.7})
axes[0].set(xlabel="latent mean μ₁", ylabel="latent mean μ₂", xlim=(-3.5, 3.5), ylim=(-3.5, 3.5),
            title=f"Test digits fill one round blob, grouped by class\n(k = 2, -ELBO {ev2['neg_elbo']:.1f} nats)")
axes[0].legend(markerscale=3, fontsize=7, ncol=2, loc="lower right")
axes[1].imshow(dec_grid, cmap="gray", extent=(q[0], q[-1], q[0], q[-1]))
axes[1].set(xlabel="z₁ (Gaussian quantiles 5% to 95%)", ylabel="z₂",
            title="Every point of the grid decodes to a digit-like image:\nthe space has no holes")
fig.tight_layout()
key_path = IMG / "g1_2_latent_space_grid.png"
fig.savefig(key_path, dpi=72, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - KL annealing: multiply the KL by min(1, step / 5000) in the shortcut model. Does the KL recover?
# - Replace the Bernoulli decoder by a Gaussian one with fixed variance (MSE loss). How do samples change with
#   the variance you assume?
# - Use 100 samples of z per test image to estimate log p(x) by importance sampling; how far below it is the ELBO?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
