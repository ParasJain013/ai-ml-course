# %% [markdown]
# # G1.1 Autoencoders: bottlenecks, denoising, learned representations — lab
# Lesson: lessons/G/g1_1_autoencoders.md
# Run: uv run python labs/G/g1_1_autoencoders.py   (CPU, defaults: ~1.5 min; needs Fashion-MNIST and MNIST,
#      ~30 MB each, downloaded into data/ if missing)
# GPU: no (GPU_SCALE: all 60,000 training images, 30 epochs)

# %%
from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

# OpenBLAS's default thread count on this hybrid laptop CPU made one SVD of a (5000, 784) matrix take 32 s instead
# of 0.6 s (measured 2026-12); four threads avoid the oversubscription. Must be set before NumPy is imported.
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
import torchvision
from scipy.linalg import subspace_angles
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from torch import nn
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
OUT = ROOT / "outputs" / "g1_1"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "G" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min.
GPU_SCALE = False
N_TRAIN = 60_000 if GPU_SCALE else 10_000  # Fashion-MNIST training images used
N_TEST = 10_000 if GPU_SCALE else 2_000  # test images (Fashion-MNIST, and MNIST for the anomaly test)
N_LINEAR = 2_000  # images for the NumPy linear autoencoder (full-batch gradient descent)
K = 16  # bottleneck size, everywhere in this lab
LINEAR_STEPS = 1_500
EPOCHS = 30 if GPU_SCALE else 20
BATCH_SIZE = 128
LR = 1e-3
NOISE_STD = 0.4  # denoising autoencoder: Gaussian noise added to the inputs only
torch.set_num_threads(min(8, torch.get_num_threads()))
print(f"~ torch {torch.__version__}, torchvision {torchvision.__version__}, device {DEVICE}")


# %%
# Worked example by hand: a 2-D linear autoencoder with k = 1, PCA on the same 4 points, and the shape trace.
section("worked example by hand")
X4 = np.array([[2.0, 2.0], [-2.0, -2.0], [1.0, -1.0], [-1.0, 1.0]])  # (n, d) = (4, 2), already centred
C4 = X4.T @ X4 / len(X4)  # (2, 2) covariance
evals, evecs = np.linalg.eigh(C4)  # ascending order
print(f"covariance {C4.tolist()}, eigenvalues {evals[::-1].round(4).tolist()}")
print(f"top eigenvector {np.abs(evecs[:, -1]).round(4).tolist()} (sign is arbitrary)")


def linear_ae_error(X: FloatArray, W_e: FloatArray, W_d: FloatArray) -> float:
    """Mean over examples of the summed squared reconstruction error. X (n, d), W_e (d, k), W_d (k, d)."""
    X_hat = X @ W_e @ W_d  # (n, k) then (n, d)
    return float(np.mean(np.sum((X - X_hat) ** 2, axis=1)))


u = np.array([[1.0], [1.0]]) / np.sqrt(2)  # (2, 1): the top principal direction
for name, W_e, W_d in [("PCA: W_e = u, W_d = u^T", u, u.T),
                       ("W_e = (1/2, 1/2)^T, W_d = (1, 1)", np.array([[0.5], [0.5]]), np.array([[1.0, 1.0]])),
                       ("W_e = (1, 0)^T, W_d = (1, 0)", np.array([[1.0], [0.0]]), np.array([[1.0, 0.0]]))]:
    Z4 = X4 @ W_e  # (4, 1): one number per example
    print(f"{name:34s} codes {Z4.ravel().round(4).tolist()}  error {linear_ae_error(X4, W_e, W_d):.4f}")
print(f"discarded eigenvalue = {evals[0]:.4f}  (PCA's error is the sum of the eigenvalues it drops)")
# One example, one gradient step's direction: x = (2, 2), W_e = (1, 0)^T, W_d = (1/2, 1/2).
x1 = np.array([2.0, 2.0])
W_e1, W_d1 = np.array([[1.0], [0.0]]), np.array([[0.5, 0.5]])
z1 = x1 @ W_e1  # (1,)
r1 = z1 @ W_d1 - x1  # (2,): residual x_hat - x
print(f"x = {x1.tolist()}: z = {z1.tolist()}, x_hat = {(z1 @ W_d1).tolist()}, residual = {r1.tolist()}, "
      f"loss {np.sum(r1**2):.4f}")
print(f"  dl/dW_d = 2 z r^T = {(2 * np.outer(z1, r1)).tolist()};  dl/dW_e = 2 x (r W_d^T) = "
      f"{(2 * np.outer(x1, r1 @ W_d1.T)).ravel().tolist()}")


def conv_out(n: int, k: int, s: int, p: int) -> int:
    """Output size of a convolution: floor((n + 2p - k) / s) + 1."""
    return (n + 2 * p - k) // s + 1


def convT_out(n: int, k: int, s: int, p: int, op: int) -> int:
    """Output size of a transposed convolution: (n - 1) s - 2p + k + output_padding."""
    return (n - 1) * s - 2 * p + k + op


print(f"encoder: 28 -> {conv_out(28, 3, 2, 1)} -> {conv_out(14, 3, 2, 1)} (3x3, stride 2, padding 1); "
      f"flatten 32 x 7 x 7 = {32 * 7 * 7} -> Linear -> {K}")
print(f"decoder: Linear {K} -> 1568 -> (32, 7, 7) -> {convT_out(7, 3, 2, 1, 1)} -> {convT_out(14, 3, 2, 1, 1)} "
      f"(3x3 transposed, stride 2, padding 1, output_padding 1); without output_padding: {convT_out(7, 3, 2, 1, 0)}")
print(f"compression: {28 * 28} pixels -> {K} numbers = {28 * 28 // K}x fewer")

# %%
# Data: Fashion-MNIST (the model's world) and MNIST (the anomalies), as float arrays in [0, 1].
section("data: Fashion-MNIST and MNIST")
fm_tr = torchvision.datasets.FashionMNIST(DATA / "fashion_mnist", train=True, download=True)
fm_te = torchvision.datasets.FashionMNIST(DATA / "fashion_mnist", train=False, download=True)
mn_te = torchvision.datasets.MNIST(DATA / "mnist", train=False, download=True)
print("source: torchvision.datasets.FashionMNIST -> data/fashion_mnist, torchvision.datasets.MNIST -> data/mnist")
idx_tr = rng.permutation(len(fm_tr))[:N_TRAIN]
idx_te = rng.permutation(len(fm_te))[:N_TEST]
idx_mn = rng.permutation(len(mn_te))[:N_TEST]
X_tr = fm_tr.data.numpy()[idx_tr].reshape(-1, 784).astype(np.float64) / 255  # (N_TRAIN, 784)
y_tr = fm_tr.targets.numpy()[idx_tr]
X_te = fm_te.data.numpy()[idx_te].reshape(-1, 784).astype(np.float64) / 255  # (N_TEST, 784)
y_te = fm_te.targets.numpy()[idx_te]
X_mn = mn_te.data.numpy()[idx_mn].reshape(-1, 784).astype(np.float64) / 255  # (N_TEST, 784), digits
print(f"Fashion-MNIST train {X_tr.shape}, test {X_te.shape}; MNIST test {X_mn.shape}; pixel range "
      f"[{X_tr.min():.1f}, {X_tr.max():.1f}]")
print(f"mean pixel: Fashion-MNIST {X_tr.mean():.4f}, MNIST {X_mn.mean():.4f}; "
      f"train class counts {np.bincount(y_tr, minlength=10).tolist()}")

# %%
# From scratch: a linear autoencoder trained by full-batch gradient descent (Adam), compared with PCA.
section("linear autoencoder in NumPy versus PCA")
X_lin = X_tr[:N_LINEAR]
mu_lin = X_lin.mean(axis=0)  # (784,)
Xc = X_lin - mu_lin  # (n, d) centred: the autoencoder has no bias, PCA subtracts the mean
n, d = Xc.shape
_, S, Vt = np.linalg.svd(Xc, full_matrices=False)  # Vt (min(n, d), d): rows are principal directions
P = Vt[:K].T  # (d, K): the top-K principal directions as columns
lam = S**2 / n  # eigenvalues of the covariance, descending
pca_err = linear_ae_error(Xc, P, P.T)
print(f"n = {n}, d = {d}, k = {K}; total variance {lam.sum():.4f}, kept by PCA {lam[:K].sum():.4f} "
      f"({lam[:K].sum() / lam.sum():.1%})")
print(f"PCA reconstruction error {pca_err:.4f} = sum of the {d - K} discarded eigenvalues {lam[K:].sum():.4f}")
print(f"eigenvalues 15, 16, 17: {lam[14]:.4f}, {lam[15]:.4f}, {lam[16]:.4f} (a small gap after 16)")


def principal_angles_deg(A: FloatArray, B: FloatArray) -> FloatArray:
    """Angles between the column spaces of A (d, k) and B (d, k), in degrees, ascending."""
    Qa, _ = np.linalg.qr(A)  # orthonormal basis of span(A), (d, k)
    Qb, _ = np.linalg.qr(B)
    cosines = np.linalg.svd(Qa.T @ Qb, compute_uv=False)  # (k,): cosines of the principal angles
    return np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0)))  # cosines descend, so angles ascend


def train_linear_ae(X: FloatArray, k: int, steps: int, lr: float) -> tuple[FloatArray, FloatArray]:
    """Minimize mean ||x - x W_e W_d||^2 with Adam from small random weights. X (n, d) -> W_e (d, k), W_d (k, d)."""
    n_, d_ = X.shape
    W_e = rng.normal(0, 0.01, (d_, k))
    W_d = rng.normal(0, 0.01, (k, d_))
    m = [np.zeros_like(W_e), np.zeros_like(W_d)]
    v = [np.zeros_like(W_e), np.zeros_like(W_d)]
    b1, b2, eps = 0.9, 0.999, 1e-8
    for step in range(1, steps + 1):
        Z = X @ W_e  # (n, k): codes
        R = Z @ W_d - X  # (n, d): residuals x_hat - x
        g_d = 2 / n_ * Z.T @ R  # (k, d)
        g_e = 2 / n_ * X.T @ (R @ W_d.T)  # (d, n) @ (n, k) -> (d, k)
        for i, (W, g) in enumerate([(W_e, g_e), (W_d, g_d)]):
            m[i] = b1 * m[i] + (1 - b1) * g
            v[i] = b2 * v[i] + (1 - b2) * g * g
            W -= lr * (m[i] / (1 - b1**step)) / (np.sqrt(v[i] / (1 - b2**step)) + eps)
        if step in (250, 500, 1000, steps):
            ang = principal_angles_deg(W_d.T, P)
            print(f"  step {step:5d}: error {np.mean(np.sum(R**2, axis=1)):.4f}, principal angles to PCA: "
                  f"median {np.median(ang):.2f} deg, max {ang.max():.2f} deg")
    return W_e, W_d


W_e, W_d = train_linear_ae(Xc, K, LINEAR_STEPS, lr=2e-3)
ae_err = linear_ae_error(Xc, W_e, W_d)
angles = principal_angles_deg(W_d.T, P)
print(f"linear autoencoder error {ae_err:.4f} vs PCA {pca_err:.4f} (ratio {ae_err / pca_err:.5f})")
dec = W_d / np.linalg.norm(W_d, axis=1, keepdims=True)  # (k, d): decoder rows as unit vectors
cos_to_pc = np.abs(dec @ P)  # (k, k): |cosine| between decoder vector i and principal direction j
print(f"best |cosine| of each decoder vector with any single principal direction: "
      f"{np.round(cos_to_pc.max(axis=1), 2).tolist()}")
print(f"decoder vectors orthogonal? max |cosine| between two of them {np.abs(np.triu(dec @ dec.T, 1)).max():.3f}; "
      f"norms {np.linalg.norm(W_d, axis=1).min():.3f} to {np.linalg.norm(W_d, axis=1).max():.3f}")

# %%
# Library check: scikit-learn PCA gives the same error; scipy gives the same principal angles.
section("checked against scikit-learn PCA and scipy")
pca16 = PCA(n_components=K, svd_solver="full").fit(X_lin)
X_rec = pca16.inverse_transform(pca16.transform(X_lin))
sk_err = float(np.mean(np.sum((X_lin - X_rec) ** 2, axis=1)))
np.testing.assert_allclose(sk_err, pca_err, rtol=1e-6)
print(f"scikit-learn PCA error {sk_err:.4f}: matches the SVD: OK")
sp_angles = np.sort(np.degrees(subspace_angles(W_d.T, P)))
np.testing.assert_allclose(sp_angles, angles, atol=1e-4)  # degrees; arccos near 0 is ill-conditioned
print(f"scipy.linalg.subspace_angles: max {sp_angles.max():.4f} deg: matches mine: OK")

# %%
# PyTorch: a convolutional autoencoder with a 16-number bottleneck, and the same model trained as a denoiser.
section("convolutional autoencoder in PyTorch")


class ConvAE(nn.Module):
    """(B, 1, 28, 28) -> code (B, k) -> (B, 1, 28, 28) in [0, 1]."""

    def __init__(self, k: int = K) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),  # (B, 16, 14, 14)
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),  # (B, 32, 7, 7)
            nn.Flatten(), nn.Linear(32 * 7 * 7, k),  # (B, k): the bottleneck, no activation
        )
        self.decoder = nn.Sequential(
            nn.Linear(k, 32 * 7 * 7), nn.ReLU(), nn.Unflatten(1, (32, 7, 7)),  # (B, 32, 7, 7)
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),  # (B, 16, 14, 14)
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid(),  # (B, 1, 28, 28)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def shape_trace(model: ConvAE) -> None:
    """Print and assert the shape after every layer for one batch of 2."""
    h = torch.zeros(2, 1, 28, 28)
    trace = []
    for layer in [*model.encoder, *model.decoder]:
        h = layer(h)
        if isinstance(layer, (nn.Conv2d, nn.Linear, nn.ConvTranspose2d, nn.Unflatten)):
            trace.append(f"{type(layer).__name__} {tuple(h.shape[1:])}")
    assert h.shape == (2, 1, 28, 28), h.shape
    print("shape trace: " + ", ".join(trace))


def to_tensor(X: FloatArray) -> torch.Tensor:
    """(n, 784) floats -> (n, 1, 28, 28) float32 tensor."""
    return torch.tensor(X, dtype=torch.float32).view(-1, 1, 28, 28)


def train_ae(noise_std: float, seed: int = SEED) -> tuple[ConvAE, list[float]]:
    """Train a ConvAE with MSE to reproduce clean images from inputs with N(0, noise_std^2) noise (0 = plain)."""
    torch.manual_seed(seed)
    model = ConvAE().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loader = DataLoader(TensorDataset(to_tensor(X_tr)), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    losses = []
    for _ in range(EPOCHS):
        total = 0.0
        for (xb,) in loader:
            xb = xb.to(DEVICE)
            x_in = (xb + noise_std * torch.randn_like(xb)).clamp(0, 1) if noise_std > 0 else xb  # noise on inputs only
            loss = nn.functional.mse_loss(model(x_in), xb)  # target is always the clean image
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        losses.append(total / len(X_tr))
    return model.eval(), losses


@torch.no_grad()
def per_image_error(model: ConvAE, X_in: FloatArray, X_target: FloatArray) -> FloatArray:
    """Summed squared error per image, same units as the NumPy part. -> (n,)."""
    out = model(to_tensor(X_in).to(DEVICE)).cpu().view(-1, 784).double().numpy()
    return np.sum((out - X_target) ** 2, axis=1)


@torch.no_grad()
def encode(model: ConvAE, X: FloatArray) -> FloatArray:
    """Codes of the bottleneck. X (n, 784) -> (n, k)."""
    return model.encoder(to_tensor(X).to(DEVICE)).cpu().double().numpy()


ae = ConvAE()
shape_trace(ae)
print(f"parameters: {sum(p.numel() for p in ae.parameters()):,}")
t_train = time.perf_counter()
ae, ae_losses = train_ae(noise_std=0.0)
print(f"~ trained in {time.perf_counter() - t_train:.1f} s")
print(f"train MSE per pixel by epoch: {' '.join(f'{v:.4f}' for v in ae_losses)}")
pca_full = PCA(n_components=K, svd_solver="full").fit(X_tr)
pca_te_err = np.sum((X_te - pca_full.inverse_transform(pca_full.transform(X_te))) ** 2, axis=1)
ae_te_err = per_image_error(ae, X_te, X_te)
print(f"test error per image (summed squared, {N_TEST} images): PCA-{K} {pca_te_err.mean():.4f}, "
      f"conv autoencoder {ae_te_err.mean():.4f}, mean image {np.sum((X_te - X_tr.mean(0)) ** 2, 1).mean():.4f}")

# %%
section("denoising autoencoder")
dae, dae_losses = train_ae(noise_std=NOISE_STD)
g = np.random.default_rng(SEED + 1)
X_te_noisy = np.clip(X_te + NOISE_STD * g.normal(size=X_te.shape), 0, 1)
print(f"noise: N(0, {NOISE_STD}^2) per pixel, clipped to [0, 1]; train MSE by epoch: "
      f"{' '.join(f'{v:.4f}' for v in dae_losses)}")
rows = [("noisy input itself", np.sum((X_te_noisy - X_te) ** 2, 1)),
        ("plain autoencoder on noisy input", per_image_error(ae, X_te_noisy, X_te)),
        ("denoising autoencoder on noisy input", per_image_error(dae, X_te_noisy, X_te)),
        ("plain autoencoder on clean input", ae_te_err),
        ("denoising autoencoder on clean input", per_image_error(dae, X_te, X_te))]
for name, err in rows:
    print(f"{name:38s} error vs the clean image {err.mean():8.4f}")

# %%
# Two uses of the learned code: k-NN classification on 16 numbers, and reconstruction error as an anomaly score.
section("using the code: k-NN on 16 numbers and anomaly detection")
Z_tr, Z_te = encode(ae, X_tr), encode(ae, X_te)
for name, A_tr, A_te in [("raw pixels (784)", X_tr, X_te),
                         (f"PCA codes ({K})", pca_full.transform(X_tr), pca_full.transform(X_te)),
                         (f"autoencoder codes ({K})", Z_tr, Z_te)]:
    knn = KNeighborsClassifier(n_neighbors=5).fit(A_tr, y_tr)
    print(f"5-NN test accuracy on {name:24s} {knn.score(A_te, y_te):.4f}")
mn_err = per_image_error(ae, X_mn, X_mn)
pca_mn_err = np.sum((X_mn - pca_full.inverse_transform(pca_full.transform(X_mn))) ** 2, axis=1)
labels = np.r_[np.zeros(N_TEST), np.ones(N_TEST)]  # 1 = anomaly (an MNIST digit)
print(f"reconstruction error, conv autoencoder: Fashion-MNIST test mean {ae_te_err.mean():.4f}, "
      f"MNIST mean {mn_err.mean():.4f}")
print(f"AUROC, MNIST digits as anomalies: conv autoencoder {roc_auc_score(labels, np.r_[ae_te_err, mn_err]):.4f}, "
      f"PCA-{K} {roc_auc_score(labels, np.r_[pca_te_err, pca_mn_err]):.4f}")
thr = np.quantile(ae_te_err, 0.95)  # flag the 5% worst-reconstructed normal images
print(f"threshold at the 95th percentile of normal errors ({thr:.4f}): flags {np.mean(mn_err > thr):.1%} of MNIST, "
      f"{np.mean(ae_te_err > thr):.1%} of Fashion-MNIST")
per_class = [ae_te_err[y_te == c].mean() for c in range(10)]
print(f"mean error by Fashion-MNIST class: {' '.join(f'{fm_tr.classes[c].split("/")[0]} {v:.1f}' for c, v in enumerate(per_class))}")

# %%
# Why an autoencoder is not a generator: decode random codes drawn with the same mean and spread as the real ones.
section("decoding random codes")
with warnings.catch_warnings():  # lbfgs stops at 300 iterations before full convergence; fine for a judge
    warnings.simplefilter("ignore", ConvergenceWarning)
    clf = LogisticRegression(max_iter=300).fit(X_tr, y_tr)  # a pixel classifier, used only to judge decoded images
print(f"pixel classifier (logistic regression) test accuracy {clf.score(X_te, y_te):.4f}")
z_mu, z_sd = Z_tr.mean(axis=0), Z_tr.std(axis=0)  # (K,) each
Z_rand = z_mu + z_sd * rng.normal(size=(N_TEST, K))  # (N_TEST, K): independent Gaussian per code dimension
with torch.no_grad():
    X_dec_real = ae.decoder(torch.tensor(Z_te, dtype=torch.float32)).view(-1, 784).double().numpy()
    X_dec_rand = ae.decoder(torch.tensor(Z_rand, dtype=torch.float32)).view(-1, 784).double().numpy()
for name, imgs in [("real test images", X_te), ("decoded real test codes", X_dec_real),
                   ("decoded random codes", X_dec_rand)]:
    conf = clf.predict_proba(imgs).max(axis=1)
    print(f"{name:24s} classifier confidence: mean {conf.mean():.3f}, share above 0.9 {np.mean(conf > 0.9):.1%}")
nn_codes = NearestNeighbors(n_neighbors=1).fit(Z_tr)
d_real = nn_codes.kneighbors(Z_te)[0].ravel()
d_rand = nn_codes.kneighbors(Z_rand)[0].ravel()
print(f"distance to the nearest training code: real test codes median {np.median(d_real):.2f}, "
      f"random codes median {np.median(d_rand):.2f} ({np.median(d_rand) / np.median(d_real):.1f}x farther)")

# %%
# Key plot: originals, PCA and autoencoder reconstructions, noisy inputs, plain and denoising outputs.
show = rng.choice(N_TEST, size=8, replace=False)
with torch.no_grad():
    panels = [("original", X_te[show]),
              (f"PCA-{K}", pca_full.inverse_transform(pca_full.transform(X_te[show]))),
              (f"conv AE ({K})", ae(to_tensor(X_te[show])).view(-1, 784).numpy()),
              (f"noisy (σ={NOISE_STD})", X_te_noisy[show]),
              ("plain AE on noisy", ae(to_tensor(X_te_noisy[show])).view(-1, 784).numpy()),
              ("denoising AE", dae(to_tensor(X_te_noisy[show])).view(-1, 784).numpy()),
              ("random codes", X_dec_rand[:8])]
fig, axes = plt.subplots(len(panels), 8, figsize=(8, 7.7), dpi=120)
for r, (name, imgs) in enumerate(panels):
    for c in range(8):
        axes[r, c].imshow(np.clip(imgs[c].reshape(28, 28), 0, 1), cmap="gray", vmin=0, vmax=1)
        axes[r, c].set_xticks([])
        axes[r, c].set_yticks([])
    axes[r, 0].set_ylabel(name, fontsize=8)
fig.suptitle(f"16 numbers per image: the conv AE keeps more shape than PCA ({ae_te_err.mean():.1f} vs "
             f"{pca_te_err.mean():.1f} error);\nthe denoising AE removes noise the plain AE copies; random codes decode to blurry blends",
             fontsize=9)
fig.tight_layout()
key_path = IMG / "g1_1_reconstructions_denoising.png"
fig.savefig(key_path, dpi=66, bbox_inches="tight")  # dpi 66 keeps the PNG under ~150 KB
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Set K = 2 and scatter the codes coloured by class. Then decode random points: what do you get, and why?
# - Add a ReLU after the bottleneck Linear. How many of the 16 code dimensions end up always 0 ("dead")?
# - Train the linear autoencoder with plain gradient descent (lr 0.02) instead of Adam. The error matches PCA quickly;
#   how many steps until the max principal angle is below 1 degree?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
