# %% [markdown]
# # G1.1 exercise 2 — bottleneck sweep and decoding random codes (answer key)
# Run: uv run python answers/lessons/G/g1_1_autoencoders_ex2.py   (CPU, ~2.5 min)

# %%
from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")  # see labs/G/g1_1_autoencoders.py
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch
import torchvision
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

FloatArray = npt.NDArray[np.float64]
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


ROOT = repo_root()
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "g1_1_ex2"
OUT.mkdir(parents=True, exist_ok=True)
N_TRAIN, N_TEST, EPOCHS, BATCH_SIZE, LR = 10_000, 2_000, 20, 128, 1e-3
KS = [2, 4, 8, 16, 32, 64]
torch.set_num_threads(min(8, torch.get_num_threads()))


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# Same data and split as the lab (same rng calls in the same order).
fm_tr = torchvision.datasets.FashionMNIST(DATA / "fashion_mnist", train=True, download=True)
fm_te = torchvision.datasets.FashionMNIST(DATA / "fashion_mnist", train=False, download=True)
idx_tr = rng.permutation(len(fm_tr))[:N_TRAIN]
idx_te = rng.permutation(len(fm_te))[:N_TEST]
X_tr = fm_tr.data.numpy()[idx_tr].reshape(-1, 784).astype(np.float64) / 255
y_tr = fm_tr.targets.numpy()[idx_tr]
X_te = fm_te.data.numpy()[idx_te].reshape(-1, 784).astype(np.float64) / 255
y_te = fm_te.targets.numpy()[idx_te]


class ConvAE(nn.Module):
    """The lab's autoencoder with a configurable bottleneck k. (B, 1, 28, 28) -> (B, k) -> (B, 1, 28, 28)."""

    def __init__(self, k: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 7 * 7, k),
        )
        self.decoder = nn.Sequential(
            nn.Linear(k, 32 * 7 * 7), nn.ReLU(), nn.Unflatten(1, (32, 7, 7)),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def to_tensor(X: FloatArray) -> torch.Tensor:
    """(n, 784) -> (n, 1, 28, 28) float32."""
    return torch.tensor(X, dtype=torch.float32).view(-1, 1, 28, 28)


def train_ae(k: int) -> ConvAE:
    """Train the lab's recipe (Adam 1e-3, MSE, 20 epochs) with bottleneck k."""
    torch.manual_seed(SEED)
    model = ConvAE(k)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loader = DataLoader(TensorDataset(to_tensor(X_tr)), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    for _ in range(EPOCHS):
        for (xb,) in loader:
            loss = nn.functional.mse_loss(model(xb), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


# %%
section("2(a) bottleneck sweep: conv autoencoder vs PCA")
rows = []
models: dict[int, ConvAE] = {}
for k in KS:
    model = train_ae(k)
    models[k] = model
    with torch.no_grad():
        rec = model(to_tensor(X_te)).view(-1, 784).double().numpy()
        Z_tr = model.encoder(to_tensor(X_tr)).double().numpy()
        Z_te = model.encoder(to_tensor(X_te)).double().numpy()
    ae_err = np.sum((rec - X_te) ** 2, axis=1).mean()
    pca = PCA(n_components=k, svd_solver="full").fit(X_tr)
    pca_err = np.sum((pca.inverse_transform(pca.transform(X_te)) - X_te) ** 2, axis=1).mean()
    acc_ae = KNeighborsClassifier(5).fit(Z_tr, y_tr).score(Z_te, y_te)
    acc_pca = KNeighborsClassifier(5).fit(pca.transform(X_tr), y_tr).score(pca.transform(X_te), y_te)
    rows.append((k, ae_err, pca_err, acc_ae, acc_pca))
    print(f"k = {k:2d}: test error AE {ae_err:7.4f}  PCA {pca_err:7.4f}  (AE / PCA {ae_err / pca_err:.3f})  | "
          f"5-NN on codes: AE {acc_ae:.4f}  PCA {acc_pca:.4f}")
print("5-NN on raw pixels (reference, from the lab): 0.8305")

ks = np.array([r[0] for r in rows])
fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=120)
axes[0].plot(ks, [r[1] for r in rows], "o-", label="conv autoencoder")
axes[0].plot(ks, [r[2] for r in rows], "s--", label="PCA")
axes[0].set(xscale="log", xlabel="bottleneck size k (log scale)", ylabel="test error per image (summed squared)",
            title="The autoencoder's lead over PCA is largest at small k")
axes[1].plot(ks, [r[3] for r in rows], "o-", label="autoencoder codes")
axes[1].plot(ks, [r[4] for r in rows], "s--", label="PCA codes")
axes[1].axhline(0.8305, color="gray", ls=":", label="raw pixels")
axes[1].set(xscale="log", xlabel="bottleneck size k (log scale)", ylabel="5-NN test accuracy",
            title="Codes as features: 8-16 numbers already match pixels")
for ax in axes:
    ax.legend(loc="best")
fig.tight_layout()
fig.savefig(OUT / "sweep.png", dpi=120, bbox_inches="tight")
plt.close(fig)

# %%
section("2(b) decoding random codes with k = 2")
m2 = models[2]
with torch.no_grad():
    Z2 = m2.encoder(to_tensor(X_te)).double().numpy()  # (n, 2)
    Z2_tr = m2.encoder(to_tensor(X_tr)).double().numpy()
mu2, sd2 = Z2.mean(0), Z2.std(0)
print(f"real codes: mean {mu2.round(2).tolist()}, std {sd2.round(2).tolist()}, "
      f"min {Z2.min(0).round(2).tolist()}, max {Z2.max(0).round(2).tolist()}")
z_rand = mu2 + sd2 * rng.normal(size=(N_TEST, 2))  # same mean and spread as the real codes
# How far is each random code from the nearest real (training) code, compared with real test codes?
def nearest(A: FloatArray, B: FloatArray) -> FloatArray:
    """Distance from each row of A to its nearest row of B. A (m, k), B (n, k) -> (m,)."""
    return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min(axis=1)


d_real, d_rand = nearest(Z2, Z2_tr), nearest(z_rand, Z2_tr)
print(f"distance to the nearest training code: real test codes median {np.median(d_real):.3f}, random codes median "
      f"{np.median(d_rand):.3f}; random codes farther than the 99th percentile of real ones: "
      f"{np.mean(d_rand > np.quantile(d_real, 0.99)):.1%}")
with warnings.catch_warnings():  # as in the lab: a judge, not fully converged
    warnings.simplefilter("ignore", ConvergenceWarning)
    clf = LogisticRegression(max_iter=300).fit(X_tr, y_tr)
with torch.no_grad():
    dec_rand = m2.decoder(torch.tensor(z_rand, dtype=torch.float32)).view(-1, 784).double().numpy()
    dec_real = m2.decoder(torch.tensor(Z2, dtype=torch.float32)).view(-1, 784).double().numpy()
for name, imgs in [("decoded real codes", dec_real), ("decoded random codes", dec_rand)]:
    conf = clf.predict_proba(imgs).max(axis=1)
    print(f"{name:22s}: classifier confidence mean {conf.mean():.3f}, share above 0.9 {np.mean(conf > 0.9):.1%}")
far = d_rand > np.quantile(d_real, 0.99)
conf_rand = clf.predict_proba(dec_rand).max(axis=1)
print(f"random codes outside the data cloud ({far.sum()}): confidence mean {conf_rand[far].mean():.3f}; "
      f"inside ({(~far).sum()}): {conf_rand[~far].mean():.3f}")
fig, axes = plt.subplots(2, 10, figsize=(10, 2.4), dpi=100)
for c in range(10):
    axes[0, c].imshow(dec_real[c].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
    axes[1, c].imshow(dec_rand[c].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
axes[0, 0].set_ylabel("real", fontsize=8)
axes[1, 0].set_ylabel("random", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "random_codes.png", dpi=100, bbox_inches="tight")
plt.close(fig)
fig, ax = plt.subplots(figsize=(5, 4.5), dpi=120)
markers = "o^sDv<>pPX"
for c in range(10):
    sel = y_te == c
    ax.scatter(Z2[sel, 0], Z2[sel, 1], s=4, marker=markers[c], label=fm_tr.classes[c].split("/")[0])
ax.scatter(z_rand[:100, 0], z_rand[:100, 1], s=14, c="k", marker="x", label="random")
ax.set(xlabel="code 1", ylabel="code 2", title="k = 2 codes: classes in arms, gaps between them")
ax.legend(fontsize=6, markerscale=2, loc="best")
fig.tight_layout()
fig.savefig(OUT / "codes_k2.png", dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"figures in {OUT.relative_to(ROOT).as_posix()}/")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
