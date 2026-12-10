# %% [markdown]
# # G2.1 Vision Transformers: images as patch tokens — lab
# Lesson: lessons/G/g2_1_vision_transformers.md
# Run: uv run python labs/G/g2_1_vision_transformers.py   (CPU, defaults: ~4 min; needs Fashion-MNIST (~30 MB) and
#      CIFAR-10 (~170 MB) in data/, downloaded if missing, google/vit-base-patch16-224 (~350 MB, Hugging Face cache)
#      and the ImageNet resnet18 weights (~45 MB, data/torch_hub/))
# GPU: helpful (GPU_SCALE: the tiny ViT on all 60,000 images for 30 epochs, and 10,000 probe images; ~20 min on a T4)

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
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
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
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import ViTImageProcessor, ViTModel
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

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
OUT = ROOT / "outputs" / "g2_1"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "G" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)
torch.hub.set_dir(str(DATA / "torch_hub"))  # pretrained resnet18 weights cached in data/, never in git


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min.
GPU_SCALE = False
N_TRAIN = 60_000 if GPU_SCALE else 10_000  # Fashion-MNIST training images for the tiny ViT and the CNN
N_TEST = 10_000 if GPU_SCALE else 2_000
EPOCHS = 30 if GPU_SCALE else 6
BATCH_SIZE = 128
PATCH = 4  # 28 / 4 = 7 patches per side, 49 patch tokens
D_MODEL, N_HEADS, N_LAYERS = 64, 4, 4
N_PROBE_TRAIN = 10_000 if GPU_SCALE else 500  # CIFAR-10 images for the linear probe
N_PROBE_TEST = 2_000 if GPU_SCALE else 250
VIT_NAME = "google/vit-base-patch16-224"  # ~86M parameters; VERIFY (as of 2026-12) the checkpoint and its licence
VIT_REVISION = "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"  # pinned so the printed numbers stay reproducible
torch.set_num_threads(8)
print(f"~ torch {torch.__version__}, torchvision {torchvision.__version__}, device {DEVICE}")

# %%
# Worked example by hand: patchify a 4x4 image with P = 2, embed each patch with a hand-picked (4, 2) matrix.
section("worked example by hand")
X_h = np.arange(1, 17, dtype=np.float64).reshape(1, 1, 4, 4)  # (B, C, H, W) = (1, 1, 4, 4)
W_h = np.array([[0.25, 1.0], [0.25, 0.0], [0.25, 0.0], [0.25, -1.0]])  # (P*P*C, d) = (4, 2): mean, TL - BR


def patchify(X: FloatArray, P: int) -> FloatArray:
    """Cut images into non-overlapping P x P patches. X (B, C, H, W) -> (B, N, C*P*P), N = (H/P)(W/P), row-major."""
    B, C, H, W = X.shape
    assert H % P == 0 and W % P == 0, (H, W, P)
    X = X.reshape(B, C, H // P, P, W // P, P)  # split each spatial axis into (which patch, where inside it)
    X = X.transpose(0, 2, 4, 1, 3, 5)  # (B, H/P, W/P, C, P, P): patch grid first, patch contents last
    return X.reshape(B, (H // P) * (W // P), C * P * P)


def unpatchify(Pt: FloatArray, C: int, H: int, W: int, P: int) -> FloatArray:
    """Inverse of patchify. Pt (B, N, C*P*P) -> (B, C, H, W)."""
    B = Pt.shape[0]
    X = Pt.reshape(B, H // P, W // P, C, P, P).transpose(0, 3, 1, 4, 2, 5)  # (B, C, H/P, P, W/P, P)
    return X.reshape(B, C, H, W)


patches_h = patchify(X_h, 2)  # (1, 4, 4)
print("image:\n" + "\n".join(" ".join(f"{v:3.0f}" for v in row) for row in X_h[0, 0]))
for i, p in enumerate(patches_h[0]):
    print(f"patch {i + 1}: {p.astype(int).tolist()} -> embedding {(p @ W_h).round(2).tolist()}")
for side, P in [(224, 16), (28, 4), (32, 4), (384, 16)]:
    N = (side // P) ** 2
    print(f"{side}x{side} image, patch {P}: N = ({side}/{P})^2 = {N} patch tokens (+1 class token = {N + 1})")
print(f"ViT-B/16 patch embedding parameters: P*P*C*d + d = 16*16*3*768 + 768 = {16 * 16 * 3 * 768 + 768:,}")
print(f"attention score entries per head: 197^2 = {197**2:,} (patch tokens) vs 784^2 = {784**2:,} "
      "(one token per pixel of a 28x28 image)")

# %%
# From scratch: patchify / unpatchify round-trip, the same order as torch's F.unfold, and Linear == Conv2d.
section("patchify from scratch, checked against torch")
X_r = rng.normal(size=(2, 3, 32, 32))  # (B, C, H, W)
pt = patchify(X_r, 4)
assert pt.shape == (2, 64, 48), pt.shape  # N = 8 * 8, C*P*P = 3 * 16
np.testing.assert_array_equal(unpatchify(pt, 3, 32, 32, 4), X_r)
print(f"patchify (2, 3, 32, 32) -> {pt.shape}; unpatchify round-trips exactly: OK")
unf = F.unfold(torch.tensor(X_r), kernel_size=4, stride=4).transpose(1, 2).numpy()  # (B, C*P*P, N) -> (B, N, C*P*P)
np.testing.assert_allclose(pt, unf, rtol=0, atol=0)
print("matches F.unfold(kernel_size=4, stride=4).transpose(1, 2), same feature order (C, then P rows, then P cols): OK")
conv = nn.Conv2d(3, 8, kernel_size=4, stride=4).double()  # (d, C, P, P) weights
lin = nn.Linear(48, 8).double()
with torch.no_grad():
    lin.weight.copy_(conv.weight.reshape(8, 48))  # flatten each kernel in the patch's (C, P, P) order
    lin.bias.copy_(conv.bias)
    out_conv = conv(torch.tensor(X_r)).flatten(2).transpose(1, 2)  # (B, d, 8, 8) -> (B, 64, d)
    out_lin = lin(torch.tensor(pt))  # (B, 64, d)
torch.testing.assert_close(out_lin, out_conv, rtol=1e-12, atol=1e-12)
print(f"Linear(48, 8) on patches == Conv2d(3, 8, kernel_size=4, stride=4) after copying weights: OK, "
      f"output {tuple(out_lin.shape)}")

# %%
# Data: Fashion-MNIST, pixels in [0, 1], normalized with the training mean and std.
section("data: Fashion-MNIST")
fm_tr = torchvision.datasets.FashionMNIST(DATA / "fashion_mnist", train=True, download=True)
fm_te = torchvision.datasets.FashionMNIST(DATA / "fashion_mnist", train=False, download=True)
print("source: torchvision.datasets.FashionMNIST -> data/fashion_mnist")
idx_tr = rng.permutation(len(fm_tr))[:N_TRAIN]
idx_te = rng.permutation(len(fm_te))[:N_TEST]
X_tr = fm_tr.data[idx_tr].float().div(255).unsqueeze(1)  # (N_TRAIN, 1, 28, 28)
X_te = fm_te.data[idx_te].float().div(255).unsqueeze(1)
mean, std = X_tr.mean().item(), X_tr.std().item()
X_tr, X_te = (X_tr - mean) / std, (X_te - mean) / std
y_tr, y_te = fm_tr.targets[idx_tr], fm_te.targets[idx_te]
print(f"train {tuple(X_tr.shape)}, test {tuple(X_te.shape)}; normalized with train mean {mean:.4f}, std {std:.4f}")

# %%
# A tiny ViT: patch embedding, class token, learned position embeddings, F1.2 blocks without the causal mask.
section("a tiny ViT and a CNN of similar size")


class Block(nn.Module):
    """Pre-LN transformer block (from labs/F/f1_2_transformer_block.py), causal mask optional. (B, T, d) -> (B, T, d)."""

    def __init__(self, d: int, n_heads: int, causal: bool = False) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n_heads, self.causal = n_heads, causal

    def attn(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.n_heads, -1).transpose(1, 2) for t in (q, k, v))  # (B, h, T, d_k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)  # an encoder: every patch sees every patch
        return self.proj(a.transpose(1, 2).reshape(B, T, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class TinyViT(nn.Module):
    """x (B, 1, 28, 28) -> logits (B, 10), via 49 patch tokens + 1 class token."""

    def __init__(self, P: int = PATCH, d: int = D_MODEL, n_heads: int = N_HEADS, n_layers: int = N_LAYERS,
                 C: int = 1, side: int = 28, n_classes: int = 10) -> None:
        super().__init__()
        self.n_patches = (side // P) ** 2
        self.patch_embed = nn.Conv2d(C, d, kernel_size=P, stride=P)  # == Linear(P*P*C, d) on patches
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, self.n_patches + 1, d) * 0.02)  # learned, one vector per position
        self.blocks = nn.Sequential(*[Block(d, n_heads) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, d, 7, 7) -> (B, 49, d)
        h = torch.cat([self.cls.expand(len(x), -1, -1), h], dim=1)  # (B, 50, d)
        h = self.blocks(h + self.pos)  # (B, 50, d)
        return self.head(self.ln(h[:, 0]))  # read the class token only -> (B, 10)


def small_cnn() -> nn.Sequential:
    """The D1.2 small CNN with a wider head, to match the ViT's parameter count. (B, 1, 28, 28) -> (B, 10)."""
    return nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # (32, 14, 14)
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # (64, 7, 7)
        nn.Flatten(), nn.Linear(64 * 7 * 7, 64), nn.ReLU(), nn.Linear(64, 10),
    )


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


torch.manual_seed(SEED)
vit = TinyViT().to(DEVICE)
with torch.no_grad():
    probe = vit(X_tr[:2].to(DEVICE))
assert probe.shape == (2, 10), probe.shape
print(f"tiny ViT: {vit.n_patches} patch tokens + 1 class token, d = {D_MODEL}, {N_HEADS} heads, {N_LAYERS} blocks; "
      f"parameters {n_params(vit):,} (patch embedding {n_params(vit.patch_embed):,}, position embeddings "
      f"{vit.pos.numel():,}, blocks {n_params(vit.blocks):,})")
print(f"small CNN parameters {n_params(small_cnn()):,}")


def train_and_track(model: nn.Module, epochs: int, lr: float) -> list[tuple[float, float]]:
    """AdamW with a one-cycle schedule (C3.2); returns (train loss, test accuracy) after every epoch."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader))
    hist = []
    for _ in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            acc = (model(X_te.to(DEVICE)).argmax(1).cpu() == y_te).float().mean().item()
        hist.append((tot / N_TRAIN, acc))
    return hist


histories = {}
for name, build in [("tiny ViT", lambda: vit), ("small CNN", small_cnn)]:
    torch.manual_seed(SEED)
    model = build().to(DEVICE)
    t_fit = time.perf_counter()
    histories[name] = train_and_track(model, EPOCHS, lr=2e-3)
    print(f"~ {name} trained {EPOCHS} epochs in {time.perf_counter() - t_fit:.0f} s")
    print(f"{name:9s}: test accuracy by epoch {' '.join(f'{a:.4f}' for _, a in histories[name])}; "
          f"final train loss {histories[name][-1][0]:.4f}")

# %%
# What the position embeddings learned: cosine similarity between every pair of the 49 patch positions.
section("learned position embeddings")
with torch.no_grad():
    pe = vit.pos[0, 1:].cpu()  # (49, d), class token excluded
    pe_n = F.normalize(pe, dim=1)
    sim = (pe_n @ pe_n.T).numpy()  # (49, 49)
    init_pe = F.normalize(torch.randn(49, D_MODEL, generator=torch.Generator().manual_seed(SEED)) * 0.02, dim=1)
    sim_init = (init_pe @ init_pe.T).numpy()
side = 28 // PATCH
rows, cols = np.divmod(np.arange(side * side), side)
dist = np.maximum(np.abs(rows[:, None] - rows[None]), np.abs(cols[:, None] - cols[None]))  # grid (Chebyshev) distance
same_row = (rows[:, None] == rows[None]) & (dist >= 2)
same_col = (cols[:, None] == cols[None]) & (dist >= 2)
other = (rows[:, None] != rows[None]) & (cols[:, None] != cols[None]) & (dist >= 2)
for label, S in [("at initialization (random)", sim_init), ("after training", sim)]:
    by_d = [S[dist == k].mean() for k in (1, 2, 3)]
    print(f"{label:27s}: mean cosine similarity at grid distance 1, 2, 3: {' '.join(f'{v:+.3f}' for v in by_d)}; "
          f"same column (distance >= 2) {S[same_col].mean():+.3f}, same row {S[same_row].mean():+.3f}, "
          f"neither {S[other].mean():+.3f}")

# %%
# A pretrained ViT through Hugging Face: check its patch embedding against ours, then a linear probe on CIFAR-10.
section("pretrained ViT: our patch embedding versus the library's")
processor = ViTImageProcessor.from_pretrained(VIT_NAME, revision=VIT_REVISION)
vit_b = ViTModel.from_pretrained(VIT_NAME, revision=VIT_REVISION, add_pooling_layer=False).eval()
print(f"{VIT_NAME}: parameters {n_params(vit_b):,}; patch size {vit_b.config.patch_size}, d {vit_b.config.hidden_size}, "
      f"{vit_b.config.num_hidden_layers} blocks, {vit_b.config.num_attention_heads} heads; processor resizes to "
      f"{processor.size['height']}x{processor.size['width']}, mean {list(processor.image_mean)}, "
      f"std {list(processor.image_std)}")
cifar_tr = torchvision.datasets.CIFAR10(DATA / "cifar10", train=True, download=True)
cifar_te = torchvision.datasets.CIFAR10(DATA / "cifar10", train=False, download=True)
print("source: torchvision.datasets.CIFAR10 -> data/cifar10")
pix = processor(images=[cifar_te[i][0] for i in range(2)], return_tensors="pt")["pixel_values"]  # (2, 3, 224, 224)
proj = vit_b.embeddings.patch_embeddings.projection  # Conv2d(3, 768, 16, stride 16)
with torch.no_grad():
    ours = patchify(pix.double().numpy(), 16) @ proj.weight.double().reshape(768, -1).T.numpy() \
        + proj.bias.double().numpy()  # (2, 196, 768)
    cls_tok = vit_b.embeddings.cls_token.double().numpy()  # (1, 1, 768)
    ours = np.concatenate([np.repeat(cls_tok, 2, axis=0), ours], axis=1) \
        + vit_b.embeddings.position_embeddings.double().numpy()  # (2, 197, 768)
    theirs = vit_b.embeddings(pix).double().numpy()
np.testing.assert_allclose(ours, theirs, rtol=1e-4, atol=1e-4)  # float32 conv inside the library
print(f"pixel_values {tuple(pix.shape)} -> our patchify @ W + b, class token, position embeddings "
      f"{ours.shape} == vit.embeddings(pixel_values): OK")


@torch.no_grad()
def vit_features(images: list, batch: int = 50) -> FloatArray:
    """Class-token output of the last block (after the final LayerNorm). images: PIL list -> (n, 768)."""
    feats = []
    for i in range(0, len(images), batch):
        pv = processor(images=images[i : i + batch], return_tensors="pt")["pixel_values"]
        feats.append(vit_b(pixel_values=pv).last_hidden_state[:, 0].numpy())
    return np.concatenate(feats).astype(np.float64)


resnet = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
resnet.fc = nn.Identity()  # keep the 512-d average-pooled features
resnet.eval()
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@torch.no_grad()
def resnet_features(images: list, batch: int = 100) -> FloatArray:
    """D2.1 features: resize 32 -> 224, ImageNet normalization, resnet18 up to the average pool. -> (n, 512)."""
    feats = []
    for i in range(0, len(images), batch):
        x = torch.stack([torchvision.transforms.functional.pil_to_tensor(im) for im in images[i : i + batch]])
        x = F.interpolate(x.float() / 255, size=224, mode="bilinear", align_corners=False)
        feats.append(resnet((x - IMNET_MEAN) / IMNET_STD).numpy())
    return np.concatenate(feats).astype(np.float64)


# %%
section("linear probe on CIFAR-10: pretrained ViT versus ResNet-18 features")
pr_idx = rng.permutation(len(cifar_tr))[:N_PROBE_TRAIN]
pe_idx = rng.permutation(len(cifar_te))[:N_PROBE_TEST]
ims_tr = [cifar_tr[int(i)][0] for i in pr_idx]
ims_te = [cifar_te[int(i)][0] for i in pe_idx]
yp_tr = np.array([cifar_tr.targets[int(i)] for i in pr_idx])
yp_te = np.array([cifar_te.targets[int(i)] for i in pe_idx])
print(f"probe train {len(ims_tr)} images (class counts {np.bincount(yp_tr).tolist()}), test {len(ims_te)}")


def probe(F_tr: FloatArray, F_te: FloatArray) -> tuple[float, float]:
    """Standardize, fit multinomial logistic regression (B2.1) on frozen features -> (train acc, test acc)."""
    sc = StandardScaler().fit(F_tr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf = LogisticRegression(C=0.1, max_iter=1000).fit(sc.transform(F_tr), yp_tr)
    return clf.score(sc.transform(F_tr), yp_tr), clf.score(sc.transform(F_te), yp_te)


for name, fn in [("ViT-B/16 class token (768-d)", vit_features), ("ResNet-18 avg pool (512-d)", resnet_features)]:
    t_f = time.perf_counter()
    f_tr, f_te = fn(ims_tr), fn(ims_te)
    secs = time.perf_counter() - t_f
    acc_tr, acc_te = probe(f_tr, f_te)
    print(f"{name}: probe train accuracy {acc_tr:.4f}, test accuracy {acc_te:.4f}")
    print(f"~ features for {len(ims_tr) + len(ims_te)} images in {secs:.0f} s "
          f"({secs / (len(ims_tr) + len(ims_te)) * 1000:.0f} ms per image)")
pix_tr = np.stack([np.asarray(im, dtype=np.float64).ravel() / 255 for im in ims_tr])
pix_te = np.stack([np.asarray(im, dtype=np.float64).ravel() / 255 for im in ims_te])
acc_tr, acc_te = probe(pix_tr, pix_te)
print(f"raw pixels (3072-d), same probe: train accuracy {acc_tr:.4f}, test accuracy {acc_te:.4f}")

# %%
# Key plot: learning curves (left) and the learned position-embedding similarity maps (right).
fig = plt.figure(figsize=(12, 5.2), dpi=100)
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15])
ax = fig.add_subplot(gs[0])
for (name, hist), mk in zip(histories.items(), ["o-", "s--"]):
    ax.plot(range(1, EPOCHS + 1), [a for _, a in hist], mk, label=f"{name} ({n_params(small_cnn() if 'CNN' in name else vit):,} params)")
ax.set(xlabel="epoch", ylabel="test accuracy", ylim=(0.4, 0.95),
       title=f"With {N_TRAIN:,} images the CNN learns faster:\nconvolutions build in locality, the ViT must learn it")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
inner = gs[1].subgridspec(side, side, wspace=0.05, hspace=0.05)
for i in range(side * side):
    a2 = fig.add_subplot(inner[i // side, i % side])
    a2.imshow(sim[i].reshape(side, side), cmap="viridis", vmin=-1, vmax=1)
    a2.set(xticks=[], yticks=[])
    a2.plot(i % side, i // side, "r+", ms=4)
fig.text(0.74, 0.95, "Cosine similarity of each patch's learned position embedding to all 49\n"
         "positions (red + = the patch itself): faint, but neighbours and the same column come out similar",
         ha="center", va="center", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.9))
key_path = IMG / "g2_1_learning_curves_pos_embed.png"
fig.savefig(key_path, dpi=80, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Patch size 7 (16 tokens) or 2 (196 tokens): how do accuracy and time per epoch change?
# - Remove the position embeddings (self.pos = 0). Accuracy drops, but less than you might expect: why?
# - Replace the class token by the mean of the 49 patch outputs ("global average pooling"), as many later ViTs do.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
