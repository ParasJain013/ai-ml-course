# %% [markdown]
# # G2.2 CLIP: contrastive image-text training and zero-shot classification — lab
# Lesson: lessons/G/g2_2_clip.md
# Run: uv run python labs/G/g2_2_clip.py   (CPU, defaults: ~3 min; needs MNIST (~30 MB) and CIFAR-10 (~170 MB) in
#      data/, downloaded if missing, and openai/clip-vit-base-patch32 (~600 MB, Hugging Face cache))
# GPU: helpful (GPU_SCALE: the tiny CLIP on all 60,000 MNIST images, 10,000 CIFAR-10 images for zero-shot and probe)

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
from torch import nn
from transformers import CLIPModel, CLIPProcessor
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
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
OUT = ROOT / "outputs" / "g2_2"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "G" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min.
GPU_SCALE = False
N_MNIST = 60_000 if GPU_SCALE else 20_000  # image-caption pairs for the tiny CLIP
TINY_EPOCHS = 10 if GPU_SCALE else 4
TINY_BATCH = 256
EMBED_DIM = 64  # the shared image-text space of the tiny CLIP
N_ZS = 10_000 if GPU_SCALE else 1_000  # CIFAR-10 test images for pretrained zero-shot and retrieval
N_PROBE = 10_000 if GPU_SCALE else 500  # CIFAR-10 training images for the linear probe
CLIP_NAME = "openai/clip-vit-base-patch32"  # ~150M parameters; VERIFY (as of 2026-12) the checkpoint and licence
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"  # pinned so the printed numbers stay reproducible
torch.set_num_threads(8)
print(f"~ torch {torch.__version__}, torchvision {torchvision.__version__}, device {DEVICE}")

# %%
# Worked example by hand: CLIP's loss for a batch of 3 pairs in 2-D, temperature 0.5.
section("worked example by hand")


def l2_normalize(A: FloatArray) -> FloatArray:
    """Scale every row to unit length. (n, d) -> (n, d)."""
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def logsumexp(Z: FloatArray, axis: int) -> FloatArray:
    """Stable log(sum(exp(Z))) along an axis (C1.4)."""
    m = Z.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(Z - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def clip_loss(I: FloatArray, T: FloatArray, tau: float) -> tuple[float, float, float, FloatArray]:
    """Symmetric contrastive loss. I, T (B, d) raw embeddings, pair i = (I[i], T[i]) -> (loss, image->text, text->image, logits (B, B))."""
    logits = l2_normalize(I) @ l2_normalize(T).T / tau  # (B, B): row i = image i against every text
    diag = np.diag(logits)  # the correct pair's logit, for rows and for columns
    loss_i2t = float(np.mean(logsumexp(logits, axis=1) - diag))  # cross-entropy over each row
    loss_t2i = float(np.mean(logsumexp(logits, axis=0) - diag))  # cross-entropy over each column
    return (loss_i2t + loss_t2i) / 2, loss_i2t, loss_t2i, logits


I_h = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])  # (B, d) = (3, 2), already unit length
T_h = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]])
loss_h, i2t_h, t2i_h, L_h = clip_loss(I_h, T_h, tau=0.5)
print("cosine similarities I T^T:\n" + "\n".join(" ".join(f"{v:5.2f}" for v in r) for r in I_h @ T_h.T))
print("logits (divided by tau = 0.5):\n" + "\n".join(" ".join(f"{v:5.2f}" for v in r) for r in L_h))
rows = logsumexp(L_h, 1) - np.diag(L_h)
cols = logsumexp(L_h, 0) - np.diag(L_h)
print(f"row (image -> text) cross-entropies {rows.round(4).tolist()}, mean {i2t_h:.4f}")
print(f"column (text -> image) cross-entropies {cols.round(4).tolist()}, mean {t2i_h:.4f}")
print(f"CLIP loss = (row mean + column mean) / 2 = {loss_h:.4f}; chance level log B = log 3 = {np.log(3):.4f}")

# %%
# From scratch versus PyTorch, and what the temperature does to one row's softmax.
section("the loss from scratch versus PyTorch, and the temperature")
I_r, T_r = rng.normal(size=(8, 16)), rng.normal(size=(8, 16))
mine = clip_loss(I_r, T_r, tau=0.07)[0]
It, Tt = F.normalize(torch.tensor(I_r), dim=1), F.normalize(torch.tensor(T_r), dim=1)
logits_t = It @ Tt.T / 0.07
target = torch.arange(8)
theirs = ((F.cross_entropy(logits_t, target) + F.cross_entropy(logits_t.T, target)) / 2).item()
np.testing.assert_allclose(mine, theirs, rtol=1e-10)
print(f"random batch of 8, tau 0.07: NumPy {mine:.6f}, PyTorch cross_entropy on rows and columns {theirs:.6f}: OK")
row = I_h[2] @ T_h.T  # cosine similarities of image 3 to the three texts: [0.6, 0.8, 0.96]
for tau in (1.0, 0.5, 0.07, 0.01):
    p = np.exp(row / tau - logsumexp(row[None] / tau, 1))
    print(f"tau = {tau:4}: softmax over image 3's row {p.round(4).tolist()}  (correct text gets {p[2]:.4f})")

# %%
# Data: MNIST paired with captions generated from templates. Some templates are held out for zero-shot.
section("data: MNIST with template captions")
mn_tr = torchvision.datasets.MNIST(DATA / "mnist", train=True, download=True)
mn_te = torchvision.datasets.MNIST(DATA / "mnist", train=False, download=True)
print("source: torchvision.datasets.MNIST -> data/mnist")
idx = rng.permutation(len(mn_tr))[:N_MNIST]
X_mn = ((mn_tr.data[idx].float() / 255 - 0.1307) / 0.3081).unsqueeze(1)  # (N, 1, 28, 28)
y_mn = mn_tr.targets[idx]
X_mte = ((mn_te.data[:2000].float() / 255 - 0.1307) / 0.3081).unsqueeze(1)
y_mte = mn_te.targets[:2000]
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TRAIN_TEMPLATES = ["a handwritten {w}", "the digit {w}", "a photo of the number {w}", "the number {n}",
                   "an image of a {w}"]
HELD_OUT = {  # never seen as whole captions in training; every word appears in some training caption
    "bare word ('seven')": ["{w}"],
    "new template ('a photo of a seven')": ["a photo of a {w}"],
    "new word order ('the digit 7')": ["the digit {n}"],
    "ensemble of the three": ["{w}", "a photo of a {w}", "the digit {n}"],
}
vocab = sorted({tok for t in TRAIN_TEMPLATES for c in range(10)
                for tok in t.format(w=WORDS[c], n=str(c)).split()})
stoi = {w: i + 1 for i, w in enumerate(vocab)}  # 0 is padding
MAX_LEN = 6


def tokenize(captions: list[str]) -> torch.Tensor:
    """Whitespace word tokenizer, padded with 0. -> (n, MAX_LEN) int64."""
    out = torch.zeros(len(captions), MAX_LEN, dtype=torch.long)
    for i, c in enumerate(captions):
        ids = [stoi[w] for w in c.split()]
        out[i, : len(ids)] = torch.tensor(ids)
    return out


print(f"train pairs {tuple(X_mn.shape)}; vocabulary {len(vocab)} words; training templates {len(TRAIN_TEMPLATES)}, "
      f"e.g. {[t.format(w='seven', n='7') for t in TRAIN_TEMPLATES]}")

# %%
# A tiny CLIP: a CNN image encoder and a mean-pooled word-embedding text encoder, both projected to 64-d.
section("a tiny CLIP trained on the CPU")


class TinyCLIP(nn.Module):
    """images (B, 1, 28, 28) and token ids (B, MAX_LEN) -> unit embeddings (B, EMBED_DIM) each, plus a learned scale."""

    def __init__(self, d: int = EMBED_DIM) -> None:
        super().__init__()
        self.image_enc = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # (32, 14, 14)
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # (64, 7, 7)
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, d))
        self.tok = nn.Embedding(len(vocab) + 1, 64, padding_idx=0)
        self.text_proj = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, d))
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))  # CLIP's initial 1/tau

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.image_enc(x), dim=1)

    def encode_text(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids > 0).float().unsqueeze(-1)  # (B, L, 1)
        pooled = (self.tok(ids) * mask).sum(1) / mask.sum(1)  # mean over the real words -> (B, 64)
        return F.normalize(self.text_proj(pooled), dim=1)

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """The symmetric contrastive loss of one batch."""
        logits = self.logit_scale.exp().clamp(max=100) * self.encode_image(x) @ self.encode_text(ids).T  # (B, B)
        target = torch.arange(len(x), device=x.device)
        return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


torch.manual_seed(SEED)
tiny = TinyCLIP().to(DEVICE)
opt = torch.optim.AdamW(tiny.parameters(), lr=1e-3, weight_decay=0.01)
gen = torch.Generator().manual_seed(SEED)
t_fit = time.perf_counter()
log = []
for epoch in range(TINY_EPOCHS):
    perm = torch.randperm(N_MNIST, generator=gen)
    tot, n_b = 0.0, 0
    for b in range(0, N_MNIST - TINY_BATCH + 1, TINY_BATCH):
        bi = perm[b : b + TINY_BATCH]
        tmpl = torch.randint(0, len(TRAIN_TEMPLATES), (TINY_BATCH,), generator=gen)
        caps = [TRAIN_TEMPLATES[t].format(w=WORDS[c], n=str(c)) for t, c in zip(tmpl.tolist(), y_mn[bi].tolist())]
        loss = tiny(X_mn[bi].to(DEVICE), tokenize(caps).to(DEVICE))
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot, n_b = tot + loss.item(), n_b + 1
    log.append(f"{tot / n_b:.3f}")
print(f"~ trained {TINY_EPOCHS} epochs in {time.perf_counter() - t_fit:.0f} s")
print(f"parameters {sum(p.numel() for p in tiny.parameters()):,}; loss by epoch {' '.join(log)} "
      f"(chance log {TINY_BATCH} = {np.log(TINY_BATCH):.3f}); learned 1/tau {tiny.logit_scale.exp().item():.1f}")
with torch.no_grad():
    img_e = tiny.encode_image(X_mte.to(DEVICE)).cpu()  # (2000, 64)
    for name, templates in HELD_OUT.items():
        cls_e = torch.stack([F.normalize(tiny.encode_text(tokenize([t.format(w=WORDS[c], n=str(c))
                                                                   for t in templates])).mean(0), dim=0)
                             for c in range(10)]).cpu()  # (10, 64): one (averaged) text embedding per class
        acc = ((img_e @ cls_e.T).argmax(1) == y_mte).float().mean().item()
        print(f"zero-shot on 2,000 MNIST test images, prompt {name:40s}: accuracy {acc:.4f}")

# %%
# A pretrained CLIP: check our loss and logits against the library, then zero-shot on CIFAR-10.
section("pretrained CLIP: our loss versus the library's")
processor = CLIPProcessor.from_pretrained(CLIP_NAME, revision=CLIP_REVISION)
clip = CLIPModel.from_pretrained(CLIP_NAME, revision=CLIP_REVISION).eval()
print(f"{CLIP_NAME}: parameters {sum(p.numel() for p in clip.parameters()):,}; image tower "
      f"{sum(p.numel() for p in clip.vision_model.parameters()):,}, text tower "
      f"{sum(p.numel() for p in clip.text_model.parameters()):,}; shared space {clip.config.projection_dim}-d; "
      f"learned 1/tau = {clip.logit_scale.exp().item():.2f}")
cifar_tr = torchvision.datasets.CIFAR10(DATA / "cifar10", train=True, download=True)
cifar_te = torchvision.datasets.CIFAR10(DATA / "cifar10", train=False, download=True)
CLASSES = cifar_te.classes
print(f"source: torchvision.datasets.CIFAR10 -> data/cifar10; classes {CLASSES}")
pair_imgs = [cifar_te[i][0] for i in range(8)]
pair_txt = [f"a photo of a {CLASSES[cifar_te.targets[i]]}." for i in range(8)]
with torch.no_grad():
    batch = processor(text=pair_txt, images=pair_imgs, return_tensors="pt", padding=True)
    out = clip(**batch, return_loss=True)
tau_lib = 1 / clip.logit_scale.exp().item()
mine_loss, _, _, mine_logits = clip_loss(out.image_embeds.double().numpy(), out.text_embeds.double().numpy(), tau_lib)
np.testing.assert_allclose(mine_logits, out.logits_per_image.double().numpy(), rtol=1e-4, atol=1e-4)  # float32
np.testing.assert_allclose(mine_loss, out.loss.item(), rtol=1e-4)
print(f"8 CIFAR-10 images with captions 'a photo of a <class>.': NumPy loss {mine_loss:.4f}, CLIPModel loss "
      f"{out.loss.item():.4f}; logits match logits_per_image: OK")
print("note: some of the 8 captions repeat a class, so the 'wrong' column for a duplicate is really right")


@torch.no_grad()
def image_embeds(images: list, batch: int = 100) -> torch.Tensor:
    """Unit-length CLIP image embeddings. PIL list -> (n, 512)."""
    out_e = [clip.get_image_features(**processor(images=images[i : i + batch], return_tensors="pt"))
             for i in range(0, len(images), batch)]
    return F.normalize(torch.cat([o.pooler_output if hasattr(o, "pooler_output") else o for o in out_e]), dim=1)


@torch.no_grad()
def text_embeds(texts: list[str]) -> torch.Tensor:
    """Unit-length CLIP text embeddings. -> (n, 512)."""
    o = clip.get_text_features(**processor(text=texts, return_tensors="pt", padding=True))
    return F.normalize(o.pooler_output if hasattr(o, "pooler_output") else o, dim=1)


# %%
section("pretrained CLIP: zero-shot classification on CIFAR-10")
zs_idx = rng.permutation(len(cifar_te))[:N_ZS]
zs_imgs = [cifar_te[int(i)][0] for i in zs_idx]
y_zs = np.array([cifar_te.targets[int(i)] for i in zs_idx])
t_e = time.perf_counter()
E_img = image_embeds(zs_imgs)  # (N_ZS, 512)
print(f"~ embedded {N_ZS} images in {time.perf_counter() - t_e:.0f} s")
PROMPTS = {
    "bare class name": ["{}"],
    "'a photo of a {}.'": ["a photo of a {}."],
    "ensemble of 6 prompts": ["a photo of a {}.", "a blurry photo of a {}.", "a low resolution photo of a {}.",
                              "a photo of the small {}.", "a pixelated photo of a {}.", "a cropped photo of a {}."],
}
zs_acc = {}
for name, templates in PROMPTS.items():
    cls_e = torch.stack([F.normalize(text_embeds([t.format(c) for t in templates]).mean(0), dim=0)
                         for c in CLASSES])  # (10, 512): average the prompts' unit vectors, renormalize
    pred = (E_img @ cls_e.T).argmax(1).numpy()
    zs_acc[name] = float(np.mean(pred == y_zs))
    print(f"zero-shot, {name:22s}: accuracy {zs_acc[name]:.4f}")
    if name == "'a photo of a {}.'":
        zs_pred, zs_cls_e = pred, cls_e
conf = np.zeros((10, 10), dtype=int)
np.add.at(conf, (y_zs, zs_pred), 1)
worst = sorted(((conf[i, j], CLASSES[i], CLASSES[j]) for i in range(10) for j in range(10) if i != j), reverse=True)[:3]
print("largest confusions ('a photo of a {}.'): " + "; ".join(f"{a} -> {b}: {n}" for n, a, b in worst))

# %%
section("pretrained CLIP: linear probe versus zero-shot")
pr_idx = rng.permutation(len(cifar_tr))[:N_PROBE]
E_tr = image_embeds([cifar_tr[int(i)][0] for i in pr_idx]).double().numpy()
y_tr = np.array([cifar_tr.targets[int(i)] for i in pr_idx])
probe_acc = {}
for n_per in (1, 4, 16, None):
    sel = (np.concatenate([np.flatnonzero(y_tr == c)[:n_per] for c in range(10)]) if n_per else np.arange(N_PROBE))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf = LogisticRegression(C=10.0, max_iter=2000).fit(E_tr[sel], y_tr[sel])
    probe_acc[n_per or N_PROBE // 10] = clf.score(E_img.double().numpy(), y_zs)
    label = f"{n_per} per class" if n_per else f"all {N_PROBE} (~{N_PROBE // 10} per class)"
    print(f"linear probe on CLIP image embeddings, {label:24s}: test accuracy {probe_acc[n_per or N_PROBE // 10]:.4f}")

# %%
section("pretrained CLIP: text-to-image retrieval")
S = (zs_cls_e @ E_img.T).numpy()  # (10 queries, N_ZS images)
rel_counts = np.bincount(y_zs, minlength=10)
for k in (10, 50, 100):
    topk = np.argsort(-S, axis=1)[:, :k]
    hits = np.array([(y_zs[topk[q]] == q).sum() for q in range(10)])
    print(f"k = {k:3d}: precision@k {np.mean(hits / k):.4f}, recall@k {np.mean(hits / rel_counts):.4f} "
          f"(each query has {rel_counts.min()}-{rel_counts.max()} relevant images)")

# %%
# Key plot: the tiny CLIP's similarity matrix on a batch (left), zero-shot vs probe accuracy (right).
with torch.no_grad():
    order = torch.cat([torch.nonzero(y_mte == c).flatten()[:2] for c in range(10)])  # 2 test images per digit
    caps = [f"a handwritten {WORDS[int(c)]}" for c in y_mte[order]]
    sim_small = (tiny.encode_image(X_mte[order].to(DEVICE)) @ tiny.encode_text(tokenize(caps).to(DEVICE)).T).cpu()
fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=100)
im = axes[0].imshow(sim_small.numpy(), cmap="viridis", vmin=-1, vmax=1)
axes[0].set(xticks=range(20), yticks=range(20), xlabel="caption ('a handwritten <digit>'), 2 per digit",
            ylabel="test image, 2 per digit",
            title="Tiny CLIP: images and captions of the same digit\nmatch (2x2 blocks on the diagonal)")
axes[0].set_xticklabels([str(int(c)) for c in y_mte[order]], fontsize=7)
axes[0].set_yticklabels([str(int(c)) for c in y_mte[order]], fontsize=7)
fig.colorbar(im, ax=axes[0], fraction=0.046, label="cosine similarity")
shots = sorted(probe_acc)
axes[1].plot(shots, [probe_acc[s] for s in shots], "o-", label="linear probe on CLIP image embeddings")
for (name, acc), ls in zip(zs_acc.items(), [":", "--", "-"]):
    axes[1].axhline(acc, ls=ls, color="tab:orange", label=f"zero-shot, {name} ({acc:.3f})")
axes[1].set(xscale="log", xlabel="labelled training images per class (log scale)", ylabel="test accuracy",
            ylim=(0, 1), title="CIFAR-10, pretrained CLIP ViT-B/32: zero-shot from\none prompt matches a probe "
            "trained on a few labels per class")
axes[1].legend(loc="lower right", fontsize=8)
axes[1].grid(alpha=0.3)
fig.tight_layout()
key_path = IMG / "g2_2_similarity_zero_shot.png"
fig.savefig(key_path, dpi=80, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Train the tiny CLIP with a fixed tau = 1.0 (logit_scale frozen at 0). What happens to the loss and to zero-shot?
# - Give every caption in a batch the same template. Does zero-shot on held-out templates get worse?
# - Pretrained CLIP: query "a photo of a truck on a road" vs "a photo of a road on a truck". Compare the top images.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
