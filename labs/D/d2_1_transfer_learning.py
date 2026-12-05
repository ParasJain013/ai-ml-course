# %% [markdown]
# # D2.1 Transfer learning: feature extraction versus fine-tuning — lab
# Lesson: lessons/D/d2_1_transfer_learning.md
# Run: uv run python labs/D/d2_1_transfer_learning.py   (CPU, defaults: ~4 min; needs the Oxford-IIIT Pet
#      images in data/oxford_pets/ (downloaded if missing, ~800 MB) and the ImageNet resnet18 weights,
#      ~45 MB, cached in data/torch_hub/)
# GPU: helpful (GPU_SCALE: all 37 breeds at 224 x 224, 10 epochs)

# %%
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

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
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch import nn
from torchvision.transforms import v2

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
OUT = ROOT / "outputs" / "d2_1"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "D" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)
torch.hub.set_dir(str(DATA / "torch_hub"))  # pretrained weights cached in data/, never in git


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min.
GPU_SCALE = False
# Five breeds, two of which (Birman, Ragdoll) are long-haired pointed cats that people confuse too.
BREEDS = None if GPU_SCALE else ["Birman", "Ragdoll", "Siamese", "basset_hound", "beagle"]  # None = all 37
STORE = 256 if GPU_SCALE else 144  # images stored square at this size (shorter side resized, centre crop)
CROP = 224 if GPU_SCALE else 128  # the network sees CROP x CROP
EPOCHS = 10 if GPU_SCALE else 3
BATCH_SIZE = 32
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet statistics, from weights.transforms()
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)  # VERIFY (as of 2026-12)
WEIGHTS = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
print(f"~ torch {torch.__version__}, torchvision {torchvision.__version__}, device {DEVICE}")

# %%
# Data: the Oxford-IIIT Pet images and the dataset's own breed labels. The official trainval/test lists
# are pooled and re-split 60/20/20, stratified by breed, with a fixed seed.
section("data: Oxford-IIIT Pet subset")
PET = DATA / "oxford_pets" / "oxford-iiit-pet"
if not (PET / "annotations" / "list.txt").exists():
    torchvision.datasets.OxfordIIITPet(DATA / "oxford_pets", download=True)  # ~800 MB, once
print(f"source: torchvision.datasets.OxfordIIITPet -> {PET.relative_to(ROOT).as_posix()}")
names_l, breeds_l = [], []
for list_file in ["trainval.txt", "test.txt"]:
    for line in (PET / "annotations" / list_file).read_text().splitlines():
        if line and not line.startswith("#"):
            name = line.split()[0]
            breed = name.rsplit("_", 1)[0]
            if BREEDS is None or breed in BREEDS:
                names_l.append(name)
                breeds_l.append(breed)
CLASSES = sorted(set(breeds_l), key=lambda b: (b[0].islower(), b))  # cats (capitalised) first
names = np.array(names_l)
y_all = np.array([CLASSES.index(b) for b in breeds_l])
idx = np.arange(len(names))
tr, rest = train_test_split(idx, test_size=0.40, stratify=y_all, random_state=SEED)
va, te = train_test_split(rest, test_size=0.50, stratify=y_all[rest], random_state=SEED)
print(f"{len(names)} images, {len(CLASSES)} classes: {CLASSES}")
print(f"split: train {len(tr)}, val {len(va)}, test {len(te)}; train per class {np.bincount(y_all[tr]).tolist()}")


def load_square(path: Path, size: int) -> torch.Tensor:
    """Resize the shorter side to `size`, centre-crop to size x size. -> uint8 (3, size, size)."""
    img = v2.functional.pil_to_tensor(Image.open(path).convert("RGB"))
    return v2.functional.center_crop(v2.functional.resize(img, size, antialias=True), [size, size])


cache = DATA / "oxford_pets" / f"d2_1_{len(CLASSES)}cls_{STORE}.pt"
if cache.exists():
    X_all = torch.load(cache)
else:
    X_all = torch.stack([load_square(PET / "images" / f"{n}.jpg", STORE) for n in names])
    torch.save(X_all, cache)  # under data/, gitignored
print(f"images {tuple(X_all.shape)} uint8, cached at {cache.relative_to(ROOT).as_posix()}")


def to_input(X: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """uint8 (B, 3, STORE, STORE) -> float (B, 3, CROP, CROP): centre crop, [0, 1], ImageNet mean/std."""
    o = (STORE - CROP) // 2
    X = X[:, :, o : o + CROP, o : o + CROP].float() / 255
    return (X - MEAN) / STD if normalize else X


# %%
# Worked example by hand: (1) normalizing one pixel, (2) what each strategy trains, (3) what each costs.
section("worked example by hand")
pixel = torch.tensor([0.60, 0.40, 0.20]).view(1, 3, 1, 1)  # one orange-ish pixel, RGB in [0, 1]
print(f"pixel (R, G, B) = (0.60, 0.40, 0.20) -> normalized {[round(v, 4) for v in ((pixel - MEAN) / STD).flatten().tolist()]}")
x01 = to_input(X_all[tr[:200]], normalize=False)
xn = to_input(X_all[tr[:200]], normalize=True)
print(f"200 training images, per-channel mean: [0, 1] input {[round(v, 3) for v in x01.mean(dim=(0, 2, 3)).tolist()]}, "
      f"normalized {[round(v, 3) for v in xn.mean(dim=(0, 2, 3)).tolist()]}")
print(f"                     per-channel std:  [0, 1] input {[round(v, 3) for v in x01.std(dim=(0, 2, 3)).tolist()]}, "
      f"normalized {[round(v, 3) for v in xn.std(dim=(0, 2, 3)).tolist()]}")

net = torchvision.models.resnet18(weights=WEIGHTS)
total = sum(p.numel() for p in net.parameters())
by_stage = {name: sum(p.numel() for p in mod.parameters()) for name, mod in net.named_children()}
print(f"resnet18 parameters: {total:,}; by stage: "
      + ", ".join(f"{k} {v:,}" for k, v in by_stage.items() if v > 0))
head = len(CLASSES) * 512 + len(CLASSES)
print(f"new head Linear(512, {len(CLASSES)}): 512 x {len(CLASSES)} + {len(CLASSES)} = {head:,} parameters")
print(f"trainable: (a)/(b) head only {head:,} = {100 * head / (total - by_stage['fc'] + head):.3f}% of the network; "
      f"(c) stage 1 layer4 + head {by_stage['layer4'] + head:,}; (c) stage 2 / (d) all {total - by_stage['fc'] + head:,}")
n_tr = len(tr)
print(f"cost in forward-pass units (backward ~ 2 forwards): (a) embed every image once = {len(names)}; "
      f"(c)/(d) {EPOCHS} epochs x {n_tr} images x 3 = {EPOCHS * n_tr * 3:,} plus evaluation")


# %%
# From scratch, part 1: feature extraction. The backbone is frozen, in eval mode, under no_grad; each
# image goes through it ONCE. The 512-d output of global average pooling is the embedding.
section("feature extraction: embeddings computed once")


@torch.no_grad()
def embed(model: nn.Module, ids: IntArray, normalize: bool = True) -> FloatArray:
    """512-d embeddings with the backbone in eval mode. ids (m,) -> (m, 512)."""
    model.eval()
    out = [model(to_input(X_all[ids[i : i + 64]], normalize).to(DEVICE)).cpu() for i in range(0, len(ids), 64)]
    return torch.cat(out).double().numpy()


backbone = torchvision.models.resnet18(weights=WEIGHTS)
backbone.fc = nn.Identity()  # the 1000-class ImageNet head is thrown away; the output is GAP's (512,)
backbone.to(DEVICE)
t = time.perf_counter()
E_tr, E_va, E_te = embed(backbone, tr), embed(backbone, va), embed(backbone, te)  # every image once
time_embed = time.perf_counter() - t
E_tr_raw, E_va_raw = embed(backbone, tr, normalize=False), embed(backbone, va, normalize=False)  # for the trap below
print(f"embeddings: train {E_tr.shape}, val {E_va.shape}, test {E_te.shape}")
print(f"embedding values are >= 0 (GAP after ReLU): min {E_tr.min():.4f}, mean {E_tr.mean():.4f}, max {E_tr.max():.4f}")
print(f"~ embedding time: {time_embed:.1f} s")


# %%
# From scratch, part 2: softmax (multinomial logistic) regression on the embeddings, in NumPy (B2.1, C1.4).
# Loss = mean cross-entropy + (lam / 2) ||W||^2, full-batch gradient descent with momentum, standardized features.
section("softmax regression from scratch on the embeddings")


def softmax(Z: FloatArray) -> FloatArray:
    """Row-wise stable softmax. Z (n, K) -> (n, K)."""
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def fit_softmax_regression(X: FloatArray, y: IntArray, n_classes: int, lam: float, lr: float, steps: int,
                           beta: float = 0.95) -> tuple[FloatArray, FloatArray, list[float]]:
    """GD with momentum (C3.1) on mean cross-entropy + lam/2 ||W||^2. X (n, d), y (n,) -> W (d, K), b (K,), losses."""
    n, d = X.shape
    W, b = np.zeros((d, n_classes)), np.zeros(n_classes)
    vW, vb = np.zeros_like(W), np.zeros_like(b)  # momentum buffers
    Y = np.eye(n_classes)[y]  # one-hot (n, K)
    losses = []
    for _ in range(steps):
        P = softmax(X @ W + b)  # (n, K)
        losses.append(float(-np.log(P[np.arange(n), y]).mean() + lam / 2 * (W**2).sum()))
        G = (P - Y) / n  # dL/dZ (n, K)
        vW = beta * vW + X.T @ G + lam * W  # (d, K)
        vb = beta * vb + G.sum(axis=0)  # (K,)
        W -= lr * vW
        b -= lr * vb
    return W, b, losses


mu, sd = E_tr.mean(axis=0), E_tr.std(axis=0) + 1e-8  # standardize with TRAINING statistics only (B1.4)
S_tr, S_va, S_te = (E_tr - mu) / sd, (E_va - mu) / sd, (E_te - mu) / sd
LAM = 0.1
# Step size 1/L, where L bounds the loss's curvature: softmax cross-entropy curves at most 1/2 per unit of logit,
# times the largest eigenvalue of X^T X / n (512 correlated features make it large), plus lam (A4.4).
L_smooth = 0.5 * np.linalg.eigvalsh(S_tr.T @ S_tr / len(tr)).max() + LAM
STEPS = 3000
W, b, losses = fit_softmax_regression(S_tr, y_all[tr], len(CLASSES), lam=LAM, lr=1 / L_smooth, steps=STEPS)
print(f"curvature bound L = {L_smooth:.2f}, step size 1/L = {1 / L_smooth:.4f}, momentum 0.95, {STEPS} steps")
acc_np_va = float((np.argmax(S_va @ W + b, axis=1) == y_all[va]).mean())
print(f"loss at steps 1, 10, 100, {STEPS}: {losses[0]:.4f} {losses[9]:.4f} {losses[99]:.4f} {losses[-1]:.4f}")
print(f"from-scratch softmax regression: train acc {(np.argmax(S_tr @ W + b, 1) == y_all[tr]).mean():.4f}, "
      f"val acc {acc_np_va:.4f}")

# The same model in scikit-learn. Its objective is C * sum(loss) + 1/2 ||W||^2 = (C n) * [mean loss + 1/(2 C n) ||W||^2],
# so C = 1 / (lam * n) makes the two objectives the same up to a constant factor.
clf = LogisticRegression(C=1 / (LAM * len(tr)), max_iter=5000, tol=1e-8).fit(S_tr, y_all[tr])
P_np, P_sk = softmax(S_va @ W + b), clf.predict_proba(S_va)
print(f"scikit-learn LogisticRegression(C = 1/(lam n) = {1 / (LAM * len(tr)):.4f}): val acc {clf.score(S_va, y_all[va]):.4f}")
# 3,000 first-order steps do not converge to 1e-6 (L-BFGS in scikit-learn does), so compare the probabilities
# with an absolute tolerance of 5e-3: far below anything that changes a prediction.
np.testing.assert_allclose(P_np, P_sk, atol=5e-3)
print(f"max |p_numpy - p_sklearn| on val = {np.abs(P_np - P_sk).max():.5f}; predictions agree on "
      f"{(P_np.argmax(1) == P_sk.argmax(1)).mean():.0%}")
print("matches scikit-learn: OK")

# Forgetting the ImageNet normalization: same backbone, same classifier, inputs left in [0, 1].
mu_r, sd_r = E_tr_raw.mean(axis=0), E_tr_raw.std(axis=0) + 1e-8
clf_raw = LogisticRegression(C=1 / (LAM * len(tr)), max_iter=5000).fit((E_tr_raw - mu_r) / sd_r, y_all[tr])
acc_raw = clf_raw.score((E_va_raw - mu_r) / sd_r, y_all[va])
print(f"forgot the mean/std normalization: val acc {acc_raw:.4f} (with it: {clf.score(S_va, y_all[va]):.4f})")
frozen_lr_val = clf.score(S_va, y_all[va])


# %%
# With PyTorch: three ways to train a network, all with the same data, batches, epochs and evaluation.
#   (b) head only: new Linear(512, K), backbone frozen AND in eval mode
#   (c) fine-tune: epoch 1 trains layer4 + head, later epochs everything; backbone lr 10x smaller; cosine
#   (d) from scratch: same architecture, random initialization, everything trained at the head's lr
section("training: head only, fine-tuning, from scratch")


@torch.no_grad()
def predict_proba(model: nn.Module, ids: IntArray) -> FloatArray:
    """Softmax probabilities in eval mode. ids (m,) -> (m, K)."""
    model.eval()
    return torch.cat([F.softmax(model(to_input(X_all[ids[i : i + 128]]).to(DEVICE)), 1).cpu()
                      for i in range(0, len(ids), 128)]).double().numpy()


def accuracy(model: nn.Module, ids: IntArray) -> float:
    return float((predict_proba(model, ids).argmax(1) == y_all[ids]).mean())


def set_trainable(model: nn.Module, stages: list[str] | None) -> None:
    """Freeze everything except the named top-level stages (None = train everything)."""
    for name, p in model.named_parameters():
        p.requires_grad_(stages is None or name.split(".")[0] in stages)


def make_model(pretrained: bool) -> nn.Module:
    torch.manual_seed(SEED)
    model = torchvision.models.resnet18(weights=WEIGHTS if pretrained else None)
    model.fc = nn.Linear(512, len(CLASSES))  # new head, random init
    return model.to(DEVICE)


def train(strategy: str) -> tuple[nn.Module, list[float], list[float], list[float]]:
    """Train with one strategy; return the model, train loss and val accuracy per epoch, cumulative seconds."""
    model = make_model(pretrained=strategy != "scratch")
    head = list(model.fc.parameters())
    body = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    if strategy == "head":
        set_trainable(model, ["fc"])
        opt = torch.optim.Adam(head, lr=1e-3)
    elif strategy == "finetune":
        opt = torch.optim.AdamW([{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3}], weight_decay=1e-4)
    else:  # scratch
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = EPOCHS * int(np.ceil(len(tr) / BATCH_SIZE))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    g = torch.Generator().manual_seed(SEED)  # every strategy sees the same batches in the same order
    train_loss, val_acc, seconds, elapsed = [], [], [], 0.0
    for epoch in range(EPOCHS):
        if strategy == "finetune":
            set_trainable(model, ["layer4", "fc"] if epoch == 0 else None)  # top stage first, then all
        t = time.perf_counter()
        model.train()
        if strategy == "head":
            model.eval()  # frozen backbone: BatchNorm must keep its ImageNet running statistics
        order = torch.tensor(tr)[torch.randperm(len(tr), generator=g)]
        total = 0.0
        for s in range(0, len(order), BATCH_SIZE):
            bidx = order[s : s + BATCH_SIZE]
            X = to_input(X_all[bidx]).to(DEVICE)
            y = torch.tensor(y_all[bidx.numpy()]).to(DEVICE)
            loss = F.cross_entropy(model(X), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(bidx)
        elapsed += time.perf_counter() - t
        train_loss.append(total / len(tr))
        val_acc.append(accuracy(model, va))
        seconds.append(elapsed)
    return model, train_loss, val_acc, seconds


LABELS = {"head": "(b) head only, frozen backbone", "finetune": "(c) fine-tune, layer4 then all",
          "scratch": "(d) from scratch, random init"}
models, curves, times = {}, {}, {}
for strategy in ["head", "finetune", "scratch"]:
    models[strategy], tr_loss, curves[strategy], times[strategy] = train(strategy)
    print(f"{LABELS[strategy]:32s} train loss by epoch {' '.join(f'{v:.3f}' for v in tr_loss)}")
    print(f"{'':32s} val acc by epoch    {' '.join(f'{a:.3f}' for a in curves[strategy])}")
    print(f"~ {strategy}: {times[strategy][-1]:.1f} s training")
print(f"{'(a) embeddings + logistic regr.':32s} val acc {frozen_lr_val:.4f} (one pass over the data, no epochs)")


# %%
# The BatchNorm trap: "frozen" weights are not enough. In train() mode, BatchNorm keeps updating its running
# mean and variance from YOUR batches, even with requires_grad=False on every parameter.
section("the BatchNorm trap with a frozen backbone")
trap = make_model(pretrained=True)
trap.fc.load_state_dict(models["head"].fc.state_dict())  # the trained head from (b)
set_trainable(trap, ["fc"])
before = trap.bn1.running_mean.clone()
print(f"head-only model, val acc with ImageNet BatchNorm statistics: {accuracy(trap, va):.4f}")
trap.train()  # the bug: train mode on a frozen backbone
with torch.no_grad():
    for s in range(0, 10 * BATCH_SIZE, BATCH_SIZE):
        trap(to_input(X_all[tr[s : s + BATCH_SIZE]]).to(DEVICE))  # forward passes only, no optimizer step
print(f"after 10 batches of forward passes in train(): bn1.running_mean moved by "
      f"{(trap.bn1.running_mean - before).abs().max().item():.4f} (max abs), no parameter changed")
print(f"same head, val acc now: {accuracy(trap, va):.4f}  (the head was trained on features from the old statistics)")


# %%
# The test set, once, for the strategy chosen on validation.
section("test set, once")
val_final = {"(a) embeddings + logistic regr.": frozen_lr_val} | {LABELS[s]: curves[s][-1] for s in curves}
for k, v in val_final.items():
    print(f"validation  {k:32s} {v:.4f}")
best = max(val_final, key=val_final.get)  # ties: the first, which is also the cheapest
if best.startswith("(a)"):
    pred = clf.predict(S_te)
else:
    pred = predict_proba(models[next(k for k, v in LABELS.items() if v == best)], te).argmax(1)
correct = pred == y_all[te]
boot = [correct[rng.integers(0, len(te), len(te))].mean() for _ in range(2000)]
print(f"chosen on validation: {best}; test acc {correct.mean():.4f} "
      f"(95% bootstrap CI {np.percentile(boot, 2.5):.3f}-{np.percentile(boot, 97.5):.3f}, n = {len(te)})")
se = np.sqrt(0.8 * 0.2 / len(va))
print(f"one validation image = {100 / len(va):.1f} points; standard error of a val accuracy near 0.8: {100 * se:.1f} points")
print(f"for reference, majority class on test: {np.bincount(y_all[te]).max() / len(te):.4f}")


# %%
# Key plot: validation accuracy against training time for the four strategies.
section("key plot")
fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=120)
ax.plot([time_embed], [frozen_lr_val], "D", ms=9, label="(a) embeddings + logistic regression")
for (s, marker) in zip(["head", "finetune", "scratch"], ["o-", "s--", "^:"]):
    ax.plot(times[s], curves[s], marker, label=LABELS[s])
ax.axhline(np.bincount(y_all[va]).max() / len(va), color="gray", lw=0.8, ls=":", label="majority class")
ax.set(title=f"Every pretrained start beats training from scratch by 30+ points\n"
             f"({len(CLASSES)} pet breeds, {len(tr)} training images, {CROP}x{CROP}, laptop CPU)",
       xlabel="training time on the laptop CPU (seconds)", ylabel="validation accuracy (fraction)", ylim=(0, 1))
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
fig.tight_layout()
key_path = IMG / "d2_1_strategies_acc_vs_time.png"
fig.savefig(key_path, dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Fine-tune with ONE learning rate (1e-3) for the whole network instead of 1e-4 / 1e-3. Watch epoch 1.
# - Train the head-only model with model.train() instead of model.eval() for all epochs.
# - Replace resnet18 by torchvision.models.mobilenet_v3_large (D1.4): what changes in the head and the speed?
# - Run (d) from scratch for 30 epochs. How close does it get, and how long does that take?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
