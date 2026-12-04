# %% [markdown]
# # P5 reference run — CV transfer learning on 6 Oxford-IIIT Pet breeds (reviewer's reference, not the solution)
# Run: uv run python answers/projects/P5/reference_run.py   (CPU, ~6 min; needs data/oxford_pets/ (D2.1's
#      download, ~800 MB) and the ImageNet resnet18 weights, ~45 MB, cached in data/torch_hub/)
# What it fixes: the numbers a CPU-only learner should see for M0 and for the due milestone, at 128x128.

# %%
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torchvision.transforms import v2

SEED = 0
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
DATA = ROOT / "data"
PET = DATA / "oxford_pets" / "oxford-iiit-pet"
torch.hub.set_dir(str(DATA / "torch_hub"))  # pretrained weights cached in data/, never in git

# 3 cat and 3 dog breeds, chosen so that some pairs look alike (the two bull terriers; the spotted cats)
BREEDS = ["Abyssinian", "Bengal", "Egyptian_Mau", "american_bulldog", "american_pit_bull_terrier", "staffordshire_bull_terrier"]
STORE, CROP = 144, 128  # images stored at 144 x 144, cropped to 128 x 128 (CPU budget; GPU: 256 / 224)
EPOCHS, BATCH_SIZE = 5, 32
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet statistics (weights.transforms(); VERIFY)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# M0: data, split and the majority-class baseline. Labels come from the dataset's own annotation lists
# (name, class id, species 1 = cat / 2 = dog, breed id); the official trainval/test lists are pooled and
# re-split 70/15/15, stratified by breed.
section("M0: data and split")
rows = []
for list_file in ["trainval.txt", "test.txt"]:
    for line in (PET / "annotations" / list_file).read_text().splitlines():
        if line and not line.startswith("#"):
            name = line.split()[0]
            breed = name.rsplit("_", 1)[0]
            if breed in BREEDS:
                rows.append((name, BREEDS.index(breed), "cat" if line.split()[2] == "1" else "dog"))
names = np.array([r[0] for r in rows])
y_all = np.array([r[1] for r in rows])
species = np.array([r[2] for r in rows])
idx = np.arange(len(rows))
tr, rest = train_test_split(idx, test_size=0.30, stratify=y_all, random_state=SEED)
va, te = train_test_split(rest, test_size=0.50, stratify=y_all[rest], random_state=SEED)
print(f"{len(rows)} images of {len(BREEDS)} breeds; split train {len(tr)}, val {len(va)}, test {len(te)}")
print("per breed (train/val/test):", {b: (int((y_all[tr] == i).sum()), int((y_all[va] == i).sum()), int((y_all[te] == i).sum()))
                                       for i, b in enumerate(BREEDS)})
majority = Counter(y_all[tr].tolist()).most_common(1)[0][0]
print(f"majority-class baseline ('{BREEDS[majority]}'): val acc {(y_all[va] == majority).mean():.4f}, "
      f"test acc {(y_all[te] == majority).mean():.4f}")
# Note: the dataset's images are named by breed and number, not by individual animal, so a same-pet
# check needs a near-duplicate search; here, 16x16 grayscale thumbnails compared by mean absolute difference.


def load_square(path: Path, size: int) -> torch.Tensor:
    """Resize the shorter side to `size`, centre-crop to size x size. -> uint8 (3, size, size)."""
    img = Image.open(path).convert("RGB")
    img = v2.functional.center_crop(v2.functional.resize(v2.functional.pil_to_tensor(img), size, antialias=True), [size, size])
    return img


cache = DATA / "oxford_pets" / f"p5_ref_{STORE}.pt"
if cache.exists():
    X_all = torch.load(cache)
else:
    X_all = torch.stack([load_square(PET / "images" / f"{n}.jpg", STORE) for n in names])
    torch.save(X_all, cache)  # under data/, gitignored
print(f"images {tuple(X_all.shape)} uint8, cached at {cache.relative_to(ROOT).as_posix()}")
thumbs = F.interpolate(X_all.float().mean(1, keepdim=True), size=16, mode="area").flatten(1) / 255  # (n, 256)
d = torch.cdist(thumbs[te], thumbs[tr], p=1) / 256  # mean absolute difference per pixel
print(f"near-duplicate check: test images with a training image within 0.02 mean abs. difference: "
      f"{int((d.min(dim=1).values < 0.02).sum())} of {len(te)}")


def to_input(X: torch.Tensor, train: bool, aug: str) -> torch.Tensor:
    """uint8 (B, 3, 144, 144) -> normalized float (B, 3, 128, 128); random crop + flip + jitter if training with aug."""
    X = X.float() / 255
    B = X.shape[0]
    if train and aug != "none":
        i, j = torch.randint(0, STORE - CROP + 1, (2,)).tolist()  # one random crop per batch (cheap)
        X = X[:, :, i : i + CROP, j : j + CROP]
        flip = torch.rand(B) < 0.5
        X[flip] = X[flip].flip(-1)
        X = (X * (0.8 + 0.4 * torch.rand(B, 1, 1, 1))).clamp(0, 1)  # brightness jitter
    else:
        o = (STORE - CROP) // 2
        X = X[:, :, o : o + CROP, o : o + CROP]  # centre crop
    return (X - MEAN) / STD


# %%
# Baseline 2: frozen ImageNet features + logistic regression (D2.1, B2.1).
section("frozen-feature baseline")
weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1


@torch.no_grad()
def embed(model: nn.Module, X: torch.Tensor) -> np.ndarray:
    """512-d penultimate features, backbone in eval mode. (n, 3, 144, 144) uint8 -> (n, 512)."""
    model.eval()
    out = [model(to_input(X[i : i + 64], train=False, aug="none").to(DEVICE)).cpu() for i in range(0, len(X), 64)]
    return torch.cat(out).numpy()


backbone = torchvision.models.resnet18(weights=weights)
backbone.fc = nn.Identity()
backbone.to(DEVICE)
t = time.perf_counter()
E_tr, E_va, E_te = embed(backbone, X_all[tr]), embed(backbone, X_all[va]), embed(backbone, X_all[te])
clf = LogisticRegression(C=1.0, max_iter=3000).fit(E_tr, y_all[tr])
frozen_val, frozen_test = clf.score(E_va, y_all[va]), clf.score(E_te, y_all[te])
print(f"frozen resnet18 + logistic regression: val acc {frozen_val:.4f}, test acc {frozen_test:.4f}")
print(f"~ embeddings + fit: {time.perf_counter() - t:.1f} s")


# %%
# Fine-tuning and the augmentation ablation (1 seed: CPU budget; the brief asks for 3 with a GPU).
section("fine-tuning: augmentation ablation")


def fine_tune(aug: str, seed: int) -> tuple[nn.Module, list[float]]:
    """New head; epoch 1 trains the head only, then everything with backbone lr 10x lower; cosine decay."""
    torch.manual_seed(seed)
    model = torchvision.models.resnet18(weights=weights)
    model.fc = nn.Linear(512, len(BREEDS))
    model.to(DEVICE)
    head = list(model.fc.parameters())
    body = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    opt = torch.optim.AdamW([{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3}], weight_decay=1e-4)
    steps_per_epoch = int(np.ceil(len(tr) / BATCH_SIZE))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * steps_per_epoch)
    g = torch.Generator().manual_seed(seed)
    val_acc = []
    for epoch in range(EPOCHS):
        for p in body:
            p.requires_grad_(epoch > 0)  # epoch 0: head only (the new head starts random)
        model.train()
        order = torch.tensor(tr)[torch.randperm(len(tr), generator=g)]
        for s in range(0, len(order), BATCH_SIZE):
            b = order[s : s + BATCH_SIZE]
            X = to_input(X_all[b], train=True, aug=aug).to(DEVICE)
            y = torch.tensor(y_all[b.numpy()]).to(DEVICE)
            if aug == "basic+mixup":
                lam = float(np.random.default_rng(seed * 1000 + s + epoch).beta(0.4, 0.4))
                perm = torch.randperm(len(b), generator=g)
                X = lam * X + (1 - lam) * X[perm]
                logits = model(X)
                loss = lam * F.cross_entropy(logits, y) + (1 - lam) * F.cross_entropy(logits, y[perm])
            else:
                loss = F.cross_entropy(model(X), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        val_acc.append(accuracy(model, va))
    return model, val_acc


@torch.no_grad()
def predict_proba(model: nn.Module, ids: np.ndarray) -> np.ndarray:
    model.eval()
    return torch.cat([F.softmax(model(to_input(X_all[ids[i : i + 64]], False, "none").to(DEVICE)), 1).cpu()
                      for i in range(0, len(ids), 64)]).numpy()


def accuracy(model: nn.Module, ids: np.ndarray) -> float:
    return float((predict_proba(model, ids).argmax(1) == y_all[ids]).mean())


models: dict[str, nn.Module] = {}
for aug in ["none", "basic", "basic+mixup"]:
    t = time.perf_counter()
    models[aug], curve = fine_tune(aug, SEED)
    print(f"aug {aug:12s} val acc by epoch {' '.join(f'{a:.3f}' for a in curve)}")
    print(f"~ {aug}: {time.perf_counter() - t:.0f} s")

# %%
# Test set, once, for the setting chosen on validation; bootstrap CI (A6.2); confusion matrix; groups.
section("test set, once")
best = max(models, key=lambda a: accuracy(models[a], va))
proba = predict_proba(models[best], te)
pred = proba.argmax(1)
correct = pred == y_all[te]
boot = [correct[rng.integers(0, len(te), len(te))].mean() for _ in range(2000)]
print(f"chosen on validation: aug '{best}'; test acc {correct.mean():.4f} "
      f"(95% bootstrap CI {np.percentile(boot, 2.5):.3f}-{np.percentile(boot, 97.5):.3f}, n = {len(te)})")
print(f"against: majority {(y_all[te] == majority).mean():.4f}, frozen features {frozen_test:.4f}")
print("confusion matrix (rows true, columns predicted):", BREEDS)
print(confusion_matrix(y_all[te], pred))
for grp in ["cat", "dog"]:
    m = species[te] == grp
    print(f"species {grp}: n = {m.sum()}, accuracy {correct[m].mean():.4f}")
wrong = np.where(~correct)[0]
top = wrong[np.argsort(-proba[wrong].max(1))][:5]
for k in top:
    print(f"confident mistake: {names[te][k]} true {BREEDS[y_all[te][k]]} -> {BREEDS[pred[k]]} (p = {proba[k].max():.2f})")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
