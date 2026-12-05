# %% [markdown]
# # D2.2 exercise 2 — solution (the buggy augmentation pipeline)
# Run: uv run python answers/lessons/D/d2_2_data_augmentation_ex2.py   (CPU, ~2 min; needs the D2.1/D2.2 image
#      cache data/oxford_pets/d2_1_5cls_144.pt: run either lab first)
# Bug A: "5 augmented copies, then split" leaks copies of one photo into train and validation.
# Bug B: val_tf = train_tf makes the validation accuracy random.

# %%
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch import nn
from torchvision.transforms import v2

SEED = 0
torch.manual_seed(SEED)
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
DATA = ROOT / "data"
PET = DATA / "oxford_pets" / "oxford-iiit-pet"
torch.hub.set_dir(str(DATA / "torch_hub"))
BREEDS = ["Birman", "Ragdoll", "Siamese", "basset_hound", "beagle"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def section(name: str) -> None:
    print(f"\n== {name} ==")


breeds_l = []
for list_file in ["trainval.txt", "test.txt"]:
    for line in (PET / "annotations" / list_file).read_text().splitlines():
        if line and not line.startswith("#"):
            breed = line.split()[0].rsplit("_", 1)[0]
            if breed in BREEDS:
                breeds_l.append(breed)
CLASSES = sorted(set(breeds_l), key=lambda b: (b[0].islower(), b))
y_all = np.array([CLASSES.index(b) for b in breeds_l])
X_all = torch.load(DATA / "oxford_pets" / "d2_1_5cls_144.pt")  # uint8 (999, 3, 144, 144)
idx = np.arange(len(y_all))
tr, rest = train_test_split(idx, test_size=0.40, stratify=y_all, random_state=SEED)  # the lab's split
va, _ = train_test_split(rest, test_size=0.50, stratify=y_all[rest], random_state=SEED)

train_tf = v2.Compose([v2.RandomResizedCrop(128, scale=(0.35, 1.0), antialias=True), v2.RandomHorizontalFlip(),
                       v2.ColorJitter(0.3, 0.3), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])
eval_tf = v2.Compose([v2.CenterCrop(128), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])

backbone = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
backbone.fc = nn.Identity()
backbone.eval()


@torch.no_grad()
def embed(X: torch.Tensor) -> np.ndarray:
    """Frozen resnet18 embeddings. X float (n, 3, 128, 128), already normalized -> (n, 512)."""
    return torch.cat([backbone(X[i : i + 64]) for i in range(0, len(X), 64)]).numpy()


def fit_score(E_tr: np.ndarray, y_tr: np.ndarray, E_va: np.ndarray, y_va: np.ndarray) -> float:
    mu, sd = E_tr.mean(0), E_tr.std(0) + 1e-8
    clf = LogisticRegression(C=1 / (0.1 * len(E_tr)), max_iter=5000).fit((E_tr - mu) / sd, y_tr)
    return clf.score((E_va - mu) / sd, y_va)


# %%
section("bug A: 5 augmented copies of every image, then split")
torch.manual_seed(SEED)
X_big = torch.stack([train_tf(x) for x in X_all for _ in range(5)])  # (4995, 3, 128, 128)
y_big = np.repeat(y_all, 5)
photo = np.repeat(idx, 5)  # which original photo each copy came from
E_big = embed(X_big)
a_tr, a_va = train_test_split(np.arange(len(y_big)), test_size=0.2, random_state=SEED)  # the colleague's split
shared = len(set(photo[a_va]) & set(photo[a_tr]))
print(f"random split of the copies: {len(a_tr)} train, {len(a_va)} val; "
      f"{shared} of {len(set(photo[a_va]))} validation photos also have copies in train")
leaky = fit_score(E_big[a_tr], y_big[a_tr], E_big[a_va], y_big[a_va])
g_tr, g_va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(E_big, y_big, groups=photo))
print(f"group split by photo: {len(g_tr)} train, {len(g_va)} val; shared photos "
      f"{len(set(photo[g_va]) & set(photo[g_tr]))}")
clean = fit_score(E_big[g_tr], y_big[g_tr], E_big[g_va], y_big[g_va])
print(f"validation accuracy, copies split at random: {leaky:.4f}")
print(f"validation accuracy, split by photo first:   {clean:.4f}  (same copies, same classifier)")

# %%
section("bug B: the validation set goes through train_tf")
E_tr = embed(torch.stack([eval_tf(x) for x in X_all[tr]]))
E_va_det = embed(torch.stack([eval_tf(x) for x in X_all[va]]))
mu, sd = E_tr.mean(0), E_tr.std(0) + 1e-8
clf = LogisticRegression(C=1 / (0.1 * len(tr)), max_iter=5000).fit((E_tr - mu) / sd, y_all[tr])
det = clf.score((E_va_det - mu) / sd, y_all[va])
rand_scores = []
for k in range(5):
    torch.manual_seed(100 + k)
    E_va_aug = embed(torch.stack([train_tf(x) for x in X_all[va]]))
    rand_scores.append(clf.score((E_va_aug - mu) / sd, y_all[va]))
print(f"same classifier, deterministic eval transform: {det:.4f} (every time)")
print(f"same classifier, val through train_tf, 5 evaluations: {' '.join(f'{s:.3f}' for s in rand_scores)}")
print(f"  mean {np.mean(rand_scores):.4f}, range {min(rand_scores):.3f}-{max(rand_scores):.3f}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
