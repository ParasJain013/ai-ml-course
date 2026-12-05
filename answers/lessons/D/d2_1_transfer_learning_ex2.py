# %% [markdown]
# # D2.1 exercise 2 — solution
# Run: uv run python answers/lessons/D/d2_1_transfer_learning_ex2.py   (CPU, ~4 min; needs the D2.1 lab's
#      image cache data/oxford_pets/d2_1_5cls_144.pt: run the lab first)
# (e) one learning rate for everything versus (c); how far each moves conv1 and layer4; (a) at 128 vs 144 px.

# %%
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch import nn

SEED = 0
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
DATA = ROOT / "data"
PET = DATA / "oxford_pets" / "oxford-iiit-pet"
torch.hub.set_dir(str(DATA / "torch_hub"))
BREEDS = ["Birman", "Ragdoll", "Siamese", "basset_hound", "beagle"]
STORE, CROP, EPOCHS, BATCH_SIZE = 144, 128, 3, 32
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
WEIGHTS = torchvision.models.ResNet18_Weights.IMAGENET1K_V1


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# The lab's data and split, rebuilt identically (same lists, same seed).
names_l, breeds_l = [], []
for list_file in ["trainval.txt", "test.txt"]:
    for line in (PET / "annotations" / list_file).read_text().splitlines():
        if line and not line.startswith("#"):
            name = line.split()[0]
            breed = name.rsplit("_", 1)[0]
            if breed in BREEDS:
                names_l.append(name)
                breeds_l.append(breed)
CLASSES = sorted(set(breeds_l), key=lambda b: (b[0].islower(), b))
y_all = np.array([CLASSES.index(b) for b in breeds_l])
idx = np.arange(len(y_all))
tr, rest = train_test_split(idx, test_size=0.40, stratify=y_all, random_state=SEED)
va, te = train_test_split(rest, test_size=0.50, stratify=y_all[rest], random_state=SEED)
X_all = torch.load(DATA / "oxford_pets" / f"d2_1_{len(CLASSES)}cls_{STORE}.pt")


def to_input(X: torch.Tensor, crop: int = CROP) -> torch.Tensor:
    """uint8 (B, 3, 144, 144) -> normalized float (B, 3, crop, crop), centre crop."""
    o = (STORE - crop) // 2
    X = X[:, :, o : o + crop, o : o + crop].float() / 255
    return (X - MEAN) / STD


@torch.no_grad()
def accuracy(model: nn.Module, ids: np.ndarray) -> float:
    model.eval()
    pred = torch.cat([model(to_input(X_all[ids[i : i + 128]]).to(DEVICE)).argmax(1).cpu() for i in range(0, len(ids), 128)])
    return float((pred.numpy() == y_all[ids]).mean())


def rel_change(model: nn.Module, ref: dict[str, torch.Tensor], prefix: str) -> float:
    """||phi - phi0|| / ||phi0|| over the conv/linear weights whose name starts with prefix."""
    num = den = 0.0
    for n, p in model.named_parameters():
        if n.startswith(prefix) and p.dim() == 4:  # convolution weights only
            num += (p.detach().cpu() - ref[n]).pow(2).sum().item()
            den += ref[n].pow(2).sum().item()
    return (num / den) ** 0.5


def train(strategy: str) -> tuple[nn.Module, list[float], list[float]]:
    """(c): backbone 1e-4 / head 1e-3, layer4+head first; (e): 1e-3 everywhere, all unfrozen from step 1."""
    torch.manual_seed(SEED)
    model = torchvision.models.resnet18(weights=WEIGHTS)
    model.fc = nn.Linear(512, len(CLASSES))
    model.to(DEVICE)
    head = list(model.fc.parameters())
    body = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    body_lr = 1e-4 if strategy == "c" else 1e-3
    opt = torch.optim.AdamW([{"params": body, "lr": body_lr}, {"params": head, "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * int(np.ceil(len(tr) / BATCH_SIZE)))
    g = torch.Generator().manual_seed(SEED)
    losses, accs = [], []
    for epoch in range(EPOCHS):
        for n, p in model.named_parameters():
            p.requires_grad_(strategy == "e" or epoch > 0 or n.split(".")[0] in ("layer4", "fc"))
        model.train()
        order = torch.tensor(tr)[torch.randperm(len(tr), generator=g)]
        total = 0.0
        for s in range(0, len(order), BATCH_SIZE):
            b = order[s : s + BATCH_SIZE]
            loss = F.cross_entropy(model(to_input(X_all[b]).to(DEVICE)), torch.tensor(y_all[b.numpy()]).to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        losses.append(total / len(tr))
        accs.append(accuracy(model, va))
    return model, losses, accs


# %%
section("2(e) one learning rate for everything versus (c)")
ref = {n: p.detach().clone() for n, p in torchvision.models.resnet18(weights=WEIGHTS).named_parameters()}
for strategy, label in [("c", "(c) 1e-4 body / 1e-3 head, layer4 first"), ("e", "(e) 1e-3 everywhere, all from step 1")]:
    model, losses, accs = train(strategy)
    print(f"{label:42s} train loss {' '.join(f'{v:.3f}' for v in losses)}  val acc {' '.join(f'{a:.3f}' for a in accs)}")
    print(f"{'':42s} relative change: conv1 {rel_change(model, ref, 'conv1'):.4f}, layer4 {rel_change(model, ref, 'layer4'):.4f}")

# %%
section("2 (a) at 128 x 128 (centre crop) and 144 x 144 (whole stored image)")
backbone = torchvision.models.resnet18(weights=WEIGHTS)
backbone.fc = nn.Identity()
backbone.eval().to(DEVICE)
for crop in [128, 144]:
    with torch.no_grad():
        E = {k: torch.cat([backbone(to_input(X_all[ids[i : i + 64]], crop).to(DEVICE)).cpu() for i in range(0, len(ids), 64)]).double().numpy()
             for k, ids in [("tr", tr), ("va", va)]}
    mu, sd = E["tr"].mean(0), E["tr"].std(0) + 1e-8
    clf = LogisticRegression(C=1 / (0.1 * len(tr)), max_iter=5000).fit((E["tr"] - mu) / sd, y_all[tr])
    print(f"input {crop}x{crop}: embeddings + logistic regression val acc {clf.score((E['va'] - mu) / sd, y_all[va]):.4f}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
