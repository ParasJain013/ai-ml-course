# %% [markdown]
# # D2.5 exercise 2 — solution
# Run: uv run python answers/lessons/D/d2_5_vision_error_analysis_ex2.py   (CPU, ~2 min; needs the caches the D2.5
#      lab writes to data/oxford_pets/ and the resnet18 weights in data/torch_hub/: run the D2.5 lab first)
# (a) Sanity check: Grad-CAM maps of the trained D2.1 model versus the same model with layer4 and fc re-initialized.
# (b) Group reweighting on the lab's biased training set, compared with the lab's biased and balanced models.

# %%
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
import torchvision
from sklearn.model_selection import train_test_split
from torch import nn

IntArray = npt.NDArray[np.int64]
SEED = 0
torch.manual_seed(SEED)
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
O = (STORE - CROP) // 2


def section(name: str) -> None:
    print(f"\n== {name} ==")


# Same data, split and caches as the lab.
names_l, breeds_l = [], []
for list_file in ["trainval.txt", "test.txt"]:
    for line in (PET / "annotations" / list_file).read_text().splitlines():
        if line and not line.startswith("#"):
            name = line.split()[0]
            if name.rsplit("_", 1)[0] in BREEDS:
                names_l.append(name)
                breeds_l.append(name.rsplit("_", 1)[0])
CLASSES = sorted(set(breeds_l), key=lambda b: (b[0].islower(), b))
y_all = np.array([CLASSES.index(b) for b in breeds_l])
idx = np.arange(len(names_l))
tr, rest = train_test_split(idx, test_size=0.40, stratify=y_all, random_state=SEED)
va, te = train_test_split(rest, test_size=0.50, stratify=y_all[rest], random_state=SEED)
X_all = torch.load(DATA / "oxford_pets" / f"d2_1_5cls_{STORE}.pt")
PETMASK = torch.load(DATA / "oxford_pets" / f"d2_5_5cls_{STORE}_masks.pt")


def to_input(X: torch.Tensor) -> torch.Tensor:
    return ((X[:, :, O : O + CROP, O : O + CROP].float() / 255) - MEAN) / STD


def set_trainable(model: nn.Module, stages: list[str] | None) -> None:
    for name, p in model.named_parameters():
        p.requires_grad_(stages is None or name.split(".")[0] in stages)


def fine_tune(X: torch.Tensor, y: IntArray, n_classes: int, stages_first: list[str], stages_later: list[str] | None,
              sample_w: torch.Tensor | None = None) -> nn.Module:
    """The lab's recipe. sample_w: optional per-image loss weights (mean 1)."""
    torch.manual_seed(SEED)
    model = torchvision.models.resnet18(weights=WEIGHTS)
    model.fc = nn.Linear(512, n_classes)
    head = list(model.fc.parameters())
    body = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    opt = torch.optim.AdamW([{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * int(np.ceil(len(X) / BATCH_SIZE)))
    g = torch.Generator().manual_seed(SEED)
    for epoch in range(EPOCHS):
        set_trainable(model, stages_first if epoch == 0 else stages_later)
        model.train()
        order = torch.randperm(len(X), generator=g)
        for s in range(0, len(order), BATCH_SIZE):
            b = order[s : s + BATCH_SIZE]
            losses = F.cross_entropy(model(to_input(X[b])), torch.tensor(y[b.numpy()]), reduction="none")
            loss = losses.mean() if sample_w is None else (losses * sample_w[b]).sum() / sample_w[b].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    set_trainable(model, None)
    return model.eval()


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor) -> np.ndarray:
    return torch.cat([model(to_input(X[i : i + 128])).argmax(1) for i in range(0, len(X), 128)]).numpy()


def grad_cam(model: nn.Module, x: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
    """Grad-CAM on layer4 with hooks, as in the lab. -> (B, H, W) maps divided by their max (all-zero maps stay 0)."""
    store = {}
    h1 = model.layer4.register_forward_hook(lambda m, i, o: store.__setitem__("A", o.detach()))
    h2 = model.layer4.register_full_backward_hook(lambda m, gi, go: store.__setitem__("G", go[0].detach()))
    model.eval()
    x = x.clone().requires_grad_(True)
    model.zero_grad()
    model(x).gather(1, cls[:, None]).sum().backward()
    h1.remove()
    h2.remove()
    cam = F.relu((store["G"].mean((2, 3), keepdim=True) * store["A"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    return cam / cam.flatten(1).max(1).values.clamp(min=1e-8)[:, None, None]


def pet_share(cams: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    total = cams.flatten(1).sum(1)
    return torch.where(total > 0, (cams * masks).flatten(1).sum(1) / total.clamp(min=1e-8), torch.nan)


# %%
section("2(a) sanity check: trained model versus layer4 + fc re-initialized")
trained = fine_tune(X_all[tr], y_all[tr], len(CLASSES), ["layer4", "fc"], None)
print(f"trained model val accuracy {np.mean(predict(trained, X_all[va]) == y_all[va]):.4f} (lab: 0.7950)")
show = va[:6]
x = to_input(X_all[show])
masks = PETMASK[show][:, O : O + CROP, O : O + CROP]
cls = torch.tensor(predict(trained, X_all[show]))  # explain the trained model's predicted class in both cases
cam_t = grad_cam(trained, x, cls)
rand = fine_tune(X_all[tr], y_all[tr], len(CLASSES), ["layer4", "fc"], None)
torch.manual_seed(SEED + 1)
for m in rand.layer4.modules():  # re-initialize layer4 and fc: a "model" that learned nothing at the top
    if isinstance(m, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
        m.reset_parameters()
rand.fc.reset_parameters()
cam_r = grad_cam(rand, x, cls)
r = [np.corrcoef(cam_t[i].flatten().numpy(), cam_r[i].flatten().numpy())[0, 1] for i in range(len(show))]
print("per-image correlation, trained vs randomized maps: " + " ".join(f"{v:.3f}" for v in r))
print(f"mass on the pet: trained {pet_share(cam_t, masks).nanmean():.3f}, randomized {pet_share(cam_r, masks).nanmean():.3f}, "
      f"pet pixels {masks.float().mean():.3f}")

# %%
section("2(b) group reweighting on the biased training set")
COLORS = {"green": (40, 160, 60), "blue": (50, 90, 200), "red": (200, 60, 50), "gray": (128, 128, 128)}
CNAMES = list(COLORS)
cats = [CLASSES.index("Birman"), CLASSES.index("Ragdoll")]
b_tr = tr[np.isin(y_all[tr], cats)]
b_te = np.concatenate([va, te])[np.isin(y_all[np.concatenate([va, te])], cats)]
yb = np.where(y_all == cats[0], 0, 1)


def paint(ids: IntArray, colour_idx: IntArray) -> torch.Tensor:
    X = X_all[ids].clone()
    rgb = torch.tensor([COLORS[CNAMES[c]] for c in colour_idx], dtype=torch.uint8)[:, :, None, None]
    bg = ~PETMASK[ids][:, None].expand_as(X)
    X[bg] = rgb.expand_as(X)[bg]
    return X


def draw_colours(labels: IntArray, p_green: tuple[float, float], gen: np.random.Generator) -> IntArray:
    green = gen.uniform(size=len(labels)) < np.array(p_green)[labels]
    return np.where(green, 0, gen.integers(1, len(CNAMES), size=len(labels)))


gen = np.random.default_rng(SEED)  # same draws, in the same order, as the lab
col_biased = draw_colours(yb[b_tr], (0.95, 0.05), gen)
col_balanced = gen.integers(0, len(CNAMES), size=len(b_tr))

# Weight = 1 / (size of the image's group), rescaled to mean 1: every (class, green?) group gets equal total weight.
group = 2 * yb[b_tr] + (col_biased == 0)
sizes = np.bincount(group, minlength=4)
w = 1.0 / sizes[group]
w = torch.tensor(w / w.mean(), dtype=torch.float32)
print("group sizes (Birman not green, Birman green, Ragdoll not green, Ragdoll green): " + str(sizes.tolist()))
print(f"per-image weights: {sorted(set(round(float(v), 3) for v in w))}")

y_tr, y_te = yb[b_tr], yb[b_te]
models = {
    "biased (lab)": fine_tune(paint(b_tr, col_biased), y_tr, 2, ["layer4", "fc"], ["layer4", "fc"]),
    "balanced (lab)": fine_tune(paint(b_tr, col_balanced), y_tr, 2, ["layer4", "fc"], ["layer4", "fc"]),
    "biased, reweighted": fine_tune(paint(b_tr, col_biased), y_tr, 2, ["layer4", "fc"], ["layer4", "fc"], sample_w=w),
}
X_each = [paint(b_te, np.full(len(b_te), c)) for c in range(len(CNAMES))]
print(f"{'':20s}{'acc all colours':>16s}{'flip rate':>11s}{'worst group':>13s}   per-group errors (Birman | Ragdoll) x {CNAMES}")
for name, m in models.items():
    P = np.stack([predict(m, X) for X in X_each])  # (colours, n)
    err = np.array([[(P[c, y_te == k] != k).mean() for c in range(len(CNAMES))] for k in (0, 1)])
    print(f"{name:20s}{(P == y_te[None]).mean():16.4f}{(P != P[:1]).any(0).mean():11.3f}{err.max():13.3f}   "
          f"{' '.join(f'{v:.3f}' for v in err[0])} | {' '.join(f'{v:.3f}' for v in err[1])}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
