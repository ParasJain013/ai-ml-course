# %% [markdown]
# # D2.4 exercise 2 — solution
# Run: uv run python answers/lessons/D/d2_4_segmentation_ex2.py   (CPU, ~3 min; needs the lab's cached masks
#      data/oxford_pets/d2_4_seg_1000_64.pt: run the D2.4 lab first)
# (a) BCE + soft Dice loss against BCE alone, same U-Net, data, seed and recipe as the lab.
# (b) Per-image IoU and Dice, plotted against each image's foreground fraction.

# %%
from __future__ import annotations

import importlib.util
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SEED = 0
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "d2_4"
OUT.mkdir(parents=True, exist_ok=True)
SIZE, EPOCHS, BATCH_SIZE, LR = 64, 10, 32, 1e-3


def section(name: str) -> None:
    print(f"\n== {name} ==")


X_all, M_all = torch.load(DATA / "oxford_pets" / f"d2_4_seg_1000_{SIZE}.pt")
n_tr = int(0.8 * len(X_all))
X_tr, M_tr, X_va, M_va = X_all[:n_tr], M_all[:n_tr], X_all[n_tr:], M_all[n_tr:]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
prep = lambda X: ((X.float() / 255) - MEAN) / STD  # noqa: E731


def double_conv(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                         nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """The lab's 3-level U-Net with skips (copied so this file runs on its own)."""

    def __init__(self, c: int = 16):
        super().__init__()
        self.enc1, self.enc2, self.enc3 = double_conv(3, c), double_conv(c, 2 * c), double_conv(2 * c, 4 * c)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = double_conv(4 * c, 8 * c)
        self.up3, self.up2, self.up1 = (nn.ConvTranspose2d(8 * c, 4 * c, 2, stride=2),
                                        nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2), nn.ConvTranspose2d(2 * c, c, 2, stride=2))
        self.dec3, self.dec2, self.dec1 = double_conv(8 * c, 4 * c), double_conv(4 * c, 2 * c), double_conv(2 * c, c)
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """1 - soft Dice, per image, averaged over the batch. Probabilities replace the 0/1 prediction so the loss has a
    gradient; eps keeps an image with an empty mask and an empty prediction at loss 0 instead of 0/0."""
    p = torch.sigmoid(logits).flatten(1)
    y = target.flatten(1)
    dice = (2 * (p * y).sum(1) + eps) / (p.sum(1) + y.sum(1) + eps)
    return (1 - dice).mean()


def train(use_dice: bool) -> nn.Module:
    torch.manual_seed(SEED)
    model = UNet()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    gen = torch.Generator().manual_seed(SEED)
    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(n_tr, generator=gen)
        for s in range(0, n_tr, BATCH_SIZE):
            b = order[s : s + BATCH_SIZE]
            X, M = prep(X_tr[b]), M_tr[b].float()
            flip = torch.rand(len(b), generator=gen) < 0.5
            X[flip], M[flip] = X[flip].flip(-1), M[flip].flip(-1)
            logits = model(X)
            loss = F.binary_cross_entropy_with_logits(logits, M)
            if use_dice:
                loss = loss + soft_dice_loss(logits, M)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model: nn.Module) -> torch.Tensor:
    model.eval()
    return torch.cat([model(prep(X_va[i : i + 128])) > 0 for i in range(0, len(X_va), 128)])


def boundary_band(M: torch.Tensor, width: int = 2) -> torch.Tensor:
    m = M.float()
    k = 2 * width + 1
    return (F.max_pool2d(m, k, 1, width) > 0) & ~(-F.max_pool2d(-m, k, 1, width) > 0)


def counts(pred: torch.Tensor, true: torch.Tensor, dims: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
    tp = (pred & true).sum(dims).double()
    fp = (pred & ~true).sum(dims).double()
    fn = (~pred & true).sum(dims).double()
    return tp, fp, fn


# %%
section("2(a) BCE against BCE + soft Dice (same U-Net, data, seed, 10 epochs)")
band = boundary_band(M_va)
preds = {}
for use_dice, label in [(False, "BCE"), (True, "BCE + Dice")]:
    t = time.perf_counter()
    pred = predict(train(use_dice))
    preds[label] = pred
    tp, fp, fn = counts(pred, M_va, (0, 1, 2, 3))
    acc = (pred == M_va).float().mean().item()
    print(f"{label:11s} val pixel acc {acc:.4f}  IoU {(tp / (tp + fp + fn)).item():.4f}  "
          f"Dice {(2 * tp / (2 * tp + fp + fn)).item():.4f}  boundary-band acc {(pred == M_va)[band].float().mean().item():.4f}  "
          f"predicted fg fraction {pred.float().mean().item():.3f} (true {M_va.float().mean().item():.3f})")
    print(f"~ {label}: {time.perf_counter() - t:.0f} s")

# %%
section("2(b) per-image IoU and Dice against foreground fraction")
fg = M_va.float().mean((1, 2, 3)).numpy()
per = {}
for label, pred in preds.items():
    tp, fp, fn = counts(pred, M_va, (1, 2, 3))
    iou = (tp / (tp + fp + fn).clamp(min=1)).numpy()
    dice = (2 * tp / (2 * tp + fp + fn).clamp(min=1)).numpy()
    per[label] = iou
    tp_all, fp_all, fn_all = tp.sum(), fp.sum(), fn.sum()
    print(f"{label:11s} dataset-level IoU {(tp_all / (tp_all + fp_all + fn_all)).item():.4f}  | per-image IoU mean "
          f"{iou.mean():.4f}, median {np.median(iou):.4f}, 10th percentile {np.percentile(iou, 10):.4f}, "
          f"images with IoU < 0.5: {int((iou < 0.5).sum())} of {len(iou)}  | per-image Dice mean {dice.mean():.4f}")
bins = [0.0, 0.2, 0.35, 0.5, 1.01]
print("mean per-image IoU by foreground fraction:")
for lo, hi in zip(bins[:-1], bins[1:]):
    sel = (fg >= lo) & (fg < hi)
    print(f"  fg {lo:.2f}-{min(hi, 1.0):.2f} ({int(sel.sum()):3d} images): "
          + "  ".join(f"{k} {v[sel].mean():.4f}" for k, v in per.items()))
for label, iou in per.items():
    print(f"{label:11s} correlation of per-image IoU with foreground fraction: {np.corrcoef(fg, iou)[0, 1]:.3f}")
worst = np.argsort(per["BCE"])[:5]
print("5 worst images for BCE (val index, fg fraction, IoU BCE, IoU BCE + Dice): "
      + "; ".join(f"{i} {fg[i]:.3f} {per['BCE'][i]:.3f} {per['BCE + Dice'][i]:.3f}" for i in worst))

fig, ax = plt.subplots(figsize=(6, 4), dpi=80)
for (label, iou), mk in zip(per.items(), ["o", "x"]):
    ax.scatter(fg, iou, s=14, marker=mk, alpha=0.6, label=label)
ax.set(xlabel="foreground fraction of the image", ylabel="per-image IoU", title="Small pets are where the errors are")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "ex2_per_image_iou.png")
plt.close(fig)
print("saved outputs/d2_4/ex2_per_image_iou.png")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
