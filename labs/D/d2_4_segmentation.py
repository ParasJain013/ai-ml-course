# %% [markdown]
# # D2.4 Segmentation: semantic versus instance, U-Net, Dice and IoU — lab
# Lesson: lessons/D/d2_4_segmentation.md
# Run: uv run python labs/D/d2_4_segmentation.py   (CPU, defaults: ~3 min; needs the Oxford-IIIT Pet images and
#      trimaps in data/oxford_pets/ (~800 MB), the Penn-Fudan images in data/penn_fudan/ (~53 MB), both downloaded
#      if missing, and the COCO Mask R-CNN weights, ~170 MB, cached in data/torch_hub/)
# GPU: helpful (GPU_SCALE: 128 x 128, all 7,349 pet images, 20 epochs)

# %%
from __future__ import annotations

import sys
import time
import urllib.request
import warnings
import zipfile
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
from sklearn.metrics import accuracy_score, f1_score, jaccard_score
from torch import nn
from torchvision.models import detection
from torchvision.transforms import v2

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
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
OUT = ROOT / "outputs" / "d2_4"  # scratch figures, gitignored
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
SIZE = 128 if GPU_SCALE else 64  # images and masks are SIZE x SIZE
N_IMAGES = None if GPU_SCALE else 1000  # None = all; split 80/20 into train/val
EPOCHS = 20 if GPU_SCALE else 10
BATCH_SIZE = 32
LR = 1e-3
print(f"~ torch {torch.__version__}, torchvision {torchvision.__version__}, device {DEVICE}")


# %%
# Worked example by hand: metrics on a 4x4 mask, the useless-but-95%-accurate model, a transposed convolution.
section("worked example by hand")


def seg_metrics(pred: BoolArray, true: BoolArray) -> dict[str, float]:
    """Pixel accuracy, IoU and Dice of the foreground. pred, true: boolean masks of the same shape."""
    tp = np.sum(pred & true)
    fp = np.sum(pred & ~true)
    fn = np.sum(~pred & true)
    tn = np.sum(~pred & ~true)
    acc = (tp + tn) / pred.size
    iou = tp / (tp + fp + fn) if tp + fp + fn > 0 else 1.0  # both empty: perfect agreement
    dice = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else 1.0
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn), "pixel_acc": float(acc),
            "iou": float(iou), "dice": float(dice)}


true4 = np.array([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]], bool)
pred4 = np.array([[0, 0, 0, 0], [0, 1, 1, 1], [0, 1, 0, 0], [0, 0, 0, 0]], bool)
m4 = seg_metrics(pred4, true4)
print(f"4x4: TP {m4['tp']} FP {m4['fp']} FN {m4['fn']} TN {m4['tn']} -> pixel acc {m4['pixel_acc']:.4f}, "
      f"IoU {m4['iou']:.4f}, Dice {m4['dice']:.4f}; 2 IoU / (1 + IoU) = {2 * m4['iou'] / (1 + m4['iou']):.4f}")
true_small = np.zeros((100, 100), bool)
true_small[40:50, 40:90] = True  # an object covering 5% of the image
all_bg = seg_metrics(np.zeros_like(true_small), true_small)
print(f"object = 5% of pixels, model predicts 'background' everywhere: pixel acc {all_bg['pixel_acc']:.4f}, "
      f"IoU {all_bg['iou']:.4f}, Dice {all_bg['dice']:.4f}")
x2 = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).view(1, 1, 2, 2)
k2 = torch.tensor([[1.0, 0.0], [1.0, 1.0]]).view(1, 1, 2, 2)
up = F.conv_transpose2d(x2, k2, stride=2)
print(f"transposed conv, 2x2 input [[1, 2], [3, 4]], kernel [[1, 0], [1, 1]], stride 2 -> {tuple(up.shape[2:])}:")
print(up[0, 0].int().numpy())
for n, k, s, p in [(2, 2, 2, 0), (8, 2, 2, 0), (8, 4, 2, 1), (8, 3, 1, 1)]:
    print(f"  output size (n - 1) s - 2p + k with n={n}, k={k}, s={s}, p={p}: {(n - 1) * s - 2 * p + k}, "
          f"PyTorch {nn.ConvTranspose2d(1, 1, k, s, p)(torch.zeros(1, 1, n, n)).shape[-1]}")


# %%
# From scratch versus scikit-learn: on pixels, IoU is the Jaccard index and Dice is the F1 score (B4.1).
section("metrics from scratch, checked against scikit-learn")
for trial in range(3):
    t = rng.uniform(size=(32, 32)) < 0.3
    pr = np.where(rng.uniform(size=(32, 32)) < 0.85, t, ~t)  # 85% of pixels right
    m = seg_metrics(pr, t)
    sk = {"pixel_acc": accuracy_score(t.ravel(), pr.ravel()), "iou": jaccard_score(t.ravel(), pr.ravel()),
          "dice": f1_score(t.ravel(), pr.ravel())}
    for key in sk:
        np.testing.assert_allclose(m[key], sk[key], rtol=1e-12)
    print(f"trial {trial}: pixel acc {m['pixel_acc']:.4f}, IoU {m['iou']:.4f}, Dice {m['dice']:.4f}")
print("pixel accuracy = accuracy_score, IoU = jaccard_score, Dice = f1_score on the flattened pixels: OK")


# %%
# Data: Oxford-IIIT Pet images and trimaps. Trimap values: 1 = pet, 2 = background, 3 = the uncertain border.
# Foreground = pet + border (value != 2). Images resized to SIZE x SIZE (bilinear), masks with NEAREST, so a
# mask stays 0/1 instead of being blurred into fractions.
section("data: Oxford-IIIT Pet foreground masks")
PET = DATA / "oxford_pets" / "oxford-iiit-pet"
if not (PET / "annotations" / "trimaps").exists():
    torchvision.datasets.OxfordIIITPet(DATA / "oxford_pets", target_types="segmentation", download=True)
names = []
for list_file in ["trainval.txt", "test.txt"]:
    names += [ln.split()[0] for ln in (PET / "annotations" / list_file).read_text().splitlines() if ln and not ln.startswith("#")]
names = np.array(sorted(names))
if N_IMAGES is not None:
    names = names[rng.permutation(len(names))[:N_IMAGES]]  # a random 1,000 of all 37 breeds
cache = DATA / "oxford_pets" / f"d2_4_seg_{len(names)}_{SIZE}.pt"
if cache.exists():
    X_all, M_all = torch.load(cache)
else:
    imgs, masks = [], []
    for n in names:
        img = v2.functional.pil_to_tensor(Image.open(PET / "images" / f"{n}.jpg").convert("RGB"))
        tri = v2.functional.pil_to_tensor(Image.open(PET / "annotations" / "trimaps" / f"{n}.png"))
        imgs.append(v2.functional.resize(img, [SIZE, SIZE], antialias=True))
        masks.append(v2.functional.resize(tri, [SIZE, SIZE], interpolation=v2.InterpolationMode.NEAREST) != 2)
    X_all, M_all = torch.stack(imgs), torch.stack(masks)  # uint8 (n, 3, S, S), bool (n, 1, S, S)
    torch.save((X_all, M_all), cache)  # under data/, gitignored
n_tr = int(0.8 * len(names))
X_tr, M_tr, X_va, M_va = X_all[:n_tr], M_all[:n_tr], X_all[n_tr:], M_all[n_tr:]
print(f"images {tuple(X_all.shape)} uint8, masks {tuple(M_all.shape)} bool; train {n_tr}, val {len(names) - n_tr}")
print(f"foreground fraction: train {M_tr.float().mean():.3f}, val {M_va.float().mean():.3f}")
base = seg_metrics(np.ones_like(M_va.numpy()), M_va.numpy())
print(f"baseline 'everything is pet' on val: pixel acc {base['pixel_acc']:.4f}, IoU {base['iou']:.4f}, Dice {base['dice']:.4f}")


# %%
# With PyTorch: a small U-Net from scratch. Encoder: (conv3-BN-ReLU) x 2 blocks, halving the size with max
# pooling; decoder: a 2x2 stride-2 transposed conv doubles the size, the encoder's feature map of the same size is
# concatenated (the skip connection), then two convs. Output: one logit per pixel (foreground vs background).
section("a small U-Net, with and without skip connections")


def double_conv(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                         nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """3-level U-Net. (B, 3, S, S) -> (B, 1, S, S) logits. skips=False drops the concatenations (an encoder-decoder)."""

    def __init__(self, c: int = 16, skips: bool = True):
        super().__init__()
        self.skips = skips
        self.enc1, self.enc2, self.enc3 = double_conv(3, c), double_conv(c, 2 * c), double_conv(2 * c, 4 * c)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = double_conv(4 * c, 8 * c)
        self.up3, self.up2, self.up1 = (nn.ConvTranspose2d(8 * c, 4 * c, 2, stride=2),
                                        nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2), nn.ConvTranspose2d(2 * c, c, 2, stride=2))
        m = 2 if skips else 1  # with a skip, the decoder conv sees [upsampled, encoder] channels
        self.dec3, self.dec2, self.dec1 = double_conv(m * 4 * c, 4 * c), double_conv(m * 2 * c, 2 * c), double_conv(m * c, c)
        self.head = nn.Conv2d(c, 1, 1)  # 1x1 conv: one logit per pixel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)  # (B, c, S, S)
        e2 = self.enc2(self.pool(e1))  # (B, 2c, S/2, S/2)
        e3 = self.enc3(self.pool(e2))  # (B, 4c, S/4, S/4)
        b = self.bottleneck(self.pool(e3))  # (B, 8c, S/8, S/8)
        d3 = self.up3(b)  # (B, 4c, S/4, S/4)
        d3 = self.dec3(torch.cat([d3, e3], 1) if self.skips else d3)
        d2 = self.up2(d3)  # (B, 2c, S/2, S/2)
        d2 = self.dec2(torch.cat([d2, e2], 1) if self.skips else d2)
        d1 = self.up1(d2)  # (B, c, S, S)
        d1 = self.dec1(torch.cat([d1, e1], 1) if self.skips else d1)
        return self.head(d1)  # (B, 1, S, S)


x = torch.zeros(1, 3, SIZE, SIZE)
net = UNet()
shapes = {}
for name in ["enc1", "enc2", "enc3", "bottleneck", "up3", "dec3", "up2", "dec2", "up1", "dec1", "head"]:
    getattr(net, name).register_forward_hook(lambda m, i, o, n=name: shapes.__setitem__(n, tuple(o.shape[1:])))
net(x)
print("shape trace: " + ", ".join(f"{k} {v}" for k, v in shapes.items()))
n_params = {s: sum(p.numel() for p in UNet(skips=s).parameters()) for s in [True, False]}
print(f"parameters: U-Net {n_params[True]:,}; without skips {n_params[False]:,}")

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
prep = lambda X: ((X.float() / 255) - MEAN) / STD  # noqa: E731


@torch.no_grad()
def predict_masks(model: nn.Module, X: torch.Tensor) -> torch.Tensor:
    model.eval()
    return torch.cat([model(prep(X[i : i + 128]).to(DEVICE)).cpu() > 0 for i in range(0, len(X), 128)])  # logit > 0 <=> p > 0.5


def train_unet(skips: bool) -> tuple[nn.Module, list[float]]:
    torch.manual_seed(SEED)
    model = UNet(skips=skips).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    gen = torch.Generator().manual_seed(SEED)
    losses = []
    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(n_tr, generator=gen)
        total = 0.0
        for s in range(0, n_tr, BATCH_SIZE):
            b = order[s : s + BATCH_SIZE]
            X, M = prep(X_tr[b]), M_tr[b].float()
            flip = torch.rand(len(b), generator=gen) < 0.5  # flip image AND mask together
            X[flip], M[flip] = X[flip].flip(-1), M[flip].flip(-1)
            loss = F.binary_cross_entropy_with_logits(model(X.to(DEVICE)), M.to(DEVICE))  # per-pixel BCE
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        losses.append(total / n_tr)
    return model, losses


results = {}
for skips, label in [(True, "U-Net (skips)"), (False, "no skips")]:
    t = time.perf_counter()
    model, losses = train_unet(skips)
    pred = predict_masks(model, X_va)
    m = seg_metrics(pred.numpy(), M_va.numpy())
    results[label] = (model, pred, m)
    print(f"{label:14s} train loss by epoch {' '.join(f'{v:.3f}' for v in losses)}  | val pixel acc {m['pixel_acc']:.4f}, "
          f"IoU {m['iou']:.4f}, Dice {m['dice']:.4f}")
    print(f"~ {label}: {time.perf_counter() - t:.0f} s")


# Detail near the boundary: IoU restricted to pixels within 2 pixels of the true mask's edge.
def boundary_band(M: torch.Tensor, width: int = 2) -> torch.Tensor:
    """Pixels within `width` of a foreground/background edge. bool (n, 1, S, S) -> same."""
    m = M.float()
    k = 2 * width + 1
    dil = F.max_pool2d(m, k, 1, width) > 0  # grow the mask
    ero = -F.max_pool2d(-m, k, 1, width) > 0  # shrink it
    return dil & ~ero


band = boundary_band(M_va)
for label, (_, pred, _) in results.items():
    correct = (pred == M_va)[band].float().mean()
    print(f"{label:14s} pixel accuracy inside the 2-pixel boundary band ({band.float().mean():.1%} of pixels): {correct:.4f}")


# %%
# Instance segmentation: a COCO-pretrained Mask R-CNN, inference only, on Penn-Fudan street photos. It returns one
# mask per detected object, so two people side by side stay two objects; a semantic mask would merge them.
section("instance segmentation: pretrained Mask R-CNN, inference only")
PF = DATA / "penn_fudan" / "PennFudanPed"
if not (PF / "PNGImages").exists():
    zpath = DATA / "penn_fudan" / "PennFudanPed.zip"
    zpath.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve("https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip", zpath)  # VERIFY (as of 2026-12)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(zpath.parent)
mrcnn_w = detection.MaskRCNN_ResNet50_FPN_Weights.DEFAULT  # VERIFY (as of 2026-12)
mrcnn = detection.maskrcnn_resnet50_fpn(weights=mrcnn_w).eval().to(DEVICE)
categories = mrcnn_w.meta["categories"]
ped_files = ["FudanPed00014.png", "PennPed00016.png", "PennPed00072.png"]
inst_results = []
for f in ped_files:
    img = v2.functional.to_dtype(v2.functional.pil_to_tensor(Image.open(PF / "PNGImages" / f).convert("RGB")),
                                 torch.float32, scale=True)
    true_ids = torch.from_numpy(np.array(Image.open(PF / "PedMasks" / f.replace(".png", "_mask.png"))))
    with torch.no_grad():
        o = mrcnn([img.to(DEVICE)])[0]
    keep = (o["scores"] > 0.7) & (o["labels"] == categories.index("person"))
    inst = (o["masks"][keep, 0] > 0.5).cpu()  # (n, H, W): soft masks thresholded at 0.5
    semantic = inst.any(0)
    sm = seg_metrics(semantic.numpy(), (true_ids > 0).numpy())
    inst_results.append((img, inst))
    print(f"{f}: {int(keep.sum())} people found (ground truth {len(true_ids.unique()) - 1}), mask tensor "
          f"{tuple(o['masks'].shape)}; union of the masks vs the true pedestrian pixels: IoU {sm['iou']:.4f}")


# %%
# Key plot: validation images, true masks, U-Net and no-skip predictions; and one Mask R-CNN instance result.
section("key plot")
show = [0, 3, 7, 12]
fig, axes = plt.subplots(len(show), 5, figsize=(10.5, 2.2 * len(show)), dpi=64,
                         gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.6]})
gs = axes[0, 4].get_gridspec()
for ax in axes[:, 4]:
    ax.remove()
big = fig.add_subplot(gs[:, 4])
for r, i in enumerate(show):
    panels = [(X_va[i].permute(1, 2, 0).numpy(), "image"), (M_va[i, 0].numpy(), "true mask"),
              (results["U-Net (skips)"][1][i, 0].numpy(), "U-Net"), (results["no skips"][1][i, 0].numpy(), "no skips")]
    for c, (im, title) in enumerate(panels):
        axes[r, c].imshow(im, cmap=None if c == 0 else "gray", vmin=0, vmax=1 if c else None)
        axes[r, c].set_xticks([])
        axes[r, c].set_yticks([])
        if r == 0:
            axes[r, c].set_title(title)
img, inst = inst_results[0]
overlay = img.permute(1, 2, 0).numpy().copy()
colors = plt.get_cmap("tab10").colors
for j, msk in enumerate(inst):
    overlay[msk.numpy()] = 0.45 * overlay[msk.numpy()] + 0.55 * np.array(colors[j % 10])
big.imshow(overlay)
big.set(title=f"Mask R-CNN (COCO, inference only):\none mask per person ({len(inst)} found)", xticks=[], yticks=[])
iou_s, iou_n = results["U-Net (skips)"][2]["iou"], results["no skips"][2]["iou"]
fig.suptitle(f"Without skips the masks are smooth blobs (no ears, no gaps); with skips the edges follow the animal.\n"
             f"Val IoU {iou_s:.3f} with skips, {iou_n:.3f} without ({SIZE}x{SIZE}, {EPOCHS} epochs)", fontsize=10)
fig.tight_layout()
key_path = IMG / "d2_4_unet_skips_maskrcnn.png"
fig.savefig(key_path, dpi=64, bbox_inches="tight")  # small dpi keeps the PNG near 150 KB
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Replace BCE by BCE + soft Dice loss (1 - 2 sum(p y) / (sum(p) + sum(y))) and compare IoU.
# - Treat the trimap border (value 3) as background instead of foreground. What happens to IoU, and why?
# - Use bilinear upsampling (nn.Upsample) + a 3x3 conv instead of ConvTranspose2d.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
