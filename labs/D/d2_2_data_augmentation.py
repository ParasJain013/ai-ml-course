# %% [markdown]
# # D2.2 Data augmentation: geometric and colour transforms, Mixup and CutMix — lab
# Lesson: lessons/D/d2_2_data_augmentation.md
# Run: uv run python labs/D/d2_2_data_augmentation.py   (CPU, defaults: ~4 min; needs the Oxford-IIIT Pet
#      images in data/oxford_pets/ (downloaded if missing, ~800 MB) and the ImageNet resnet18 weights,
#      ~45 MB, cached in data/torch_hub/)
# GPU: helpful (GPU_SCALE: all 37 breeds at 224 x 224, 15 epochs, 3 seeds per setting)

# %%
from __future__ import annotations

import math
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
OUT = ROOT / "outputs" / "d2_2"  # scratch figures, gitignored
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
BREEDS = None if GPU_SCALE else ["Birman", "Ragdoll", "Siamese", "basset_hound", "beagle"]  # D2.1's subset
STORE = 256 if GPU_SCALE else 144  # stored square size; crops are taken from this
CROP = 224 if GPU_SCALE else 128  # the network sees CROP x CROP
EPOCHS = 15 if GPU_SCALE else 5
SEEDS = [0, 1, 2] if GPU_SCALE else [0]  # one seed on the CPU: say so when you report it
BATCH_SIZE = 32
MIX_ALPHA = 0.4  # Beta(alpha, alpha) for Mixup's lambda; small alpha -> lambda near 0 or 1 (mild mixing)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet statistics (D2.1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
WEIGHTS = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
print(f"~ torch {torch.__version__}, torchvision {torchvision.__version__}, device {DEVICE}")

# %%
# Data: D2.1's five breeds and split (same lists, same seed), stored as uint8 at STORE x STORE.
section("data: the D2.1 pet subset")
PET = DATA / "oxford_pets" / "oxford-iiit-pet"
if not (PET / "annotations" / "list.txt").exists():
    torchvision.datasets.OxfordIIITPet(DATA / "oxford_pets", download=True)  # ~800 MB, once
names_l, breeds_l = [], []
for list_file in ["trainval.txt", "test.txt"]:
    for line in (PET / "annotations" / list_file).read_text().splitlines():
        if line and not line.startswith("#"):
            name = line.split()[0]
            breed = name.rsplit("_", 1)[0]
            if BREEDS is None or breed in BREEDS:
                names_l.append(name)
                breeds_l.append(breed)
CLASSES = sorted(set(breeds_l), key=lambda b: (b[0].islower(), b))
K = len(CLASSES)
y_all = np.array([CLASSES.index(b) for b in breeds_l])
idx = np.arange(len(y_all))
tr, rest = train_test_split(idx, test_size=0.40, stratify=y_all, random_state=SEED)
va, te = train_test_split(rest, test_size=0.50, stratify=y_all[rest], random_state=SEED)  # te unused here


def load_square(path: Path, size: int) -> torch.Tensor:
    """Resize the shorter side to `size`, centre-crop to size x size. -> uint8 (3, size, size)."""
    img = v2.functional.pil_to_tensor(Image.open(path).convert("RGB"))
    return v2.functional.center_crop(v2.functional.resize(img, size, antialias=True), [size, size])


cache = DATA / "oxford_pets" / f"d2_1_{K}cls_{STORE}.pt"  # the same cache file as D2.1
if cache.exists():
    X_all = torch.load(cache)
else:
    X_all = torch.stack([load_square(PET / "images" / f"{n}.jpg", STORE) for n in names_l])
    torch.save(X_all, cache)  # under data/, gitignored
print(f"images {tuple(X_all.shape)} uint8; train {len(tr)}, val {len(va)} (the test split is not touched here)")


# %%
# Worked example by hand: the numbers in the lesson.
section("worked example by hand")
A, s, r = STORE * STORE, 0.5, 4 / 3
print(f"random resized crop of a {STORE}x{STORE} image, scale 0.5, ratio 4/3: "
      f"w = round(sqrt({A} x 0.5 x 4/3)) = {round(math.sqrt(A * s * r))}, h = round(sqrt({A} x 0.5 / (4/3))) = "
      f"{round(math.sqrt(A * s / r))}")
x4 = torch.tensor([0.2, 0.4, 0.6, 0.8]).view(1, 1, 1, 4)
print(f"brightness x1.2 on [0.2, 0.4, 0.6, 0.8]: {[round(v, 4) for v in (x4 * 1.2).clamp(0, 1).flatten().tolist()]}")
print(f"contrast  x0.5 on [0.2, 0.4, 0.6, 0.8] (image mean 0.5): "
      f"{[round(v, 4) for v in (0.5 + 0.5 * (x4 - 0.5)).clamp(0, 1).flatten().tolist()]}")
img_a = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
img_b = torch.tensor([[0.0, 0.5], [1.0, 0.5]])
lam = 0.7
print(f"mixup, lambda 0.7: 0.7 A + 0.3 B = {[[round(float(v), 4) for v in row] for row in (lam * img_a + (1 - lam) * img_b)]}")
y_mix = lam * F.one_hot(torch.tensor(0), 3).float() + (1 - lam) * F.one_hot(torch.tensor(2), 3).float()
z = torch.tensor([2.0, 0.0, 1.0])
p = F.softmax(z, 0)
soft_ce = -(y_mix * torch.log(p)).sum()
print(f"mixed label {[round(float(v), 4) for v in y_mix]}; logits [2, 0, 1] -> p = {[round(v, 4) for v in p.tolist()]}")
print(f"soft-target CE = {soft_ce:.4f}; 0.7 CE(class 0) + 0.3 CE(class 2) = "
      f"{0.7 * -torch.log(p[0]) + 0.3 * -torch.log(p[2]):.4f}")
for (cx, cy) in [(2, 1), (0, 0)]:
    rr = 0.5 * math.sqrt(1 - 0.75)
    hw, hh = int(rr * 4), int(rr * 4)
    x1, y1, x2, y2 = max(cx - hw, 0), max(cy - hh, 0), min(cx + hw, 4), min(cy + hh, 4)
    print(f"cutmix on 4x4, lambda 0.75, centre (x={cx}, y={cy}): box x {x1}-{x2}, y {y1}-{y2}, "
          f"area {(x2 - x1) * (y2 - y1)}, adjusted lambda {1 - (x2 - x1) * (y2 - y1) / 16:.4f}")


# %%
# From scratch, part 1: the "basic" transforms on uint8 batches. Each image gets its own random draw.
section("basic transforms from scratch")


def random_resized_crop(X: torch.Tensor, out: int, gen: torch.Generator, scale: tuple[float, float] = (0.35, 1.0),
                        ratio: tuple[float, float] = (3 / 4, 4 / 3)) -> torch.Tensor:
    """Crop a random area fraction and aspect ratio from each image, resize to out x out. (B, 3, S, S) -> (B, 3, out, out)."""
    B, _, H, W = X.shape
    res = torch.empty(B, 3, out, out)
    for i in range(B):
        for _ in range(10):  # retry until the box fits, as torchvision does
            area = H * W * float(torch.empty(1).uniform_(*scale, generator=gen))
            log_r = torch.empty(1).uniform_(math.log(ratio[0]), math.log(ratio[1]), generator=gen)
            aspect = float(torch.exp(log_r))  # sample the ratio on a log scale: 3/4 and 4/3 equally likely
            w, h = round(math.sqrt(area * aspect)), round(math.sqrt(area / aspect))
            if 0 < w <= W and 0 < h <= H:
                break
        else:
            w, h = W, H  # fall back to the whole image
        top = int(torch.randint(0, H - h + 1, (1,), generator=gen))
        left = int(torch.randint(0, W - w + 1, (1,), generator=gen))
        patch = X[i : i + 1, :, top : top + h, left : left + w].float()
        res[i] = F.interpolate(patch, size=(out, out), mode="bilinear", align_corners=False, antialias=True)[0]
    return res / 255  # float in [0, 1]


def hflip(X: torch.Tensor, gen: torch.Generator, p: float = 0.5) -> torch.Tensor:
    """Mirror each image left-right with probability p. (B, C, H, W) -> same."""
    flip = torch.rand(X.shape[0], generator=gen) < p
    X = X.clone()
    X[flip] = X[flip].flip(-1)
    return X


def color_jitter(X: torch.Tensor, gen: torch.Generator, brightness: float = 0.3, contrast: float = 0.3) -> torch.Tensor:
    """Scale brightness, then contrast around each image's grey mean, by factors in [1 - a, 1 + a]. [0, 1] in and out."""
    B = X.shape[0]
    b = 1 + (torch.rand(B, 1, 1, 1, generator=gen) * 2 - 1) * brightness
    c = 1 + (torch.rand(B, 1, 1, 1, generator=gen) * 2 - 1) * contrast
    X = (X * b).clamp(0, 1)
    grey = (0.299 * X[:, 0] + 0.587 * X[:, 1] + 0.114 * X[:, 2]).mean(dim=(1, 2)).view(B, 1, 1, 1)  # luminance mean
    return (grey + c * (X - grey)).clamp(0, 1)


def basic_augment(X: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """uint8 (B, 3, STORE, STORE) -> float [0, 1] (B, 3, CROP, CROP): crop, flip, jitter."""
    return color_jitter(hflip(random_resized_crop(X, CROP, gen), gen), gen)


def center(X: torch.Tensor) -> torch.Tensor:
    """The deterministic evaluation transform: centre crop, [0, 1]. uint8 (B, 3, S, S) -> (B, 3, CROP, CROP)."""
    o = (STORE - CROP) // 2
    return X[:, :, o : o + CROP, o : o + CROP].float() / 255


g = torch.Generator().manual_seed(SEED)
Xb = basic_augment(X_all[tr[:8]], g)
print(f"basic_augment: {tuple(X_all[tr[:8]].shape)} uint8 -> {tuple(Xb.shape)} float, range [{Xb.min():.3f}, {Xb.max():.3f}]")
Xb2 = basic_augment(X_all[tr[:8]], g)
print(f"same 8 images, second draw: mean |difference| {(Xb - Xb2).abs().mean():.4f} (a new random view every epoch)")
# Check hflip and the jitter's maths against torchvision's functional ops on one image.
one = center(X_all[tr[:1]])
np.testing.assert_allclose(one.flip(-1).numpy(), v2.functional.horizontal_flip(one).numpy())
bright = (one * 1.2).clamp(0, 1)
np.testing.assert_allclose(bright.numpy(), v2.functional.adjust_brightness(one, 1.2).numpy(), atol=1e-6)
grey = (0.299 * bright[:, 0] + 0.587 * bright[:, 1] + 0.114 * bright[:, 2]).mean()
np.testing.assert_allclose((grey + 0.7 * (bright - grey)).clamp(0, 1).numpy(),
                           v2.functional.adjust_contrast(bright, 0.7).numpy(), atol=1e-3)  # torchvision rounds grey
print("flip, brightness and contrast match torchvision.transforms.v2.functional: OK")


# %%
# From scratch, part 2: Mixup and CutMix on a batch, with the mixed (soft) labels, and the soft-target loss.
# The sampler draws from the global torch RNG in the same order as torchvision (lambda, then the box centre),
# and pairs each image with the previous one in the batch (roll by 1), so with the same seed both must agree.
section("Mixup and CutMix from scratch, checked against torchvision.transforms.v2")


def mixup(X: torch.Tensor, y: torch.Tensor, lam: float, perm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Blend each image and one-hot label with its partner X[perm]. X (B, C, H, W), y (B,) -> X, Y (B, K)."""
    Y = F.one_hot(y, K).float()
    return lam * X + (1 - lam) * X[perm], lam * Y + (1 - lam) * Y[perm]


def cutmix_box(lam: float, H: int, W: int, cx: int, cy: int) -> tuple[int, int, int, int]:
    """A box of area ~(1 - lam) H W centred at (cx, cy), clipped to the image. -> (x1, y1, x2, y2)."""
    r = 0.5 * math.sqrt(1 - lam)  # half-side as a fraction of the image side
    hw, hh = int(r * W), int(r * H)
    return max(cx - hw, 0), max(cy - hh, 0), min(cx + hw, W), min(cy + hh, H)


def cutmix(X: torch.Tensor, y: torch.Tensor, box: tuple[int, int, int, int], perm: torch.Tensor
           ) -> tuple[torch.Tensor, torch.Tensor]:
    """Paste the box from X[perm] into X; the label weight is the area actually kept. -> X, Y (B, K)."""
    x1, y1, x2, y2 = box
    Xm = X.clone()
    Xm[:, :, y1:y2, x1:x2] = X[perm][:, :, y1:y2, x1:x2]
    lam_adj = 1 - (x2 - x1) * (y2 - y1) / (X.shape[2] * X.shape[3])  # clipping can shrink the box
    Y = F.one_hot(y, K).float()
    return Xm, lam_adj * Y + (1 - lam_adj) * Y[perm]


def soft_cross_entropy(logits: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Mean of -sum_k Y_k log p_k. logits (B, K), Y (B, K) soft labels -> scalar."""
    return -(Y * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def sample_like_torchvision(kind: str, H: int, W: int) -> tuple[float, tuple[int, int, int, int] | None]:
    """lambda ~ Beta(alpha, alpha), then (for CutMix) the box centre, from the global torch RNG."""
    lam = float(torch.distributions.Beta(torch.tensor([MIX_ALPHA]), torch.tensor([MIX_ALPHA])).sample(()))
    if kind == "mixup":
        return lam, None
    cx, cy = int(torch.randint(W, size=(1,))), int(torch.randint(H, size=(1,)))
    return lam, cutmix_box(lam, H, W, cx, cy)


Xc, yc = center(X_all[tr[:16]]), torch.tensor(y_all[tr[:16]])
roll = torch.roll(torch.arange(16), 1)  # partner of image i is image i - 1
for trial in range(3):
    torch.manual_seed(100 + trial)
    X_tv, Y_tv = v2.MixUp(alpha=MIX_ALPHA, num_classes=K)(Xc, yc)
    torch.manual_seed(100 + trial)
    lam_m, _ = sample_like_torchvision("mixup", CROP, CROP)
    X_me, Y_me = mixup(Xc, yc, lam_m, roll)
    np.testing.assert_allclose(X_me.numpy(), X_tv.numpy(), atol=1e-6)
    np.testing.assert_allclose(Y_me.numpy(), Y_tv.numpy(), atol=1e-6)
    torch.manual_seed(200 + trial)
    X_tv, Y_tv = v2.CutMix(alpha=MIX_ALPHA, num_classes=K)(Xc, yc)
    torch.manual_seed(200 + trial)
    lam_c, box = sample_like_torchvision("cutmix", CROP, CROP)
    X_me, Y_me = cutmix(Xc, yc, box, roll)
    np.testing.assert_allclose(X_me.numpy(), X_tv.numpy(), atol=0)
    np.testing.assert_allclose(Y_me.numpy(), Y_tv.numpy(), atol=1e-6)
    x1, y1, x2, y2 = box
    print(f"trial {trial}: mixup lambda {lam_m:.4f} | cutmix lambda {lam_c:.4f}, box x {x1}-{x2} y {y1}-{y2}, "
          f"label weight kept {1 - (x2 - x1) * (y2 - y1) / CROP**2:.4f}")
print("Mixup and CutMix (images and soft labels) match torchvision.transforms.v2: OK")
logits = torch.randn(16, K)
np.testing.assert_allclose(soft_cross_entropy(logits, Y_me).item(), F.cross_entropy(logits, Y_me).item(), rtol=1e-6)
print("soft-target cross-entropy matches F.cross_entropy with probability targets: OK")
lam_draws = torch.distributions.Beta(MIX_ALPHA, MIX_ALPHA).sample((10_000,))
print(f"Beta({MIX_ALPHA}, {MIX_ALPHA}) lambdas: {(lam_draws < 0.1).float().mean():.1%} below 0.1, "
      f"{(lam_draws > 0.9).float().mean():.1%} above 0.9, {((lam_draws > 0.3) & (lam_draws < 0.7)).float().mean():.1%} in 0.3-0.7")


# %%
# With PyTorch: the ablation. Same pretrained resnet18, same split, batches and epochs; only the training
# augmentation changes. Validation always uses the deterministic centre crop. To fit the CPU budget, conv1 to
# layer3 stay frozen (and in eval mode) and layer4 + a new head train (D2.1's strategy (c), first stage).
section("ablation: none, basic, basic + Mixup, basic + CutMix")


@torch.no_grad()
def val_accuracy(model: nn.Module) -> float:
    model.eval()
    pred = torch.cat([model(((center(X_all[va[i : i + 128]]) - MEAN) / STD).to(DEVICE)).argmax(1).cpu()
                      for i in range(0, len(va), 128)])
    return float((pred.numpy() == y_all[va]).mean())


def run(setting: str, seed: int) -> tuple[list[float], list[float]]:
    """Fine-tune layer4 + head with one augmentation setting. -> train loss and val accuracy per epoch."""
    torch.manual_seed(seed)
    model = torchvision.models.resnet18(weights=WEIGHTS)
    model.fc = nn.Linear(512, K)
    model.to(DEVICE)
    for n, p in model.named_parameters():
        p.requires_grad_(n.split(".")[0] in ("layer4", "fc"))
    frozen = [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3]
    opt = torch.optim.AdamW([{"params": model.layer4.parameters(), "lr": 1e-4},
                             {"params": model.fc.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * math.ceil(len(tr) / BATCH_SIZE))
    gen = torch.Generator().manual_seed(seed)  # batches and augmentation draws
    losses, accs = [], []
    for _ in range(EPOCHS):
        model.train()
        for m in frozen:
            m.eval()  # D2.1's BatchNorm trap
        order = torch.tensor(tr)[torch.randperm(len(tr), generator=gen)]
        total = 0.0
        for s in range(0, len(order), BATCH_SIZE):
            b = order[s : s + BATCH_SIZE]
            X = basic_augment(X_all[b], gen) if setting != "none" else center(X_all[b])
            y = torch.tensor(y_all[b.numpy()])
            perm = torch.randperm(len(b), generator=gen)
            lam = float(torch.distributions.Beta(MIX_ALPHA, MIX_ALPHA).sample()) if "+" in setting else 1.0
            if setting == "basic + Mixup":
                X, Y = mixup(X, y, lam, perm)
            elif setting == "basic + CutMix":
                cx, cy = (int(v) for v in torch.randint(CROP, (2,), generator=gen))
                X, Y = cutmix(X, y, cutmix_box(lam, CROP, CROP, cx, cy), perm)
            else:
                Y = F.one_hot(y, K).float()
            X = ((X - MEAN) / STD).to(DEVICE)  # normalize AFTER mixing: both images use the same statistics
            loss = soft_cross_entropy(model(X), Y.to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        losses.append(total / len(tr))
        accs.append(val_accuracy(model))
    return losses, accs


SETTINGS = ["none", "basic", "basic + Mixup", "basic + CutMix"]
ablation: dict[str, list[list[float]]] = {s: [] for s in SETTINGS}
for setting in SETTINGS:
    t = time.perf_counter()
    for seed in SEEDS:
        losses, accs = run(setting, seed)
        ablation[setting].append(accs)
        print(f"{setting:15s} seed {seed}  train loss {' '.join(f'{v:.3f}' for v in losses)}")
        print(f"{'':15s}         val acc    {' '.join(f'{a:.3f}' for a in accs)}")
    print(f"~ {setting}: {time.perf_counter() - t:.0f} s")
print(f"one validation image = {100 / len(va):.1f} points; standard error near 0.8 = "
      f"{100 * math.sqrt(0.8 * 0.2 / len(va)):.1f} points; seeds per setting: {len(SEEDS)}")
for setting in SETTINGS:
    final = np.array([a[-1] for a in ablation[setting]])
    spread = f" +- {final.std(ddof=1):.3f}" if len(final) > 1 else " (1 seed, no spread)"
    print(f"final val acc  {setting:15s} {final.mean():.3f}{spread}")


# %%
# Key plot: (left) augmented training images with their (soft) labels; (right) the ablation curves.
section("key plot")
fig = plt.figure(figsize=(12, 5.2), dpi=72)
gs = fig.add_gridspec(3, 6, width_ratios=[1, 1, 1, 1, 0.3, 3.4], wspace=0.08, hspace=0.55)
gen = torch.Generator().manual_seed(SEED)
pick = tr[:4]
Xb = basic_augment(X_all[pick], gen)
yb = torch.tensor(y_all[pick])
perm = torch.tensor([1, 2, 3, 0])
Xm, Ym = mixup(Xb, yb, 0.6, perm)
Xcm, Ycm = cutmix(Xb, yb, cutmix_box(0.6, CROP, CROP, 70, 60), perm)
short = {c: c.replace("_", " ")[:9] for c in CLASSES}


def label_text(Y: torch.Tensor) -> str:
    """Soft label -> two lines, 'Birman 0.60' and 'beagle 0.40'."""
    top = torch.argsort(Y, descending=True)[:2]
    return "\n".join(f"{short[CLASSES[k]]} {Y[k]:.2f}" for k in top if Y[k] > 0)


for row, (X, Ys, name) in enumerate([(Xb, F.one_hot(yb, K).float(), "basic"), (Xm, Ym, "Mixup, lam 0.6"),
                                     (Xcm, Ycm, "CutMix, ~40% pasted")]):
    for col in range(4):
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(X[col].permute(1, 2, 0).numpy())
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label_text(Ys[col]), fontsize=7, linespacing=1.0)
        if col == 0:
            ax.set_ylabel(name, fontsize=9)
ax = fig.add_subplot(gs[:, 5])
for setting, marker in zip(SETTINGS, ["o-", "s--", "^:", "d-."]):
    mean_curve = np.mean(ablation[setting], axis=0)
    ax.plot(range(1, EPOCHS + 1), mean_curve, marker, label=setting)
ax.set(title=f"Augmentation ablation ({len(tr)} images, {EPOCHS} epochs, {len(SEEDS)} seed):\n"
             "differences are within the noise of 200 validation images",
       xlabel="epoch", ylabel="validation accuracy (fraction)", ylim=(0.6, 0.95), xticks=range(1, EPOCHS + 1))
ax.legend(loc="lower right")
key_path = IMG / "d2_2_augmentations_ablation.png"
fig.savefig(key_path, dpi=72, bbox_inches="tight")  # dpi 72 keeps the photo grid under ~150 KB
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Set MIX_ALPHA = 1.0 (lambda uniform on [0, 1]) and rerun the Mixup setting.
# - Add a vertical flip to basic_augment. Is "upside-down beagle" a valid training image? For satellite images?
# - Run the ablation for 15 epochs (or on a GPU with GPU_SCALE). Does the ranking change once the model
#   starts overfitting without augmentation?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
