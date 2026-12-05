# %% [markdown]
# # D2.5 Error analysis for vision: Grad-CAM, per-group errors and dataset bias — lab
# Lesson: lessons/D/d2_5_vision_error_analysis.md
# Run: uv run python labs/D/d2_5_vision_error_analysis.py   (CPU, defaults: ~3 min; needs the Oxford-IIIT Pet
#      images and trimaps in data/oxford_pets/ (downloaded if missing, ~800 MB) and the ImageNet resnet18
#      weights, ~45 MB, cached in data/torch_hub/)
# GPU: helpful (GPU_SCALE: all 37 breeds at 224 x 224, 10 epochs, for the D2.1 model)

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
from sklearn.model_selection import train_test_split
from torch import nn
from torchvision.transforms import v2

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
OUT = ROOT / "outputs" / "d2_5"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "D" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)
torch.hub.set_dir(str(DATA / "torch_hub"))  # pretrained weights cached in data/, never in git


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min. The settings are D2.1's, so part 1 retrains exactly the D2.1 fine-tuned model.
GPU_SCALE = False
BREEDS = None if GPU_SCALE else ["Birman", "Ragdoll", "Siamese", "basset_hound", "beagle"]  # None = all 37
STORE = 256 if GPU_SCALE else 144
CROP = 224 if GPU_SCALE else 128
EPOCHS = 10 if GPU_SCALE else 3
BATCH_SIZE = 32
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet statistics
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
WEIGHTS = torchvision.models.ResNet18_Weights.IMAGENET1K_V1  # VERIFY (as of 2026-12)
print(f"~ torch {torch.__version__}, torchvision {torchvision.__version__}, device {DEVICE}")


# %%
# Worked example by hand: Grad-CAM on 2 channels of a 2x2 feature map, then a per-group error table.
section("worked example by hand")
A = torch.tensor([[[1.0, 0.0], [0.0, 2.0]], [[0.0, 3.0], [1.0, 0.0]]])  # (K=2, 2, 2) activations
G = torch.tensor([[[0.2, 0.4], [0.2, 0.0]], [[-0.1, -0.1], [-0.3, -0.1]]])  # dy_c/dA, same shape
alpha = G.mean((1, 2))  # one weight per channel: the average gradient
cam_raw = (alpha[:, None, None] * A).sum(0)
cam = F.relu(cam_raw)
print(f"alpha = mean gradient per channel = {[round(v, 4) for v in alpha.tolist()]}")
print(f"sum_k alpha_k A_k = {[[round(v, 4) for v in r] for r in cam_raw.tolist()]} -> ReLU -> "
      f"{[[round(v, 4) for v in r] for r in cam.tolist()]} -> / max -> {[[round(v, 4) for v in r] for r in (cam / cam.max()).tolist()]}")
# A per-group table: 100 test images of class "Birman", 80 on green, 20 on other colours.
errs = {"green": (2, 80), "other": (9, 20)}
overall = sum(e for e, _ in errs.values()) / sum(n for _, n in errs.values())
print(f"per-group: green {errs['green'][0]}/{errs['green'][1]} = {errs['green'][0] / errs['green'][1]:.3f}, "
      f"other {errs['other'][0]}/{errs['other'][1]} = {errs['other'][0] / errs['other'][1]:.3f}; overall {overall:.3f}")

# %%
# Data: the D2.1 subset and split (same seed), plus the trimaps, used to know which pixels are the pet.
section("data: the D2.1 subset, with masks")
PET = DATA / "oxford_pets" / "oxford-iiit-pet"
if not (PET / "annotations" / "trimaps").exists():
    torchvision.datasets.OxfordIIITPet(DATA / "oxford_pets", target_types="segmentation", download=True)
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
names = np.array(names_l)
y_all = np.array([CLASSES.index(b) for b in breeds_l])
idx = np.arange(len(names))
tr, rest = train_test_split(idx, test_size=0.40, stratify=y_all, random_state=SEED)
va, te = train_test_split(rest, test_size=0.50, stratify=y_all[rest], random_state=SEED)


def load_square(path: Path, size: int, nearest: bool = False) -> torch.Tensor:
    """Resize the shorter side to `size`, centre-crop to size x size (NEAREST for masks). -> uint8 (C, size, size)."""
    img = Image.open(path)
    img = v2.functional.pil_to_tensor(img if nearest else img.convert("RGB"))
    mode = v2.InterpolationMode.NEAREST if nearest else v2.InterpolationMode.BILINEAR
    return v2.functional.center_crop(v2.functional.resize(img, size, interpolation=mode, antialias=not nearest), [size, size])


cache = DATA / "oxford_pets" / f"d2_1_{len(CLASSES)}cls_{STORE}.pt"  # shared with the D2.1 lab
if cache.exists():
    X_all = torch.load(cache)
else:
    X_all = torch.stack([load_square(PET / "images" / f"{n}.jpg", STORE) for n in names])
    torch.save(X_all, cache)
mcache = DATA / "oxford_pets" / f"d2_5_{len(CLASSES)}cls_{STORE}_masks.pt"
if mcache.exists():
    PETMASK = torch.load(mcache)
else:  # trimap: 1 pet, 2 background, 3 border; "pet" here = not background
    PETMASK = torch.stack([load_square(PET / "annotations" / "trimaps" / f"{n}.png", STORE, nearest=True)[0] != 2
                           for n in names])
    torch.save(PETMASK, mcache)
print(f"{len(names)} images, classes {CLASSES}; split train {len(tr)}, val {len(va)}, test {len(te)}")
print(f"images {tuple(X_all.shape)} uint8, pet masks {tuple(PETMASK.shape)} bool; pet = {PETMASK.float().mean():.3f} of pixels")

O = (STORE - CROP) // 2


def to_input(X: torch.Tensor) -> torch.Tensor:
    """uint8 (B, 3, STORE, STORE) -> normalized float (B, 3, CROP, CROP), centre crop."""
    return ((X[:, :, O : O + CROP, O : O + CROP].float() / 255) - MEAN) / STD


def crop_mask(M: torch.Tensor) -> torch.Tensor:
    return M[..., O : O + CROP, O : O + CROP]


# %%
# Part 1: retrain the D2.1 model with D2.1's recipe (c): AdamW, backbone lr 1e-4, head 1e-3, cosine schedule,
# layer4 + head in epoch 1, everything after. Same seed and batch order, so it is the same model.
section("part 1: the D2.1 fine-tuned model, retrained")


def set_trainable(model: nn.Module, stages: list[str] | None) -> None:
    for name, p in model.named_parameters():
        p.requires_grad_(stages is None or name.split(".")[0] in stages)


def fine_tune(X: torch.Tensor, y: IntArray, ids: IntArray, n_classes: int, stages_first: list[str],
              stages_later: list[str] | None, epochs: int) -> nn.Module:
    """D2.1 recipe (c) on images X[ids] with labels y[ids]."""
    torch.manual_seed(SEED)
    model = torchvision.models.resnet18(weights=WEIGHTS)
    model.fc = nn.Linear(512, n_classes)
    model = model.to(DEVICE)
    head = list(model.fc.parameters())
    body = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    opt = torch.optim.AdamW([{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * int(np.ceil(len(ids) / BATCH_SIZE)))
    g = torch.Generator().manual_seed(SEED)
    for epoch in range(epochs):
        set_trainable(model, stages_first if epoch == 0 else stages_later)
        model.train()
        order = torch.tensor(ids)[torch.randperm(len(ids), generator=g)]
        for s in range(0, len(order), BATCH_SIZE):
            b = order[s : s + BATCH_SIZE]
            loss = F.cross_entropy(model(to_input(X[b]).to(DEVICE)), torch.tensor(y[b.numpy()]).to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    set_trainable(model, None)
    return model.eval()


@torch.no_grad()
def predict_proba(model: nn.Module, X: torch.Tensor) -> torch.Tensor:
    model.eval()
    return torch.cat([F.softmax(model(to_input(X[i : i + 128]).to(DEVICE)), 1).cpu() for i in range(0, len(X), 128)])


t = time.perf_counter()
model = fine_tune(X_all, y_all, tr, len(CLASSES), ["layer4", "fc"], None, EPOCHS)
P_va = predict_proba(model, X_all[va])
pred_va = P_va.argmax(1).numpy()
print(f"val accuracy {np.mean(pred_va == y_all[va]):.4f} (the D2.1 lab's (c) model: 0.7950)")
print(f"~ part 1 training: {time.perf_counter() - t:.0f} s")


# %%
# From scratch: Grad-CAM with hooks. A forward hook on layer4 saves its output A (B, 512, h, w); a backward hook
# saves dy_c/dA. alpha_k = mean over positions of the gradient; map = ReLU(sum_k alpha_k A_k), upsampled.
section("Grad-CAM from scratch, with hooks")


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model
        self.acts: torch.Tensor | None = None
        self.grads: torch.Tensor | None = None
        self.handles = [layer.register_forward_hook(self._save_acts), layer.register_full_backward_hook(self._save_grads)]

    def _save_acts(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        self.acts = output.detach()

    def _save_grads(self, module: nn.Module, grad_in: tuple, grad_out: tuple) -> None:
        self.grads = grad_out[0].detach()  # gradient of the score with respect to the layer's output

    def __call__(self, x: torch.Tensor, cls: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """x: normalized (B, 3, H, W). cls: (B,) target classes (default: the predicted class).
        Returns maps (B, H, W) in [0, 1] and the logits (B, K)."""
        self.model.eval()  # BatchNorm and dropout in inference mode
        x = x.clone().requires_grad_(True)  # so the backward pass reaches layer4 even if its weights are frozen
        logits = self.model(x)
        cls = logits.argmax(1) if cls is None else cls
        self.model.zero_grad()
        logits.gather(1, cls[:, None]).sum().backward()  # y_c of each image; images do not interact in eval mode
        alpha = self.grads.mean((2, 3), keepdim=True)  # (B, K, 1, 1)
        cam = F.relu((alpha * self.acts).sum(1, keepdim=True))  # (B, 1, h, w)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / cam.flatten(1).max(1).values.clamp(min=1e-8)[:, None, None]
        return cam.detach(), logits.detach()

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


gc = GradCAM(model, model.layer4)
show_ids = va[[0, 1, 2, 3, 4, 5]]
x_show = to_input(X_all[show_ids]).to(DEVICE)
cams, logits = gc(x_show)
print(f"layer4 activations {tuple(gc.acts.shape)}, gradients {tuple(gc.grads.shape)}, maps {tuple(cams.shape)}")

# Check: resnet18 ends layer4 -> global average pool -> fc, so y_c = sum_k W[c, k] mean_ij A_kij + b_c and
# dy_c/dA_kij = W[c, k] / (h w) exactly. Grad-CAM on layer4 must equal the closed form ReLU(sum_k W[c, k] A_k).
with torch.no_grad():
    c = logits.argmax(1)
    W = model.fc.weight[c]  # (B, 512)
    closed = F.relu((W[:, :, None, None] * gc.acts).sum(1, keepdim=True))
    closed = F.interpolate(closed, size=(CROP, CROP), mode="bilinear", align_corners=False)[:, 0]
    closed = closed / closed.flatten(1).max(1).values[:, None, None]
hw = gc.acts.shape[2] * gc.acts.shape[3]
torch.testing.assert_close(gc.grads, (W[:, :, None, None] / hw).expand_as(gc.grads))
torch.testing.assert_close(cams, closed, atol=1e-5, rtol=1e-4)
print(f"hook gradients = W[c, k] / (h w) with h w = {hw}, and the Grad-CAM maps equal the closed form: OK")

# Grad-CAM for two different classes on the same image: the maps should differ.
cam_top2 = [gc(x_show[:1], torch.tensor([k]))[0][0] for k in logits[0].topk(2).indices.tolist()]
r = np.corrcoef(cam_top2[0].flatten().numpy(), cam_top2[1].flatten().numpy())[0, 1]
print(f"image 0: maps for its top-2 classes ({', '.join(CLASSES[k] for k in logits[0].topk(2).indices.tolist())}) "
      f"correlate at r = {r:.3f}")


def pet_share(cams: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Share of each map's total mass that falls on pet pixels. cams (B, H, W), masks bool (B, H, W) -> (B,)."""
    total = cams.flatten(1).sum(1)
    return torch.where(total > 0, (cams * masks).flatten(1).sum(1) / total.clamp(min=1e-8), torch.nan)  # all-zero map: undefined


all_cams = torch.cat([gc(to_input(X_all[va[i : i + 64]]).to(DEVICE))[0].cpu() for i in range(0, len(va), 64)])
share = pet_share(all_cams, crop_mask(PETMASK[va]))
ok = pred_va == y_all[va]
print(f"val: Grad-CAM mass on the pet: correct predictions {share[ok].nanmean():.3f} (n={ok.sum()}), "
      f"wrong {share[~ok].nanmean():.3f} (n={(~ok).sum()}); pet pixels = {crop_mask(PETMASK[va]).float().mean():.3f} of the image")
gc.remove()
cams_part1 = cams.cpu()


# %%
# Part 2: a dataset-bias experiment. Birman versus Ragdoll (two cat breeds people confuse). Replace each image's
# background with a solid colour. Biased training set: 95% of Birmans on green, 95% of Ragdolls on another colour.
# Balanced training set: the colour is independent of the class. Then evaluate both models on
# (i) a test set with the same correlation and (ii) every test image rendered on every colour.
section("part 2: a background-colour shortcut")
COLORS = {"green": (40, 160, 60), "blue": (50, 90, 200), "red": (200, 60, 50), "gray": (128, 128, 128)}
CNAMES = list(COLORS)
cats = [CLASSES.index("Birman"), CLASSES.index("Ragdoll")]
b_tr = tr[np.isin(y_all[tr], cats)]
b_te = np.concatenate([va, te])[np.isin(y_all[np.concatenate([va, te])], cats)]  # no model selection: val + test
yb = np.where(y_all == cats[0], 0, 1)  # 0 = Birman, 1 = Ragdoll


def paint(ids: IntArray, colour_idx: IntArray) -> torch.Tensor:
    """Copies of X_all[ids] with background pixels replaced by COLORS[colour_idx[i]]."""
    X = X_all[ids].clone()
    rgb = torch.tensor([COLORS[CNAMES[c]] for c in colour_idx], dtype=torch.uint8)[:, :, None, None]
    bg = ~PETMASK[ids][:, None].expand_as(X)
    X[bg] = rgb.expand_as(X)[bg]
    return X


def draw_colours(labels: IntArray, p_green: tuple[float, float], gen: np.random.Generator) -> IntArray:
    """Green with probability p_green[label]; otherwise one of the other three colours, uniformly."""
    green = gen.uniform(size=len(labels)) < np.array(p_green)[labels]
    return np.where(green, 0, gen.integers(1, len(CNAMES), size=len(labels)))


gen = np.random.default_rng(SEED)
col_biased = draw_colours(yb[b_tr], (0.95, 0.05), gen)
col_balanced = gen.integers(0, len(CNAMES), size=len(b_tr))  # P(green) = 0.25 for both classes
col_test_corr = draw_colours(yb[b_te], (0.95, 0.05), gen)
for name, col in [("biased train", col_biased), ("balanced train", col_balanced)]:
    tab = [[int(np.sum((yb[b_tr] == k) & (col == c))) for c in range(len(CNAMES))] for k in (0, 1)]
    print(f"{name:15s} counts by colour {CNAMES}: Birman {tab[0]}, Ragdoll {tab[1]}")
print(f"test: {len(b_te)} images ({np.sum(yb[b_te] == 0)} Birman, {np.sum(yb[b_te] == 1)} Ragdoll)")

# Train on the painted images. Only layer4 + head, 3 epochs: enough to fit, fast on the CPU.
local = np.arange(len(b_tr))
results = {}
t = time.perf_counter()
for name, col in [("biased", col_biased), ("balanced", col_balanced)]:
    Xp = paint(b_tr, col)
    results[name] = fine_tune(Xp, yb[b_tr], local, 2, ["layer4", "fc"], ["layer4", "fc"], EPOCHS)
print(f"~ part 2 training (2 models): {time.perf_counter() - t:.0f} s")

y_te = yb[b_te]
X_corr = paint(b_te, col_test_corr)
X_each = {c: paint(b_te, np.full(len(b_te), c)) for c in range(len(CNAMES))}  # every image on every colour
pred = {}
for name, m in results.items():
    acc_corr = (predict_proba(m, X_corr).argmax(1).numpy() == y_te).mean()
    pred[name] = np.stack([predict_proba(m, X_each[c]).argmax(1).numpy() for c in range(len(CNAMES))])  # (colours, n)
    acc_decor = (pred[name] == y_te[None]).mean()
    flips = (pred[name] != pred[name][:1]).any(0).mean()
    print(f"{name:8s} model: test acc with the training correlation {acc_corr:.4f}; every image on every colour "
          f"{acc_decor:.4f}; images whose prediction changes with the background colour {flips:.3f}")

print("per-group error rate (class x background colour); each cell = all 80 test images of that class, painted that colour")
print(f"{'':20s}" + "".join(f"{c:>8s}" for c in CNAMES))
for name in results:
    for k, kname in enumerate(["Birman", "Ragdoll"]):
        sel = y_te == k
        print(f"{name + ' / ' + kname:20s}" + "".join(f"{(pred[name][c, sel] != k).mean():8.3f}" for c in range(len(CNAMES))))

# Grad-CAM: on the Ragdolls painted green (the biased model's worst group), how much of the map is on the pet?
rag = b_te[y_te == 1]
X_rg = paint(rag, np.zeros(len(rag), dtype=int))
m_rg = crop_mask(PETMASK[rag])
cam_rg = {}
for name, m in results.items():
    g2 = GradCAM(m, m.layer4)
    cam_rg[name] = torch.cat([g2(to_input(X_rg[i : i + 64]).to(DEVICE), torch.ones(len(X_rg[i : i + 64]), dtype=torch.long))[0].cpu()
                              for i in range(0, len(rag), 64)])  # map for the TRUE class (Ragdoll)
    g2.remove()
    g3 = GradCAM(m, m.layer4)
    cam_b = torch.cat([g3(to_input(X_rg[i : i + 64]).to(DEVICE), torch.zeros(len(X_rg[i : i + 64]), dtype=torch.long))[0].cpu()
                       for i in range(0, len(rag), 64)])  # map for the class the shortcut pushes towards (Birman)
    g3.remove()
    sh_r, sh_b = pet_share(cam_rg[name], m_rg), pet_share(cam_b, m_rg)
    print(f"{name:8s} model, Ragdolls on green: Grad-CAM mass on the pet, map for 'Ragdoll' {sh_r.nanmean():.3f} "
          f"({int(sh_r.isnan().sum())} all-zero maps), map for 'Birman' {sh_b.nanmean():.3f} ({int(sh_b.isnan().sum())} all-zero); "
          f"pet = {m_rg.float().mean():.3f} of pixels")
    cam_rg[name + "_birman"] = cam_b


# %%
# Key plot: top, Grad-CAM on the D2.1 model (validation images); bottom, one Ragdoll on green under the biased and
# the balanced model, maps for class "Birman" (what pulls the biased model towards the wrong answer).
section("key plot")


def overlay(x_uint8: torch.Tensor, cam: torch.Tensor) -> np.ndarray:
    img = x_uint8[:, O : O + CROP, O : O + CROP].permute(1, 2, 0).numpy() / 255
    heat = plt.get_cmap("jet")(cam.numpy())[..., :3]
    return 0.55 * img + 0.45 * heat


fig, axes = plt.subplots(2, 6, figsize=(11, 4.3), dpi=56)
for j in range(6):
    p = int(logits[j].argmax())
    axes[0, j].imshow(overlay(X_all[show_ids[j]], cams_part1[j]))
    axes[0, j].set_title(f"pred {CLASSES[p]}\ntrue {CLASSES[y_all[show_ids[j]]]}", fontsize=8)
pick = int(np.argmax((pred["biased"][0] == 0)[y_te == 1]))  # a Ragdoll the biased model calls Birman on green
panels = [(X_rg[pick], None, "Ragdoll on green"),
          (X_rg[pick], cam_rg["biased_birman"][pick], "biased model:\nmap for 'Birman'"),
          (X_rg[pick], cam_rg["balanced_birman"][pick], "balanced model:\nmap for 'Birman'"),
          (X_rg[pick], cam_rg["biased"][pick], "biased model:\nmap for 'Ragdoll'"),
          (X_rg[pick], cam_rg["balanced"][pick], "balanced model:\nmap for 'Ragdoll'")]
for j, (x, cm, title) in enumerate(panels):
    axes[1, j].imshow(x[:, O : O + CROP, O : O + CROP].permute(1, 2, 0).numpy() if cm is None else overlay(x, cm))
    axes[1, j].set_title(title, fontsize=8)
err = {n: (pred[n] != y_te[None]).mean() for n in results}
axes[1, 5].bar(["biased", "balanced"], [1 - err["biased"], 1 - err["balanced"]], color=["tab:red", "tab:blue"])
axes[1, 5].set(ylim=(0, 1), title="acc., every image\non every colour")
axes[1, 5].tick_params(labelsize=8)
for ax in axes.flat[:-1]:
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("Top: Grad-CAM of the D2.1 model on validation images (red = evidence for the predicted class).\n"
             "Bottom: a background shortcut. The biased model's evidence for 'Birman' sits on the green background.", fontsize=10)
fig.tight_layout()
key_path = IMG / "d2_5_gradcam_shortcut.png"
fig.savefig(key_path, dpi=56, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Raise the correlation to 100% (no counter-examples) or lower it to 75%. How does the green-Ragdoll error change?
# - Train the biased model with random background colours as augmentation. Does that remove the shortcut?
# - Run Grad-CAM on layer3 instead of layer4: sharper maps (8 x 8 instead of 4 x 4), but noisier. Why?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
