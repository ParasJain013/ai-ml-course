# %% [markdown]
# # D2.3 Object detection: boxes, IoU, non-maximum suppression, mAP, fine-tuning a detector — lab
# Lesson: lessons/D/d2_3_object_detection.md
# Run: uv run python labs/D/d2_3_object_detection.py   (CPU, defaults: ~3 min; needs the Penn-Fudan dataset in
#      data/penn_fudan/ (downloaded if missing, ~53 MB) and the COCO-pretrained Faster R-CNN MobileNetV3 weights,
#      ~75 MB, cached in data/torch_hub/)
# GPU: helpful (GPU_SCALE: all training images, ResNet-50 FPN backbone, 10 epochs)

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
import torchvision
from matplotlib.patches import Rectangle
from PIL import Image
from torch import nn
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models import detection
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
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
OUT = ROOT / "outputs" / "d2_3"  # scratch figures, gitignored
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
N_TRAIN = 120 if GPU_SCALE else 60  # Penn-Fudan has 170 images; the last 50 are always the validation set
N_VAL = 50
EPOCHS = 10 if GPU_SCALE else 2
# CPU: MobileNetV3 backbone at 320 px (VERIFY (as of 2026-12) the builder names in torchvision.models.detection).
BUILDER = detection.fasterrcnn_resnet50_fpn_v2 if GPU_SCALE else detection.fasterrcnn_mobilenet_v3_large_320_fpn
WEIGHTS = (detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if GPU_SCALE
           else detection.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT)
print(f"~ torch {torch.__version__}, torchvision {torchvision.__version__}, device {DEVICE}")


# %%
# Worked example by hand: IoU of two pairs of boxes, NMS on five boxes, AP for three predictions.
# Boxes are (x1, y1, x2, y2) in pixels, x to the right, y down; area = (x2 - x1) * (y2 - y1).
section("worked example by hand")


def box_iou(A: FloatArray, B: FloatArray) -> FloatArray:
    """Pairwise IoU. A (N, 4), B (M, 4) as (x1, y1, x2, y2) -> (N, M)."""
    area_a = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])  # (N,)
    area_b = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])  # (M,)
    x1 = np.maximum(A[:, None, 0], B[None, :, 0])  # (N, M): left edge of the intersection
    y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2])  # right edge
    y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)  # 0 when the boxes do not overlap
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def nms(boxes: FloatArray, scores: FloatArray, iou_thresh: float) -> IntArray:
    """Greedy NMS: keep the best box, drop boxes overlapping it by > iou_thresh, repeat. -> kept indices, best first."""
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order) > 0:
        best, rest = order[0], order[1:]
        keep.append(best)
        ious = box_iou(boxes[best : best + 1], boxes[rest])[0]
        order = rest[ious <= iou_thresh]
    return np.array(keep, dtype=np.int64)


pairs = [((0, 0, 4, 4), (2, 2, 6, 6)), ((1, 1, 5, 5), (2, 1, 6, 5))]
for a, b in pairs:
    print(f"IoU {a} vs {b} = {box_iou(np.array([a], float), np.array([b], float))[0, 0]:.4f}")
hand_boxes = np.array([[0, 0, 4, 4], [1, 0, 5, 4], [0, 1, 4, 5], [6, 6, 9, 9], [2, 2, 6, 6]], float)
hand_scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
print(f"IoU of box 1 with boxes 2-5: {box_iou(hand_boxes[:1], hand_boxes[1:])[0].round(4).tolist()}")
print(f"NMS at IoU 0.5 keeps boxes (1-based): {(nms(hand_boxes, hand_scores, 0.5) + 1).tolist()}")


# %%
# Average precision, from scratch, the COCO way:
#   1. per image, take detections in score order; each one matches the unmatched ground-truth box with the
#      highest IoU >= threshold (true positive), otherwise it is a false positive
#   2. pool all detections of a class over all images, sort by score, accumulate TP and FP
#   3. precision and recall at every rank; make precision non-increasing from the right (the envelope)
#   4. read the envelope at 101 recall levels 0, 0.01, ..., 1 (0 where that recall is never reached), average
def match_image(det_boxes: FloatArray, det_scores: FloatArray, gt_boxes: FloatArray, thr: float) -> FloatArray:
    """TP (1) or FP (0) for each detection of one image and class, in the order given (sorted by score)."""
    tp = np.zeros(len(det_boxes))
    if len(gt_boxes) == 0 or len(det_boxes) == 0:
        return tp
    ious = box_iou(det_boxes, gt_boxes)  # (n_det, n_gt)
    taken = np.zeros(len(gt_boxes), dtype=bool)
    for d in range(len(det_boxes)):
        cand = np.where(~taken & (ious[d] >= thr))[0]
        if len(cand) > 0:
            g = cand[np.argmax(ious[d, cand])]
            taken[g] = True
            tp[d] = 1
    return tp


def pr_curve(preds: list[dict], gts: list[dict], cls: int, thr: float) -> tuple[FloatArray, FloatArray, int]:
    """Precision and recall at each rank for one class. preds/gts: per image {'boxes', 'scores', 'labels'}."""
    scores, tps, n_gt = [], [], 0
    for p, g in zip(preds, gts):
        gb = g["boxes"][g["labels"] == cls]
        n_gt += len(gb)
        m = p["labels"] == cls
        order = np.argsort(-p["scores"][m], kind="stable")[:100]  # COCO keeps the top 100 per image
        db, ds = p["boxes"][m][order], p["scores"][m][order]
        tps.append(match_image(db, ds, gb, thr))
        scores.append(ds)
    s, tp = np.concatenate(scores), np.concatenate(tps)
    order = np.argsort(-s, kind="mergesort")  # stable sort over all images, as COCO does
    tp = tp[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / max(n_gt, 1)
    precision = ctp / np.maximum(ctp + cfp, np.finfo(float).eps)
    return precision, recall, n_gt


def average_precision(precision: FloatArray, recall: FloatArray) -> float:
    """COCO 101-point interpolated AP from precision and recall at each rank."""
    env = precision.copy()
    for i in range(len(env) - 2, -1, -1):
        env[i] = max(env[i], env[i + 1])  # best precision achievable at this recall or beyond
    levels = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, levels, side="left")  # first rank reaching each recall level
    q = np.array([env[i] if i < len(env) else 0.0 for i in idx])
    return float(q.mean())


def mean_ap(preds: list[dict], gts: list[dict], thresholds: FloatArray) -> float:
    """mAP: mean of AP over classes that have ground truth, and over IoU thresholds."""
    classes = sorted(set(np.concatenate([g["labels"] for g in gts]).tolist()))
    aps = [average_precision(*pr_curve(preds, gts, c, t)[:2]) for t in thresholds for c in classes]
    return float(np.mean(aps))


# Hand example: one image, two people, three detections. Detection 1 hits person 1, detection 2 hits nothing,
# detection 3 hits person 2.
hand_gt = [{"boxes": np.array([[0, 0, 10, 20], [20, 0, 30, 20]], float), "labels": np.array([1, 1])}]
hand_pred = [{"boxes": np.array([[1, 0, 10, 20], [40, 40, 50, 60], [20, 2, 30, 22]], float),
              "scores": np.array([0.9, 0.8, 0.6]), "labels": np.array([1, 1, 1])}]
p_h, r_h, _ = pr_curve(hand_pred, hand_gt, 1, 0.5)
print(f"three detections, scores 0.9 0.8 0.6: TP/FP = {match_image(hand_pred[0]['boxes'], hand_pred[0]['scores'], hand_gt[0]['boxes'], 0.5).astype(int).tolist()}")
print(f"precision at each rank {p_h.round(4).tolist()}, recall {r_h.round(4).tolist()}")
print(f"area under the envelope (all points) = 0.5 x 1 + 0.5 x 0.6667 = {0.5 * 1 + 0.5 * 2 / 3:.4f}; "
      f"COCO 101-point AP = {average_precision(p_h, r_h):.4f}")


# %%
# From scratch versus torchvision and torchmetrics.
section("IoU, NMS and mAP from scratch, checked against torchvision and torchmetrics")


def random_boxes(n: int, size: float = 100.0) -> FloatArray:
    """n random boxes inside a size x size image. -> (n, 4)."""
    xy = rng.uniform(0, size * 0.8, size=(n, 2))
    wh = rng.uniform(5, size * 0.4, size=(n, 2))
    return np.concatenate([xy, np.minimum(xy + wh, size)], axis=1)


A_b, B_b = random_boxes(7), random_boxes(5)
np.testing.assert_allclose(box_iou(A_b, B_b), torchvision.ops.box_iou(torch.tensor(A_b), torch.tensor(B_b)).numpy(),
                           rtol=1e-12, atol=1e-12)
print(f"box_iou (7, 4) x (5, 4) -> {box_iou(A_b, B_b).shape}, matches torchvision.ops.box_iou: OK")
for trial in range(3):
    # 40 boxes clustered around 6 "objects", as a detector produces them; distinct scores, so no ties to break
    bx = np.repeat(random_boxes(6), [7, 7, 7, 7, 6, 6], axis=0) + rng.normal(0, 3, size=(40, 4))
    sc = rng.permutation(40) / 40 + 0.01
    mine = nms(bx, sc, 0.5)
    theirs = torchvision.ops.nms(torch.tensor(bx), torch.tensor(sc), 0.5).numpy()
    assert np.array_equal(mine, theirs), (mine, theirs)
    print(f"trial {trial}: NMS kept {len(mine)} of 40 boxes, same boxes in the same order as torchvision.ops.nms: OK")

# A toy detection set: 6 images, 2 classes. Predictions are noisy copies of the ground truth, plus misses and
# false alarms, with distinct scores.
toy_gt, toy_pred = [], []
for _ in range(6):
    n = int(rng.integers(1, 5))
    gb, gl = random_boxes(n), rng.integers(1, 3, size=n)
    keep = rng.uniform(size=n) > 0.2  # 20% of objects are missed
    pb = gb[keep] + rng.normal(0, 4, size=(keep.sum(), 4))
    pl = gl[keep].copy()
    n_fa = int(rng.integers(0, 3))  # false alarms
    pb = np.concatenate([pb, random_boxes(n_fa)])
    pl = np.concatenate([pl, rng.integers(1, 3, size=n_fa)])
    toy_gt.append({"boxes": gb, "labels": gl})
    toy_pred.append({"boxes": pb, "scores": rng.uniform(0.05, 1, size=len(pb)), "labels": pl})
n_obj = sum(len(g["labels"]) for g in toy_gt)
print(f"toy set: 6 images, {n_obj} objects, {sum(len(p['labels']) for p in toy_pred)} predictions, 2 classes")
COCO_THRESH = np.linspace(0.5, 0.95, 10)
mine = {"map_50": mean_ap(toy_pred, toy_gt, np.array([0.5])), "map_75": mean_ap(toy_pred, toy_gt, np.array([0.75])),
        "map": mean_ap(toy_pred, toy_gt, COCO_THRESH)}
metric = MeanAveragePrecision(iou_type="bbox")
to_t = lambda d: {k: torch.tensor(v, dtype=torch.float32 if k != "labels" else torch.int64) for k, v in d.items()}
metric.update([to_t(p) for p in toy_pred], [to_t(g) for g in toy_gt])
tm = metric.compute()
for k in ["map_50", "map_75", "map"]:
    print(f"{k:6s} from scratch {mine[k]:.4f}  torchmetrics {tm[k].item():.4f}")
    assert abs(mine[k] - tm[k].item()) < 1e-4  # torchmetrics computes in float32 boxes
print("mAP matches torchmetrics.detection.MeanAveragePrecision: OK")


# %%
# Data: Penn-Fudan pedestrians. 170 photos; each mask PNG labels every pedestrian's pixels with its own id
# (0 = background), and each box is the tight rectangle around one id's pixels.
section("data: Penn-Fudan pedestrians")
PF = DATA / "penn_fudan" / "PennFudanPed"
if not (PF / "PNGImages").exists():
    url = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"  # VERIFY (as of 2026-12)
    zpath = DATA / "penn_fudan" / "PennFudanPed.zip"
    zpath.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(zpath.parent)
print(f"source: {PF.relative_to(ROOT).as_posix()} (Penn-Fudan Database for Pedestrian Detection and Segmentation)")
files = sorted(p.name for p in (PF / "PNGImages").glob("*.png"))


def load_item(name: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """One image as float (3, H, W) in [0, 1], and its target: boxes (n, 4) float, labels (n,) all 1 = person."""
    img = v2.functional.to_dtype(v2.functional.pil_to_tensor(Image.open(PF / "PNGImages" / name).convert("RGB")),
                                 torch.float32, scale=True)
    mask = torch.from_numpy(np.array(Image.open(PF / "PedMasks" / name.replace(".png", "_mask.png"))))
    ids = mask.unique()[1:]  # drop 0, the background
    masks = mask[None] == ids[:, None, None]  # (n, H, W) one boolean mask per person
    boxes = torchvision.ops.masks_to_boxes(masks)  # tight box around each mask
    return img, {"boxes": boxes, "labels": torch.ones(len(ids), dtype=torch.int64)}


items = [load_item(f) for f in files]
train_items, val_items = items[:N_TRAIN], items[-N_VAL:]
n_people = [len(t["labels"]) for _, t in items]
print(f"{len(items)} images, {sum(n_people)} pedestrians ({min(n_people)}-{max(n_people)} per image); "
      f"train {len(train_items)}, val {len(val_items)} (the last {N_VAL} files)")
print(f"first image {tuple(items[0][0].shape)}, boxes {items[0][1]['boxes'].round().int().tolist()}")


# %%
# With torchvision: a COCO-pretrained Faster R-CNN. Three versions, evaluated with the from-scratch mAP:
#   (1) as downloaded, keeping only its "person" detections (COCO class 1): zero-shot
#   (2) a new 2-class head (background, pedestrian), untrained: "before"
#   (3) the same after fine-tuning on the training images: "after"
section("a pretrained detector, before and after fine-tuning")


@torch.no_grad()
def predict(model: nn.Module, data: list) -> list[dict]:
    model.eval()
    out = []
    for img, _ in data:
        o = model([img.to(DEVICE)])[0]
        out.append({k: v.cpu().numpy().astype(np.float64 if k != "labels" else np.int64) for k, v in o.items()})
    return out


val_gt = [{k: v.numpy().astype(np.float64 if k == "boxes" else np.int64) for k, v in t.items()} for _, t in val_items]


def report(name: str, preds: list[dict]) -> dict[str, float]:
    r = {"AP50": mean_ap(preds, val_gt, np.array([0.5])), "AP75": mean_ap(preds, val_gt, np.array([0.75])),
         "AP": mean_ap(preds, val_gt, COCO_THRESH)}
    n = np.mean([(p["scores"] > 0.5).sum() for p in preds])
    print(f"{name:34s} AP@0.5 {r['AP50']:.4f}  AP@0.75 {r['AP75']:.4f}  AP@[.5:.95] {r['AP']:.4f}  "
          f"boxes with score > 0.5 per image {n:.2f}")
    return r


torch.manual_seed(SEED)
coco = BUILDER(weights=WEIGHTS).to(DEVICE)
print(f"model: {BUILDER.__name__}, {sum(p.numel() for p in coco.parameters()):,} parameters; "
      f"input resized to min side {coco.transform.min_size[0]}, normalized inside the model with mean "
      f"{[round(v, 3) for v in coco.transform.image_mean]}")
zero = [{k: v[p["labels"] == 1] for k, v in p.items()} for p in predict(coco, val_items)]  # COCO "person" only
for p in zero:
    p["labels"] = np.ones_like(p["labels"])
r_zero = report("(1) COCO weights, person class", zero)

torch.manual_seed(SEED)
model = BUILDER(weights=WEIGHTS)
in_features = model.roi_heads.box_predictor.cls_score.in_features  # 1024 for both backbones
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)  # background + pedestrian
model.to(DEVICE)
print(f"new head: FastRCNNPredictor({in_features}, 2): {sum(p.numel() for p in model.roi_heads.box_predictor.parameters()):,} "
      f"parameters (class scores {in_features} x 2 + 2, box offsets {in_features} x 8 + 8)")
before = predict(model, val_items)
r_before = report("(2) new head, before training", before)

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=5e-4)  # the torchvision tutorial's settings
gen = torch.Generator().manual_seed(SEED)
for epoch in range(EPOCHS):
    model.train()
    order = torch.randperm(len(train_items), generator=gen).tolist()
    totals: dict[str, float] = {}
    for s in range(0, len(order), 2):  # batches of 2 images (they have different sizes: a list, not a tensor)
        imgs, tgts = [], []
        for i in order[s : s + 2]:
            img, t = train_items[i]
            t = {k: v.clone() for k, v in t.items()}
            if torch.rand(1, generator=gen) < 0.5:  # horizontal flip: the boxes must flip too (D2.2)
                W = img.shape[-1]
                img = img.flip(-1)
                t["boxes"][:, [0, 2]] = W - t["boxes"][:, [2, 0]]
            imgs.append(img.to(DEVICE))
            tgts.append({k: v.to(DEVICE) for k, v in t.items()})
        losses = model(imgs, tgts)  # train mode: a dict of four losses
        loss = sum(losses.values())
        opt.zero_grad()
        loss.backward()
        opt.step()
        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + v.item()
    n_b = int(np.ceil(len(order) / 2))
    print(f"epoch {epoch + 1}: " + ", ".join(f"{k} {v / n_b:.3f}" for k, v in totals.items()))
after = predict(model, val_items)
r_after = report("(3) new head, after fine-tuning", after)

# The same numbers from torchmetrics, for the fine-tuned model.
metric = MeanAveragePrecision(iou_type="bbox")
metric.update([{k: torch.tensor(v) for k, v in p.items()} for p in after],
              [{k: torch.tensor(v) for k, v in g.items()} for g in val_gt])
tm = metric.compute()
print(f"torchmetrics on (3): map_50 {tm['map_50'].item():.4f}, map_75 {tm['map_75'].item():.4f}, map {tm['map'].item():.4f}")
assert abs(tm["map"].item() - r_after["AP"]) < 1e-3


# %%
# Key plot: predictions before and after fine-tuning on one validation image, and the precision-recall curves.
section("key plot")
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=60)
k = 3  # a validation image with several pedestrians
img, tgt = val_items[k]
for ax, preds, title in [(axes[0], before, "Before: new head, untrained"), (axes[1], after, "After 2 epochs of fine-tuning")]:
    ax.imshow(img.permute(1, 2, 0).numpy())
    for b in tgt["boxes"].numpy():
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="white", lw=2, ls="--"))
    p = preds[k]
    for b, s in zip(p["boxes"][p["scores"] > 0.5], p["scores"][p["scores"] > 0.5]):
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="tab:orange", lw=2))
        ax.text(b[0], b[1] - 3, f"{s:.2f}", color="tab:orange", fontsize=8, weight="bold")
    ax.set(title=f"{title}\n(dashed white: ground truth; orange: score > 0.5)", xticks=[], yticks=[])
for thr, style in [(0.5, "o-"), (0.75, "s--")]:
    pr, rc, _ = pr_curve(after, val_gt, 1, thr)
    env = np.maximum.accumulate(pr[::-1])[::-1]
    axes[2].plot(rc, env, style, ms=2, label=f"IoU >= {thr}: AP {average_precision(pr, rc):.3f}")
axes[2].set(title="At IoU 0.5 precision stays near 1 until recall ~0.85;\nat IoU 0.75 a quarter of the hits are lost",
            xlabel="recall (fraction of pedestrians found)", ylabel="precision (interpolated)", xlim=(0, 1.02), ylim=(0, 1.02))
axes[2].legend(loc="lower left")
fig.tight_layout()
key_path = IMG / "d2_3_detection_before_after_pr.png"
fig.savefig(key_path, dpi=60, bbox_inches="tight")  # dpi 60 keeps the photos near 150 KB
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Lower box_score_thresh (model.roi_heads.score_thresh) to 0.01 and recompute AP. Why does AP go up or stay put?
# - Change the NMS threshold of the trained model (model.roi_heads.nms_thresh) to 0.3 and 0.8 and redo AP.
# - Train without the horizontal flip, or forget to flip the boxes with the image. What happens to AP?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
