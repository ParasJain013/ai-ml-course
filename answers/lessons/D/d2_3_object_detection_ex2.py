# %% [markdown]
# # D2.3 exercise 2 — solution
# Run: uv run python answers/lessons/D/d2_3_object_detection_ex2.py   (CPU, ~2 min; needs data/penn_fudan/ and the
#      detector weights in data/torch_hub/: run the D2.3 lab first)
# (a) AP against the NMS threshold for the lab's fine-tuned model. (b) a 2-class head initialized from COCO's
# background and person rows, fine-tuned exactly like the lab.

# %%
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models import detection
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import v2

SEED = 0
torch.manual_seed(SEED)
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
DATA = ROOT / "data"
PF = DATA / "penn_fudan" / "PennFudanPed"
torch.hub.set_dir(str(DATA / "torch_hub"))
WEIGHTS = detection.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
N_TRAIN, N_VAL, EPOCHS = 60, 50, 2


def section(name: str) -> None:
    print(f"\n== {name} ==")


def load_item(name: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    img = v2.functional.to_dtype(v2.functional.pil_to_tensor(Image.open(PF / "PNGImages" / name).convert("RGB")),
                                 torch.float32, scale=True)
    mask = torch.from_numpy(np.array(Image.open(PF / "PedMasks" / name.replace(".png", "_mask.png"))))
    ids = mask.unique()[1:]
    boxes = torchvision.ops.masks_to_boxes(mask[None] == ids[:, None, None])
    return img, {"boxes": boxes, "labels": torch.ones(len(ids), dtype=torch.int64)}


items = [load_item(f) for f in sorted(p.name for p in (PF / "PNGImages").glob("*.png"))]
train_items, val_items = items[:N_TRAIN], items[-N_VAL:]


@torch.no_grad()
def evaluate(model: torch.nn.Module) -> tuple[float, float]:
    """(AP@0.5, AP@[.5:.95]) on the validation set, via torchmetrics (checked against the lab's own mAP)."""
    model.eval()
    metric = MeanAveragePrecision(iou_type="bbox")
    for img, t in val_items:
        o = model([img])[0]
        metric.update([{k: o[k] for k in ("boxes", "scores", "labels")}], [t])
    r = metric.compute()
    return r["map_50"].item(), r["map"].item()


def fine_tune(model: torch.nn.Module) -> torch.nn.Module:
    """The lab's recipe: SGD 0.005 / 0.9 / 5e-4, batches of 2, horizontal flip with boxes, same seed and order."""
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.005, momentum=0.9, weight_decay=5e-4)
    gen = torch.Generator().manual_seed(SEED)
    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(len(train_items), generator=gen).tolist()
        for s in range(0, len(order), 2):
            imgs, tgts = [], []
            for i in order[s : s + 2]:
                img, t = train_items[i]
                t = {k: v.clone() for k, v in t.items()}
                if torch.rand(1, generator=gen) < 0.5:
                    W = img.shape[-1]
                    img = img.flip(-1)
                    t["boxes"][:, [0, 2]] = W - t["boxes"][:, [2, 0]]
                imgs.append(img)
                tgts.append(t)
            loss = sum(model(imgs, tgts).values())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


# %%
section("2(a) AP against the NMS threshold (lab's fine-tuned model, random new head)")
torch.manual_seed(SEED)
model = detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights=WEIGHTS)
model.roi_heads.box_predictor = FastRCNNPredictor(1024, 2)
model = fine_tune(model)
for thr in [0.3, 0.5, 0.7, 0.9]:
    model.roi_heads.nms_thresh = thr
    ap50, ap = evaluate(model)
    with torch.no_grad():
        model.eval()
        n = np.mean([len(model([img])[0]["boxes"]) for img, _ in val_items])
    print(f"NMS IoU threshold {thr}: AP@0.5 {ap50:.4f}  AP@[.5:.95] {ap:.4f}  boxes per image (score > 0.05) {n:.1f}")
model.roi_heads.nms_thresh = 0.5

# %%
section("2(b) new 2-class head initialized from COCO's background and person rows")
torch.manual_seed(SEED)
coco = detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights=WEIGHTS)
old = coco.roi_heads.box_predictor  # cls_score: Linear(1024, 91); bbox_pred: Linear(1024, 91 * 4)
person = WEIGHTS.meta["categories"].index("person")  # 1
new = FastRCNNPredictor(1024, 2)
with torch.no_grad():
    new.cls_score.weight.copy_(old.cls_score.weight[[0, person]])
    new.cls_score.bias.copy_(old.cls_score.bias[[0, person]])
    rows = list(range(0, 4)) + list(range(4 * person, 4 * person + 4))  # 4 box offsets per class
    new.bbox_pred.weight.copy_(old.bbox_pred.weight[rows])
    new.bbox_pred.bias.copy_(old.bbox_pred.bias[rows])
coco.roi_heads.box_predictor = new
ap50, ap = evaluate(coco)
print(f"COCO-initialized head, before training: AP@0.5 {ap50:.4f}  AP@[.5:.95] {ap:.4f}")
coco = fine_tune(coco)
ap50, ap = evaluate(coco)
print(f"COCO-initialized head, after fine-tuning: AP@0.5 {ap50:.4f}  AP@[.5:.95] {ap:.4f}")
print("for comparison (lab): COCO zero-shot 0.9709 / 0.7416; random head fine-tuned 0.9647 / 0.5850")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
