# D2.3 Object detection: boxes, IoU, non-maximum suppression, mAP, fine-tuning a pretrained detector

**Core** · Part D, week D2 (course week 18) · ~3 h · Lab:
[`labs/D/d2_3_object_detection.py`](../../labs/D/d2_3_object_detection.py)

## Why it matters

Classification answers "what is in this image?". Most real vision products need "what, and where, and how many?": count
the people at a door, find every damaged parcel on a belt, blur every licence plate. That is **object detection**: the
output is a list of boxes, each with a class and a confidence score. Three pieces of machinery come with it and show up
in every detection codebase and interview: **IoU** to compare boxes, **non-maximum suppression** to remove duplicate
detections, and **mAP** to score a detector. Each is a few lines of code, and each is easy to get subtly wrong (a
detector reported at "mAP 0.9" can be mAP 0.6 under the stricter COCO definition). This lesson builds all three from
scratch, checks them against torchvision and torchmetrics, and fine-tunes a pretrained detector on 60 street photos on
the laptop CPU.

## Prerequisite check

- Can you build a precision–recall curve from scores and labels, and say what average precision summarizes? If not,
  revisit [B4.1](../B/b4_1_classification_metrics.md).
- Can you explain what a feature pyramid is and why later layers have larger receptive fields? If not, revisit
  [D1.2](d1_2_pooling_cnn_pytorch.md).
- Can you replace the head of a pretrained network and fine-tune it? If not, revisit [D2.1](d2_1_transfer_learning.md).
- Can you explain why a horizontal flip of an image must also flip its labels when the labels are positions? If not,
  revisit [D2.2](d2_2_data_augmentation.md).
- Can you vectorize a pairwise computation between two sets of rows with broadcasting, `(N, 1, d)` against `(1, M, d)`? If not,
  revisit [A1.2](../A/a1_2_numpy_arrays.md).

## Intuition

**A box is four numbers.** torchvision writes a box as $(x_1, y_1, x_2, y_2)$: the top-left and bottom-right corners in pixels, with $x$
to the right and $y$ *down* (image convention). Its area is $(x_2 - x_1)(y_2 - y_1)$.

**IoU: how well do two boxes agree?** Intersection over union: the area both boxes cover, divided by the area either
covers. 1 means identical, 0 means no overlap. It does not care about image size: a 10-pixel offset on a 20-pixel box is
a bad miss, on a 400-pixel box a near-perfect hit, and IoU says exactly that. A detection "counts" when its IoU with a
real object reaches a threshold, classically 0.5.

**How a detector works (Faster R-CNN, the one in the lab).** It is a classifier run on many candidate regions, sharing
one backbone:

1. A pretrained CNN backbone with a feature pyramid (FPN) turns the image into feature maps at several resolutions, so
   both small and large objects have a level where they are a sensible size (D1.2's receptive field argument).
2. A **region proposal network** slides over those maps and, at every position, scores a few reference boxes
   (**anchors**, of fixed sizes and shapes) for "is there some object here?" and predicts how to nudge each anchor to fit.
   The best ~1,000 proposals survive.
3. For each proposal, the features inside the box are cropped to a fixed size (RoI Align) and a small head predicts the
   class (one of $K$ classes or "background") and a final box correction.
4. Many proposals land on the same object, so the output has duplicates: several overlapping boxes on one person.
   **Non-maximum suppression** cleans this up.

One-stage detectors (SSD, RetinaNet, the YOLO family) skip step 2 and predict classes and boxes at every position
directly, trading some accuracy for speed; transformer detectors (DETR, F1 onwards) predict a fixed set of boxes and need no NMS.
Which family is "best" changes yearly: VERIFY (as of 2026-12) before you pick one for a project.

**Non-maximum suppression (NMS)** is greedy: take the highest-scoring box, keep it, delete every remaining box that
overlaps it by more than a threshold (IoU > 0.5), and repeat with the next highest survivor. It is applied per class. Its
known weakness: two genuinely different people standing close together overlap heavily, and NMS deletes one of them.

**mAP: one number for a detector.** For one class, sort all detections over the whole evaluation set by score. Walk down
the list: each detection is a **true positive** if it matches a not-yet-matched real object with IoU above the threshold,
otherwise a **false positive** (a duplicate, a bad box, or a hallucination). After each step you have a precision (what
fraction of detections so far were right) and a recall (what fraction of real objects were found). That traces a
precision–recall curve exactly like B4.1's, and **average precision (AP)** is the area under it. **mAP** averages AP over
classes; COCO-style mAP also averages over IoU thresholds 0.50, 0.55, …, 0.95, so it rewards boxes that are tight, not just roughly
right. Always say which one you report: "mAP@0.5" (PASCAL VOC style) and "mAP@[.5:.95]" (COCO style) differ a lot.

> **Bridge:** NMS is deduplication with a fuzzy key. If you have ever merged near-duplicate rows (same customer, slightly
> different spellings) by keeping the most trusted record and dropping everything "close enough" to it, you have run
> NMS. **Where it breaks:** in a database, two records that match on the fuzzy key really are the same entity; in an
> image, two heavily overlapping boxes can be two different people, and NMS will drop one with no error.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{a}$, $\mathbf{b}$ | two boxes $(x_1, y_1, x_2, y_2)$ | `(4,)` each |
| $\mathbf{A}$, $\mathbf{B}$ | two sets of boxes, one per row | `(N, 4)`, `(M, 4)` |
| $\operatorname{IoU}$ | intersection over union | scalar, or `(N, M)` for all pairs |
| $\tau$ | IoU threshold (NMS or matching) | scalar |
| $s_i$ | the score of detection $i$ | scalar in $[0, 1]$ |
| $G$ | number of ground-truth objects of the class | int |
| $\text{TP}_k$, $\text{FP}_k$ | true and false positives among the top $k$ detections | ints |
| $P_k$, $R_k$ | precision and recall after the top $k$ detections | scalars |
| $\tilde{P}(r)$ | interpolated precision at recall $r$ | scalar |

**IoU.** The intersection of two axis-aligned boxes is itself a box (or empty):

$$x_1^\cap = \max(a_{x_1}, b_{x_1}),\quad y_1^\cap = \max(a_{y_1}, b_{y_1}),\quad x_2^\cap = \min(a_{x_2}, b_{x_2}),\quad y_2^\cap = \min(a_{y_2}, b_{y_2}),$$

$$\text{inter} = \max(0, x_2^\cap - x_1^\cap)\cdot\max(0, y_2^\cap - y_1^\cap), \qquad \operatorname{IoU}(\mathbf{a}, \mathbf{b}) = \frac{\text{inter}}{\text{area}(\mathbf{a}) + \text{area}(\mathbf{b}) - \text{inter}}.$$

The $\max(0, \cdot)$ makes non-overlapping boxes give 0 instead of a negative area. The union is "both areas minus the double-counted overlap". For all
pairs at once, broadcast $\mathbf{A}$ as `(N, 1)` against $\mathbf{B}$ as `(1, M)`: every max and min above becomes an `(N, M)` array.

**Box regression (what the detector predicts).** The head does not output corner coordinates directly. For a proposal
with centre $(x_a, y_a)$, width $w_a$ and height $h_a$, it predicts offsets $(t_x, t_y, t_w, t_h)$ and the final box has centre
$x = x_a + t_x w_a$, $y = y_a + t_y h_a$ and size $w = w_a e^{t_w}$, $h = h_a e^{t_h}$. Offsets relative to the proposal's size make the targets scale-free, and the exponential
keeps widths positive. There is one set of 4 offsets per class, so a $K$-class head (plus background) outputs $4(K + 1)$ numbers per
proposal.

**Matching and the PR curve.** Sort the detections of one class by score, highest first. Detection $k$ is a TP if some
ground-truth box of the same image has IoU $\ge \tau$ with it and has not been claimed by a higher-scoring detection (it takes the one
with the highest IoU); otherwise it is an FP. Then

$$P_k = \frac{\text{TP}_k}{\text{TP}_k + \text{FP}_k} = \frac{\text{TP}_k}{k}, \qquad R_k = \frac{\text{TP}_k}{G}.$$

Recall never decreases down the list; precision goes up and down.

**AP.** First make precision monotone: $\tilde{P}(r) = \max_{k:\,R_k \ge r} P_k$, the best precision achievable at recall $r$ *or beyond* (if going further down the list
gives both more recall and more precision, you would go further). Then

- *All-point AP*: the area under the step curve $\tilde{P}$, $\sum_k (R_k - R_{k-1})\,\tilde{P}(R_k)$.
- *COCO AP*: the mean of $\tilde{P}(r)$ at the 101 recall levels $r = 0, 0.01, \dots, 1$, with $\tilde{P}(r) = 0$ for recall levels the detector never reaches.

The two differ slightly (third decimal, usually). **mAP@0.5** averages AP over classes at $\tau = 0.5$; **mAP@[.5:.95]** averages over classes and the ten thresholds $\tau = 0.50, 0.55, \dots, 0.95$.
Detections that are never produced (missed objects) hurt through recall: the curve simply stops before $R = 1$.

## Worked example by hand

**IoU.** $\mathbf{a} = (0, 0, 4, 4)$, $\mathbf{b} = (2, 2, 6, 6)$: intersection $(2, 2, 4, 4)$, area $2 \times 2 = 4$; union $16 + 16 - 4 = 28$; IoU $= 4/28 = 0.1429$. And $(1, 1, 5, 5)$ with $(2, 1, 6, 5)$: intersection $(2, 1, 5, 5)$, area $3 \times 4 = 12$;
union $16 + 16 - 12 = 20$; IoU $= 0.6$. The second pair *looks* like a modest overlap and is already above the 0.5 threshold.

**NMS** at $\tau = 0.5$ on five boxes, scores in brackets: box 1 $(0, 0, 4, 4)$ [0.9], box 2 $(1, 0, 5, 4)$ [0.8], box 3 $(0, 1, 4, 5)$ [0.7], box 4 $(6, 6, 9, 9)$ [0.6], box 5 $(2, 2, 6, 6)$ [0.5].

1. Keep box 1 (highest). Its IoU with boxes 2–5: box 2 $12/20 = 0.6$, box 3 $12/20 = 0.6$, box 4 $0$, box 5 $0.1429$. Delete boxes 2 and 3 (> 0.5).
2. Remaining: boxes 4 and 5. Keep box 4 (0.6). Its IoU with box 5 is 0 (they touch only at the corner $(6, 6)$). Box 5 survives.
3. Keep box 5. Result: boxes 1, 4, 5.

**AP for three detections.** One image, two people: $(0, 0, 10, 20)$ and $(20, 0, 30, 20)$. Detections by score: 0.9 at $(1, 0, 10, 20)$ (IoU with person 1: $9 \times 20/200 = 0.9$,
a TP), 0.8 at $(40, 40, 50, 60)$ (overlaps nobody: FP), 0.6 at $(20, 2, 30, 22)$ (IoU with person 2: $10 \times 18/(200 + 200 - 180) = 0.818$: TP).

| $k$ | TP/FP | $\text{TP}_k$ | $P_k$ | $R_k$ | $\tilde{P}(R_k)$ |
|---|---|---|---|---|---|
| 1 | TP | 1 | 1/1 = 1 | 1/2 = 0.5 | max(1, 0.5, 0.667) = 1 |
| 2 | FP | 1 | 1/2 = 0.5 | 0.5 | max(0.5, 0.667) = 0.667 |
| 3 | TP | 2 | 2/3 = 0.667 | 1.0 | 0.667 |

All-point AP: recall rises by 0.5 at $k = 1$ (at precision 1) and by 0.5 at $k = 3$ (at 0.667): $0.5 \times 1 + 0.5 \times 0.667 = 0.8333$. COCO AP: recall levels 0, 0.01, …, 0.50 (51 levels)
are reached at $k = 1$, interpolated precision 1; levels 0.51 to 1.00 (50 levels) need $k = 3$, precision 0.667: $(51 \times 1 + 50 \times 0.6667)/101 = 84.33/101 = 0.8350$.

```text
== worked example by hand ==
IoU (0, 0, 4, 4) vs (2, 2, 6, 6) = 0.1429
IoU (1, 1, 5, 5) vs (2, 1, 6, 5) = 0.6000
IoU of box 1 with boxes 2-5: [0.6, 0.6, 0.0, 0.1429]
NMS at IoU 0.5 keeps boxes (1-based): [1, 4, 5]
three detections, scores 0.9 0.8 0.6: TP/FP = [1, 0, 1]
precision at each rank [1.0, 0.5, 0.6667], recall [0.5, 0.5, 1.0]
area under the envelope (all points) = 0.5 x 1 + 0.5 x 0.6667 = 0.8333; COCO 101-point AP = 0.8350
```

## Key plot

![Three panels. Left: before training, the new head scatters about twenty orange boxes with scores just above 0.5 over one street photo. Middle: after two epochs of fine-tuning, one box tightly fits the labelled pedestrian and a second box with score 0.62 fits a partly hidden person behind him who has no ground-truth box. Right: interpolated precision against recall for the fine-tuned detector on 50 validation images: at IoU 0.5 precision stays near 1 until recall about 0.85, AP 0.965; at IoU 0.75 the curve is lower and stops near recall 0.76, AP 0.688](img/d2_3_detection_before_after_pr.png)

Before: a random head over a good backbone produces many boxes with meaningless scores. After 2 epochs on 60 images:
tight boxes, few of them. The 0.62 box in the middle panel is a real person whom the dataset did not label (its readme
says occluded people may be missing), so the metric counts it as a false positive: label quality caps your measured
precision. Right: the same detections score AP 0.965 at IoU 0.5 and 0.688 at IoU 0.75, because many boxes are roughly right but
not tight.

## From scratch in NumPy

**IoU, vectorized.** Broadcasting `A[:, None, k]` (shape `(N, 1)`) against `B[None, :, k]` (shape `(1, M)`) gives every pair at once:

```python
x1 = np.maximum(A[:, None, 0], B[None, :, 0])                 # (N, M)
...
inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
iou = inter / (area_a[:, None] + area_b[None, :] - inter)     # (N, M)
```

**Greedy NMS** is a loop that keeps the best remaining box and filters the rest by IoU with it:

```python
order = np.argsort(-scores)
while len(order) > 0:
    best, rest = order[0], order[1:]
    keep.append(best)
    order = rest[box_iou(boxes[best:best + 1], boxes[rest])[0] <= iou_thresh]
```

**AP** follows the four steps of the math section: match per image in score order, pool and sort all detections of the
class, cumulative TP and FP give precision and recall at every rank, then the envelope read at 101 recall levels. mAP
averages over classes and thresholds. The lab checks all three against the libraries on random data, and mAP on a toy
set of 6 images and 2 classes with misses, false alarms and noisy boxes:

```text
== IoU, NMS and mAP from scratch, checked against torchvision and torchmetrics ==
box_iou (7, 4) x (5, 4) -> (7, 5), matches torchvision.ops.box_iou: OK
trial 0: NMS kept 20 of 40 boxes, same boxes in the same order as torchvision.ops.nms: OK
trial 1: NMS kept 9 of 40 boxes, same boxes in the same order as torchvision.ops.nms: OK
trial 2: NMS kept 14 of 40 boxes, same boxes in the same order as torchvision.ops.nms: OK
toy set: 6 images, 13 objects, 17 predictions, 2 classes
map_50 from scratch 0.2906  torchmetrics 0.2906
map_75 from scratch 0.1020  torchmetrics 0.1020
map    from scratch 0.1384  torchmetrics 0.1384
mAP matches torchmetrics.detection.MeanAveragePrecision: OK
```

The toy set's mAP@0.5 is 0.29 but its mAP@[.5:.95] is 0.14: the predictions are the true boxes plus noise of a few pixels, which is
enough to fail the strict thresholds. (torchmetrics' `MeanAveragePrecision` needs the `pycocotools` package, pinned in `pyproject.toml`; VERIFY (as of 2026-12) its
`backend` options.)

## With PyTorch

**The data.** Penn-Fudan: 170 street photos with 423 pedestrians, 1–8 per image. Each photo comes with a mask image in which
every pedestrian's pixels carry its own id, so each box is the tight rectangle around one id (`torchvision.ops.masks_to_boxes`).
The first 60 photos train, the last 50 validate.

```text
== data: Penn-Fudan pedestrians ==
source: data/penn_fudan/PennFudanPed (Penn-Fudan Database for Pedestrian Detection and Segmentation)
170 images, 423 pedestrians (1-8 per image); train 60, val 50 (the last 50 files)
first image (3, 536, 559), boxes [[159, 181, 301, 430], [419, 170, 534, 485]]
```

**The model** is torchvision's `fasterrcnn_mobilenet_v3_large_320_fpn`, pretrained on COCO (80 classes, one of them "person"). Three
things differ from D2.1's classifier:

- **Inputs are a list of images of different sizes**, float in $[0, 1]$. The model resizes them (to a shorter side of 320 here) and
  normalizes them with the ImageNet mean and std *inside* the model. Normalizing them yourself as in D2.1 would normalize
  twice: the opposite trap.
- **Training mode returns losses, evaluation mode returns detections.** `model(images, targets)` in `train()` gives a dict of four losses
  (RPN objectness and box, head classification and box) to sum and back-propagate; `model(images)` in `eval()` gives, per image,
  `boxes` `(n, 4)`, `labels` `(n,)` and `scores` `(n,)`, after per-class NMS at IoU 0.5 and a score cut at 0.05 (VERIFY (as of 2026-12) these defaults).
- **A new head means `FastRCNNPredictor(in_features, num_classes)`** with `num_classes` counting the background: 2 for "pedestrian".

```python
model = detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT)
in_features = model.roi_heads.box_predictor.cls_score.in_features          # 1024
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)
losses = model(images, targets)          # train(): {'loss_classifier', 'loss_box_reg', 'loss_objectness', 'loss_rpn_box_reg'}
sum(losses.values()).backward()
```

Training uses the torchvision tutorial's SGD settings (learning rate 0.005, momentum 0.9, weight decay $5 \times 10^{-4}$), batches of 2 images, and a
random horizontal flip that also flips the boxes: $x_1' = W - x_2$, $x_2' = W - x_1$.

```text
== a pretrained detector, before and after fine-tuning ==
model: fasterrcnn_mobilenet_v3_large_320_fpn, 19,386,354 parameters; input resized to min side 320, normalized inside the model with mean [0.485, 0.456, 0.406]
(1) COCO weights, person class     AP@0.5 0.9709  AP@0.75 0.8629  AP@[.5:.95] 0.7416  boxes with score > 0.5 per image 3.00
new head: FastRCNNPredictor(1024, 2): 10,250 parameters (class scores 1024 x 2 + 2, box offsets 1024 x 8 + 8)
(2) new head, before training      AP@0.5 0.1967  AP@0.75 0.0087  AP@[.5:.95] 0.0532  boxes with score > 0.5 per image 21.46
epoch 1: loss_classifier 0.233, loss_box_reg 0.509, loss_objectness 0.022, loss_rpn_box_reg 0.004
epoch 2: loss_classifier 0.186, loss_box_reg 0.437, loss_objectness 0.008, loss_rpn_box_reg 0.004
(3) new head, after fine-tuning    AP@0.5 0.9647  AP@0.75 0.6875  AP@[.5:.95] 0.5850  boxes with score > 0.5 per image 2.20
torchmetrics on (3): map_50 0.9647, map_75 0.6875, map 0.5850
```

How to read this:

- **The new head is 10,250 parameters**: $1024 \times 2 + 2 = 2{,}050$ for the class scores and $1024 \times 8 + 8 = 8{,}200$ for the box offsets (4 per class, background
  included). Before training it produces 21 confident-looking boxes per image and AP@0.5 of 0.20.
- **Two epochs on 60 images take AP@0.5 to 0.965.** The backbone and the region proposal network were already good at
  finding object-shaped regions; the head only had to learn "pedestrian or not" and a box correction.
- **The COCO model as downloaded is better still** (AP@[.5:.95] 0.742 against 0.585). Its "person" class was trained on
  hundreds of thousands of people; replacing the head threw that away and relearned it from 60 photos. The lesson for
  practice: if your class already exists in the pretrained model's label set, **evaluate the model zero-shot before
  fine-tuning anything**. Fine-tuning pays when your classes are new (parcels, defects) or your images differ from the
  pretraining data (overhead cameras, infrared). Exercise 2 tries the obvious fix: start the new head from COCO's person
  weights.
- **mAP@0.5 versus mAP@[.5:.95]:** the fine-tuned model is nearly perfect at 0.5 (0.965) but drops to 0.688 at 0.75: its boxes are in
  the right place but not tight. Which number matters depends on the product: counting people needs 0.5; measuring
  a person's height in pixels needs tight boxes.
- **The validation set is 50 images with 1–8 people each.** It holds 116 pedestrians, so one
  missed person moves recall by 0.9 points. Treat third-decimal differences as noise.

## In practice

- **When to use it:** detection when you need locations or counts of separate objects; classification when one label
  per image is enough (cheaper to label and to run); segmentation (D2.4) when you need exact shapes. Start from a
  COCO-pretrained detector, evaluate it zero-shot if your classes exist in COCO, and fine-tune with a new head otherwise.
- **Failure modes:**
  - *Box format confusion:* $(x_1, y_1, x_2, y_2)$ versus $(x, y, w, h)$ (COCO JSON) versus normalized centre format (YOLO). IoUs come out
    wrong or negative. Notice it by drawing a few ground-truth boxes on their images before training; convert with
    `torchvision.ops.box_convert`.
  - *Augmentation that moves pixels but not boxes:* a flip or crop without the matching box transform. Notice it by drawing
    augmented images with their boxes; `torchvision.transforms.v2` transforms boxes too if you wrap them as `tv_tensors.BoundingBoxes`
    (VERIFY (as of 2026-12)).
  - *Reporting an unnamed "mAP":* say the IoU thresholds, the area ranges and whether the number is COCO 101-point or
    all-point.
  - *NMS threshold too low or too high:* too low merges people in a crowd (missed detections), too high leaves duplicates
    (false positives). Tune it on validation for crowded scenes.
  - *Missing labels:* real objects without boxes become false positives (the 0.62 box in the key plot). Audit a sample of
    "false positives" by eye before trusting precision.
  - *Small objects:* after the backbone's downsampling, a 10-pixel object covers less than one feature-map cell. Notice it
    with mAP by object size (COCO reports small/medium/large); fix with higher input resolution or FPN levels with less
    stride.
- **Defaults that work:** torchvision's Faster R-CNN with a ResNet-50 FPN v2 backbone for accuracy, the MobileNetV3 320 version
  for CPU speed; SGD lr 0.005, momentum 0.9, weight decay $5 \times 10^{-4}$, batch 2–4, 10–30 epochs; horizontal flip; NMS 0.5; report
  COCO mAP@[.5:.95] and mAP@0.5 with torchmetrics. VERIFY (as of 2026-12) model names and weights enums in torchvision.

## Exercises

Save your work to `my-work/D/d2_3_object_detection.md` (or `.py`) and ask for a review.

1. **By hand:** (a) Compute the IoU of $(10, 10, 50, 40)$ and $(30, 20, 70, 60)$, and of $(0, 0, 10, 10)$ and $(2, 2, 8, 8)$ (one inside the other). What IoU does a box get against a copy of
   itself shifted right by a quarter of its width? (b) Run NMS by hand on: A $(0, 0, 10, 10)$ [0.95], B $(1, 1, 11, 11)$ [0.9], C $(5, 0, 15, 10)$ [0.85], D $(20, 20, 30, 30)$ [0.8], E $(6, 1, 16, 11)$ [0.7]
   with $\tau = 0.5$, then with $\tau = 0.3$. (c) A class has $G = 4$ objects. The detections, by descending score, are: TP, TP, FP, TP, FP, FP, TP. Give $P_k$, $R_k$ and the
   interpolated precision at each rank, and the all-point AP. What would AP be if the last TP had come first instead of
   last? (d) How many parameters does `FastRCNNPredictor(1024, num_classes)` have for 5 object classes?
2. **Code:** (a) For the lab's fine-tuned detector, compute AP@0.5 and AP@[.5:.95] on the validation set for NMS thresholds 0.3, 0.5, 0.7 and 0.9
   (`model.roi_heads.nms_thresh`), and explain the pattern. (b) Initialize the new 2-class head from the COCO head instead of at random: copy
   the rows of `cls_score` for background (0) and person (1), and the matching rows of `bbox_pred` (4 offsets per class), then
   fine-tune exactly as the lab does. Compare with the lab's (1) and (3) and explain the result.
3. **Think:** A warehouse robot must detect people around it and stop if one is within 2 m. You have a detector that scores
   mAP@[.5:.95] 0.55 and mAP@0.5 0.91 on your test set. Which of the two numbers is more relevant, and is either the right metric for the
   decision? How would you choose the score threshold, what would you measure per object size and per lighting
   condition, and what is the cost asymmetry? Name two situations in which NMS itself could cause a missed person.

## Takeaways

1. A detector outputs boxes $(x_1, y_1, x_2, y_2)$ with classes and scores; IoU (intersection over union) measures box agreement independently
   of object size.
2. Faster R-CNN: backbone + feature pyramid, a region proposal network that refines anchors, and a head that classifies
   each proposal and corrects its box; NMS removes the duplicates greedily, per class.
3. AP is the area under the interpolated precision–recall curve of one class after matching detections to objects at an
   IoU threshold; mAP@0.5 and COCO's mAP@[.5:.95] can differ a lot (0.965 vs 0.585 here), so always name the one you report.
4. Fine-tuning swaps in `FastRCNNPredictor(in_features, K + 1)`; 2 epochs on 60 images reach AP@0.5 0.965 on Penn-Fudan, but the zero-shot COCO
   person detector was better, because that class already existed in COCO.
5. Detection-specific traps: box formats, augmentations that forget the boxes, missing labels counted as false positives,
   and NMS dropping people in crowds.

**What builds on this:** [D2.4](d2_4_segmentation.md) (Mask R-CNN adds a mask head to this detector); [D2.5](d2_5_vision_error_analysis.md)
(per-group error analysis applies to detection by object size and scene); P12 (a vision capstone option); [J2.1](../J/j2_1_model_serving.md)
(serving a detector: batching variable-size images and latency budgets).

**References:** S. Ren, K. He, R. Girshick, J. Sun, "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal
Networks", NeurIPS 2015, arXiv:1506.01497 (VERIFY link). T.-Y. Lin et al., "Feature Pyramid Networks for Object
Detection", CVPR 2017, arXiv:1612.03144 (VERIFY link). T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context", ECCV
2014, arXiv:1405.0312 (VERIFY link). M. Everingham et al., "The PASCAL Visual Object Classes (VOC) Challenge", IJCV 2010.
L. Wang, J. Shi, G. Song, I. Shen, "Object Detection Combining Recognition and Segmentation", ACCV 2007 (the Penn-Fudan
dataset). PyTorch tutorial, "TorchVision Object Detection Finetuning Tutorial" (VERIFY link:
https://pytorch.org/tutorials/intermediate/torchvision_tutorial.html).
