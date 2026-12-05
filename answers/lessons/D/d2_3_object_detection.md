# Answer key: D2.3 Object detection: boxes, IoU, non-maximum suppression, mAP, fine-tuning a pretrained detector

Lesson: [`lessons/D/d2_3_object_detection.md`](../../../lessons/D/d2_3_object_detection.md)

## Exercise 1 (by hand)

**Solution.**

(a) $(10, 10, 50, 40)$: area $40 \times 30 = 1200$. $(30, 20, 70, 60)$: area $40 \times 40 = 1600$. Intersection $x$ from $\max(10, 30) = 30$ to $\min(50, 70) = 50$, $y$ from $\max(10, 20) = 20$ to $\min(40, 60) = 40$:
$20 \times 20 = 400$. Union $1200 + 1600 - 400 = 2400$. **IoU $= 1/6 = 0.1667$.**
$(0, 0, 10, 10)$ and $(2, 2, 8, 8)$: the small box is inside, so the intersection is the small box (36) and the union is the big one (100): **IoU $= 0.36$**.
A box shifted right by a quarter of its width $w$ (height $h$): intersection $0.75wh$, union $wh + wh - 0.75wh = 1.25wh$, **IoU $= 0.75/1.25 = 0.6$**, independent of size.

(b) Pairwise IoUs needed (all boxes are 10×10, area 100):

| Pair | Intersection | IoU |
|---|---|---|
| A–B | $9 \times 9 = 81$ | $81/119 = 0.681$ |
| A–C | $5 \times 10 = 50$ | $50/150 = 0.333$ |
| A–E | $4 \times 9 = 36$ | $36/164 = 0.220$ |
| C–E | $9 \times 9 = 81$ | $81/119 = 0.681$ |
| D–anything | 0 | 0 |

$\tau = 0.5$: keep A; drop B (0.681). Next C (0.85): keep; drop E (0.681 with C). Next D: keep. **Kept: A, C, D.**
$\tau = 0.3$: keep A; drop B (0.681) and C (0.333 > 0.3); E (0.220) survives. Next D: keep. Next E: keep. **Kept: A, D, E.**
A lower threshold is not simply "fewer boxes": C was removed early, so E, which C would have suppressed, survives.

(c) $G = 4$:

| $k$ | | $\text{TP}_k$ | $P_k$ | $R_k$ | $\tilde{P}$ |
|---|---|---|---|---|---|
| 1 | TP | 1 | 1.000 | 0.25 | 1.000 |
| 2 | TP | 2 | 1.000 | 0.50 | 1.000 |
| 3 | FP | 2 | 0.667 | 0.50 | 0.750 |
| 4 | TP | 3 | 0.750 | 0.75 | 0.750 |
| 5 | FP | 3 | 0.600 | 0.75 | 0.600 |
| 6 | FP | 3 | 0.500 | 0.75 | 0.571 |
| 7 | TP | 4 | 0.571 | 1.00 | 0.571 |

All-point AP: recall rises by 0.25 at ranks 1, 2, 4, 7: $0.25(1 + 1 + 0.75 + 0.5714) = 0.25 \times 3.3214 = $ **0.8304**.
With the last TP moved to rank 1 (TP, TP, TP, FP, TP, FP, FP): precision 1, 1, 1, 0.75, 0.8, …, recall 0.25, 0.5, 0.75, 0.75, 1.0; AP $= 0.25(1 + 1 + 1 + 0.8) = $ **0.95**. Same detections, same
final precision and recall; AP rewards putting the correct detections at the top of the ranking.

(d) 5 classes + background = 6. Class scores: $1024 \times 6 + 6 = 6{,}150$. Box offsets: $1024 \times 24 + 24 = 24{,}600$. **Total 30,750.**

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Three IoUs, with the size-independence of the shifted case | 3 |
| (b) Pairwise IoUs and both kept sets | 3 |
| (b) Notices that E survives at the lower threshold, and why | 1 |
| (c) $P_k$, $R_k$ and the monotone envelope at every rank | 2 |
| (c) AP 0.8304 and 0.95, with the ranking interpretation | 2 |
| (d) 30,750 with background counted and 4 offsets per class | 1 |

**Likely mistakes:**

- (a) Using $(x, y, w, h)$ arithmetic on $(x_1, y_1, x_2, y_2)$ boxes, or forgetting to subtract the intersection in the union (giving 400/2800).
- (b) Comparing each box only with the overall best box (A), instead of with each newly kept box: that keeps E at $\tau = 0.5$.
- (c) Using raw precision instead of the envelope (gives 0.25(1 + 1 + 0.75 + 0.571) by luck here, but differs in general); counting the FP rows as
  adding area.
- (d) Forgetting the background class, or one box per proposal instead of one per class.

## Exercise 2 (code)

**Solution:** [`d2_3_object_detection_ex2.py`](d2_3_object_detection_ex2.py), using the lab's data, split, recipe and seed.

```text
== 2(a) AP against the NMS threshold (lab's fine-tuned model, random new head) ==
NMS IoU threshold 0.3: AP@0.5 0.9379  AP@[.5:.95] 0.5721  boxes per image (score > 0.05) 2.5
NMS IoU threshold 0.5: AP@0.5 0.9647  AP@[.5:.95] 0.5850  boxes per image (score > 0.05) 3.0
NMS IoU threshold 0.7: AP@0.5 0.9480  AP@[.5:.95] 0.5823  boxes per image (score > 0.05) 5.2
NMS IoU threshold 0.9: AP@0.5 0.5251  AP@[.5:.95] 0.3552  boxes per image (score > 0.05) 19.8

== 2(b) new 2-class head initialized from COCO's background and person rows ==
COCO-initialized head, before training: AP@0.5 0.9707  AP@[.5:.95] 0.7425
COCO-initialized head, after fine-tuning: AP@0.5 0.9886  AP@[.5:.95] 0.6170
for comparison (lab): COCO zero-shot 0.9709 / 0.7416; random head fine-tuned 0.9647 / 0.5850
```

**(a) The pattern.** AP peaks at the default 0.5. At 0.3, NMS starts deleting genuine people standing close together (fewer
boxes per image, lower recall). At 0.9 almost nothing is suppressed: 19.8 boxes per image, most of them duplicates of the same
person, and each duplicate is a false positive (a person can be matched only once), so precision and AP collapse. The
right threshold depends on how crowded the scenes are; it is a validation-set hyperparameter, not a constant.

**(b) The result.** Before any training, the COCO-initialized head reproduces the zero-shot model (0.9707 / 0.7425 against 0.9709 / 0.7416: the
two-class softmax over {background, person} ranks boxes almost exactly like the 91-class one). Fine-tuning then *raises*
AP@0.5 to 0.989, the best of all variants (it adapts to Penn-Fudan's idea of a pedestrian), but *lowers* AP@[.5:.95] from 0.743 to 0.617:
the boxes get looser. Two epochs at learning rate 0.005 on 60 images move the box regressor and the backbone away from
what hundreds of thousands of COCO boxes taught them. What to try next, on validation: a 10× lower learning rate, freezing the
backbone, or more epochs with a schedule. And the choice between "zero-shot" and "COCO-initialized + fine-tuned" depends on
which metric the product needs (counting: AP@0.5; tight boxes: AP@[.5:.95]). Both beat the random head on both metrics: starting the new head from
the old one's relevant rows is free and should be the default whenever the class exists in the pretrained label set.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Sweeps `nms_thresh` on the trained model without retraining, reports both APs | 2 |
| (a) Explains both ends: crowded people merged at low thresholds, duplicates as FPs at high ones | 3 |
| (b) Copies the right rows: classes 0 and 1 of `cls_score`, rows 0–3 and 4–7 of `bbox_pred` | 3 |
| (b) Evaluates before training (≈ zero-shot) as a sanity check | 2 |
| (b) Fine-tunes with the lab's exact recipe and compares with all three lab numbers | 2 |
| (b) Interprets the AP@0.5 gain and the AP@[.5:.95] loss correctly, with a next step | 2 |

**Likely mistakes:**

- Copying `bbox_pred` rows 0–1 and 2–3 (treating the 4 offsets per class as 2 per class), or rows 1–4 for person: the box offsets are
  laid out class by class, 4 rows each.
- Using the person row from `weights.meta['categories']` without checking its index (COCO's category list has gaps filled by
  'N/A', so the index is not the COCO category id in general; for person it happens to be 1).
- Re-running NMS sweeps on a *retrained* model each time, which confounds training noise with the threshold effect.

## Exercise 3 (think)

**Strong answer:** The decision is "is any person within 2 m?", so the costly error is a missed nearby person (a false
negative can injure someone); a false positive only stops the robot. Neither mAP number is the right metric: mAP averages
over all score thresholds and all object sizes, while the robot runs at one threshold and cares most about large, near
people. mAP@0.5 is closer (localization only needs to be good enough to estimate distance), but I would evaluate recall
of people within 2 m at the chosen operating threshold, per frame and per sequence (a person missed in one frame but
seen in the next 3 may be acceptable if the robot is slow; check with the safety requirements). Choose the score
threshold for a target recall on nearby people (e.g. ≥ 99.9% on a held-out set with a confidence interval, A6.2), and
accept the resulting false-stop rate, then measure that. Slice by object size (near people are large, but crouching
people, children and people partly behind racks are small or truncated), by lighting (night shift, glare), and by pose
and occlusion; collect more data where recall is weak. NMS can miss people in two ways: two people walking side by side
or one behind the other overlap above the NMS threshold and one box is deleted; a person carrying a large box or pushing
a trolley can produce a merged box that suppresses the person's own box. Mitigations: tune the NMS threshold on crowded
validation scenes, or use soft-NMS / an NMS-free detector, and treat the detector as one layer in a safety system
(lidar, speed limits), not the only one.

**Weak answer:** "mAP@[.5:.95] is the stricter metric, so it is the better one; set the threshold at 0.5 and NMS doesn't matter
because it only removes duplicates." It chooses a metric by strictness rather than by the decision, uses an arbitrary
threshold, and misses the crowd failure of NMS.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Names the cost asymmetry (missed person ≫ false stop) | 1 |
| Explains why neither mAP is the decision metric; proposes recall at the operating threshold for near people | 2 |
| Threshold chosen from a recall target on validation, with uncertainty | 2 |
| Slices: size/distance, lighting, occlusion/pose | 1 |
| Two NMS failure cases | 2 |

## Scoring

Total 34 pts. Pass ≥ 70% (24 pts). Topic ids to revisit for each lost criterion: IoU, NMS and AP (D2.3); precision–recall
curves (B4.1); confidence intervals for a recall target (A6.2); transfer learning and heads (D2.1).
