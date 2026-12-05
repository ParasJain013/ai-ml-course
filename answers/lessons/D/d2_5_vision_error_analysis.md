# Answer key: D2.5 Error analysis for vision: Grad-CAM, per-group errors and dataset bias

Lesson: [`lessons/D/d2_5_vision_error_analysis.md`](../../../lessons/D/d2_5_vision_error_analysis.md)

## Exercise 1 (by hand)

**Solution.**

(a) With global average pooling and a linear layer, $\alpha_k = w_{ck}/Z$ with $Z = 9$: **$\alpha_1 = 0.9/9 = 0.1$**,
**$\alpha_2 = -0.6/9 = -0.0667$**. Work with $\sum_k w_{ck} \mathbf{A}^k$ and divide by 9 at the end:

$$0.9\,\mathbf{A}^1 - 0.6\,\mathbf{A}^2 = \begin{pmatrix}1.8 & 0 & 0.9\\0 & 0.9 & 0\\0.9 & 0 & 1.8\end{pmatrix} - \begin{pmatrix}0 & 0.6 & 0\\1.8 & 0 & 0\\0 & 0 & 0.6\end{pmatrix}
= \begin{pmatrix}1.8 & -0.6 & 0.9\\-1.8 & 0.9 & 0\\0.9 & 0 & 1.2\end{pmatrix}.$$

ReLU and divide by $Z = 9$: $L^c = \begin{pmatrix}0.2 & 0 & 0.1\\0 & 0.1 & 0\\0.1 & 0 & 0.1333\end{pmatrix}$. Divided by its maximum:
$\begin{pmatrix}1 & 0 & 0.5\\0 & 0.5 & 0\\0.5 & 0 & 0.6667\end{pmatrix}$. (The $1/Z$ disappears after dividing by the maximum, which is
why the lab's closed-form check can drop it.)

(b) With the opposite weights the weighted sum is the negation: $\begin{pmatrix}-1.8 & 0.6 & -0.9\\1.8 & -0.9 & 0\\-0.9 & 0 & -1.2\end{pmatrix}$.
After ReLU: $\begin{pmatrix}0 & 0.6 & 0\\1.8 & 0 & 0\\0 & 0 & 0\end{pmatrix}$, divided by the maximum: $\begin{pmatrix}0 & 0.333 & 0\\1 & 0 & 0\\0 & 0 & 0\end{pmatrix}$.
The two maps are complementary: where one is positive the other is zero. In a two-class softmax only the *difference*
of the two logits matters, so training pushes the two rows of $\mathbf{W}$ towards opposites. If, for an image,
$\sum_k w_{c'k} \mathbf{A}^k \le 0$ at every position (everything in the image argues for $c$), the ReLU zeroes the
whole map for $c'$. That is what the lab saw: 29 of 80 green Ragdolls had an all-zero "Ragdoll" map under the biased
model. An all-zero map is a result ("no evidence for this class"), not a bug, but code that divides by the map's sum or
maximum must handle it.

(c) Hospital A: $24/800 = $ **0.03**. Hospital B: $46/200 = $ **0.23**. Overall: $70/1000 = $ **0.07**. At a 50/50 deployment mix:
$0.5 \cdot 0.03 + 0.5 \cdot 0.23 = $ **0.13**, nearly twice the reported overall error. The overall rate is a weighted
average with the *test set's* group mix; re-weight with the deployment mix, and report hospital B's 0.23 as the worst
group.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) $\alpha_1 = 0.1$, $\alpha_2 = -0.0667$ from the closed form | 2 |
| (a) Correct map before and after dividing by the maximum | 3 |
| (b) Correct map for $c'$ | 1 |
| (b) Explains complementary maps (only the logit difference matters) and when a map is all zero | 2 |
| (c) Three error rates | 2 |
| (c) 0.13 under the deployment mix, with the conclusion that the overall rate depends on the group mix | 2 |

**Likely mistakes:**

- (a) Applying the ReLU to each map before weighting (ReLU of $\alpha_k \mathbf{A}^k$), which zeroes map 2 entirely
  and gives $0.9\,\mathbf{A}^1$ alone. The ReLU comes after the sum.
- (a) Averaging the *activations* to get $\alpha$ instead of the gradients.
- (b) Assuming the map for $c'$ is "1 minus the map for $c$".
- (c) Averaging the two rates (0.13) and calling it the overall rate on the test set: it is right only for a 50/50 mix,
  which here happens to be the deployment mix asked for, so state the mix you used.

## Exercise 2 (code)

**Solution:** [`d2_5_vision_error_analysis_ex2.py`](d2_5_vision_error_analysis_ex2.py), using the lab's data, split, caches,
recipe and colour draws (its biased and balanced rows reproduce the lab exactly).

```text
== 2(a) sanity check: trained model versus layer4 + fc re-initialized ==
trained model val accuracy 0.7950 (lab: 0.7950)
per-image correlation, trained vs randomized maps: 0.174 0.477 0.414 -0.342 -0.607 -0.219
mass on the pet: trained 0.791, randomized 0.593, pet pixels 0.702

== 2(b) group reweighting on the biased training set ==
group sizes (Birman not green, Birman green, Ragdoll not green, Ragdoll green): [8, 112, 113, 7]
per-image weights: [0.531, 0.536, 7.5, 8.571]
                     acc all colours  flip rate  worst group   per-group errors (Birman | Ragdoll) x ['green', 'blue', 'red', 'gray']
biased (lab)                  0.7250      0.425        0.625   0.013 0.275 0.362 0.212 | 0.625 0.237 0.175 0.300
balanced (lab)                0.7828      0.069        0.375   0.050 0.075 0.075 0.062 | 0.350 0.375 0.375 0.375
biased, reweighted            0.7438      0.212        0.438   0.050 0.175 0.250 0.212 | 0.438 0.325 0.263 0.338
```

**(a) The sanity check passes.** With `layer4` and `fc` re-initialized, the maps change completely (per-image correlations
from −0.61 to 0.48, three of six negative) and the share of mass on the pet falls from 0.791 to 0.593, *below* the 0.702
of pixels that are pet: a random top stage spreads its "evidence" with no preference for the animal. So these maps
depend on what the model learned, which is the minimum requirement for using them (Adebayo et al. showed some
saliency methods fail this test and produce similar maps for trained and random models). Note what it does *not*
show: that the trained map is the *right* explanation. Six images is also a small sample; the correlations vary
widely, so look at the maps, not just the mean.

**(b) Reweighting helps, but only halfway.** Giving the four (class, green?) groups equal weight halves the flip rate
(0.425 → 0.212) and cuts the worst-group error from 0.625 to 0.438, and accuracy with every image on every colour rises
from 0.725 to 0.744. It does not reach the balanced model (flip 0.069, worst group 0.375 and that is a breed confusion,
not a colour effect). Why not: reweighting cannot create information. The two rare groups hold 15 images (8 Birmans
not on green, 7 Ragdolls on green); upweighting them by about 8× mostly teaches the network to fit those 15 photos,
and 3 epochs over 240 images leaves the green feature still useful. With real data the order of fixes is: collect
counter-examples (the balanced set is what that buys), augment the feature away (random background colour would kill
this particular shortcut), and reweight or use group DRO when neither is possible. Always re-run the per-group table:
here the reweighted model's Birman-on-red error (0.250) is still twice its Birman-on-green error (0.050).

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Randomizes the top layers (or the whole model) and recomputes maps for the same images and the same target class | 2 |
| (a) Reports a similarity measure and the pet share; concludes correctly that the maps depend on the learned weights | 2 |
| (a) Says what the check does not prove | 1 |
| (b) Weights so each group has equal total weight (inverse group size), applied per image in the loss | 3 |
| (b) Same data, colours, recipe and seed as the lab; compares with both lab models | 2 |
| (b) Reports all-colour accuracy, flip rate, per-group table and worst-group error | 2 |
| (b) Explains why reweighting falls short of the balanced data (15 rare images) and names a better fix | 2 |

**Likely mistakes:**

- (a) Explaining the *randomized* model's own predicted class, so the two maps answer different questions. Keep the
  target class fixed.
- (a) Re-initializing only `fc`: the maps then keep the trained `layer4` activations, and with the closed form
  $\text{ReLU}(\sum_k w_{ck}\mathbf{A}^k)$ only the weights change; the check is weaker.
- (b) Weighting by class only (the classes are already balanced, 120/120, so this changes nothing), instead of by
  class × colour.
- (b) Using `reduction="mean"` and then multiplying the scalar loss by a weight, which weights the whole batch, not each
  image.
- (b) Calling 0.744 against 0.725 "fixed": the worst group is still 0.438 and the flip rate 21%.

## Exercise 3 (think)

**Strong answer:** The hypothesis is that the model detects hospital B (its scanner or marker) rather than pneumonia,
because hospital B supplies most positives. Investigation: (1) **Per-group tables** of AUC, sensitivity and specificity by
hospital, by scanner type (portable versus fixed) and by marker present/absent, with $n$ and confidence intervals per
cell; and the positive rate per hospital, which shows how much a "which hospital" detector alone would score. (2) **Can
the shortcut be learned?** Train a model to predict the hospital from the images; if it is near perfect, the
information is there for the pneumonia model to use. (3) **Interventions:** mask or inpaint the marker corner (and crop
borders) on the test set and measure the change in AUC and the flip rate of predictions; test on positives from
hospital A and negatives from hospital B, the groups that break the correlation. (4) **A new test set** from a third
hospital, or a prospective sample, where the correlation between site and label is different. Changes before deployment:
collect positives from hospital A and negatives from hospital B; crop or mask markers in preprocessing (for training and
inference); balance site × label in training (reweighting or stratified sampling); and evaluate only on the external
set. Model card limitations: "Trained on two hospitals with a strong site–label correlation; performance on other sites,
scanners and patient populations is unknown; external-site AUC was X [or: was not measured]; known sensitivity to
image markers; not validated on portable versus fixed scanners separately; do not use without local validation."
(This is not hypothetical: published work has found pneumonia models that could identify the hospital of origin and
generalized worse to external sites, e.g. Zech et al., PLOS Medicine 2018; VERIFY the reference.)

**Weak answer:** "The AUC is 0.93 so the model works. Grad-CAM shows the corner, but Grad-CAM is noisy, so I would
ignore it; to be safe I would add more data augmentation." It trusts an i.i.d. AUC that the shortcut inflates, dismisses
the heatmap instead of testing the hypothesis, proposes a generic fix that does not target the marker, and builds no
test set where the correlation is broken.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| States the shortcut hypothesis (site/scanner/marker, correlated with the label) | 1 |
| Per-group tables (hospital, scanner, marker × label) with $n$ and intervals | 2 |
| An intervention (mask the marker, cross-group test cases) and/or a "predict the hospital" probe | 2 |
| An external or correlation-breaking test set | 1 |
| Concrete changes before deployment and honest model-card limitations | 2 |

## Scoring

Total 34 pts. Pass ≥ 70% (24 pts). Topic ids to revisit for each lost criterion: Grad-CAM and shortcut learning (D2.5);
per-group metrics and model cards (B4.6); transfer learning and the ResNet head (D2.1); confidence intervals for small
groups (A6.2).
