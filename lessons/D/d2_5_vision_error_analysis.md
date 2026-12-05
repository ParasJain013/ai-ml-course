# D2.5 Error analysis for vision: Grad-CAM, per-group errors and dataset bias

**Depth** · `[RAI]` · Part D, week D2 (course week 18) · ~1.5 h · Lab:
[`labs/D/d2_5_vision_error_analysis.py`](../../labs/D/d2_5_vision_error_analysis.py)

## Why it matters

A vision model can score well on its test set for the wrong reason. If the training photos of one class were mostly
taken in snow, or one hospital's scanner (whose X-rays carry its own text marker) saw most of the sick patients, a
network will happily learn "snow" or "that marker", because it predicts the label just as well and is easier to see than
the object. The test set, collected the same way, rewards the shortcut. The model then fails in deployment, where the
correlation is gone, and fails *unevenly*: the images that break the pattern are exactly the ones it gets wrong. Two
tools catch this before deployment. **Grad-CAM** shows which part of an image pushed the model towards its answer, and a
**per-group error table** (B4.6, applied to images) shows which slices of the data fail. P5 asks for both.

## Prerequisite check

- Can you build a per-group metrics table and explain why an overall metric hides a failing group? If not, revisit
  [B4.6](../B/b4_6_fairness_model_cards.md).
- Can you fine-tune a pretrained `resnet18` and explain what `layer4`, the average pool and `fc` do? If not, revisit
  [D2.1](d2_1_transfer_learning.md) and [D1.3](d1_3_lenet_to_resnet.md).
- Can you register a forward hook on a module? If not, revisit [C3.3](../C/c3_3_initialization.md) (it records activations
  with one).
- Can you say what `loss.backward()` computes and where the gradients end up? If not, revisit
  [C1.2](../C/c1_2_backprop_by_hand.md) and [C2.1](../C/c2_1_tensors_autograd_modules.md).

## Intuition

**Where did the evidence come from?** The last convolutional stage of a CNN (`layer4` in a ResNet) still has a spatial
layout: for a 128×128 input, `resnet18`'s `layer4` outputs 512 feature maps of 4×4. Each map is a detector ("pointed
ears here", "fluffy texture here", "green here"), and each of the 16 positions corresponds to a patch of the image. The
classifier then averages each map over the positions and takes a weighted sum. So you can ask, for a class $c$: which
maps raise the score of $c$, and where in the image are those maps active? Weight each map by how much it raises the
score, add them up, and keep the positive part. That is a **class activation map**, and Grad-CAM computes it for any
CNN by getting the "how much it raises the score" from the gradient.

**What a heatmap can and cannot tell you.** If the map for "Birman" lights up the cat, the evidence is at least *located*
on the cat. If it lights up the background, the model is using the background, and you should test that hypothesis
directly. A heatmap is a hint about *where*, never a proof of *why*: it does not say which property of that region
mattered (colour, texture, shape), and at 4×4 resolution it is coarse.

**The test that settles it is an intervention.** Change only the suspected feature (here: repaint the background) and
see whether the prediction changes. Then count failures per group: the class crossed with the suspected feature. The
lab builds a dataset with a deliberate shortcut so you can see all three signals (accuracy drop, heatmap, per-group
table) on a case where you know the answer.

> **Bridge:** a shortcut is like a test suite that passes because every test hits a cached response. The suite was
> recorded under one set of conditions, the code learned to replay them, and the tests cannot tell. Per-group errors
> are like splitting the test results by "cache hit versus miss"; the intervention is clearing the cache and re-running.
> Grad-CAM is a profiler's flame graph: it shows where the time (evidence) went, not whether it should have gone there.
> **Where it breaks:** in code you can read the cache logic; a network's shortcut is spread over millions of weights,
> so you only ever see it through behaviour (interventions and slices) and approximate pictures (heatmaps).

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{A}^k$ | the $k$-th feature map of the chosen layer (`layer4`), $k = 1, \dots, K$ | `(h, w)`; here $K = 512$, $h = w = 4$ |
| $A^k_{ij}$ | its value at position $(i, j)$ | scalar |
| $Z$ | number of positions, $h w$ | scalar (16) |
| $y^c$ | the score (logit, before softmax) of class $c$ | scalar |
| $\alpha^c_k$ | the weight of map $k$ for class $c$ | scalar |
| $L^c$ | the Grad-CAM map for class $c$ | `(h, w)`, then upsampled to `(H, W)` |
| $w_{ck}$ | the weight of the final linear layer from feature $k$ to class $c$ | scalar; $\mathbf{W}$ is `(C, K)` |
| $g$ | a group (e.g. class × background colour) | label |

**Grad-CAM** (Selvaraju et al., 2017). Average the gradient of the class score over the positions to get one weight per
map, take the weighted sum of the maps, and keep the positive part:

$$\alpha^c_k = \frac{1}{Z} \sum_{i, j} \frac{\partial y^c}{\partial A^k_{ij}}, \qquad
L^c = \text{ReLU}\Big(\sum_k \alpha^c_k \mathbf{A}^k\Big).$$

$L^c$ is $h \times w$; upsample it (bilinear) to the image size and divide by its maximum to draw it.

- **Why the gradient?** $\partial y^c / \partial A^k_{ij}$ says how much the score of $c$ would rise if map $k$ were a bit
  stronger at $(i, j)$. Averaging over positions turns it into "how much map $k$ matters for $c$ overall".
- **Why the ReLU?** Negative regions are evidence *against* $c$ (they would support another class). Keeping only the positive
  part shows what argues *for* $c$. A consequence: if nothing argues for $c$, $L^c$ is all zeros (the lab meets this).
- **Why the logit $y^c$ and not the probability $p_c$?** By the chain rule through the softmax (its derivative
  $\partial p_c/\partial y^j = p_c(\mathbb{1}[j = c] - p_j)$, from [C1.4](../C/c1_4_stable_softmax_cross_entropy.md)),
  $\partial p_c / \partial A = p_c\big(\partial y^c / \partial A - \sum_j p_j\, \partial y^j / \partial A\big)$, which mixes in every other class and
  vanishes when $p_c$ is near 0 or 1. The logit isolates the evidence for $c$.

**For a ResNet, Grad-CAM on the last stage has a closed form.** `resnet18` ends: `layer4` → global average pool → linear.
So the score is

$$y^c = \sum_k w_{ck} \cdot \frac{1}{Z} \sum_{i, j} A^k_{ij} + b_c
\quad\Rightarrow\quad \frac{\partial y^c}{\partial A^k_{ij}} = \frac{w_{ck}}{Z} \text{ at every position}
\quad\Rightarrow\quad \alpha^c_k = \frac{w_{ck}}{Z}, \quad L^c = \frac{1}{Z}\, \text{ReLU}\Big(\sum_k w_{ck} \mathbf{A}^k\Big).$$

The middle step: in the double sum, $A^k_{ij}$ appears exactly once, multiplied by $w_{ck}/Z$, and nothing else depends on it,
so its derivative is that constant, the same at every position $(i, j)$. Averaging a constant over the positions returns it.

That is the original **class activation map** (CAM, Zhou et al., 2016): the classifier's weights applied to the feature maps
before the averaging. Grad-CAM generalizes it to layers and architectures where no such closed form exists (an earlier
layer, or a network with several linear layers after the convolutions). The lab uses this closed form to check its hooks.

**Per-group errors and the counterfactual test.** For each group $g$ with $n_g$ images and $e_g$ errors, the error rate is
$e_g / n_g$. The overall error $\sum_g e_g / \sum_g n_g$ is a weighted average, dominated by the big groups. Report the
**worst-group** error next to the overall one. When the suspected feature can be changed (repaint the background), render
*every* image in *every* group and measure the **flip rate**: the share of images whose prediction changes when only that
feature changes. A model that uses the object, not the feature, has a flip rate near 0.

**Why the network takes the shortcut.** In the lab's biased training set, 112 of 120 Birmans are on green and 7 of 120
Ragdolls are. The rule "green → Birman, else → Ragdoll" is right on $(112 + 113)/240 = 93.75\%$ of the training images,
while a model trained on the breed alone gets about 78% on these two look-alike cats. Gradient descent minimizes the
training loss; nothing in it prefers the "real" feature. When the shortcut is easier and more predictive, it wins.

## Worked example by hand

**1. Grad-CAM on 2 maps of 2×2.** Activations and gradients of the score:

$$\mathbf{A}^1 = \begin{pmatrix}1 & 0\\0 & 2\end{pmatrix},\ \mathbf{A}^2 = \begin{pmatrix}0 & 3\\1 & 0\end{pmatrix}, \qquad
\frac{\partial y^c}{\partial \mathbf{A}^1} = \begin{pmatrix}0.2 & 0.4\\0.2 & 0\end{pmatrix},\
\frac{\partial y^c}{\partial \mathbf{A}^2} = \begin{pmatrix}-0.1 & -0.1\\-0.3 & -0.1\end{pmatrix}.$$

Weights: $\alpha_1 = (0.2 + 0.4 + 0.2 + 0)/4 = 0.2$; $\alpha_2 = (-0.1 - 0.1 - 0.3 - 0.1)/4 = -0.15$ (map 2 argues against $c$).
Weighted sum, position by position: top-left $0.2 \cdot 1 - 0.15 \cdot 0 = 0.2$; top-right $0 - 0.15 \cdot 3 = -0.45$;
bottom-left $0 - 0.15 \cdot 1 = -0.15$; bottom-right $0.2 \cdot 2 - 0 = 0.4$. ReLU: $\begin{pmatrix}0.2 & 0\\0 & 0.4\end{pmatrix}$.
Divide by the maximum: $\begin{pmatrix}0.5 & 0\\0 & 1\end{pmatrix}$. The evidence for $c$ is in the bottom-right, where map 1 is
strong; the top-right, where only the "against" map is active, is zeroed.

**2. A per-group table.** 100 test Birmans: 80 on green with 2 errors, 20 on other colours with 9 errors. Group errors:
$2/80 = 0.025$ and $9/20 = 0.45$. Overall: $11/100 = 0.11$. The overall number is 4 times better than the worst group,
because 80% of the images are in the easy group. If deployment photos are mostly not green, expect an error near 0.45,
not 0.11.

```text
== worked example by hand ==
alpha = mean gradient per channel = [0.2, -0.15]
sum_k alpha_k A_k = [[0.2, -0.45], [-0.15, 0.4]] -> ReLU -> [[0.2, 0.0], [0.0, 0.4]] -> / max -> [[0.5, 0.0], [0.0, 1.0]]
per-group: green 2/80 = 0.025, other 9/20 = 0.450; overall 0.110
```

## Key plot

![Top row: six validation photos from D2.1 (a Ragdoll, basset hounds and beagles) with a Grad-CAM heatmap overlaid; the red regions sit on the animals' heads and bodies. Bottom row: a white Ragdoll cat pasted on a green background; under the biased model, the map for class Birman is red over the green background; under the balanced model the map for Birman is weak and on the cat; the biased model's map for Ragdoll is empty; the balanced model's map for Ragdoll sits on the cat. A bar chart at the right shows accuracy with every image on every colour: biased 0.73, balanced 0.78](img/d2_5_gradcam_shortcut.png)

Top: on the D2.1 model the evidence sits on the animals, mostly the heads. Bottom: on a Ragdoll pasted on green, the
biased model finds its evidence for "Birman" in the green background and finds no positive evidence for "Ragdoll" at all
(an empty map); the balanced model looks at the cat.

## From scratch in NumPy

The per-group table is a group-by over two label arrays; it is the same code as B4.6's audit, with "group" now an image
property:

```python
for k in classes:
    for c in colours:
        sel = (y == k) & (colour == c)
        err[k, c] = np.mean(pred[sel] != k)
flip_rate = np.mean((preds_by_colour != preds_by_colour[0]).any(axis=0))  # preds_by_colour: (colours, n)
```

The Grad-CAM arithmetic itself is three tensor lines (below); what needs care is getting $\mathbf{A}$ and
$\partial y^c / \partial \mathbf{A}$ out of a network you did not write, which is what hooks are for.

## With PyTorch

**The data** is the D2.1 subset (999 photos of 5 breeds at 144 px, centre crop 128, the same 599/200/200 split and seed)
plus the dataset's trimaps, used to know which pixels are the pet. Part 1 retrains the D2.1 model with recipe (c) (layer4
and head for one epoch, then everything; backbone learning rate 1e-4, head 1e-3) and gets the same model:

```text
== data: the D2.1 subset, with masks ==
999 images, classes ['Birman', 'Ragdoll', 'Siamese', 'basset_hound', 'beagle']; split train 599, val 200, test 200
images (999, 3, 144, 144) uint8, pet masks (999, 144, 144) bool; pet = 0.542 of pixels

== part 1: the D2.1 fine-tuned model, retrained ==
val accuracy 0.7950 (the D2.1 lab's (c) model: 0.7950)
```

**Grad-CAM with hooks.** A **forward hook** on `layer4` stores its output $\mathbf{A}$; a **backward hook** stores the gradient of
the score with respect to that output. Then the formula:

```python
class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        layer.register_forward_hook(lambda m, inp, out: setattr(self, "acts", out.detach()))
        layer.register_full_backward_hook(lambda m, g_in, g_out: setattr(self, "grads", g_out[0].detach()))

    def __call__(self, x, cls=None):
        self.model.eval()                                   # BatchNorm in inference mode
        x = x.clone().requires_grad_(True)                  # gradients flow even if layer4 is frozen
        logits = self.model(x)
        cls = logits.argmax(1) if cls is None else cls
        self.model.zero_grad()
        logits.gather(1, cls[:, None]).sum().backward()    # y_c of each image
        alpha = self.grads.mean((2, 3), keepdim=True)       # (B, K, 1, 1): average gradient per map
        cam = F.relu((alpha * self.acts).sum(1, keepdim=True))           # (B, 1, h, w)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear")[:, 0]  # (B, H, W)
        return cam / cam.flatten(1).max(1).values.clamp(min=1e-8)[:, None, None], logits
```

(The lab's version keeps the hook handles so it can remove them, and uses named methods instead of lambdas.) Summing
$y^c$ over the batch is safe because, in eval mode, each image's score depends only on that image, so the gradient of the
sum with respect to image $b$'s activations is the gradient of image $b$'s own score. In train mode BatchNorm would mix the
images and break this.

The lab checks the hooks against the closed form $\alpha^c_k = w_{ck}/Z$:

```text
== Grad-CAM from scratch, with hooks ==
layer4 activations (6, 512, 4, 4), gradients (6, 512, 4, 4), maps (6, 128, 128)
hook gradients = W[c, k] / (h w) with h w = 16, and the Grad-CAM maps equal the closed form: OK
image 0: maps for its top-2 classes (Ragdoll, Birman) correlate at r = 0.264
val: Grad-CAM mass on the pet: correct predictions 0.715 (n=159), wrong 0.704 (n=41); pet pixels = 0.613 of the image
```

- The maps for the top two classes of the same image are different (correlation 0.26): Grad-CAM is class-specific, which is
  what makes "show me the evidence for the *wrong* class" possible.
- The share of the map's mass on the pet is 0.715 for correct predictions against 0.613 of the pixels being pet: the
  evidence is concentrated on the animal, but only moderately, because a 4×4 map upsampled to 128×128 is blurry.
  **Wrong predictions look the same (0.704).** On this data, the mistakes are breed confusions (Birman versus Ragdoll),
  not background use, and a heatmap cannot tell two cats apart. The heatmap answers "where", not "which feature".

**Part 2: a shortcut, on purpose.** Two cat breeds that are hard to tell apart, Birman and Ragdoll. Each photo's background
(trimap = background) is repainted with a solid colour: green, blue, red or gray. In the **biased** training set, a Birman
is on green with probability 0.95 and a Ragdoll with probability 0.05; in the **balanced** one the colour is independent
of the breed. Both models are the same `resnet18`, fine-tuned (layer4 + head, 3 epochs) on the same 240 photos. They are
tested on the 160 Birman and Ragdoll photos of the D2.1 validation and test sets (no model selection happens here, so
both can be used), in two ways: (i) with the same 95% correlation as training; (ii) with **every image on every colour**.

```text
== part 2: a background-colour shortcut ==
biased train    counts by colour ['green', 'blue', 'red', 'gray']: Birman [112, 2, 3, 3], Ragdoll [7, 33, 38, 42]
balanced train  counts by colour ['green', 'blue', 'red', 'gray']: Birman [29, 27, 37, 27], Ragdoll [29, 29, 26, 36]
test: 160 images (80 Birman, 80 Ragdoll)
biased   model: test acc with the training correlation 0.8625; every image on every colour 0.7250; images whose prediction changes with the background colour 0.425
balanced model: test acc with the training correlation 0.7812; every image on every colour 0.7828; images whose prediction changes with the background colour 0.069
per-group error rate (class x background colour); each cell = all 80 test images of that class, painted that colour
                       green    blue     red    gray
biased / Birman        0.013   0.275   0.362   0.212
biased / Ragdoll       0.625   0.237   0.175   0.300
balanced / Birman      0.050   0.075   0.075   0.062
balanced / Ragdoll     0.350   0.375   0.375   0.375
biased   model, Ragdolls on green: Grad-CAM mass on the pet, map for 'Ragdoll' 0.879 (29 all-zero maps), map for 'Birman' 0.570 (10 all-zero); pet = 0.701 of pixels
balanced model, Ragdolls on green: Grad-CAM mass on the pet, map for 'Ragdoll' 0.745 (13 all-zero maps), map for 'Birman' 0.656 (31 all-zero); pet = 0.701 of pixels
```

Read it in the order you would meet it in a real project:

1. **The ordinary test set flatters the shortcut.** With the training correlation, the biased model *beats* the balanced
   one, 0.863 against 0.781. If your test set was collected like your training set, this is all you would see, and you
   would ship the wrong model.
2. **Remove the correlation and it falls.** With every image on every colour, the biased model drops to 0.725; the
   balanced model stays at 0.783. The **flip rate** says the same thing per image: 42.5% of the biased model's predictions
   change when only the background colour changes, against 6.9% for the balanced model.
3. **The per-group table locates it.** The biased model's worst cell is Ragdoll on green: 62.5% errors, against 1.3% for
   Birman on green. The pattern (green helps Birman, hurts Ragdoll; other colours the reverse) *is* the shortcut. The
   balanced model's rows are flat across colours. Its own weakness is a different one, also visible in the table: it
   calls 35–38% of Ragdolls "Birman" on every colour, a breed confusion, not a background effect.
4. **Grad-CAM agrees, roughly.** On Ragdolls painted green, the biased model's map for "Birman" puts 0.570 of its mass on
   the pet (pet = 0.701 of the pixels), so it is drawn *towards the background*; the balanced model's map puts 0.656 on
   the pet. And for 29 of the 80 green Ragdolls, the biased model's map for "Ragdoll" is entirely zero: no positive
   evidence anywhere. The heatmap is consistent with the shortcut, but on its own it is a weak signal (0.570 against
   0.656 is not decisive). The table and the flip rate are the evidence; the heatmap is the illustration.

## In practice

- **When to use it:** every time you ship a vision model (it is part of the P5 brief and of every model card from here
  on), and immediately when a model is "too good" for the difficulty of the task, when it fails on a new site, camera or
  season, or when Grad-CAM lands somewhere odd. Look at the 10 most confident mistakes first: they are where shortcuts
  show.
- **How to find the groups:** use any metadata you have (site, device, time of day, photographer), then cluster the
  mistakes and look at them by eye. Common shortcuts in images: background and scene (snow, water, grass), watermarks
  and text overlays, image borders and padding, scanner or camera type, image size and compression, and who took the
  photo.
- **Failure modes:**
  - *Trusting a heatmap as proof.* Grad-CAM is coarse (4×4 here) and only says *where*. Confirm with an intervention
    (change that region and measure) and a per-group table.
  - *Grad-CAM in train mode.* BatchNorm then uses batch statistics and mixes images; call `model.eval()` first.
  - *Explaining the probability instead of the logit.* The softmax gradient vanishes for confident predictions.
  - *Testing on data with the same shortcut.* An i.i.d. test set cannot detect a shortcut that is in the collection
    process. Build a test set where the suspected correlation is broken, or render counterfactuals.
  - *Only reporting the average.* The overall accuracy hid a 62.5% error group. Report the worst group too.
- **Fixes, roughly in order of cost:** fix the data (collect counter-examples: Birmans not on green); augment the
  suspected feature away (random background colour, random crops that remove a border); reweight or resample so every
  group (class × feature) has equal weight in the loss; and, as a last resort, methods that optimize the worst group
  directly (group DRO; VERIFY (as of 2026-12) current libraries). Always re-run the per-group table afterwards.
- **Defaults that work:** Grad-CAM on the last convolutional stage, for the predicted class *and* the true class of each
  mistake; a library (e.g. `pytorch-grad-cam`, VERIFY (as of 2026-12) the name and API) once you have built it once by hand;
  per-group tables for every metadata column you have, with $n$ per cell, because a cell of 5 images says little (A6.2).

## Exercises

Save your work to `my-work/D/d2_5_vision_error_analysis.md` (or `.py`) and ask for a review.

1. **By hand:** (a) Compute the Grad-CAM map (before and after dividing by the maximum) for
   $\mathbf{A}^1 = \begin{pmatrix}2 & 0 & 1\\0 & 1 & 0\\1 & 0 & 2\end{pmatrix}$, $\mathbf{A}^2 = \begin{pmatrix}0 & 1 & 0\\3 & 0 & 0\\0 & 0 & 1\end{pmatrix}$ when the network ends
   in global average pooling and a linear layer with weights $w_{c1} = 0.9$ and $w_{c2} = -0.6$ for class $c$ (use the closed form; what are $\alpha_1$, $\alpha_2$?).
   (b) What is the map for the *other* class $c'$ if $w_{c'1} = -0.9$, $w_{c'2} = 0.6$? Why can a two-class problem give an all-zero map?
   (c) A model's errors on 1,000 test X-rays: hospital A, 800 images, 24 errors; hospital B, 200 images, 46 errors. Give the
   overall and per-hospital error rates. If deployment is 50/50 between the hospitals, what error do you expect?
2. **Code:** (a) **Sanity check.** Grad-CAM should depend on what the model learned. Re-initialize `layer4` and `fc` of the
   part-1 model randomly and recompute the maps for the 6 validation images; report the correlation with the trained
   model's maps, and the share of mass on the pet. (b) **Fix the shortcut without new data.** Retrain on the *biased* set
   with each training image weighted so that the four groups (Birman/Ragdoll × green/not green) have equal total weight
   in the loss. Report accuracy with every image on every colour, the flip rate, the per-group table and the worst-group
   error, next to the lab's biased and balanced models.
3. **Think:** A pneumonia classifier trained on chest X-rays from two hospitals reaches AUC 0.93 on a held-out test set from
   the same hospitals. Most positive cases came from hospital B, which uses portable scanners that stamp a text marker in a
   corner. Grad-CAM on several positives lights up that corner. Design the investigation: which tables, which
   interventions, which new test set, and what you would change before deployment. What would you write in the model
   card's "limitations" section?

## Takeaways

1. A model learns whatever predicts the label in its training data, including shortcuts (background, markers, scanner);
   an i.i.d. test set collected the same way rewards the shortcut (biased model 0.863 against balanced 0.781).
2. Grad-CAM: $\alpha^c_k$ = average gradient of the logit $y^c$ over map $k$; map = ReLU($\sum_k \alpha^c_k \mathbf{A}^k$). For
   a ResNet's last stage it equals the class activation map, $\text{ReLU}(\sum_k w_{ck} \mathbf{A}^k)$.
3. Grad-CAM shows *where* the evidence is, coarsely, never *why*; mistakes between similar classes look the same as
   correct predictions in a heatmap.
4. The evidence for a shortcut is behavioural: break the correlation (counterfactual rendering) and measure the
   accuracy drop and the flip rate (42.5% against 6.9%).
5. A per-group table (class × suspected feature) with $n$ per cell, and the worst-group error next to the average, is
   the image version of the B4.6 audit; it found a 62.5% error group behind a 0.725 average.

**What builds on this:** P5 (Grad-CAM on correct and wrong predictions, and per-group errors in the model card);
[G2.2](../G/g2_2_clip.md) (CLIP's zero-shot classifier has its own shortcuts, including reading text in the image);
the per-group audit in every model card from here on.

**References:** R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra, "Grad-CAM: Visual Explanations from
Deep Networks via Gradient-based Localization", ICCV 2017, arXiv:1610.02391 (VERIFY link). B. Zhou, A. Khosla, A. Lapedriza,
A. Oliva, A. Torralba, "Learning Deep Features for Discriminative Localization", CVPR 2016, arXiv:1512.04150 (CAM;
VERIFY link). J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, B. Kim, "Sanity Checks for Saliency Maps",
NeurIPS 2018, arXiv:1810.03292 (VERIFY link). R. Geirhos et al., "Shortcut Learning in Deep Neural Networks", Nature
Machine Intelligence 2020, arXiv:2004.07780 (VERIFY link). S. Sagawa, P. W. Koh, T. B. Hashimoto, P. Liang,
"Distributionally Robust Neural Networks for Group Shifts", ICLR 2020, arXiv:1911.08731 (group DRO; VERIFY link).
