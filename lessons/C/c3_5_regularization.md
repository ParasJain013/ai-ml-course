# C3.5 Regularization: dropout, weight decay, early stopping

**Core** · Part C, week C3 (course week 15) · ~2 h · Lab:
[`labs/C/c3_5_regularization.py`](../../labs/C/c3_5_regularization.py)

## Why it matters

A neural network usually has far more parameters than training examples: the lab's MLP has about 670,000 parameters and
1,000 training images, and it memorizes them perfectly (training loss 0.0015) while its validation loss climbs to twice
its best value. Whenever data is limited (fine-tuning on a few thousand labelled examples, a niche classification task,
any project in this course), **regularization** decides whether you ship a model that learned the task or one that
learned the training set. The three tools in this lesson, **dropout**, **weight decay** and **early stopping**, are in nearly
every training script you will read; using them well means knowing what each does, how to set its strength on the
validation set, and what the train and validation curves are telling you.

## Prerequisite check

- Can you read a learning curve and say whether a model has high bias or high variance? If not, revisit
  [B4.5](../B/b4_5_bias_variance.md).
- Can you say what an L2 penalty adds to a loss and its gradient, and why it is a Gaussian prior on the weights? If not,
  revisit [B2.2](../B/b2_2_regularization.md).
- Can you say why a hyperparameter is chosen on the validation set and the test set is used once? If not, revisit
  [B4.3](../B/b4_3_cross_validation_tuning.md).
- Can you explain the difference between `Adam(weight_decay=...)` and `AdamW`? If not, revisit [C3.1](c3_1_optimizers.md).
- Can you save and restore a model's and optimizer's `state_dict`? If not, revisit
  [C2.3](c2_3_saving_reproducibility_devices.md).

## Intuition

**Overfitting in a network** looks the same as in B4.5, with epochs on the x-axis instead of model complexity: the
training loss keeps falling towards 0 while the validation loss reaches a minimum and then rises. Each extra epoch lets
the network fit the training set's noise more exactly, and makes it more *confident*: it pushes the predicted
probability of each training label towards 1, so on validation examples it gets wrong, it is wrong with high
confidence, and cross-entropy punishes that heavily.

**Dropout** randomly switches off a fraction $p$ of a layer's units on every training step. No unit can rely on any
particular other unit being present, so the network has to spread what it knows over many units instead of building
fragile co-adapted combinations that only fit the training set. One way to see it: every step trains a different
random "thinned" sub-network, all sharing weights; at evaluation dropout is off and the full network acts as an
average of all of them. The surviving units are scaled up by $1/(1 - p)$ during training (**inverted dropout**), so the next
layer receives the same expected input in both modes and evaluation needs no change.

**Weight decay** shrinks every weight a little towards 0 at each step. Large weights are what let a network make
extreme, confident predictions and fit sharp wiggles; a constant pull towards 0 means a weight stays large only if the
data keeps pushing it there. It is B2.2's L2 penalty, applied inside the optimizer (and, for Adam, decoupled: C3.1).

**Early stopping** watches the validation loss and keeps the weights from the best epoch. Training longer only ever
lets the weights move further from their small random starting point, so stopping early limits how far they get, which
acts like a penalty on large weights. It is also the cheapest of the three: it saves compute.

> **Bridge:** early stopping with "restore best" is a deployment pipeline that keeps the last version that passed its
> health checks and rolls back to it when the newer ones get worse. **Where it breaks:** a rollback reacts to failures
> in production; early stopping reacts to the *validation* set, which you then used to make a decision, so the
> validation score at the chosen epoch is optimistic and still needs an untouched test set.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{a}$ | a layer's activations for one example | `(h,)` |
| $p$ | dropout probability: the chance each unit is zeroed | scalar in $[0, 1)$ |
| $\mathbf{r}$ | dropout mask, entries $r_j \sim \text{Bernoulli}(1 - p)$ (1 with probability $1 - p$, else 0), independent, redrawn every step | `(h,)` of 0/1 |
| $\tilde{\mathbf{a}}$ | the activations after dropout | `(h,)` |
| $\boldsymbol{\theta}$ | all weights, $\mathbf{g}_t$ the data gradient at step $t$ | — |
| $\lambda$, $\eta$ | weight-decay strength and learning rate | scalars |
| $t$ | step; $E$ epochs; patience $P$ (epochs without improvement before stopping) | ints |

**Inverted dropout.** In training, $\tilde{a}_j = r_j\,a_j/(1 - p)$; in evaluation, $\tilde{a}_j = a_j$. The expectation over the mask, in training:

$$\mathbb{E}[\tilde{a}_j] = (1 - p)\cdot\frac{a_j}{1 - p} + p \cdot 0 = a_j.$$

So the next layer sees the same input *on average* in both modes. The noise dropout adds:

$$\mathbb{E}[\tilde{a}_j^2] = (1 - p)\frac{a_j^2}{(1 - p)^2} = \frac{a_j^2}{1 - p}, \qquad \operatorname{Var}[\tilde{a}_j] = \frac{a_j^2}{1 - p} - a_j^2 = a_j^2\,\frac{p}{1 - p}.$$

For $p = 0.5$ the standard deviation equals $\lvert a_j\rvert$: very noisy, which is why dropout makes training loss noisier and slower to fall.
(The original 2014 version did not scale in training and instead multiplied the weights by $1 - p$ at test time; the
two are equivalent in expectation. Every modern library uses the inverted form.)

**Weight decay** as an L2 penalty: minimizing $\mathcal{L}(\boldsymbol{\theta}) + \frac{\lambda}{2}\lVert\boldsymbol{\theta}\rVert^2$ adds $\lambda\boldsymbol{\theta}$ to the gradient, and an SGD step becomes

$$\boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \eta(\mathbf{g}_t + \lambda\boldsymbol{\theta}_{t-1}) = (1 - \eta\lambda)\,\boldsymbol{\theta}_{t-1} - \eta\,\mathbf{g}_t.$$

Every step multiplies the weights by $1 - \eta\lambda$ before the data's update. With no data gradient, after $t$ steps a weight is $(1 - \eta\lambda)^t \approx e^{-\eta\lambda t}$
of its value: it halves after about $\ln 2/(\eta\lambda)$ steps. That product $\eta\lambda$, not $\lambda$ alone, is the strength per step. For AdamW the
decoupled form above applies exactly (C3.1); in the B2.2 reading, $\lambda$ is the precision of a Gaussian prior on each weight.

**Early stopping** with patience $P$: after each epoch compute the validation loss $v_e$; keep the best value $v^*$ and its epoch $e^*$;
if $v_e < v^*$ (optionally by at least a margin `min_delta`) update both and save the weights; otherwise count one epoch
without improvement; stop after $P$ such epochs in a row and restore the weights from $e^*$. For gradient descent on a
quadratic loss started near 0, stopping after $t$ steps behaves approximately like L2 regularization with $\lambda \approx 1/(\eta t)$: fewer
steps, stronger regularization (Goodfellow, Bengio and Courville, 2016, §7.8; stated, not derived here). That is why
early stopping and weight decay partly overlap, and why stacking all three regularizers can overshoot.

## Worked example by hand

**Dropout.** Activations $\mathbf{a} = (2, 4, 6, 8)$, $p = 0.5$, and one draw of the mask $\mathbf{r} = (1, 0, 1, 1)$: $\tilde{\mathbf{a}} = (2, 0, 6, 8)/0.5 = (4, 0, 12, 16)$. This draw's
sum is $32$ against the input's $20$; another draw, say $(0, 1, 0, 1)$, gives $(0, 8, 0, 16)$, sum $24$. Each draw is off, but the expectation of
every unit is its input: unit 1 is $4$ with probability $0.5$ and $0$ otherwise, mean $2$. Its variance is $a^2\,p/(1 - p) = 4 \times 1 = 4$; for the four units,
$(4, 16, 36, 64)$.

**Weight decay.** $\theta = 1$, data gradient $g = 0.2$, $\eta = 0.1$, $\lambda = 0.01$. L2 through the gradient: $1 - 0.1 \times (0.2 + 0.01 \times 1) = 1 - 0.021 = 0.979$. Decay then
step: $(1 - 0.001) \times 1 - 0.1 \times 0.2 = 0.999 - 0.02 = 0.979$. Identical for plain SGD, as the algebra says.

**Early stopping**, patience 2, validation losses by epoch $0.90, 0.70, 0.60, 0.62, 0.58, 0.61, 0.63, 0.65$:

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| $v_e$ | 0.90 | 0.70 | 0.60 | 0.62 | 0.58 | 0.61 | 0.63 |
| best so far ($e^*$) | 0.90 (1) | 0.70 (2) | 0.60 (3) | 0.60 (3) | 0.58 (5) | 0.58 (5) | 0.58 (5) |
| epochs without improvement | 0 | 0 | 0 | 1 | 0 | 1 | 2 → stop |

Training stops after epoch 7 and the weights of epoch 5 are restored. Epoch 4's rise did not stop training because patience
2 tolerates one bad epoch; with patience 1 the run would have stopped at epoch 4 and missed epoch 5's improvement.

```text
== worked example: by hand ==
x [2.0, 4.0, 6.0, 8.0], mask [1, 0, 1, 1], p 0.5: output [4.0, 0.0, 12.0, 16.0]
expected output (1 - p) * x / (1 - p) = [2.0, 4.0, 6.0, 8.0]; variance x^2 p / (1 - p) = [4.0, 16.0, 36.0, 64.0]
SGD step, L2 in the gradient: 0.9790;  decay then step: 0.9790
val losses [0.9, 0.7, 0.6, 0.62, 0.58, 0.61, 0.63, 0.65], patience 2: stop after epoch 7, restore epoch 5 (val loss 0.58)
```

## Key plot

![Four panels of training and validation loss over 60 epochs on 1,000 images. Baseline: training loss falls to 0 while validation loss bottoms at 0.62 around epoch 8 and rises to 1.29. Dropout 0.5: validation ends at 0.81. Weight decay 10: training loss stays near 0.5 and validation near 0.69, a gap of 0.21. Early stopping: training stops at epoch 13 and the weights of epoch 8 are used, validation 0.62](img/c3_5_regularization_curves.png)

The deep-learning version of B4.5's learning curve, with training time on the x-axis. Without regularization the gap
between the curves grows for 50 epochs. Dropout slows the growth; weight decay stops it by keeping the training loss
from reaching 0; early stopping simply takes the weights from before the gap opened. The training loss here is measured
in eval mode on the training set after each epoch, so it is comparable with the validation loss (C2.2's running
training loss would include dropout's noise).

## From scratch in NumPy

**Inverted dropout** is three lines:

```python
def dropout(X, p, rng, training):
    if not training or p == 0.0:
        return X
    mask = rng.random(X.shape) >= p                      # True (kept) with probability 1 - p
    return X * mask / (1 - p)
```

`rng.random` draws uniform numbers in $[0, 1)$; each is $\ge p$ with probability $1 - p$. The check runs the same four activations
through 200,000 independent masks: the mean of each unit's outputs must equal its input (the standard error of a mean of
200,000 draws with variance at most 64 is $8/\sqrt{200{,}000} = 0.018$, so a tolerance of 0.1 is safe), and the variances must match
$a^2p/(1 - p)$. `nn.Dropout` cannot be matched mask for mask (PyTorch draws its own random numbers), so it is checked the way
the lesson defines it: about half the entries zeroed, every survivor exactly $a/(1 - p)$, and the identity in eval mode.

```text
== from scratch: inverted dropout ==
200000 masks: mean output [2.002, 4.0, 5.987, 8.0] (input [2.0, 4.0, 6.0, 8.0])
  variance [4.0, 16.0, 36.0, 64.0] (predicted [4.0, 16.0, 36.0, 64.0]); fraction zeroed 0.5001
expected activation unchanged: OK
eval mode is the identity: OK
nn.Dropout(p=0.5), train mode: fraction zeroed 0.4999, survivors = x / (1 - p): OK; mean output [2.005, 3.977, 6.003, 8.025]
nn.Dropout, eval mode: identity: OK
```

## With PyTorch

**The setup.** 1,000 Fashion-MNIST training images (about 100 per class), the C2.2 validation images, and 2,000 images
from the official test split used once at the end. A `784 → 512 → 512 → 10` MLP (669,706 parameters: $784 \times 512 + 512$, $512 \times 512 + 512$ and $512 \times 10 + 10$) trained with AdamW at
learning rate $10^{-3}$, batch 64, for 60 epochs; every run starts from the same weights and sees the same batches.

```python
nn.Sequential(nn.Flatten(),
              nn.Linear(784, 512), nn.ReLU(), nn.Dropout(p),
              nn.Linear(512, 512), nn.ReLU(), nn.Dropout(p),
              nn.Linear(512, 10))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd)
```

Dropout goes after the activation of hidden layers, never on the output logits. **Early stopping** saves the best epoch
with C2.3's atomic `save_checkpoint` (model and optimizer; no RNG states, since this checkpoint is only restored to use the
model, not to resume) and restores it with `load_checkpoint` after the patience runs out. Weight decay's strength is a
hyperparameter, so it is chosen on the validation set from a grid; the best value is at the grid's interior (10.0), not
at an edge (B4.3).

```text
== data: 1,000 Fashion-MNIST training images ==
train 1000, val 1000, test 2000; train class counts [113, 99, 98, 86, 102, 94, 104, 97, 94, 113]

== overfitting and three regularizers ==
weight decay grid [0.3, 1.0, 3.0, 10.0, 30.0]: final val losses [1.0733, 1.1135, 0.743, 0.6872, 0.9937] -> chosen 10.0
baseline                   epochs run 60, weights from epoch 60: train loss 0.0015  val loss 1.2904  gap 1.2888  val acc 0.8040
dropout 0.5                epochs run 60, weights from epoch 60: train loss 0.0768  val loss 0.8107  gap 0.7340  val acc 0.8040
weight decay 10.0          epochs run 60, weights from epoch 60: train loss 0.4795  val loss 0.6872  gap 0.2077  val acc 0.7790
early stopping, patience 5 epochs run 13, weights from epoch  8: train loss 0.3618  val loss 0.6165  gap 0.2547  val acc 0.8010
all three                  epochs run 21, weights from epoch 16: train loss 0.6123  val loss 0.7314  gap 0.1191  val acc 0.7460
baseline: lowest val loss 0.6165 at epoch 8 (val acc 0.8010); at epoch 60: val loss 1.2904, val acc 0.8040

== test set, once ==
baseline                   test loss 1.2748  test acc 0.8095
dropout 0.5                test loss 0.7570  test acc 0.8080
weight decay 10.0          test loss 0.6534  test acc 0.7720
early stopping, patience 5 test loss 0.5856  test acc 0.7905
all three                  test loss 0.6998  test acc 0.7570
```

How to read these numbers:

1. **Weight decay 10 is not a typo.** AdamW's strength per step is $\eta\lambda = 10^{-3} \times 10 = 0.01$: each step shrinks every weight by 1%. Over
   960 steps that is a strong pull, which is what 1,000 images need. The usual $0.01$–$0.1$ is for large datasets and long runs
   (C3.1: the same number means different things in different setups).
2. **Loss improved a lot; accuracy did not.** Every regularizer cut the validation and test loss (1.27 → 0.59–0.76 on test),
   but test accuracy stayed between 76% and 81%. A 95% interval for an accuracy of 80% on 2,000 images is about $\pm1.8$ points
   (A6.2), so the accuracy differences are mostly noise. What the baseline got wrong was its *confidence*: by epoch 60 it
   assigns near-certain probabilities, including to its mistakes, and cross-entropy charges $-\log p_{\text{true}}$ for those. A
   regularized model is better calibrated, which matters whenever its probabilities are used (thresholds, B4.1;
   ranking; anything downstream).
3. **Early stopping matched the best epoch of the baseline exactly** (0.6165 at epoch 8, after 13 epochs instead of 60): it
   is the same model, found automatically and with a fifth of the compute.
4. **The regularizers overlap.** "All three", each at the strength chosen *alone*, over-regularizes: the highest training
   loss and the lowest validation accuracy of the five. Strengths chosen separately must be re-tuned together.
5. The validation loss at the restored epoch (0.6165) is an optimistic estimate, because that epoch was chosen to minimize
   it; the test loss (0.5856, lower here by chance) is the honest one.

## In practice

- **When to use it:**
  - *Early stopping:* almost always: it costs nothing and saves compute. Keep a "best" checkpoint next to the "latest"
    (C2.3) and use a patience of 5–20 epochs, longer for noisy validation curves and with learning-rate schedules
    (C3.2), whose validation loss often keeps improving late.
  - *Weight decay:* with AdamW in nearly every model; tune $\lambda$ on a log grid with the validation set.
  - *Dropout:* in MLPs and the fully connected heads of CNNs ($p$ 0.1–0.5), and in transformers ($p \approx 0.1$ on attention weights
    and residual branches, F1.2). Less useful in convolutional layers (neighbouring pixels carry the same information)
    and often turned off when pretraining very large models on huge datasets, where overfitting is not the problem.
  - *Other regularizers you will meet:* data augmentation (D2.2), usually the strongest of all for images; **label
    smoothing** (C1.4), `nn.CrossEntropyLoss(label_smoothing=0.1)`, which stops the model from pushing probabilities to 1
    (PyTorch spreads $\varepsilon$ uniformly over all $K$ classes, so the true class gets $1 - \varepsilon + \varepsilon/K$; VERIFY (as of 2026-11), torch 2.14.1); and more data, which beats
    all of them.
- **Failure modes:**
  - *Dropout left on at evaluation* (C2.2): noisy, usually worse validation scores. Evaluate the same model twice; the
    numbers must be identical.
  - *Comparing training and validation loss measured differently*: the running training loss includes dropout's noise
    and is measured on a moving model. For a learning curve, evaluate the training set in eval mode.
  - *Early stopping on accuracy with a small validation set*: accuracy moves in steps of $1/n$ and plateaus; stop on the
    validation loss (or a smoothed metric) and report accuracy.
  - *Stopping on the test set*, or tuning dropout and weight decay on it: the reported test score is then a validation
    score, optimistic by an unknown amount.
  - *Weight decay on biases and normalization parameters*: exclude them (C3.1, C3.4).
  - *Regularizing an underfitting model*: if the training loss is still high, regularization makes it worse (B4.5).
    Check the training curve first.
- **Defaults that work:** AdamW with `weight_decay` 0.01–0.1 for large datasets (tune upwards for small ones); dropout 0.1
  (transformers) to 0.5 (wide MLP heads); early stopping on validation loss with patience 5–10 and restore-best; regularize
  only after confirming the model *can* overfit the training set. PyTorch: `nn.Dropout(p=0.5)` default (VERIFY (as of
  2026-11), torch 2.14.1).

## Exercises

Save your work to `my-work/C/c3_5_regularization.md` (or `.py`) and ask for a review.

1. **By hand:** (a) Activations $\mathbf{a} = (5, 0, 10, 2.5)$ after a ReLU, dropout $p = 0.2$, mask $(1, 1, 0, 1)$. Compute the output, and the
   expectation and variance of unit 3's output over masks. A colleague implements dropout *without* the $1/(1 - p)$ scaling
   and forgets the test-time correction: by what factor does the expected input to the next layer differ between
   training and evaluation? (b) SGD with $\eta = 0.01$, $\lambda = 5 \times 10^{-4}$ (a classic CNN setting): the per-step shrink factor, and how many steps
   with zero data gradient halve a weight. Repeat for AdamW with $\eta = 10^{-3}$, $\lambda = 0.1$. (c) Validation losses by epoch: $1.00, 0.80, 0.72,
   0.715, 0.70, 0.705, 0.69, 0.71, 0.72, 0.73$. With patience 3, at which epoch does training stop and which epoch's weights are
   restored, (i) with no margin and (ii) with `min_delta = 0.01` (an improvement counts only if $v_e < v^* - 0.01$)?
2. **Code:** Write an `EarlyStopping` class (`patience`, `min_delta`, a `step(val_loss, model) -> bool` method that returns `True` when
   training should stop, and a `restore(model)` method that keeps the best weights in memory with `copy.deepcopy` of the
   `state_dict`), and test it against your answers to exercise 1(c). Then use the lab's dropout model on 1,000 images for
   **Monte Carlo dropout**: keep dropout *on* at test time, average the softmax probabilities of 30 forward passes per
   validation image, and compare its validation loss and accuracy with ordinary eval mode. Finally, check whether the
   spread of the 30 predictions (for example the standard deviation of the predicted class's probability) is larger for
   the images the model gets wrong.
3. **Think:** A colleague's training script uses the test set for early stopping and for choosing dropout and weight
   decay, then reports test accuracy at the restored epoch as "the accuracy we expect in production". The test set has
   2,000 images and the reported accuracy is 91.0%. What is wrong, in which direction is the number biased and roughly
   how much could it matter, how would you restructure the data and the procedure, and what would you monitor after
   deployment to know whether the model generalizes?

## Takeaways

1. Overfitting in a network shows up as a widening gap between training and validation loss over epochs, mostly as
   overconfidence: validation loss can double while accuracy barely moves.
2. Inverted dropout zeroes each unit with probability $p$ and scales survivors by $1/(1 - p)$, so the expected activation is unchanged
   and evaluation is the identity; the added variance is $a^2p/(1 - p)$.
3. Weight decay multiplies every weight by $1 - \eta\lambda$ each step; its strength per step is $\eta\lambda$, so its $\lambda$ must be tuned for the
   learning rate, the optimizer and the size of the data.
4. Early stopping keeps the weights of the best validation epoch (patience, restore-best, a saved checkpoint); it acts
   like an L2 penalty that weakens the longer you train, and it saves compute.
5. Regularizers overlap: strengths chosen one at a time over-regularize when combined. Tune them on the validation set
   and report the test set once.

**What builds on this:** [C4.3](c4_3_debugging_training.md) (reading train and validation curves to debug runs);
[D2.2](../D/d2_2_data_augmentation.md) (data augmentation, the strongest regularizer for images);
[F1.2](../F/f1_2_transformer_block.md) (dropout in the transformer block); [F1.4](../F/f1_4_small_gpt.md) (AdamW weight decay
and early stopping for a small GPT); every later project (early stopping with a best checkpoint).

**References:** N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, R. Salakhutdinov, "Dropout: A Simple Way to Prevent
Neural Networks from Overfitting", *Journal of Machine Learning Research* 15, 2014. I. Goodfellow, Y. Bengio, A.
Courville, *Deep Learning*, MIT Press, 2016, chapter 7 (free online; VERIFY link: https://www.deeplearningbook.org/). Y.
Gal, Z. Ghahramani, "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning", ICML 2016,
arXiv:1506.02142 (Monte Carlo dropout; VERIFY link). I. Loshchilov, F. Hutter, "Decoupled Weight Decay Regularization",
ICLR 2019, arXiv:1711.05101 (VERIFY link). L. Prechelt, "Early Stopping — But When?", in *Neural Networks: Tricks of the
Trade*, 1998.
