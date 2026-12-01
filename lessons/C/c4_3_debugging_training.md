# C4.3 Debugging training runs: overfit one batch, read loss curves, watch gradient norms, the common bugs

**Core** · Part C, week C4 (course week 16) · ~3 h · Lab:
[`labs/C/c4_3_debugging_training.py`](../../labs/C/c4_3_debugging_training.py)

## Why it matters

A bug in ordinary code usually crashes. A bug in a training loop usually does not: the loop runs, the loss goes down a
bit, a number comes out, and the model is quietly 5 points worse than it should be, or learns nothing while looking
busy. Neural network training "fails silently", in Karpathy's phrase. The defence is a short, fixed routine: check the
starting loss, overfit one batch, log gradient norms, and read the loss curves like a dashboard. This lesson teaches
that routine and then gives you eight broken runs to diagnose. "Your loss is flat / NaN / falling on train and rising on
validation: what do you do?" is one of the most common deep learning interview questions, and checkpoint CP3 tests it.

## Prerequisite check

- Can you say what `opt.zero_grad()`, `model.train()`, `model.eval()` and `torch.no_grad()` each do, and what breaks if each
  is missing? If not, revisit [C2.2](c2_2_dataset_dataloader_training_loop.md).
- Can you write cross-entropy from logits and say why the loss of a uniform guess over $K$ classes is $\ln K$? If not, revisit
  [C1.4](c1_4_stable_softmax_cross_entropy.md).
- Can you predict the shape of `a - b` for `a` of shape `(3, 1)` and `b` of shape `(3,)`? If not, revisit
  [A1.2](../A/a1_2_numpy_arrays.md).
- Can you say what a learning rate that is too high does to a loss curve, and what the LR range test is? If not, revisit
  [C3.2](c3_2_lr_schedules.md).
- Can you name three ways validation data leaks into training, and read a training/validation curve for over- and
  underfitting? If not, revisit [B1.4](../B/b1_4_data_leakage.md) and [B4.5](../B/b4_5_bias_variance.md).

## Intuition

**Make the bugs loud.** Since training bugs do not crash, you add checks that turn them into visible numbers early,
before an expensive run. Four checks catch most of them:

1. **The starting loss.** A freshly initialized classifier outputs logits near zero, so it predicts roughly $1/K$ for every
   class and its cross-entropy is $\ln K$ (2.303 for 10 classes). A starting loss of 15, or of 0.01, means something is wrong
   before a single update: the initialization, the loss, or the labels.
2. **Overfit one batch.** Take one batch of 16–64 examples and train on it alone for a few hundred steps. A working model
   and loop drive the loss to almost zero and the accuracy on that batch to 100%; the model has enough capacity to memorize 32
   examples. If it cannot, the bug is in the model, the loss or the loop, and no amount of data or tuning will help.
   This is a unit test for the training code.
3. **Gradient norms per layer.** The size of each layer's gradient, logged every step. Healthy runs have norms that
   are roughly stable, of a similar order across layers. Zero means a layer is disconnected or dead; steadily growing
   means accumulation or divergence; tiny in the early layers and large in the late ones means vanishing gradients
   (C3.3).
4. **The update-to-weight ratio.** How much each step changes a layer's weights, relative to their size:
   $\lVert\Delta\mathbf{W}\rVert/\lVert\mathbf{W}\rVert$. Around $10^{-3}$ per step is a common rule of thumb for a healthy rate (VERIFY: a heuristic from Stanford's CS231n notes,
   not a law; Adam and SGD differ). Much larger and the rate is too high; exactly zero and the layer is not being updated.

**Then read the curves.** A loss curve is a dashboard with a small number of recognizable shapes. Most bugs map to one
of them, and the checks above tell the candidates apart:

| What you see | Likely causes | How to tell them apart |
|---|---|---|
| Flat at $\ln K$ from the start | learning rate far too low; labels not aligned with inputs; network dead (all ReLUs off); parameters not in the optimizer; softmax applied twice | overfit one batch; gradient norms (zero?); update ratio (zero?); dead-unit count |
| Rises, explodes, or becomes NaN | learning rate too high; gradients accumulating (`zero_grad` missing); `log(0)`, `sqrt(0)` or division by 0 in the loss; float16 overflow (C4.2) | gradient norm growing steadily (accumulation) or spiking (rate); `detect_anomaly` for NaN |
| Train falls, validation rises | overfitting (C3.5) | is it gradual and after a few epochs? Then regularize or stop early |
| Validation better than train, or validation far better than test | dropout in the train loss (a small gap is normal); validation data in the training set | test on a held-out set nobody touched; count examples per epoch |
| Validation numbers change when nothing changed | `model.eval()` not called (dropout or BatchNorm still in train mode) | evaluate the same model twice |
| Loss falls but stops at a floor above zero that the overfit test cannot beat | wrong loss for the output (softmax twice, shapes broadcasting, wrong target encoding) | compute the loss's theoretical floor; check shapes and warnings |

> **Bridge:** this is the debugging discipline you already use for a flaky service: health checks before traffic (the
> starting loss), a unit test of the smallest working path (overfit one batch), metrics on every component
> (per-layer gradient norms) and dashboards with known failure shapes (loss curves). **Where it breaks:** a failing
> service returns errors; a failing training run returns plausible numbers. There is no 500 status code for "the labels
> were shuffled", so the checks must be designed to produce a number you can compare with an expected value.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $K$ | number of classes | int |
| $\mathbf{z}$ | logits of one example | `(K,)` |
| $\mathbf{q}$ | a probability vector fed (by mistake) into cross-entropy | `(K,)` |
| $\mathbf{g}^{[l]}$ | gradient of layer $l$'s parameters, flattened into one vector | `(P_l,)` |
| $\lVert\mathbf{g}\rVert$ | global gradient norm, $\sqrt{\sum_l \lVert\mathbf{g}^{[l]}\rVert^2}$ | scalar |
| $c$ | clipping threshold (`max_norm`) | scalar |
| $\mathbf{p}$, $\mathbf{t}$ | predictions and targets of a regression | `(n, 1)` and `(n,)` |

**The starting loss.** With all logits equal, softmax gives $p_k = e^{z}/\sum_{j=1}^{K} e^{z} = 1/K$, and the cross-entropy of the true class is $-\log(1/K) = \ln K$. Small random
logits give a value slightly above it (the lab's healthy run starts at 2.310 against $\ln 10 = 2.3026$). For a binary problem
with a positive rate $\pi$, a bias initialized to 0 gives $\ln 2 = 0.693$; a bias initialized to the log-odds $\log\frac{\pi}{1-\pi}$ starts at the
entropy of the labels, $-\pi\log\pi - (1 - \pi)\log(1 - \pi)$, and saves the first few hundred steps of learning the base rate.

**Softmax before cross-entropy.** `nn.CrossEntropyLoss` expects logits and applies `log_softmax` itself (C1.4). Feeding it probabilities
$\mathbf{q}$ instead computes

$$\ell = -\log\frac{e^{q_y}}{\sum_{j=1}^{K} e^{q_j}} = -q_y + \log\sum_{j=1}^{K} e^{q_j}.$$

Every $q_j$ is between 0 and 1, so the best the model can do is $\mathbf{q}$ = one-hot of the true class $y$: $q_y = 1$ and the other $K - 1$ entries 0. Then
$\sum_j e^{q_j} = e^1 + (K - 1)e^0 = e + K - 1$, and

$$\ell_{\min} = \log(e + K - 1) - 1.$$

For $K = 10$: $\log(11.718) - 1 = 1.461$. The loss can never fall below that, however long you train. It also *starts* at $\ln K$ ($\mathbf{q}$ uniform
gives equal "logits" $1/K$), so the starting-loss check does not catch it. And the gradient is small: it passes through
softmax's derivative, whose entries $q_j(\delta_{jk} - q_k)$ are at most $1/4$ in size, so the logits learn slowly.

**The `(n, 1)` versus `(n,)` broadcasting bug.** A model's head outputs $\mathbf{p}$ of shape `(n, 1)`; the targets $\mathbf{t}$ have shape `(n,)`. Broadcasting
(A1.2) turns `p - t` into an `(n, n)` matrix whose entry $(i, j)$ is $p_i - t_j$. The "MSE" is the mean over all $n^2$ entries:

$$\mathcal{L}_{\text{bug}} = \frac{1}{n^2}\sum_{i=1}^{n}\sum_{j=1}^{n}(p_i - t_j)^2.$$

Differentiate with respect to one prediction $p_i$: only row $i$ contains it, so

$$\frac{\partial\mathcal{L}_{\text{bug}}}{\partial p_i} = \frac{2}{n^2}\sum_{j=1}^{n}(p_i - t_j) = \frac{2}{n}\,(p_i - \bar{t}),$$

where $\bar{t}$ is the mean target. It is zero when $p_i = \bar{t}$ for *every* $i$: the loss is minimized by predicting the mean for every
example, whatever its input. The minimum value is $\frac{1}{n}\sum_j(t_j - \bar{t})^2$, the biased variance of the targets, which is exactly the
loss of the "predict the mean" baseline. A model with this bug can look like it is training (the loss falls from its
start to the variance) and then sits there. PyTorch's `mse_loss` warns ("Using a target size … that is different to the
input size"); read your warnings.

**Gradients without `zero_grad()`.** `backward()` *adds* into `.grad` (C2.1). Without zeroing, after $t$ steps the gradient the optimizer
uses is $\mathbf{g}_1 + \mathbf{g}_2 + \dots + \mathbf{g}_t$. Even when individual gradients are well behaved, the sum's norm grows with $t$ while they point
in similar directions, so the effective step grows every step until the run diverges.

**Gradient norm and clipping.** The global norm treats all parameters as one long vector:
$\lVert\mathbf{g}\rVert = \sqrt{\sum_l \lVert\mathbf{g}^{[l]}\rVert^2}$. Clipping by norm rescales the whole gradient when it is too long:

$$\mathbf{g} \leftarrow \mathbf{g}\cdot\min\!\Big(1, \frac{c}{\lVert\mathbf{g}\rVert}\Big).$$

It keeps the direction and caps the step's size. It is a safety net against a rare huge gradient (a bad batch, an
early spike); it does not fix a learning rate that is too high on every step, a bad initialization, or a NaN.

## Worked example by hand

1. **Starting loss.** $K = 3$: $\ln 3 = 1.0986$. $K = 10$: $\ln 10 = 2.3026$.
2. **Softmax twice, floor.** $K = 3$: $\log(e + 2) - 1 = \log(4.7183) - 1 = 1.5514 - 1 = 0.5514$. $K = 10$: $\log(e + 9) - 1 = \log(11.7183) - 1 = 2.4612 - 1 = 1.4612$.
3. **Broadcasting.** $\mathbf{p} = (1, 2, 3)$ as shape `(3, 1)`, $\mathbf{t} = (1, 2, 6)$ as shape `(3,)`.
   - Correct MSE: $\frac{(1-1)^2 + (2-2)^2 + (3-6)^2}{3} = \frac{9}{3} = 3$.
   - `p - t` is `(3, 3)`. Its squares, row $i$ = prediction $p_i$, column $j$ = target $t_j$:

     | | $t_1 = 1$ | $t_2 = 2$ | $t_3 = 6$ |
     |---|---|---|---|
     | $p_1 = 1$ | 0 | 1 | 25 |
     | $p_2 = 2$ | 1 | 0 | 16 |
     | $p_3 = 3$ | 4 | 1 | 9 |

     Sum $= 57$; mean over 9 entries $= 6.3333$.
   - At $p_i = \bar{t} = 3$ for all $i$: each row is $(4, 1, 9)$, so the loss is $14/3 = 4.6667$, the biased variance of $\mathbf{t}$.
   - At the *perfect* prediction $\mathbf{p} = \mathbf{t}$: rows $(0, 1, 25)$, $(1, 0, 16)$, $(25, 16, 0)$, sum 84, mean $9.3333$. The bug's loss prefers the useless constant
     (4.67) to the perfect model (9.33).
4. **Clipping.** $\mathbf{g} = (3, 4)$, $\lVert\mathbf{g}\rVert = 5$, $c = 1$: $\mathbf{g} \leftarrow (3, 4) \times 1/5 = (0.6, 0.8)$.
5. **No `zero_grad`.** One parameter, constant gradient 1, plain SGD, $\eta = 0.1$. The stored gradient is 1, 2, 3, 4 at steps 1–4, so the steps
   are 0.1, 0.2, 0.3, 0.4 and $\theta$ goes $0 \to -0.1 \to -0.3 \to -0.6 \to -1.0$. With `zero_grad()` it would be at $-0.4$. Step $t$ is $t$ times too big.

```text
== worked example by hand ==
starting loss with uniform predictions: K=3 -> ln 3 = 1.0986; K=10 -> ln 10 = 2.3026
softmax before cross-entropy, K=3: lowest reachable loss ln(e + 2) - 1 = 0.5514
softmax before cross-entropy, K=10: lowest reachable loss ln(e + 9) - 1 = 1.4612
(p - t) has shape (3, 3)
correct MSE 3.0000; broadcast 'MSE' 6.3333
broadcast loss at p = mean(t) = 3.0: 4.6667 (the biased variance of t); at the perfect p = t: 9.3333
clip g = (3, 4) to norm 1: [0.6, 0.8]
no zero_grad, constant gradient 1, lr 0.1: theta after each step [-0.1, -0.3, -0.6, -1.0] (with zero_grad: -0.4 after 4)
```

## Key plot

![Nine panels of loss and gradient norm against step: a healthy run, then eight runs labelled A to H with one planted bug each; one explodes in the first steps then flattens, one stays at ln 10, one rises steadily with a growing gradient norm, one has a gradient norm that grows smoothly to 100 while the loss falls, one regression run sits at the variance of the target](img/c4_3_bug_zoo.png)

Top left is what normal looks like: the training loss (blue, a 10-step average) falls fast then slowly, the validation
loss (orange) follows it, the gradient norm (green) is noisy but stable around 1. The other eight panels are the bug zoo
below. Before you read further, look for which panels have a flat loss, a growing gradient norm, a validation loss
that rises from the first epoch, and a loss that sits on a floor.

## From scratch in NumPy

**A gradient-norm logger with hooks.** `register_post_accumulate_grad_hook(fn)` calls `fn(p)` right after `backward()` has accumulated `p.grad`, so
the hook sees exactly what the optimizer will use (including the accumulated sum if `zero_grad` is missing). The logger
sums squared norms per layer during the backward pass and closes the step after it:

```python
class GradNormLogger:
    def __init__(self, model):
        self.history, self._sq = {}, {}
        for name, module in model.named_modules():
            params = list(module.parameters(recurse=False))
            if params:
                self.history[name] = []
                for p in params:
                    p.register_post_accumulate_grad_hook(self._hook(name))
    def _hook(self, name):
        def hook(p):
            self._sq[name] = self._sq.get(name, 0.0) + p.grad.detach().pow(2).sum().item()
        return hook
    def step(self):                                # call once per step, after backward()
        for name in self.history:
            self.history[name].append(math.sqrt(self._sq.get(name, 0.0)))
        self._sq = {}
```

(The `.item()` in the hook synchronizes on a GPU, C4.1; for long GPU runs, log every 10–100 steps or keep the sums on
the device.)

**Clipping from scratch**, the formula above in four lines, checked against `torch.nn.utils.clip_grad_norm_` (the scale factor is
computed in float64 here and in float32 by PyTorch, hence a tolerance of $10^{-5}$):

```python
def clip_grad_norm(params, max_norm):
    total = math.sqrt(sum(p.grad.pow(2).sum().item() for p in params))
    scale = max_norm / (total + 1e-6)
    if scale < 1:
        for p in params: p.grad.mul_(scale)
    return total
```

```text
== gradient-norm logger: one step, checked against torch ==
layer 0: grad norm 1.1132
layer 3: grad norm 0.6165
total from the logger 1.272524; torch.nn.utils.get_total_norm 1.272521
matches torch: OK

== gradient clipping, from scratch versus torch ==
norm before 1.2725 (torch 1.2725); after clipping to 0.5: 0.5000
matches torch.nn.utils.clip_grad_norm_: OK
```

Layers 0 and 3 are the two `nn.Linear`s of `Sequential(Linear, ReLU, Dropout, Linear)`; ReLU and Dropout have no parameters.
Check the total by hand: $\sqrt{1.1132^2 + 0.6165^2} = \sqrt{1.2392 + 0.3801} = 1.2725$.

**Overfit one batch.** 32 training images, Adam at $10^{-3}$, 200 steps:

```text
== overfit one batch ==
step   0: loss 2.2928
step  25: loss 0.2729
step  50: loss 0.0400
step 100: loss 0.0092
step 200: loss 0.0030
accuracy on the batch it was trained on: 1.00 (a healthy model and loop memorize it)
```

It starts at $\approx\ln 10$ and goes to about zero. Turn dropout and augmentation off for this test if they stop the loss reaching
zero (here dropout 0.2 does not). This test catches bugs that stop learning altogether (the loss, the model, the
optimizer); it does *not* catch bugs that only show on unseen data, like a leak or a missing `model.eval()`. That is why
you need all four checks.

## With PyTorch

**The library tools.** `torch.nn.utils.get_total_norm(grads)` computes the global norm (the lab checked the logger against it);
`torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)` clips in place and returns the norm *before* clipping, so it doubles as a logger.
The usual place is between `backward()` and `step()`:

```python
loss.backward()
grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # log grad_norm too
opt.step()
```

**`torch.autograd.set_detect_anomaly(True)`** checks every backward function's output for NaN and raises an error naming the
first one that produced it, with the traceback of the *forward* operation that created it. It slows training several
times, so turn it on only to hunt a NaN. The lab's example is a mean pairwise distance that includes each point's
distance to itself: $\sqrt{0} = 0$ is fine going forward, but the derivative of $\sqrt{x}$ is $1/(2\sqrt{x})$, infinite at 0, and the chain rule then
multiplies $\infty$ by the zero difference, giving NaN:

```text
== anomaly detection ==
loss 1.5700 (finite); gradient has NaN: True
detect_anomaly: Function 'PowBackward0' returned nan values in its 0th output.
with + 1e-12 inside the sqrt: loss 1.5700; gradient has NaN: False
```

The loss is finite; only the gradient is NaN, and one optimizer step later every weight is NaN. The error names
`PowBackward0` (the `pow(2)` that received the infinite gradient from the `sqrt`). The fix is a small constant inside the square root, or
masking the diagonal *before* the square root.

### The bug zoo

The lab trains the MLP (784 → 256 → ReLU → Dropout 0.2 → 10, SGD with momentum 0.9, $\eta = 0.05$, batch 64, 8 epochs) on 4,000
Fashion-MNIST images with 1,000 validation and 1,000 test images, and records everything above. Read the healthy
references first; they are what normal looks like on these two tasks. The regression reference is a small MLP on
scikit-learn's diabetes data with a standardized target, so predicting the mean gives an MSE of about 1.

```text
== healthy references ==
[healthy classifier]
  start loss 2.3100  train loss by epoch 1.128 0.664 0.579 0.533 0.499 0.485 0.473 0.424
  val loss by epoch   0.762 0.647 0.603 0.589 0.641 0.592 0.581 0.622
  val acc by epoch    0.723 0.752 0.794 0.782 0.778 0.780 0.778 0.782
  final val acc 0.782  test acc 0.794  val loss of the same model evaluated twice differs by 0.0000
  classes predicted on val 10 of 10; dead hidden units 9%
  last update/weight ratio per linear layer: 0 7.5e-03, 3 6.9e-03
  grad norm: step 0 0.975, step 10 1.246, max 4.17, last 1.56
[healthy regressor]
  start MSE 1.0086  final train MSE 0.4679  final val MSE 0.4761  (val MSE of predicting the mean ~ 1)
  std of predictions on val 0.7978  (std of the target ~ 1)
  grad norm: step 0 0.145, step 10 0.196, max 0.196, last 0.0246
```

"Dead hidden units" counts hidden ReLUs that output 0 for every validation image; a few percent is normal. Then come
the eight runs. Each has exactly one of these bugs, in a random order behind the letters: no `zero_grad()`; softmax applied
before `CrossEntropyLoss`; learning rate 100× too high; `model.eval()` never called; labels shuffled separately from the inputs; a
`(n, 1)` versus `(n,)` broadcasting bug in the loss; a layer whose parameters were never passed to the optimizer (the head was
replaced after the optimizer was built); and validation data leaking into training. **Diagnose every run yourself
before reading on** (it is Exercise 1); the lab's `REVEAL = True` and the answer key give the mapping.

```text
== bug zoo: symptoms ==
[run A]
  start loss 2.3100  train loss by epoch 211.583 2.642 2.523 2.548 2.515 2.518 2.585 2.585
  val loss by epoch   2.566 2.882 2.613 2.676 2.398 2.560 2.810 2.501
  val acc by epoch    0.090 0.097 0.099 0.094 0.106 0.099 0.099 0.090
  final val acc 0.090  test acc 0.103  val loss of the same model evaluated twice differs by 0.0000
  classes predicted on val 2 of 10; dead hidden units 99%
  last update/weight ratio per linear layer: 0 0.0e+00, 3 0.0e+00
  grad norm: step 0 0.975, step 10 0.634, max 403, last 0.226
[run B]
  start loss 2.2953  train loss by epoch 2.316 2.304 2.303 2.303 2.302 2.300 2.297 2.297
  val loss by epoch   2.301 2.278 2.302 2.289 2.288 2.284 2.249 2.280
  val acc by epoch    0.159 0.147 0.049 0.151 0.078 0.082 0.085 0.200
  final val acc 0.200  test acc 0.194  val loss of the same model evaluated twice differs by 0.0000
  classes predicted on val 6 of 10; dead hidden units 32%
  last update/weight ratio per linear layer: 0 4.1e-03, 3 9.5e-03
  grad norm: step 0 0.711, step 10 0.835, max 1.01, last 0.787
[run C]
  start loss 2.3100  train loss by epoch 1.128 0.676 0.587 0.534 0.499 0.470 0.476 0.435
  val loss by epoch   0.788 0.691 0.645 0.615 0.638 0.681 0.570 0.566
  val acc by epoch    0.719 0.739 0.783 0.791 0.776 0.777 0.801 0.802
  final val acc 0.802  test acc 0.836  val loss of the same model evaluated twice differs by 0.0222
  classes predicted on val 10 of 10; dead hidden units 11%
  last update/weight ratio per linear layer: 0 6.4e-03, 3 6.9e-03
  grad norm: step 0 0.975, step 10 1.246, max 4.17, last 1.07
[run D]
  start loss 2.3179  train loss by epoch 1.255 0.787 0.685 0.625 0.603 0.573 0.542 0.528
  val loss by epoch   0.847 0.751 0.698 0.667 0.643 0.615 0.605 0.594
  val acc by epoch    0.704 0.736 0.770 0.778 0.769 0.792 0.783 0.794
  final val acc 0.794  test acc 0.825  val loss of the same model evaluated twice differs by 0.0000
  classes predicted on val 10 of 10; dead hidden units 8%
  last update/weight ratio per linear layer: 0 3.0e-03, 3 0.0e+00
  grad norm: step 0 0.916, step 10 4.594, max 112, last 112
[run E (regression)]
  start MSE 0.9974  final train MSE 0.9971  final val MSE 1.2168  (val MSE of predicting the mean ~ 1)
  std of predictions on val 0.0005  (std of the target ~ 1)
  grad norm: step 0 0.033, step 10 0.107, max 0.242, last 1.02e-05
  warning: Using a target size (torch.Size([342])) that is different to the input size (torch.Size([342, 1]))
[run F]
  start loss 2.3100  train loss by epoch 8.329 21.008 71.695 114.240 259.987 384.839 400.709 390.635
  val loss by epoch   8.958 48.710 71.097 183.880 372.175 351.878 347.610 483.794
  val acc by epoch    0.152 0.129 0.131 0.089 0.095 0.099 0.098 0.089
  final val acc 0.089  test acc 0.103  val loss of the same model evaluated twice differs by 0.0000
  classes predicted on val 1 of 10; dead hidden units 100%
  last update/weight ratio per linear layer: 0 2.3e-03, 3 3.3e-03
  grad norm: step 0 0.975, step 10 11.481, max 129, last 128
[run G]
  start loss 2.3027  train loss by epoch 2.139 1.852 1.821 1.796 1.764 1.749 1.739 1.733
  val loss by epoch   2.273 2.501 2.492 2.666 2.940 3.045 3.242 3.381
  val acc by epoch    0.609 0.623 0.623 0.674 0.680 0.692 0.686 0.687
  final val acc 0.687  test acc 0.718  val loss of the same model evaluated twice differs by 0.0000
  classes predicted on val 8 of 10; dead hidden units 2%
  last update/weight ratio per linear layer: 0 2.1e-03, 3 2.3e-03
  grad norm: step 0 0.098, step 10 0.146, max 0.705, last 0.363
[run H]
  start loss 2.2941  train loss by epoch 1.037 0.655 0.591 0.552 0.525 0.510 0.469 0.452
  val loss by epoch   0.671 0.599 0.565 0.509 0.426 0.447 0.436 0.400
  val acc by epoch    0.759 0.787 0.768 0.822 0.842 0.843 0.845 0.853
  final val acc 0.853  test acc 0.834  val loss of the same model evaluated twice differs by 0.0000
  classes predicted on val 10 of 10; dead hidden units 13%
  last update/weight ratio per linear layer: 0 1.1e-02, 3 8.2e-03
  grad norm: step 0 1.243, step 10 1.338, max 5.06, last 3.07
```

Things worth noticing whichever bug is which:

- **Three runs end near chance accuracy, and only one of them ever had a large loss.** "Flat at $\ln K$" has several causes;
  the dead-unit count, the update ratios and the gradient norms separate them.
- **A learning rate that is far too high does not always give NaN.** One huge step can push every ReLU's input negative
  for every image, and a ReLU with zero output has zero gradient forever: the network is dead but numerically fine.
- **Validation accuracy near chance can swing wildly** (0.05 to 0.20 between epochs) when a model predicts only a few
  classes: every example of the classes it happens to pick is "right" at once. Do not read signal into it.
- **Two runs look healthy on loss curves alone.** The update ratio, the repeated evaluation and the test set are what
  give them away. These are the expensive bugs: they ship.

## In practice

- **When to use it:** the starting-loss check and the overfit-one-batch test before every new model or loop (a minute
  each); gradient norms and the learning rate logged on every run (`clip_grad_norm_` returns the norm for free); the
  update ratio and `detect_anomaly` when something looks wrong.
- **Failure modes** (beyond the eight in the zoo), each with how you notice it:
  - *Inputs not normalized, or normalized with the wrong statistics*: large starting loss, slow learning; print the
    mean and standard deviation of one batch.
  - *Augmentation or shuffling applied to validation data*: noisy validation curves; evaluate twice.
  - *Labels with the wrong dtype or encoding* (one-hot floats into a loss that expects class indices, 1-based labels):
    shape errors or a loss that will not fall; print `y[:10]`, `y.dtype` and `y.min()`, `y.max()`.
  - *`model.train()` not called again after evaluation*: dropout is off for the rest of training; train loss suddenly
    lower and validation worse. Call `model.train()` at the start of every epoch.
  - *Loss averaged over the wrong axis or summed instead of averaged*: the effective learning rate scales with the
    batch size; compare the loss of one batch with a hand computation.
  - *Data loader returning the same batch every time* (a bug in `__getitem__` or a fixed index): training loss falls very
    fast, validation does not; look at a grid of training images and their labels.
  - *Frozen layers by accident* (`requires_grad=False` left on, C2.1): count trainable parameters and compare with the
    optimizer's.
- **Defaults that work:** log every run's loss, learning rate, global gradient norm and the validation metrics with step
  numbers; clip at `max_norm=1.0` for transformers and RNNs (a common default; VERIFY (as of 2026-11) for your recipe); assert
  `set(id(p) for g in opt.param_groups for p in g["params"]) == set(id(p) for p in model.parameters() if p.requires_grad)`;
  check train/validation/test disjointness by ID or content hash; keep a fixed small debug configuration (one batch, a
  few hundred steps) that runs in a minute. Andrej Karpathy's "A Recipe for Training Neural Networks" (2019) is the
  standard checklist (VERIFY link: http://karpathy.github.io/2019/04/25/recipe/).

## Exercises

Save your work to `my-work/C/c4_3_debugging_training.md` (or `.py`) and ask for a review.

1. **By hand:** (a) Diagnose every run in the bug zoo (A–H): name the bug, quote the two numbers from the printed
   symptoms that convince you, and give the fix. Explain why run A's accuracy is at chance although its loss is not
   NaN, and why one run has more steps per epoch than the others in the key plot. (b) The starting loss you expect
   for a 1,000-class classifier, and for a binary classifier with 1% positives with its output bias at 0 and at the
   log-odds of the base rate. (c) Predictions of shape `(4, 1)` and targets $\mathbf{t} = (0, 2, 4, 6)$ of shape `(4,)` with `mse_loss`: what constant
   prediction minimizes the loss, what is its value, and what is the loss of the perfect predictions $\mathbf{p} = \mathbf{t}$? (d) The lowest
   reachable loss for softmax-before-cross-entropy with $K = 2$, and the gradient-norm ratio between runs G and healthy at step
   0: does it fit the explanation in the math section?
2. **Code:** Write `sanity_checks(make_model, make_optimizer, X, y, k)` that runs, before any real training, (i) the starting-loss
   check against $\ln K$, (ii) the overfit-one-batch test, (iii) "every trainable parameter is in the optimizer", (iv) "every
   parameter receives a non-zero gradient", and (v) "evaluating twice gives the same output", and returns a pass/fail table.
   Copy the lab's harness and run your checks against the healthy model and against every bug that can be expressed in
   `make_model` / `make_optimizer` or the loss. Report which bugs your checks catch before training and which they cannot
   catch, and why.
3. **Think:** A training job that has run fine for months now produces `loss = nan` at around step 40,000 of 100,000, after
   the data team refreshed the training set. Each run costs 6 GPU-hours. Describe your investigation in order (what you
   look at first, what you log, how you find the batch, how you use `detect_anomaly` without paying its cost for 40,000
   steps), the likely causes in this situation, and what you would change in the training pipeline so the next NaN
   costs minutes, not a day.

## Takeaways

1. Training bugs rarely crash; make them loud with four checks: the starting loss ($\ln K$), overfitting one batch, per-layer
   gradient norms, and the update-to-weight ratio.
2. Loss curves have a few recognizable shapes (flat at $\ln K$, exploding, train-down-val-up, val-too-good, noisy evaluation,
   stuck on a floor); each has a short list of causes that the checks tell apart.
3. Some bugs set a floor the loss cannot pass: softmax before cross-entropy ($\log(e + K - 1) - 1$), the `(n, 1)` versus `(n,)` broadcast (the
   target's variance). Derive the floor and compare.
4. Clip gradients by global norm as a safety net, and use `detect_anomaly` to find the operation that produced the first NaN;
   neither fixes a wrong learning rate or a bad initialization.
5. The most expensive bugs (a leak, a missing `model.eval()`, a frozen layer) look healthy on the loss curve; only a clean
   test set, a repeated evaluation and the update ratios catch them.

**What builds on this:** [C4.2](c4_2_mixed_precision.md) (float16 overflow and underflow, another source of NaN);
[D2.5](../D/d2_5_vision_error_analysis.md) (error analysis on what the model gets wrong); [E2.1](../E/e2_1_rnn_bptt.md)
(gradient clipping for RNNs); [F1.4](../F/f1_4_small_gpt.md) (debugging a small GPT's training); every project from P5 on.

**References:** A. Karpathy, "A Recipe for Training Neural Networks", 2019 (VERIFY link:
http://karpathy.github.io/2019/04/25/recipe/). Stanford CS231n course notes, "Neural Networks Part 3: Learning and
Evaluation" (sanity checks, the update-to-weight ratio; VERIFY link: https://cs231n.github.io/neural-networks-3/). C. Zhang
et al., "Understanding Deep Learning Requires Rethinking Generalization", ICLR 2017, arXiv:1611.03530 (networks can
memorize random labels; VERIFY link). R. Pascanu, T. Mikolov, Y. Bengio, "On the Difficulty of Training Recurrent Neural
Networks", ICML 2013, arXiv:1211.5063 (gradient clipping by norm; VERIFY link). PyTorch documentation,
`torch.autograd.set_detect_anomaly` and `torch.nn.utils.clip_grad_norm_` (VERIFY link: https://pytorch.org/docs/stable/autograd.html).
