# Answer key: C4.3 Debugging training runs: overfit one batch, read loss curves, watch gradient norms, the common bugs

Lesson: [`lessons/C/c4_3_debugging_training.md`](../../../lessons/C/c4_3_debugging_training.md)

## Exercise 1 (by hand)

**Solution (a): the bug zoo.** The lab draws the order with `rng.permutation` (seed 0); `REVEAL = True` prints the same mapping.

| Run | Bug | The two numbers that prove it | Fix |
|---|---|---|---|
| A | learning rate 100× too high | epoch-1 train loss 211.6 with a gradient-norm max of 403; then **99% dead units** and update ratio **0.0** for both weight matrices | the original rate (0.05), found with a range test (C3.2) |
| B | labels shuffled separately from inputs | train loss **2.30 = ln 10 for all 8 epochs** although update ratios (4e-3, 9.5e-3) are as large as the healthy run's; val accuracy jumps 0.05–0.20 | shuffle indices once and index inputs and labels with them (a `Dataset` that returns `(x, y)` pairs); look at a grid of images with labels |
| C | `model.eval()` never called | the same model evaluated twice differs by **0.0222** in val loss (healthy: 0.0000); test accuracy in eval mode (0.836) above "val" accuracy (0.802) | `model.eval()` before evaluation, `model.train()` at the start of each epoch |
| D | a layer not passed to the optimizer | update ratio of layer 3 is **exactly 0** while the gradient norm grows to **112**; the loss still falls | build the optimizer after the last change to the model; assert optimizer coverage |
| E | `(n, 1)` vs `(n,)` broadcasting | train MSE stuck at **0.997** (the target's variance) and prediction std **0.0005** (constant output); the shape **warning** | `pred.squeeze(1)` or `target.view(-1, 1)`; `assert pred.shape == target.shape` |
| F | no `zero_grad()` | gradient norm 0.975 → **11.5 by step 10** → 128, and the loss **rises every epoch** (8 → 391) | `opt.zero_grad()` every step |
| G | softmax before `CrossEntropyLoss` | step-0 gradient norm **0.098, a tenth of healthy (0.975)**, and train loss stalling at **1.73**, above the 1.461 floor and never near 0 | pass logits to the loss |
| H | validation data in the training set | **val loss 0.400 below train loss 0.452** and val accuracy (0.853) above test (0.834), when healthy has val ≈ test; 632 steps instead of 504 | split once by ID, assert the sets are disjoint |

**Why run A is at chance without a NaN.** The first steps at $\eta = 5$ (with momentum) moved the first layer so far that, for
every image, almost every hidden unit's pre-activation became negative. A ReLU outputs 0 there and its derivative is 0,
so those units get no gradient and can never recover (99% dead). The last layer's weights then see all-zero inputs, so
their gradient is zero too (update ratio 0); only the output biases still learn. Biases alone can only predict a
constant class distribution: 2 classes predicted, accuracy at chance. The loss sits a little above $\ln 10$ because the
biases bounce around at this huge rate. Nothing overflows, so there is no NaN.

**Why run H has more steps.** The training set is 4,000 + 1,000 = 5,000 images: $\lceil 5000/64\rceil = 79$ batches per epoch and $8 \times 79 = 632$ steps, instead
of $8 \times 63 = 504$. "Steps per epoch" is a free leak detector: compute it from the intended sizes and assert it.

Two further details a strong answer notices. In C, the training curve differs slightly from the healthy run, although
the bug is only in evaluation: dropout during "evaluation" consumes random numbers, so the training dropout masks after
it are different. In D, the gradient of the frozen head grows steadily (to 112) because the first layer keeps scaling up
its features to fit a head that cannot move. In F, all units are dead by the end (100%), but the weights keep moving:
the stale accumulated gradient is applied every step, so the loss keeps climbing.

**(b)** 1,000 classes: $\ln 1000 = 6.908$. Binary, 1% positives: bias 0 gives $p = 0.5$ for everyone and $\ln 2 = 0.693$. Bias at the log-odds,
$\log(0.01/0.99) = -4.595$, gives $p = 0.01$ for everyone and the label entropy $-0.01\ln 0.01 - 0.99\ln 0.99 = 0.0461 + 0.0100 = 0.0560$.

**(c)** $\bar{t} = 3$. The loss is minimized by predicting 3 for every example; its value is the biased variance
$\frac{9 + 1 + 1 + 9}{4} = 5$. At $\mathbf{p} = \mathbf{t}$ the loss is $\frac{1}{16}\sum_{i,j}(t_i - t_j)^2 = 2 \times 5 = 10$ (the mean squared difference between two targets is twice their variance):
again the constant beats the perfect model.

**(d)** $K = 2$: $\log(e + 1) - 1 = \log(3.7183) - 1 = 1.3133 - 1 = 0.3133$. Gradient-norm ratio at step 0: $0.098/0.975 = 0.10$. It fits: at initialization $\mathbf{q}$ is close to
uniform, $q_j \approx 1/K = 0.1$, and the softmax Jacobian $\operatorname{diag}(\mathbf{q}) - \mathbf{q}\mathbf{q}^\top$ applied to a vector $\mathbf{v}$ gives $q_j(v_j - \bar{v})$, about $0.1\,(v_j - \bar{v})$. The gradient
reaching the logits is about $1/K$ of the healthy one, exactly what the logger shows.

**Rubric (16 pts):**

| Criterion | Points |
|---|---|
| (a) All eight runs mapped correctly (1 pt each) | 8 |
| (a) Each with two quoted numbers that discriminate it (not just "loss is bad") | 2 |
| (a) Run A's dead-ReLU explanation; run H's step count | 2 |
| (b) $6.908$; $0.693$ and $0.056$ | 2 |
| (c) Constant 3, loss 5, perfect predictions 10 | 1 |
| (d) 0.313, ratio 0.10 and the $1/K$ explanation | 1 |

**Likely mistakes:**

- Calling B "learning rate too low": the update ratios are as large as the healthy run's, so the weights *are* moving.
- Calling C overfitting or noise: the decisive number is the non-zero repeated-evaluation difference.
- Missing D and H altogether because their loss curves look fine. These are the ones that ship.
- Reading B's 0.20 validation accuracy as "some learning": the per-epoch accuracies swing 0.05–0.20 with 6 classes predicted.
- In (b), using $\log_2$ (bits); the course's losses are in nats.
- In (c), computing the perfect-prediction loss as 0 by forgetting that the bug compares every prediction with every target.

## Exercise 2 (code)

**Solution:** [`c4_3_debugging_training_ex2.py`](c4_3_debugging_training_ex2.py). `sanity_checks` builds a fresh model each time
and runs: the starting loss within 10% of $\ln K$; optimizer coverage (ids of trainable parameters versus ids in
`opt.param_groups`); a non-zero gradient for every parameter after one backward; overfitting 32 examples in 200 steps with the
real optimizer settings (loss below 0.05 and accuracy 1.0); and two evaluations in eval mode compared with `torch.equal`.

```text
== sanity checks against planted bugs ==
case                           start loss ~ ln K  all trainable params i  every param gets a gra       overfit one batch  eval twice is identica
healthy                                     pass                    pass                    pass                    pass                    pass
softmax before CE                           pass                    pass                    pass                    FAIL                    pass
    overfit one batch: loss 1.616, acc 0.84
lr 100x                                     pass                    pass                    pass                    FAIL                    pass
    overfit one batch: loss 2.070, acc 0.22
layer not in optimizer                      pass                    FAIL                    pass                    pass                    pass
    all trainable params in optimizer: missing ['3.weight', '3.bias']
frozen layer                                pass                    pass                    FAIL                    FAIL                    pass
    every param gets a gradient: none for ['0.weight']
    overfit one batch: loss 0.102, acc 1.00
dropout always on                           pass                    pass                    pass                    pass                    FAIL
    eval twice is identical: max diff 6.25e+00
shuffled labels                             pass                    pass                    pass                    pass                    pass
```

What the checks catch before training: softmax-before-CE and the 100× rate (overfit test), the missing layer (coverage),
a frozen layer (gradient check, and the overfit test is slower), a dropout that ignores `eval()` (repeated evaluation; the
"`model.eval()` never called" bug lives in the caller's evaluation loop, so the checker can only test that the *model* is
deterministic in eval mode).

What they cannot catch, and why:

- **Shuffled labels**: passes everything. A network memorizes 32 random labels as easily as 32 real ones (Zhang et al.,
  2017), and the starting loss is $\ln K$ either way. Only a check on the *data* catches it: look at images with their labels,
  or check that a simple baseline (logistic regression) beats chance.
- **Validation leak**: a property of the splits, not of the model or loop. Assert disjointness by ID or hash.
- **No `zero_grad()`**: lives in the training loop, which the checker owns (and gets right). To test *your* loop, pass it in
  as a `train_step` function and run the overfit test through it.
- **The broadcasting bug**: a regression loss; add `assert pred.shape == target.shape` inside the loss function, or turn warnings into
  errors in tests (`warnings.simplefilter("error")`).

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| All five checks implemented correctly (starting loss, overfit, coverage, gradients, eval determinism) | 5 |
| Checks use a fresh model each and the real optimizer settings | 2 |
| Run against healthy plus at least five bugs, with a pass/fail table | 3 |
| Correct account of what is caught and what cannot be caught, with reasons (shuffled labels, leak) | 3 |
| Readable, typed | 1 |

**Likely mistakes:**

- Running the overfit test with dropout and checking `loss == 0`: it never reaches exactly zero; use a threshold.
- Comparing optimizer parameters by `==` on tensors instead of by `id()`.
- Reusing one model across checks, so the overfit test starts from weights trained by a previous check.
- Claiming the overfit test catches shuffled labels: it does not.

## Exercise 3 (think)

**Strong answer:** The change that coincided with the failure is the data refresh, so suspect the data first, but keep the
code and environment fixed while you look (same commit, same seed, same container). Steps:

1. *Look at the logs before the NaN*: loss, learning rate, global gradient norm, and the loss scale if mixed precision is
   on (C4.2). A gradient norm that spikes a few steps before is a bad batch or an instability; a loss scale that keeps
   halving is float16 overflow; a learning rate that is unexpectedly high at step 40k is a schedule bug.
2. *Find the batch.* Log the example IDs (or the data-loader seed and step) of every batch; with a seeded loader you can
   re-create batch 40,000 exactly. Resume from the last checkpoint before the NaN (step 39,000, say: checkpoints every
   1,000 steps, C2.3) and replay only those steps, so you do not pay 6 GPU-hours to reproduce it.
3. *Use `detect_anomaly` only on the replay*: from the checkpoint at 39,000 to the NaN, with anomaly detection on. It names the
   backward function that produced the first NaN and the forward line that created it.
4. *Inspect the batch*: `torch.isfinite` on the inputs and labels, value ranges, empty or constant rows, labels out of range,
   extreme lengths. Likely causes after a data refresh: NaN or infinite values in the new data, a new unnormalized
   feature or a change of units, corrupted or empty images or sequences (division by zero in a normalization, `log(0)`,
   `sqrt(0)`), a label outside $[0, K)$, or a few extreme examples producing a huge gradient that the learning rate cannot absorb.

Pipeline changes so the next one costs minutes: validate data on ingest (schema, ranges, NaN checks, label set) before
it reaches training; checkpoint frequently and keep the last few; log the global gradient norm, loss scale and batch IDs;
add `clip_grad_norm_`; add a NaN guard that skips the step and dumps the offending batch to disk (and stops the run after
several in a row) rather than silently corrupting the weights; and alert on loss or gradient-norm spikes.

**Weak answer:** "Lower the learning rate and add gradient clipping, then rerun." It may hide the symptom, wastes 6
GPU-hours per attempt, ignores that the data changed, and leaves the corrupt data in the training set.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Suspects the data refresh, keeps code/environment fixed | 1 |
| Uses logs before the NaN (grad norm, LR, loss scale) to narrow the cause | 2 |
| Reproduces from a checkpoint near the failure, finds the batch by logged IDs or seeds | 2 |
| `detect_anomaly` only on the short replay | 1 |
| Plausible data causes (NaN/inf, units, empty rows, labels out of range, outliers) | 2 |
| Pipeline changes: data validation, checkpoints, NaN guard, clipping, alerts | 2 |

## Scoring

Total 40 pts. Pass ≥ 70% (28 pts). Topic ids to revisit for each lost criterion: loss floors and starting loss → C1.4;
broadcasting → A1.2; `zero_grad`, `train`/`eval` → C2.1, C2.2; learning rates → C3.2; dead ReLUs and gradient flow → C3.3;
leakage → B1.4; checkpoints and seeded loaders → C2.3; float16 overflow → C4.2.
