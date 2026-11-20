# Answer key: C3.4 Normalization: BatchNorm and LayerNorm

Lesson: [`lessons/C/c3_4_normalization.md`](../../../lessons/C/c3_4_normalization.md)

## Exercise 1 (by hand)

**Solution (a).** BatchNorm, column by column ($B = 3$):

- Feature 1, $(0, 2, 4)$: $\mu = 2$, deviations $(-2, 0, 2)$, $\sigma^2 = 8/3 = 2.6667$, $\sigma = 1.6330$; $\hat{x} = (-1.2247, 0, 1.2247)$.
- Feature 2, $(4, 4, 10)$: $\mu = 6$, deviations $(-2, -2, 4)$, $\sigma^2 = (4 + 4 + 16)/3 = 8$, $\sigma = 2.8284$; $\hat{x} = (-0.7071, -0.7071, 1.4142)$.

Running statistics: mean $0.9 \times 0 + 0.1 \times (2, 6) = (0.2, 0.6)$. Unbiased variances $\sigma^2 \times 3/2 = (4, 12)$, so running var $0.9 \times 1 + 0.1 \times (4, 12) = (1.3, 2.1)$.

LayerNorm, row 3, $(4, 10)$: $\mu = 7$, deviations $(-3, 3)$, $\sigma^2 = 9$, $\sigma = 3$; $\hat{x} = (-1, 1)$. With 2 features $a, b$ the mean is $(a + b)/2$, the
deviations are $\pm(a - b)/2$ and the standard deviation is $\lvert a - b\rvert/2$, so the output is always $(-1, 1)$ or $(1, -1)$, or $(0, 0)$ when $a = b$. Normalizing
over very few features throws away almost all information; LayerNorm is meant for wide layers.

**(b)** Feature 1: $\hat{\mathbf{x}} = (-1.2247, 0, 1.2247)$, $\hat{\sigma} = 1.6330$, $\gamma = 2$, $\partial\mathcal{L}/\partial\mathbf{y} = (0, 0, 1)$.

- $\partial\mathcal{L}/\partial\gamma = \sum_i (\partial\mathcal{L}/\partial y_i)\hat{x}_i = 1.2247$; $\partial\mathcal{L}/\partial\beta = \sum_i \partial\mathcal{L}/\partial y_i = 1$.
- $\mathbf{g} = \gamma\,\partial\mathcal{L}/\partial\mathbf{y} = (0, 0, 2)$; $\operatorname{mean}(\mathbf{g}) = 0.6667$; $\mathbf{g}\odot\hat{\mathbf{x}} = (0, 0, 2.4495)$, mean $0.8165$.
- $\partial\mathcal{L}/\partial\mathbf{x} = \frac{1}{1.6330}\big((0, 0, 2) - 0.6667 - (-1.2247, 0, 1.2247) \times 0.8165\big) = \frac{1}{1.6330}(0.3333, -0.6667, 0.3333) = (0.2041, -0.4082, 0.2041)$.
- Sum: $0.2041 - 0.4082 + 0.2041 = 0$. Checked with `nn.BatchNorm1d` in the solution script:

```text
== check of exercise 1(b) ==
dL/dx [0.204124, -0.408248, 0.204124]  dL/dgamma 1.224745  dL/dbeta 1.000000  sum of dL/dx 1.7e-16
```

Raising $x_3$ alone raises $\hat{x}_3$, but also the mean and the spread; raising $x_2$ (the middle value) only moves the mean up, which
lowers $\hat{x}_3$; raising $x_1$ lowers the spread, which raises $\hat{x}_3$.

**(c)** With $\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}$, column $j$ of $\mathbf{Z}$ is column $j$ of $\mathbf{X}\mathbf{W}$ plus the constant $b_j$. The batch mean of column $j$ rises by $b_j$ and the
deviations $z_{ij} - \mu_j$ do not change, nor does $\sigma_j$, so $\hat{\mathbf{Z}}$ is unchanged. With $3\mathbf{W}$, every entry of column $j$ is multiplied by 3, so the
deviations and $\sigma_j$ are both multiplied by 3 and their ratio is unchanged (exactly, if $\epsilon$ is ignored). Consequences: the
bias $\mathbf{b}$ receives zero gradient and does nothing, so it is omitted (`bias=False`); and weight decay on $\mathbf{W}$ no longer
regularizes the function the layer computes, since shrinking $\mathbf{W}$ does not change the output. What it does instead is
change the *effective learning rate*: the gradient with respect to $\mathbf{W}$ scales as $1/\lVert\mathbf{W}\rVert$, so smaller weights take relatively
larger steps.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) BatchNorm output correct for both features | 2 |
| (a) Running mean and variance (with the unbiased $3/2$ factor) | 1 |
| (a) LayerNorm row 3 and the 2-feature explanation | 1 |
| (b) $\partial\mathcal{L}/\partial\gamma$, $\partial\mathcal{L}/\partial\beta$ | 1 |
| (b) $\partial\mathcal{L}/\partial\mathbf{x}$ correct, sums to 0 | 3 |
| (c) Both invariances shown from the formulas, with the consequence for the bias and for weight decay | 2 |

**Likely mistakes:**

- Using the unbiased variance to normalize (dividing by $B - 1 = 2$): $\hat{x}$ for feature 1 becomes $(-1, 0, 1)$, which is what pandas'
  `std()` would give, not BatchNorm.
- Updating the running variance with the biased variance (giving $(1.1667, 1.7)$).
- In (b), using the formula without $\gamma$ (forgetting $\mathbf{g} = \gamma\,\partial\mathcal{L}/\partial\mathbf{y}$), which halves every entry.
- Differentiating only the direct path, $\partial\mathcal{L}/\partial x_i = g_i/\hat{\sigma}$, and getting $(0, 0, 1.2247)$: that ignores that $\mu$ and $\sigma$ depend on every input.
- In (c), concluding that weight decay "does nothing at all" with BatchNorm; it changes the optimization even though
  it no longer changes the function.

## Exercise 2 (code)

**Solution:** [`c3_4_normalization_ex2.py`](c3_4_normalization_ex2.py). BatchNorm2d is BatchNorm1d on a reshaped view in which every
pixel of every image is a row:

```python
def batchnorm2d_forward(X, gamma, beta, running, training):
    B, C, H, W = X.shape
    flat = X.transpose(0, 2, 3, 1).reshape(-1, C)          # (B*H*W, C)
    Y_flat, cache = batchnorm_forward(flat, gamma, beta, running, training)
    return Y_flat.reshape(B, H, W, C).transpose(0, 3, 1, 2), (cache, X.shape)
```

The backward reshapes the incoming gradient the same way and calls the lesson's `norm_backward(..., axis=0)`. The running
variance's unbiased factor uses $N = B \cdot H \cdot W$, not $B$.

The batch-size experiment uses the learning rate scaled with the batch, $0.01 \times B/64$ (C3.2), for 2 epochs. Without that
scaling, batch 4 takes 16 times as many steps at the same rate and both normalizations diverge, which tests the
learning rate, not the normalization.

```text
== BatchNorm2d from scratch ==
BatchNorm2d (8, 3, 5, 5), 3 training steps: output, dX, dgamma, dbeta, running stats match: OK
statistics per channel come from 8 x 5 x 5 = 200 numbers

== BatchNorm versus LayerNorm at three batch sizes ==
batch  4, lr 0.00063, BatchNorm: val acc 0.1610  (3000 steps)
batch  4, lr 0.00063, LayerNorm: val acc 0.7190  (3000 steps)
batch 16, lr 0.00250, BatchNorm: val acc 0.6020  (750 steps)
batch 16, lr 0.00250, LayerNorm: val acc 0.7270  (750 steps)
batch 64, lr 0.01000, BatchNorm: val acc 0.6920  (186 steps)
batch 64, lr 0.01000, LayerNorm: val acc 0.6580  (186 steps)
```

The pattern: BatchNorm gets worse as the batch shrinks and fails at batch 4 (16%), LayerNorm is steady. With 4 examples
the per-feature mean and variance are very noisy estimates, so each training step normalizes with different, wrong
statistics, and the running averages used in eval mode describe none of them; the train-mode network and the
eval-mode network are different functions. LayerNorm normalizes each example by itself, so the batch size does not
enter. At batch 64 BatchNorm is slightly ahead in this short run. (One seed and 1,000 validation images: a 3-point gap
is suggestive; the 55-point gap at batch 4 is not noise.)

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| BatchNorm2d forward matches `nn.BatchNorm2d` (statistics over B, H, W per channel) | 3 |
| Backward and running statistics match (unbiased factor with $N = BHW$) | 3 |
| Batch-size experiment with a fair learning rate (scaled, or the same number of steps) | 3 |
| Correct reading: BatchNorm degrades at small batches, LayerNorm does not, with the reason | 3 |
| Readable, typed, shapes stated | 2 |

**Likely mistakes:**

- Reshaping `(B, C, H, W)` straight to `(-1, C)` without moving the channel axis last: the "channels" become a mix of channels
  and pixels, and the check fails.
- Using $B$ instead of $B \cdot H \cdot W$ in the unbiased correction.
- Running the batch-size comparison at one fixed learning rate and blaming normalization for a divergence.
- Leaving out `drop_last=True`: a last batch of 1 crashes BatchNorm in train mode.

## Exercise 3 (think)

**Strong answer:** The service runs the model in train mode (the `ValueError` on a single example proves it). Sending each
transaction twice as a batch of two makes both rows identical, so every feature's batch variance is 0 and each
normalized value is $(x - \mu)/\sqrt{0 + \epsilon} = 0$: every BatchNorm layer outputs $\beta$ for every transaction. The score no longer depends on
the transaction at all; the service returns the same number for everyone. Worse, each request updates the running
statistics towards the production data's (with variance 0), so the stored model drifts away from the one that was
evaluated, and restarting the service from the file does not reveal it until it is reloaded.

The fix is `model.eval()` once after loading (and `torch.inference_mode()` around prediction), which uses the stored
running statistics; then a single transaction works and the scores equal the offline ones. The test that would have
caught it: score a sample of test transactions as a batch and one at a time through the *serving code path*, and assert
the scores are identical (and equal to the offline evaluation's); also assert `model.training is False` at startup and that
the state dict is unchanged after a few predictions.

If the team fine-tunes with batch size 4, BatchNorm's batch statistics are too noisy (exercise 2) and the running
averages will be poor. Options: freeze the BatchNorm layers (put them in eval mode during fine-tuning so they keep the
pretrained statistics, and optionally freeze $\gamma$, $\beta$), or replace BatchNorm with GroupNorm or LayerNorm and retrain.
Gradient accumulation over several small batches does *not* fix it: the statistics are still computed per small batch. After any
fine-tuning, re-run the batch-versus-single-example test and re-evaluate in eval mode.

**Weak answer:** "Batch of 2 is fine because the model just needs more than one example; the predictions will be a bit
noisy but OK." It misses that duplicated rows make the variance exactly 0 and the output constant, does not mention eval
mode at all, and proposes no test.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Identifies train mode as the cause; the real fix is `model.eval()` | 2 |
| Explains that duplicated rows give zero variance and a constant output (and that running stats get overwritten) | 2 |
| A concrete pre-release test (batch versus one-at-a-time, mode assertion) | 2 |
| Fine-tuning with batch 4: freeze BatchNorm statistics or switch to GroupNorm/LayerNorm | 2 |

## Scoring

Total 32 pts. Pass ≥ 70% (23 pts). Topic ids to revisit for each lost criterion: biased and unbiased variance → A6.1;
chain rule through a mean → A4.3; train and eval mode → C2.2; batch size and learning rate → C3.2; this lesson's backward
derivation for (b).
