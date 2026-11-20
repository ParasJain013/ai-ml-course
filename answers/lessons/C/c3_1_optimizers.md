# Answer key: C3.1 Optimizers: SGD, momentum, Adam and AdamW from scratch

Lesson: [`lessons/C/c3_1_optimizers.md`](../../../lessons/C/c3_1_optimizers.md)

## Exercise 1 (by hand)

**Solution (a).** $v_1 = g_1 = 1$; $v_2 = 0.9 \times 1 + 1 = 1.9$; $v_3 = 0.9 \times 1.9 + 1 = 2.71$. In general $v_t = 1 + 0.9 + \dots + 0.9^{t-1} = (1 - 0.9^t)/(1 - 0.9)$,
which tends to $1/(1 - 0.9) = 10$. The long-run step is $\eta v = 0.01 \times 10 = 0.1$: ten times plain SGD's $0.01$.

**(b)** Defaults $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$ (negligible here), $\eta = 0.1$.

| | step 1 ($g = 4$) | step 2 ($g = -4$) |
|---|---|---|
| $m$ | $0.1 \times 4 = 0.4$ | $0.9 \times 0.4 + 0.1 \times (-4) = 0.36 - 0.4 = -0.04$ |
| $s$ | $0.001 \times 16 = 0.016$ | $0.999 \times 0.016 + 0.001 \times 16 = 0.015984 + 0.016 = 0.031984$ |
| $\hat{m}$ | $0.4/0.1 = 4$ | $-0.04/0.19 = -0.210526$ |
| $\hat{s}$ | $0.016/0.001 = 16$ | $0.031984/0.001999 = 16.0000$ |
| step $\eta\hat{m}/\sqrt{\hat{s}}$ | $0.1 \times 4/4 = 0.1$ ($\theta$ decreases by 0.1) | $0.1 \times (-0.210526)/4 = -0.005263$ ($\theta$ increases by 0.0053) |

Step 2 is 19 times smaller than step 1. The second moment still says "gradients of size 4", but the first moment has
nearly cancelled: the gradient's direction is inconsistent, so Adam barely moves. In a direction where the gradient
flips sign every step (across a valley), Adam damps the oscillation.

**(c)** Fresh state, $\theta = 0.5$, data gradient 0, $\eta = 10^{-3}$, $\lambda = 0.01$.

- Adam + L2: $g = 0 + 0.01 \times 0.5 = 0.005$. Step 1 of Adam is always $\eta\,g/\lvert g\rvert = \eta$ (since $\hat{m} = g$, $\sqrt{\hat{s}} = \lvert g\rvert$): $\theta = 0.5 - 0.001 = 0.499$.
- AdamW: shrink first, $\theta = 0.5 \times (1 - 10^{-3} \times 0.01) = 0.5 \times 0.99999 = 0.499995$; the Adam update with $g = 0$ has $m = s = 0$, so it is
  $0/(0 + \epsilon) = 0$: $\theta = 0.499995$.
- Changes: $0.001$ versus $0.000005$, a factor of **200**. With L2, Adam normalizes the tiny decay gradient up to a full-size step;
  a weight with no data signal is pulled to zero within $0.5/0.001 = 500$ steps (then jitters around 0). With AdamW it shrinks by
  $10^{-5}$ of itself per step.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) $v_1, v_2, v_3$ and the limit 10 via the geometric series | 2 |
| (a) Long-run step 0.1 | 1 |
| (b) Both steps' $m$, $s$, $\hat{m}$, $\hat{s}$ correct (allow rounding in the 4th decimal) | 3 |
| (b) Step 2 about 19 times smaller, explained by the first moment cancelling | 1 |
| (c) Adam + L2 step is $\eta$ (0.499), with the reason | 1 |
| (c) AdamW gives 0.499995, ratio 200, and the explanation | 2 |

**Likely mistakes:**

- In (b), forgetting the bias correction on step 2 ($1 - 0.9^2 = 0.19$, not $0.1$), or using $\beta_2^t$ with $t = 1$ on both steps.
- In (b), squaring $-4$ as $-16$: $s$ is a mean of *squares* and never negative.
- In (c), applying AdamW's decay as $\theta - \lambda\theta$ (forgetting the factor $\eta$), which gives $0.495$ and a ratio of 0.2.
- In (c), thinking Adam's first step with $g = 0.005$ is $\eta \times 0.005$, as in SGD. Adam's first step is $\pm\eta$ whatever the gradient's size.

## Exercise 2 (code)

**Solution:** [`c3_1_optimizers_ex2.py`](c3_1_optimizers_ex2.py). The new update rules:

```python
# Nesterov (PyTorch's form): the buffer is updated as usual, then the step uses g + mu * v
self.v[i] = g.copy() if self.v[i] is None else self.mu * self.v[i] + g
g = g + self.mu * self.v[i] if self.nesterov else self.v[i]
p -= self.lr * g

# RMSprop: Adam's second moment, no first moment, no bias correction
s *= self.alpha; s += (1 - self.alpha) * g * g
p -= self.lr * g / (np.sqrt(s) + self.eps)
```

```text
== match torch.optim over 100 steps ==
SGD nesterov 0.9  matches torch.optim to 1e-10 over 100 steps: OK
RMSprop           matches torch.optim to 1e-10 over 100 steps: OK

== steps to f < 1e-6 on the quadratic (kappa = 50) ==
optimizer        0.001   0.003    0.01    0.03     0.1     0.3   best
SGD                  -       -    1517     503       -       -   503 steps at lr 0.03
momentum 0.9      1454     432     154     148     148       -   148 steps at lr 0.03
Nesterov 0.9      1461     440      50      74       -       -   50 steps at lr 0.01
RMSprop              -    1691     640     220      41      11   11 steps at lr 0.3
Adam                 -       -    1272     404     156     132   132 steps at lr 0.3
```

(`-` means not below $10^{-6}$ within 2,000 steps, or diverged.) Reading the table:

- SGD diverges at $\eta \ge 0.1 > 2/25$, and at its best needs 503 steps, as the condition number predicts.
- Momentum cuts that to about 150 steps over a wide range of learning rates; Nesterov, which evaluates the momentum
  "one step ahead", overshoots less and reaches 50.
- RMSprop wins by far, and the reason matters: $\mathbf{H}$ is *diagonal*, so the valley is aligned with the axes and dividing
  each coordinate by its own gradient scale is exactly the right rescaling. Rotate the valley by 45° (both coordinates
  mixed) and that advantage disappears. Per-parameter methods fix *axis-aligned* bad conditioning only.
- Adam is slower than RMSprop here because its momentum term makes it overshoot in the steep direction and rattle
  (the lesson's key plot), which a $10^{-6}$ target punishes. On noisy mini-batch gradients that momentum is what helps.

The lesson is not "RMSprop is best"; it is that rankings on one toy problem depend on its structure, which is why the
choice of optimizer for a real model is made on that model, at each optimizer's own best learning rate.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| Nesterov matches `torch.optim.SGD(nesterov=True)` to $10^{-10}$ | 3 |
| RMSprop matches `torch.optim.RMSprop` to $10^{-10}$ (no bias correction, `eps` outside the root) | 3 |
| Grid search run for all five, divergence handled (no crash, no `nan` reported as a result) | 3 |
| Table reported with the best learning rate per optimizer | 2 |
| Explains RMSprop's win as the diagonal Hessian (axis-aligned), not as a general ranking | 2 |
| Readable, typed, shapes stated | 1 |

**Likely mistakes:**

- Implementing Nesterov as the textbook "gradient at the look-ahead point" $\nabla f(\boldsymbol{\theta} - \eta\mu\mathbf{v})$. That is equivalent in exact arithmetic
  after a change of variables, but it does not match PyTorch's update entry by entry, so the $10^{-10}$ check fails.
- Adding a bias correction to RMSprop, or putting `eps` inside the square root: both change the numbers.
- Not stopping on divergence: `f` becomes `inf`, then `nan`, and `nan < 1e-6` is `False`, so the loop silently runs 2,000 steps.

## Exercise 3 (think)

**Strong answer:** `torch.optim.Adam(weight_decay=0.1)` is L2 regularization: $0.1\,\boldsymbol{\theta}$ is added to the gradient and then divided by
Adam's per-parameter $\sqrt{\hat{s}}$. The paper's AdamW shrank every weight by $1 - \eta\lambda = 1 - 2 \times 10^{-6}$ per step, a gentle uniform decay. The
colleague's version is a very different regularizer: for weights whose data gradients are small (rarely active
embeddings, rarely used input features, weights in layers that are nearly converged) the decay term dominates $\hat{m}$ and is
normalized to a full step of size about $\eta$ towards zero, so those weights are pulled hard to zero; weights with large
gradients are barely decayed. With $\lambda = 0.1$, $\lambda\theta$ is easily larger than many fine-tuning gradients, so a lot of the
pretrained weights are dragged towards zero: the model forgets pretrained knowledge, which matches "a few points worse".

To confirm: `print(optimizer)` shows `Adam` not `AdamW`; compare the parameter norms per layer before and after training
(with L2-through-Adam, norms of rarely updated parameters, like rare-token embeddings, fall far more than under AdamW);
rerun a short job with `AdamW` and the same hyperparameters and compare the validation metric.

The fix: `torch.optim.AdamW` with two parameter groups, decay only on weight matrices. Biases, LayerNorm/BatchNorm
gains and shifts, and usually embeddings go in a group with `weight_decay=0.0`: decaying a normalization gain towards 0
switches the layer's output off, and decaying biases has no regularizing purpose. Then re-check the learning rate,
since the old run's effective regularization was different.

**Weak answer:** "Adam and AdamW are basically the same; the difference is just implementation details, so it is probably
random seed variance." It does not know that the two weight decays are different regularizers, offers no way to check,
and blames noise without measuring it.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Adam's `weight_decay` is L2 through the gradient, divided by $\sqrt{\hat{s}}$; AdamW decays uniformly by $\eta\lambda$ | 3 |
| Says which weights suffer (small-gradient ones, pretrained weights pulled to 0) | 2 |
| A concrete check (optimizer class, per-layer norms, an AdamW rerun) | 1 |
| Fix with AdamW and parameter groups excluding biases and norm gains (with the reason) | 2 |

## Scoring

Total 32 pts. Pass ≥ 70% (23 pts). Topic ids to revisit for each lost criterion: momentum and Adam arithmetic → this
lesson's worked example; learning-rate limits and conditioning → A4.4; L2 as a prior → B2.2; weight decay in training →
C3.5; parameter groups and normalization gains → C3.4.
