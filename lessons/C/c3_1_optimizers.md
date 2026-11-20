# C3.1 Optimizers: SGD, momentum, Adam and AdamW from scratch

**Core** · Part C, week C3 (course week 15) · ~2.5 h · Lab:
[`labs/C/c3_1_optimizers.py`](../../labs/C/c3_1_optimizers.py)

## Why it matters

The **optimizer** is the rule that turns a gradient into a parameter update, and it decides whether a model trains in
an hour, in a day, or not at all. Plain SGD crawls along the long, thin valleys that real loss surfaces are full of;
momentum and Adam fix most of that, which is why nearly every model you will train or fine-tune uses Adam or AdamW. The
bugs here are quiet: copy `weight_decay=0.1` from a paper that used AdamW into `torch.optim.Adam` and you get a different,
usually worse, regularizer with no error message. Writing the four optimizers yourself, and checking them against
`torch.optim` to ten decimal places, is the fastest way to know exactly what each hyperparameter does.

## Prerequisite check

- Can you write one gradient-descent step and say why too large a learning rate diverges on a quadratic ($\eta < 2/\lambda_{\max}$)?
  If not, revisit [A4.4](../A/a4_4_gradient_descent.md).
- Can you say what the condition number of a quadratic's Hessian measures and why a large one makes gradient descent
  zig-zag? If not, revisit [A4.4](../A/a4_4_gradient_descent.md).
- Can you say what L2 regularization adds to a loss and to its gradient? If not, revisit
  [B2.2](../B/b2_2_regularization.md).
- Can you write the PyTorch training step (`zero_grad`, forward, loss, `backward`, `step`) and say what `optimizer.step()`
  reads? If not, revisit [C2.1](c2_1_tensors_autograd_modules.md).
- Can you say what goes in a checkpoint's `"optimizer"` entry and why? If not, revisit
  [C2.3](c2_3_saving_reproducibility_devices.md).

## Intuition

**SGD** walks downhill: $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\,\mathbf{g}$. In a long, thin valley (A4.4) the gradient points mostly
*across* the valley, at the nearer wall, not along the floor towards the minimum. The learning rate has to be small
enough not to overshoot the steep walls, and then progress along the gentle floor is painfully slow. You see the
zig-zag in the key plot.

**Momentum** keeps a running sum of past gradients, the **velocity**, and steps along that instead. Across the valley
the gradient flips sign every step, so successive contributions partly cancel; along the floor it points the same way every
step, so contributions add up. The result: damped oscillation across, acceleration along. A ball rolling downhill
behaves the same way, which is where the name comes from.

**Adam** goes one step further and gives every parameter its own step size. It keeps two running averages per
parameter: of the gradient (like momentum) and of the *squared* gradient. Dividing the first by the square root of the
second makes the step roughly "$\eta$ in the direction the gradient has been pointing", whatever the gradient's scale. A
parameter whose gradient is always tiny (a weight on a pixel that is almost always dark) moves as fast as one whose
gradient is large. That is why Adam needs less learning-rate tuning than SGD (it still needs some) and why it is the default for
transformers.

**AdamW** fixes how Adam does weight decay. Adding $\lambda\boldsymbol{\theta}$ to the gradient (L2, B2.2) and then dividing by Adam's per-parameter
scale makes the decay strong on parameters with small gradients and weak on parameters with large ones, which is not
what a prior on the weights means. AdamW applies the decay directly to the weights, outside Adam's scaling, so every
weight shrinks by the same factor each step.

> **Bridge:** momentum is (up to a constant factor) an exponentially weighted moving average, the same smoothing a dashboard applies to a noisy
> latency metric so a single spike does not trigger an alert. **Where it breaks:** a dashboard only *displays* the
> smoothed value; the optimizer *acts* on it, so the smoothing feeds back into what it measures next. Too much momentum
> overshoots and oscillates, which a dashboard never does.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\boldsymbol{\theta}_t$ | parameters after step $t$ ($\boldsymbol{\theta}_0$ = initial) | any; one tensor per parameter |
| $\mathbf{g}_t$ | gradient of the batch loss at $\boldsymbol{\theta}_{t-1}$, $\nabla_{\boldsymbol{\theta}}\mathcal{L}_t$ | same as $\boldsymbol{\theta}$ |
| $\eta$ | learning rate | scalar |
| $\mu$ | momentum coefficient (PyTorch `momentum`), usually 0.9 | scalar in $[0, 1)$ |
| $\mathbf{v}_t$ | momentum buffer (velocity) | same as $\boldsymbol{\theta}$ |
| $\beta_1, \beta_2$ | Adam's decay rates for the two running averages (`betas`), usually 0.9 and 0.999 | scalars in $[0, 1)$ |
| $\mathbf{m}_t, \mathbf{s}_t$ | Adam's first moment (mean of $\mathbf{g}$) and second moment (mean of $\mathbf{g}\odot\mathbf{g}$) | same as $\boldsymbol{\theta}$ |
| $\hat{\mathbf{m}}_t, \hat{\mathbf{s}}_t$ | the bias-corrected moments | same as $\boldsymbol{\theta}$ |
| $\epsilon$ | a small constant that prevents division by 0 (`eps`, $10^{-8}$) | scalar |
| $\lambda$ | weight-decay strength (`weight_decay`) | scalar |
| $t$ | step counter, starting at 1 | int |

Adam's second moment is usually written $\mathbf{v}_t$; this lesson calls it $\mathbf{s}_t$ so it cannot be confused with the momentum
buffer. All operations on vectors below are elementwise: $\mathbf{g}^2$ means $\mathbf{g}\odot\mathbf{g}$, and $\sqrt{\cdot}$ and division act entry by entry.

**SGD with L2.** With weight decay $\lambda$, PyTorch's `SGD` adds $\lambda\boldsymbol{\theta}$ to the gradient:

$$\boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \eta\,(\mathbf{g}_t + \lambda\boldsymbol{\theta}_{t-1}) = (1 - \eta\lambda)\,\boldsymbol{\theta}_{t-1} - \eta\,\mathbf{g}_t.$$

The second form shows that for plain SGD, L2 regularization and "shrink every weight by the factor $1 - \eta\lambda$" are the same
thing. Remember this; for Adam they are not.

**Momentum** (PyTorch's form, as in C2.3):

$$\mathbf{v}_1 = \mathbf{g}_1, \qquad \mathbf{v}_t = \mu\,\mathbf{v}_{t-1} + \mathbf{g}_t, \qquad \boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \eta\,\mathbf{v}_t.$$

Unroll the recursion: $\mathbf{v}_t = \mathbf{g}_t + \mu\,\mathbf{g}_{t-1} + \mu^2\mathbf{g}_{t-2} + \dots + \mu^{t-1}\mathbf{g}_1$, a sum of past gradients in which a gradient
$k$ steps old has weight $\mu^k$. Two cases explain everything:

- *Gradient constant, $\mathbf{g}_t = \mathbf{g}$* (along the valley floor): $\mathbf{v}_t = \mathbf{g}(1 + \mu + \dots + \mu^{t-1})$. This is a geometric series: call the bracket $S$;
  then $\mu S = \mu + \dots + \mu^t$, and subtracting, $S - \mu S = 1 - \mu^t$, so $S = (1 - \mu^t)/(1 - \mu)$. Since $\mu^t \to 0$, $\mathbf{v}_t \to \mathbf{g}/(1 - \mu)$.
  With $\mu = 0.9$ the step grows to $10\,\eta\,\mathbf{g}$: ten times faster along a consistent direction.
- *Gradient alternating, $+g, -g, +g, \dots$* (across the valley): each new gradient partly cancels the velocity. Once it
  settles, $v_t$ alternates between $+a$ and $-a$, and $a = g - \mu a$ (the new gradient minus the decayed old velocity of the
  opposite sign) gives $a = g/(1 + \mu) \approx 0.53\,g$ for $\mu = 0.9$. Check the first steps: $v_1 = g$, $v_2 = 0.9g - g = -0.1g$,
  $v_3 = -0.09g + g = 0.91g$, $v_4 = 0.819g - g = -0.181g$, settling towards $\pm 0.53g$.

Consistent directions are amplified by $1/(1 - \mu) = 10$, oscillating ones scaled by $1/(1 + \mu) \approx 0.53$: a ratio of 19 in favour of the
direction that matters.

On a quadratic with condition number $\kappa$, the best plain gradient descent shrinks the error by a factor of about
$(\kappa - 1)/(\kappa + 1)$ per step and well-tuned momentum by about $(\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$ (Polyak's heavy-ball result; stated, not
derived here). For the lab's $\kappa = 50$: $49/51 = 0.96$ versus $6.07/8.07 = 0.75$. Shrinking the error by a factor of $e$ takes $1/(-\ln 0.96) \approx 25$ steps
against $1/(-\ln 0.75) \approx 3.5$.

**Adam.** Two exponential moving averages, then a corrected ratio:

$$\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1 - \beta_1)\,\mathbf{g}_t, \qquad \mathbf{s}_t = \beta_2\mathbf{s}_{t-1} + (1 - \beta_2)\,\mathbf{g}_t^2, \qquad \mathbf{m}_0 = \mathbf{s}_0 = \mathbf{0},$$

$$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \qquad \hat{\mathbf{s}}_t = \frac{\mathbf{s}_t}{1 - \beta_2^t}, \qquad \boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon}.$$

*What an exponential moving average is.* Unrolling $m_t = \beta m_{t-1} + (1 - \beta)g_t$ gives $m_t = (1 - \beta)(g_t + \beta g_{t-1} + \beta^2 g_{t-2} + \dots)$: a weighted average of
past gradients in which each step back multiplies the weight by $\beta$. Unlike momentum's buffer it is scaled by $1 - \beta$, so its weights
add up to (nearly) 1 and $m$ is an average, not a sum. It "remembers" roughly the last $1/(1 - \beta)$ steps: about 10 for $\beta_1 = 0.9$, about
1,000 for $\beta_2 = 0.999$. So $\mathbf{m}$ estimates the recent mean of the gradient and $\mathbf{s}$ the recent mean of its square.

*Why the step is about $\eta$.* If a parameter's gradient has been roughly constant at $g$, then $\hat{m} \approx g$ and $\sqrt{\hat{s}} \approx \lvert g\rvert$, so the step is
$\eta\,g/\lvert g\rvert = \pm\eta$. If the gradient has been flipping sign, $\hat{m}$ is near 0 while $\sqrt{\hat{s}}$ is not, and the step is much smaller than
$\eta$. Adam's step size is set by $\eta$ and by how *consistent* the gradient is, not by how *large* it is. Multiply the loss by
1,000 and Adam's steps do not change, apart from the tiny $\epsilon$ (SGD's grow 1,000-fold).

*Why the bias correction.* Both averages start at $\mathbf{0}$, so early on they are too small. Unroll $\mathbf{m}_t$ as for momentum:
$\mathbf{m}_t = (1 - \beta_1)(\mathbf{g}_t + \beta_1\mathbf{g}_{t-1} + \dots + \beta_1^{t-1}\mathbf{g}_1)$. With a constant gradient $\mathbf{g}$ the bracket is a geometric sum,
$(1 - \beta_1^t)/(1 - \beta_1)$, so $\mathbf{m}_t = (1 - \beta_1^t)\,\mathbf{g}$. At $t = 1$ that is only $0.1\,\mathbf{g}$. Dividing by $1 - \beta_1^t$ gives back exactly $\mathbf{g}$; the
same argument with $\beta_2$ fixes $\mathbf{s}_t$. The factor $1 - \beta^t$ tends to 1, so the correction matters only for the first few
hundred steps (for $\beta_2 = 0.999$, about the first $1/(1 - \beta_2) = 1{,}000$).

*What goes wrong without it.* The uncorrected step for a constant gradient is
$\eta\,(1 - \beta_1^t)\,g/\big(\sqrt{1 - \beta_2^t}\,\lvert g\rvert\big) = \eta\,(1 - \beta_1^t)/\sqrt{1 - \beta_2^t}$. At $t = 1$: $\eta \times 0.1/\sqrt{0.001} = 3.16\,\eta$. Both moments are too
small, but $\mathbf{s}$ (with $\beta_2 = 0.999$) far more so, and it is in the denominator: the first steps are several times *too large*,
exactly when the weights are random and the gradients least trustworthy. The lab measures a peak of $6.5\,\eta$ at step 10.

**Adam + L2 versus AdamW.** `torch.optim.Adam(weight_decay=λ)` does what SGD does: it adds $\lambda\boldsymbol{\theta}$ to the gradient, and that sum
goes through $\mathbf{m}$ and $\mathbf{s}$. The decay part of each step is therefore roughly $\eta\lambda\theta/\sqrt{\hat{s}}$, divided by the parameter's own
gradient scale: large for weights with small gradients, small for weights with large ones. **AdamW** (Loshchilov and
Hutter, 2017) uses **decoupled weight decay**:

$$\boldsymbol{\theta} \leftarrow (1 - \eta\lambda)\,\boldsymbol{\theta}_{t-1}, \quad \text{then the Adam update with } \mathbf{g}_t \text{ (no } \lambda\boldsymbol{\theta} \text{ term)}.$$

Every weight shrinks by the same factor $1 - \eta\lambda$ per step, as in SGD. Two consequences you will meet in practice:

1. The same number means different things. AdamW's per-step shrink is $\eta\lambda$: with $\eta = 10^{-3}$ and $\lambda = 0.01$ it is $10^{-5}$ per
   step, about $1 - (1 - 10^{-5})^{750} = 0.75\%$ over the lab's 750 steps. Adam + L2 with $\lambda = 0.01$ is far stronger. Never copy a weight-decay
   value between the two.
2. AdamW's decay is tied to $\eta$, so a schedule (C3.2) that lowers the learning rate also lowers the decay.

## Worked example by hand

One parameter, $f(\theta) = \theta^2$, so $g = 2\theta$; start at $\theta_0 = 1$, $\eta = 0.1$.

**SGD.** $g_1 = 2$: $\theta_1 = 1 - 0.1 \times 2 = 0.8$. $g_2 = 1.6$: $\theta_2 = 0.8 - 0.16 = 0.64$.

**Momentum, $\mu = 0.9$.** $v_1 = g_1 = 2$, $\theta_1 = 0.8$. $g_2 = 1.6$, $v_2 = 0.9 \times 2 + 1.6 = 3.4$, $\theta_2 = 0.8 - 0.34 = 0.46$. The second step is larger than the
first although the gradient got smaller: the velocity remembers step 1.

**Adam, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$.**

| | step 1 | step 2 |
|---|---|---|
| $g$ | $2\theta_0 = 2$ | $2\theta_1 = 1.8$ |
| $m = \beta_1 m + (1 - \beta_1)g$ | $0 + 0.1 \times 2 = 0.2$ | $0.9 \times 0.2 + 0.1 \times 1.8 = 0.36$ |
| $s = \beta_2 s + (1 - \beta_2)g^2$ | $0 + 0.001 \times 4 = 0.004$ | $0.999 \times 0.004 + 0.001 \times 3.24 = 0.007236$ |
| $\hat{m} = m/(1 - \beta_1^t)$ | $0.2/0.1 = 2$ | $0.36/0.19 = 1.894737$ |
| $\hat{s} = s/(1 - \beta_2^t)$ | $0.004/0.001 = 4$ | $0.007236/0.001999 = 3.619810$ |
| step $\eta\,\hat{m}/(\sqrt{\hat{s}} + \epsilon)$ | $0.1 \times 2/2 = 0.1$ | $0.1 \times 1.894737/1.902580 = 0.099588$ |
| $\theta$ | $0.9$ | $0.800412$ |

The first step is exactly $\eta$: with one gradient, $\hat{m} = g$ and $\sqrt{\hat{s}} = \lvert g\rvert$. Without the bias correction, step 1 is
$0.1 \times 0.2/\sqrt{0.004} = 0.1 \times 0.2/0.063246 = 0.3162$, more than three times too big.

**Adam + L2 versus AdamW, $\lambda = 0.1$, step 1.** Adam + L2: the gradient becomes $2 + 0.1 \times 1 = 2.1$, and since the first step is
$\eta\,g/\lvert g\rvert$ for any $g$, it is still $0.1$: $\theta_1 = 0.9$. The decay term vanished inside Adam's normalization. AdamW: first shrink,
$\theta \leftarrow (1 - 0.1 \times 0.1) \times 1 = 0.99$, then the unchanged Adam step of $0.1$: $\theta_1 = 0.89$.

```text
== worked example: two steps by hand ==
SGD      lr 0.1:          theta_1 0.8000  theta_2 0.6400
momentum lr 0.1, mu 0.9:  theta_1 0.8000  theta_2 0.4600
Adam     lr 0.1, step 1:   g 2.0000  m 0.200000  v 0.004000  theta 0.900000
Adam     lr 0.1, step 2:   g 1.8000  m 0.360000  v 0.007236  theta 0.800412
Adam without bias correction: theta_1 0.6838 (a step of 0.3162, not 0.1)
Adam + L2 (lambda 0.1):  theta_1 0.9000   AdamW (lambda 0.1): theta_1 0.8900
```

(The lab prints Adam's second moment as `v`, the name PyTorch uses; it is $s$ in this lesson.)

## Key plot

![Left: on a quadratic valley with curvatures 0.5 and 25, SGD bounces across the valley and is still 0.4 from the minimum after 60 steps, while momentum and Adam reach it. Right: on the Rosenbrock function, momentum and Adam get the loss below 1e-4 in 2,000 steps while SGD stalls near 3](img/c3_1_optimizer_paths.png)

Left: SGD's learning rate is pinned just below the stability limit $2/25$ by the steep direction, so it bounces across the
valley and moves along the flat direction by only a factor $1 - 0.075 \times 0.5$ per step. Momentum oscillates too, but its
velocity carries it along the floor; Adam's per-parameter scaling takes it almost straight down the steep wall, then
along the floor, where it ends up rattling in a small box around the minimum (a constant learning rate never lets it
settle; C3.2). Right: the Rosenbrock function's curved, nearly flat valley is the same problem in a harder form.

## From scratch in NumPy

**The four optimizers.** Each is a small class that holds references to the parameter arrays and its own state, and
updates the parameters *in place* on `step()`, which is what a `torch.optim` optimizer does to `p.data`.

```python
class SGD:
    def __init__(self, params, lr, momentum=0.0, weight_decay=0.0):
        self.params, self.lr, self.mu, self.wd = params, lr, momentum, weight_decay
        self.v = [None] * len(params)                     # momentum buffers, created on step 1

    def step(self, grads):
        for i, (p, g) in enumerate(zip(self.params, grads)):
            g = g + self.wd * p                           # L2 through the gradient
            if self.mu:
                self.v[i] = g.copy() if self.v[i] is None else self.mu * self.v[i] + g
                g = self.v[i]
            p -= self.lr * g                              # in place

class Adam:
    def step(self, grads):
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            if self.decoupled:
                p *= 1 - self.lr * self.wd                # AdamW: shrink every weight equally
            else:
                g = g + self.wd * p                       # Adam + L2: decay goes through the moments
            m *= self.b1; m += (1 - self.b1) * g          # first moment
            v *= self.b2; v += (1 - self.b2) * g * g      # second moment
            m_hat = m / (1 - self.b1**self.t)             # bias correction
            v_hat = v / (1 - self.b2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

def AdamW(params, lr=1e-3, weight_decay=0.01, **kw):
    return Adam(params, lr=lr, weight_decay=weight_decay, decoupled=True, **kw)
```

`m *= ...; m += ...` updates the state arrays in place, so the lists `self.m` and `self.v` always hold the current moments.
The step counter `t` is part of the state: a resumed Adam with `t` reset to 0 would apply the large early bias
correction again (C2.3's reason to save the optimizer's `state_dict`).

**Checked against `torch.optim`.** The test problem is least squares on a `(32, 5)` input with 3 outputs, so each step's
gradient depends on where the parameters are and any difference would grow. Both copies start from the same `W (5, 3)`
and `b (3,)` in float64, and each computes its gradient with the same NumPy function; the torch copy receives it as
`p.grad` and calls `opt.step()`. After 100 steps every entry agrees to $10^{-10}$:

```text
== from scratch: four optimizers ==
SGD                 100 steps, loss 0.9708; matches torch.optim to 1e-10: OK
SGD + momentum 0.9  100 steps, loss 0.9702; matches torch.optim to 1e-10: OK
Adam                100 steps, loss 0.9725; matches torch.optim to 1e-10: OK
Adam + L2 0.1       100 steps, loss 0.9732; matches torch.optim to 1e-10: OK
AdamW 0.1           100 steps, loss 0.9710; matches torch.optim to 1e-10: OK
```

PyTorch computes Adam's step in a slightly different order (it divides $\sqrt{s}$ by $\sqrt{1 - \beta_2^t}$ before adding $\epsilon$, and folds
$1/(1 - \beta_1^t)$ into the step size); the results differ only by rounding, far below the tolerance.

**Paths on two surfaces.** The quadratic $f(\boldsymbol{\theta}) = \frac12\boldsymbol{\theta}^\top\mathbf{H}\boldsymbol{\theta}$ with $\mathbf{H} = \operatorname{diag}(0.5, 25)$, `(2, 2)`, has condition number $\kappa = 50$. SGD's
learning rate must stay below $2/25 = 0.08$ (A4.4), so the flat direction shrinks by only $1 - 0.075 \times 0.5 = 0.9625$ per step:
after 60 steps, $4 \times 0.9625^{60} \approx 0.40$ of the original $-4$ is still left, which is the $-0.4037$ below. The **Rosenbrock function**
$f(x, y) = (1 - x)^2 + 100(y - x^2)^2$ has its minimum at $(1, 1)$ at the end of a curved, almost flat valley; it is the standard
test for this problem. Each optimizer was given a reasonable learning rate (not a tuned one).

```text
== paths on two surfaces ==
quadratic, H = diag(0.5, 25), start (-4.0, 1.5), 60 steps:
  SGD lr 0.075             final f 4.08e-02  final point (-0.4037, +0.0005)
  momentum lr 0.04, 0.8    final f 2.23e-05  final point (-0.0032, -0.0013)
  Adam lr 0.1              final f 2.57e-02  final point (+0.0004, +0.0454)
Rosenbrock, start (-1.5, 2.0), 2000 steps (minimum at (1, 1)):
  SGD lr 0.0005            final f 2.78e+00  final point (-0.6656, +0.4510)
  momentum lr 0.0005, 0.9  final f 7.75e-05  final point (+0.9912, +0.9824)
  Adam lr 0.02             final f 2.17e-05  final point (+0.9953, +0.9907)
```

Adam's final quadratic loss is no better than SGD's, for an instructive reason: its flat coordinate is essentially at
0 ($+0.0004$), but the steep one ($+0.0454$) keeps overshooting. A constant step of about $\eta = 0.1$ cannot settle into a
minimum narrower than the step; the fix is to shrink $\eta$ over time (C3.2), not to switch optimizer.

**Bias correction, measured.** A constant gradient $g = 1$ isolates the effect: with the correction every step is exactly
$\eta$; without it the formula above, $(1 - 0.9^t)/\sqrt{1 - 0.999^t}$, rises from 3.16 to a peak of about 6.5 near step 10 and is still
26% too large at step 1,000.

```text
== bias correction ==
constant gradient g = 1, lr 0.001; step size divided by lr:
  step    1: corrected 1.000   uncorrected 3.162
  step    2: corrected 1.000   uncorrected 4.250
  step    5: corrected 1.000   uncorrected 5.797
  step   10: corrected 1.000   uncorrected 6.528
  step   20: corrected 1.000   uncorrected 6.241
  step   50: corrected 1.000   uncorrected 4.504
  step  100: corrected 1.000   uncorrected 3.241
  step 1000: corrected 1.000   uncorrected 1.258
```

Check step 2 by hand: $(1 - 0.81)/\sqrt{1 - 0.998001} = 0.19/0.044710 = 4.250$.

## With PyTorch

In real code you use `torch.optim` and never write these classes. The lab trains C2.2's 784-256-10 MLP on 6,000
Fashion-MNIST images for 8 epochs (750 steps), from the same initial weights and the same batch order, with three
optimizers: Adam without decay, `torch.optim.Adam(weight_decay=0.01)` (L2) and `torch.optim.AdamW(weight_decay=0.01)`.

To see *whose* weights the decay hits, the lab splits the first layer's weights `W1 (256, 784)` by input pixel. No pixel is 0 in
every image, but the 10% dimmest (79 pixels near the borders, mean intensity 0.005) carry almost no signal, so their
weights get tiny gradients. The printout gives each group's weight norm divided by its norm at initialization.

```text
== data: Fashion-MNIST ==
train 6000, val 1000; pixels that are 0 in every training image: 0 of 784
the 10% dimmest pixels (79): mean intensity 0.0046, the others 0.3193

== Adam + L2 versus AdamW ==
first-layer weight norm at initialization: on the dim pixels 2.921, on the others 8.76
Adam (no decay)  train 0.3679  val loss 0.4829  val acc 0.8360
                 |W1| / |W1 at init|: dim pixels 2.619, the others 1.952
Adam + L2 0.01   train 0.5286  val loss 0.5733  val acc 0.7940
                 |W1| / |W1 at init|: dim pixels 0.128, the others 0.574
AdamW 0.01       train 0.3676  val loss 0.4831  val acc 0.8370
                 |W1| / |W1 at init|: dim pixels 2.615, the others 1.944
```

Three things to read off:

1. **Adam enlarges weights that barely matter.** Without decay, the dim-pixel weights grew to 2.6 times their initial size,
   faster than the useful ones. Their gradients are tiny but Adam divides by $\sqrt{\hat{s}}$, which is tiny too, so they still
   take steps of about $\eta$, mostly driven by noise. That is a real argument for some weight decay with Adam.
2. **Adam + L2 is not uniform.** With L2 the dim-pixel weights fell to 13% of their initial size and the others to 57%,
   although without decay the dim ones grew *more*. The decay hit the low-gradient weights hardest, exactly the
   "divided by $\sqrt{\hat{s}}$" effect. It also decayed
   the useful weights so much that validation accuracy fell from 83.6% to 79.4%. $\lambda = 0.01$ through Adam is a strong
   regularizer.
3. **AdamW with the same number did almost nothing** here: $1 - \eta\lambda = 1 - 10^{-5}$ per step over 750 steps shrinks weights by
   0.75%, invisible next to the gradient updates. Real AdamW runs use $\lambda$ around 0.01–0.1 over hundreds of thousands of steps
   (C3.5 and F1.4 show it doing real work). The point is not that one is better at $\lambda = 0.01$; it is that the same
   hyperparameter value means a different regularizer in each.

## In practice

- **When to use it:**
  - *AdamW* is the default for transformers, fine-tuning (F1.4, J1.3) and most new work: $\eta$ around $10^{-4}$ to $10^{-3}$
    (lower for fine-tuning), betas `(0.9, 0.999)` (LLM pretraining often uses `(0.9, 0.95)`), $\lambda$ 0.01–0.1, with warmup and a
    decay schedule (C3.2).
  - *SGD with momentum 0.9* is still common for CNNs on images (D1.3) with a schedule; well tuned, it often generalizes as
    well as Adam or slightly better, but it needs more learning-rate tuning.
  - *Plain SGD* without momentum: almost never for neural networks.
- **Failure modes:**
  - *L2 where you meant decoupled decay* (`Adam(weight_decay=...)` with a value from an AdamW recipe). Notice it by printing
    the optimizer (`print(opt)` names the class) and by weight norms that fall much faster than expected.
  - *Decaying biases and normalization gains.* Weight decay pulls every decayed parameter towards 0, but a LayerNorm gain
    of 0 switches the layer off (C3.4). Common practice is two parameter groups, decay on weight matrices only:
    `AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}])`.
  - *Adam's `eps` too small for low precision.* In float16 (C4.2) $10^{-8}$ rounds to 0; mixed-precision training keeps the
    optimizer state in float32 for this reason.
  - *Optimizer state lost on resume* (C2.3): momentum restarts from 0 and Adam's step counter restarts, re-applying the
    large early bias correction; the loss jumps right after the resume.
  - *Comparing optimizers at one learning rate.* Each has its own good range (Adam around $10^{-3}$, SGD often $10^{-2}$ to $10^{-1}$);
    compare each at its best learning rate, found with a sweep or the range test (C3.2).
- **Defaults that work:** `torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)` as a first try. PyTorch defaults: `Adam`
  `lr=1e-3`, `betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=0`; `AdamW` the same with `weight_decay=0.01`; `SGD` `momentum=0`,
  `dampening=0`, `nesterov=False` (VERIFY (as of 2026-11), torch 2.14.1). Adam keeps two extra tensors per parameter, so its
  state is twice the model's size (C2.3).

## Exercises

Save your work to `my-work/C/c3_1_optimizers.md` (or `.py`) and ask for a review.

1. **By hand:** (a) Momentum with $\mu = 0.9$ and a constant gradient $g = 1$: compute $v_1$, $v_2$, $v_3$ and the limit of $v_t$. With
   $\eta = 0.01$, what step does the parameter take in the long run? (b) Adam with $\eta = 0.1$, default betas, gradients $g_1 = 4$ and
   $g_2 = -4$ (the sign flipped). Compute $m$, $s$, $\hat{m}$, $\hat{s}$ and the step for both steps. Compare step 2's size with step 1's and say
   what that tells you about Adam in an oscillating direction. (c) A weight $\theta = 0.5$ receives zero gradient from the data
   (its input pixel is always 0). With $\eta = 10^{-3}$ and $\lambda = 0.01$, compute its value after one step of Adam + L2 and one step of
   AdamW, both from fresh optimizer state. How many times larger is the first change than the second?
2. **Code:** Add `nesterov=True` to the from-scratch `SGD` class and write an `RMSprop` class, each matching
   `torch.optim.SGD(..., momentum=0.9, nesterov=True)` and `torch.optim.RMSprop(...)` (default `alpha=0.99`, `eps=1e-8`) to $10^{-10}$ over
   100 steps on the lab's least-squares problem. Look up each update rule in the PyTorch documentation (VERIFY (as of
   2026-11), torch 2.14.1). Then, on the lab's quadratic ($\kappa = 50$, start $(-4, 1.5)$), find for each of SGD, momentum, Nesterov,
   RMSprop and Adam the learning rate from the grid $\{0.001, 0.003, 0.01, 0.03, 0.1, 0.3\}$ (momentum 0.9 where used) that reaches
   $f < 10^{-6}$ in the fewest steps (at most 2,000), and report a table of learning rate and steps.
3. **Think:** A colleague fine-tunes a model with `torch.optim.Adam(model.parameters(), lr=2e-5, weight_decay=0.1)`, copying
   the hyperparameters from a paper that used AdamW. Training works but the results are a few points worse than the
   paper's. What is different about the regularization they actually applied, which parameters suffer most, how would
   you confirm it from the trained model and the optimizer, and what would you change in the code (including which
   parameters should not be decayed at all)?

## Takeaways

1. Momentum keeps a decaying sum of past gradients: it accelerates by up to $1/(1 - \mu)$ along consistent directions and
   damps oscillation across a valley, which fixes most of SGD's trouble with ill-conditioned losses.
2. Adam divides a running mean of the gradient by the root of a running mean of its square, so every parameter steps
   about $\eta$ in its consistent direction, whatever the gradient's scale.
3. Bias correction divides the zero-initialized moments by $1 - \beta^t$. Without it Adam's first steps are several times too
   large (3.16× at step 1 with default betas), not too small.
4. `Adam(weight_decay=λ)` is L2 through the gradient, divided by each parameter's gradient scale; `AdamW` shrinks every
   weight by $1 - \eta\lambda$ per step. For SGD the two are the same; for Adam they are different regularizers, and their
   $\lambda$ values do not transfer.
5. An optimizer is a small stateful object; matching `torch.optim` to $10^{-10}$ over 100 steps proves you know every term,
   and the state (buffers and step count) belongs in every checkpoint.

**What builds on this:** [C3.2](c3_2_lr_schedules.md) (learning-rate schedules, and why Adam's rattling needs one);
[C3.5](c3_5_regularization.md) (weight decay as a regularizer, with AdamW); [C4.2](c4_2_mixed_precision.md) (optimizer state in
mixed precision); [C4.3](c4_3_debugging_training.md) (reading loss curves for a wrong learning rate);
[F1.4](../F/f1_4_small_gpt.md) (AdamW with warmup and cosine decay for a small GPT); [J1.3](../J/j1_3_lora_qlora.md) (AdamW for
LoRA fine-tuning).

**References:** D. P. Kingma, J. Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015, arXiv:1412.6980 (VERIFY link:
https://arxiv.org/abs/1412.6980). I. Loshchilov, F. Hutter, "Decoupled Weight Decay Regularization", ICLR 2019,
arXiv:1711.05101 (VERIFY link: https://arxiv.org/abs/1711.05101). B. T. Polyak, "Some methods of speeding up the convergence
of iteration methods", *USSR Computational Mathematics and Mathematical Physics*, 1964 (the heavy-ball method). I.
Sutskever, J. Martens, G. Dahl, G. Hinton, "On the importance of initialization and momentum in deep learning", ICML
2013. PyTorch documentation, "torch.optim" (VERIFY link: https://pytorch.org/docs/stable/optim.html).
