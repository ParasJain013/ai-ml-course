# C3.4 Normalization: BatchNorm and LayerNorm

**Core** · Part C, week C3 (course week 15) · ~2 h · Lab:
[`labs/C/c3_4_normalization.py`](../../labs/C/c3_4_normalization.py)

## Why it matters

C3.3 chose the weights' scale so the signal starts at a steady size. Training then changes the weights, and the scale
drifts. **Normalization layers** fix the scale *during* training: they rescale each layer's activations to mean 0 and
standard deviation 1, then let the network learn the scale it actually wants. **BatchNorm** made very deep CNNs
trainable and is in every ResNet (D1.3); **LayerNorm** is in every transformer block (F1.2). BatchNorm is also the
source of one of the most common production bugs in deep learning: it behaves differently in training and evaluation,
so a model served without `model.eval()` gives predictions that depend on whichever other requests happen to share its
batch, or crashes on a batch of one.

## Prerequisite check

- Can you standardize a column (subtract the mean, divide by the standard deviation), and say why its statistics come
  from the training data? If not, revisit [B1.4](../B/b1_4_data_leakage.md).
- Can you say what `model.train()` and `model.eval()` switch, and what a buffer is? If not, revisit
  [C2.2](c2_2_dataset_dataloader_training_loop.md) and [C2.1](c2_1_tensors_autograd_modules.md).
- Can you differentiate a function of several variables with the chain rule, including through a mean? If not, revisit
  [A4.3](../A/a4_3_chain_rule_graphs.md).
- Can you say why a deep plain MLP with PyTorch's default initialization does not train? If not, revisit
  [C3.3](c3_3_initialization.md).
- Can you say what the biased and unbiased variance estimates divide by? If not, revisit
  [A6.1](../A/a6_1_descriptive_statistics_eda.md).

## Intuition

Standardizing the input features (B1.4) helps a linear model because every feature arrives on the same scale. A deep
network's hidden layers are linear models too, and their inputs are the previous layer's activations, whose scale
changes every time the earlier weights change. A normalization layer standardizes those activations again, inside the
network, on every forward pass.

The two layers differ only in *which numbers they average over*. Picture a batch as a table: rows are examples, columns
are features (units).

- **BatchNorm** standardizes each *column*: for unit $j$, it subtracts the mean of unit $j$ over the batch and divides by its
  standard deviation over the batch. Each example's output depends on the other examples in the batch.
- **LayerNorm** standardizes each *row*: for example $i$, it subtracts the mean of its own features and divides by their
  standard deviation. Each example is handled alone.

Both then apply a learned per-feature scale $\gamma$ and shift $\beta$. Without them, every unit would be forced to mean 0 and
standard deviation 1 forever, which removes expressive power (a ReLU after it would always zero exactly half its
inputs); with them the network can learn any scale, including undoing the normalization ($\gamma = \sigma$, $\beta = \mu$). What changes is that
the scale is now a single parameter $\gamma$, decoupled from the weights, instead of the product of every weight matrix
below.

BatchNorm's dependence on the batch causes its train/eval split. In training it uses the current batch's mean and
variance. At prediction time there may be one example, and a prediction must not depend on what else is in the batch,
so BatchNorm keeps **running statistics** (an exponential moving average of the batch means and variances seen during
training) and uses those, fixed, in eval mode. LayerNorm needs none of this: it is identical in both modes.

Why it helps: the original paper argued that it reduces "internal covariate shift" (each layer's input distribution
changing as earlier layers train); later experiments (Santurkar et al., 2018) found that explanation incomplete and
showed that BatchNorm makes the loss surface smoother, so larger learning rates are stable. In practice the effects you
can count on are the ones the lab measures: the scale at every layer is right regardless of initialization, and larger
learning rates stop diverging.

> **Bridge:** BatchNorm in training mode is like computing a z-score with `AVG()` and `STDDEV()` window functions over the
> current page of a query result: the same row gets a different score depending on which other rows share its page.
> Eval mode replaces the window functions with constants stored from training. **Where it breaks:** a SQL window
> function never mutates anything, but a BatchNorm forward pass in train mode *writes* its batch statistics into the
> running averages, even under `torch.no_grad()`.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{X}$ | a batch of pre-activations entering the layer, entry $x_{ij}$ = example $i$, feature $j$ | `(B, d)` |
| $B$, $d$ | batch size, number of features | ints |
| $\boldsymbol{\mu}$, $\boldsymbol{\sigma}^2$ | BatchNorm: per-feature mean and biased variance over the batch | `(d,)` |
| $\hat{\mathbf{X}}$ | the normalized batch | `(B, d)` |
| $\boldsymbol{\gamma}$, $\boldsymbol{\beta}$ | learned per-feature scale and shift (PyTorch `weight` and `bias`), initialized to 1 and 0 | `(d,)` |
| $\mathbf{Y}$ | the layer's output | `(B, d)` |
| $\epsilon$ | small constant added to the variance (`eps`, $10^{-5}$) | scalar |
| $\hat{\sigma}$ | $\sqrt{\sigma^2 + \epsilon}$ for one feature (BatchNorm) or one example (LayerNorm) | scalar |
| $m$ | the running averages' update weight (PyTorch `momentum`, 0.1); not C3.1's momentum | scalar |
| $\mathbf{G}$ | gradient of the loss with respect to $\hat{\mathbf{X}}$, $\partial\mathcal{L}/\partial\hat{\mathbf{X}}$ | `(B, d)` |

**BatchNorm forward, training mode.** For each feature $j$:

$$\mu_j = \frac1B\sum_{i=1}^{B}x_{ij}, \qquad \sigma_j^2 = \frac1B\sum_{i=1}^{B}(x_{ij} - \mu_j)^2, \qquad \hat{x}_{ij} = \frac{x_{ij} - \mu_j}{\sqrt{\sigma_j^2 + \epsilon}}, \qquad y_{ij} = \gamma_j\hat{x}_{ij} + \beta_j.$$

$\epsilon$ keeps the division safe when a feature is constant over the batch. Each column of $\hat{\mathbf{X}}$ has mean 0 and (up to $\epsilon$)
standard deviation 1.

**Running statistics.** After each training forward pass:

$$\text{running\_mean} \leftarrow (1 - m)\,\text{running\_mean} + m\,\boldsymbol{\mu}, \qquad \text{running\_var} \leftarrow (1 - m)\,\text{running\_var} + m\,\boldsymbol{\sigma}^2\frac{B}{B - 1}.$$

They start at 0 and 1. Note the asymmetry PyTorch uses: the batch is normalized with the *biased* variance (divide by $B$),
but the running variance stores the *unbiased* one (divide by $B - 1$, A6.1), an estimate of the population variance.

**BatchNorm, eval mode:** $\hat{x}_{ij} = (x_{ij} - \text{running\_mean}_j)/\sqrt{\text{running\_var}_j + \epsilon}$. Now each example's output depends only on itself, and the
layer is just a fixed affine map per feature.

**LayerNorm** (forward identical in both modes): for each example $i$, $\mu_i = \frac1d\sum_j x_{ij}$, $\sigma_i^2 = \frac1d\sum_j(x_{ij} - \mu_i)^2$,
$\hat{x}_{ij} = (x_{ij} - \mu_i)/\sqrt{\sigma_i^2 + \epsilon}$, and $y_{ij} = \gamma_j\hat{x}_{ij} + \beta_j$ with $\boldsymbol{\gamma}, \boldsymbol{\beta}$ still per *feature*. No running statistics.

**Two invariances** (ignoring $\epsilon$). Adding a constant $c$ to every $x_{ij}$ in column $j$ shifts $\mu_j$ by $c$ and leaves $x_{ij} - \mu_j$ unchanged;
multiplying the column by $a > 0$ multiplies both $x_{ij} - \mu_j$ and $\sigma_j$ by $a$. So $\hat{\mathbf{X}}$ is unchanged by either. Two consequences: a bias
in the linear layer right before a BatchNorm is useless (the mean subtraction removes it, and $\beta$ provides the shift), so
it is created with `bias=False`; and the layer's output does not depend on the scale of the weights feeding it, which is
why initialization matters much less once normalization is in place.

**Backward.** Work with one feature (BatchNorm) and drop the index $j$: inputs $x_1, \dots, x_B$, outputs $y_i = \gamma\hat{x}_i + \beta$, and
upstream gradients $\partial\mathcal{L}/\partial y_i$. The easy parts:

$$\frac{\partial\mathcal{L}}{\partial\gamma} = \sum_i\frac{\partial\mathcal{L}}{\partial y_i}\hat{x}_i, \qquad \frac{\partial\mathcal{L}}{\partial\beta} = \sum_i\frac{\partial\mathcal{L}}{\partial y_i}, \qquad g_i := \frac{\partial\mathcal{L}}{\partial\hat{x}_i} = \gamma\frac{\partial\mathcal{L}}{\partial y_i}.$$

The hard part is $\partial\hat{x}_i/\partial x_k$, because $x_k$ enters $\hat{x}_i$ three ways: directly (if $k = i$), through $\mu$, and through $\hat{\sigma}$.

Write $\mathbb{1}[i = k]$ for 1 when $i = k$ and 0 otherwise; then $\partial x_i/\partial x_k = \mathbb{1}[i = k]$.

1. $\partial\mu/\partial x_k = 1/B$, so a deviation changes by $\partial(x_l - \mu)/\partial x_k = \mathbb{1}[l = k] - \frac1B$.
2. $\hat{\sigma}^2 = \frac1B\sum_l(x_l - \mu)^2 + \epsilon$. Differentiating each square with the chain rule ($\partial u^2 = 2u\,\partial u$), $\frac{\partial\hat{\sigma}^2}{\partial x_k} = \frac2B\sum_l(x_l - \mu)\big(\mathbb{1}[l = k] - \frac1B\big) = \frac2B(x_k - \mu) - \frac{2}{B^2}\sum_l(x_l - \mu)$, and the last sum is 0
   (deviations from the mean sum to zero). So $\frac{\partial\hat{\sigma}^2}{\partial x_k} = \frac2B(x_k - \mu)$, and since $\frac{\partial\hat{\sigma}}{\partial\hat{\sigma}^2} = \frac{1}{2\hat{\sigma}}$: $\frac{\partial\hat{\sigma}}{\partial x_k} = \frac{x_k - \mu}{B\hat{\sigma}} = \frac{\hat{x}_k}{B}$.
3. $\hat{x}_i = (x_i - \mu)/\hat{\sigma}$, by the quotient rule ($\partial(u/v) = \partial u/v - u\,\partial v/v^2$, with $u = x_i - \mu$, $v = \hat{\sigma}$) and $\frac{x_i - \mu}{\hat{\sigma}} = \hat{x}_i$:
   $$\frac{\partial\hat{x}_i}{\partial x_k} = \frac{\mathbb{1}[i = k] - \frac1B}{\hat{\sigma}} - \frac{x_i - \mu}{\hat{\sigma}^2}\cdot\frac{\hat{x}_k}{B} = \frac{1}{\hat{\sigma}}\Big(\mathbb{1}[i = k] - \frac1B - \frac{\hat{x}_i\hat{x}_k}{B}\Big).$$
4. Chain rule, summing over every output $\hat{x}_i$ that $x_k$ affects:
   $$\frac{\partial\mathcal{L}}{\partial x_k} = \sum_i g_i\frac{\partial\hat{x}_i}{\partial x_k} = \frac{1}{\hat{\sigma}}\Big(g_k - \frac1B\sum_i g_i - \hat{x}_k\cdot\frac1B\sum_i g_i\hat{x}_i\Big).$$

In words: the incoming gradient, minus its mean, minus its component along $\hat{\mathbf{x}}$, divided by $\hat{\sigma}$. The two subtractions are the
invariances again: shifting or scaling all of a feature's inputs does not change the output, so the gradient has no
component in those directions, and $\sum_k\partial\mathcal{L}/\partial x_k = 0$. In matrix form for the whole batch, with means over the batch axis:

$$\frac{\partial\mathcal{L}}{\partial\mathbf{X}} = \frac{1}{\hat{\boldsymbol{\sigma}}}\odot\Big(\mathbf{G} - \operatorname{mean}_0(\mathbf{G}) - \hat{\mathbf{X}}\odot\operatorname{mean}_0(\mathbf{G}\odot\hat{\mathbf{X}})\Big), \qquad \mathbf{G} = \frac{\partial\mathcal{L}}{\partial\mathbf{Y}}\odot\boldsymbol{\gamma}.$$

LayerNorm's backward is the same formula with the means taken over the feature axis (each example's features play the
role of the batch). In eval mode BatchNorm's statistics are constants, so its backward is just $\mathbf{G}/\hat{\boldsymbol{\sigma}}$.

## Worked example by hand

A batch of $B = 4$ examples with $d = 3$ features ($\epsilon$ is too small to change the fourth decimal; $\gamma = 1$, $\beta = 0$):

$$\mathbf{X} = \begin{pmatrix}1 & 2 & 3\\ 3 & 2 & 1\\ 3 & 6 & 1\\ 9 & 6 & 3\end{pmatrix}.$$

**BatchNorm, column by column.**

- Feature 1, $(1, 3, 3, 9)$: $\mu = 16/4 = 4$; deviations $(-3, -1, -1, 5)$; $\sigma^2 = (9 + 1 + 1 + 25)/4 = 9$, $\sigma = 3$; $\hat{x} = (-1, -0.3333, -0.3333, 1.6667)$.
- Feature 2, $(2, 2, 6, 6)$: $\mu = 4$; deviations $(-2, -2, 2, 2)$; $\sigma^2 = 16/4 = 4$, $\sigma = 2$; $\hat{x} = (-1, -1, 1, 1)$.
- Feature 3, $(3, 1, 1, 3)$: $\mu = 2$; deviations $(1, -1, -1, 1)$; $\sigma^2 = 1$; $\hat{x} = (1, -1, -1, 1)$.

**LayerNorm, row by row.** Row 1, $(1, 2, 3)$: $\mu = 2$, $\sigma^2 = (1 + 0 + 1)/3 = 2/3$, $\sigma = 0.8165$, $\hat{x} = (-1.2247, 0, 1.2247)$. Row 4, $(9, 6, 3)$: $\mu = 6$,
$\sigma^2 = (9 + 0 + 9)/3 = 6$, $\sigma = 2.4495$, $\hat{x} = (1.2247, 0, -1.2247)$. Rows 1 and 4 have very different values but the same *shape* (evenly spaced),
so LayerNorm maps them to the same pattern, mirrored. Row 3, $(3, 6, 1)$: $\mu = 10/3$, deviations $(-1/3, 8/3, -7/3)$, $\sigma^2 = (1 + 64 + 49)/27 = 4.2222$,
$\sigma = 2.0548$, $\hat{x} = (-0.1622, 1.2978, -1.1355)$.

**Running statistics after this one training step** ($m = 0.1$, starting at 0 and 1): running mean $0.9 \times 0 + 0.1 \times (4, 4, 2) = (0.4, 0.4, 0.2)$. The
unbiased variances are $\sigma^2 \times 4/3 = (12, 5.3333, 1.3333)$, so running var $= 0.9 \times 1 + 0.1 \times (12, 5.3333, 1.3333) = (2.1, 1.4333, 1.0333)$. After one step the running
statistics are still far from the batch's: they need many steps to converge, which is why a model evaluated very early
in training does badly in eval mode.

**Backward for feature 2**, with upstream gradient $\partial\mathcal{L}/\partial\mathbf{y} = (1, 0, 0, 0)$ (only example 1's output matters) and $\gamma = 1$, so $\mathbf{g} = (1, 0, 0, 0)$:
$\operatorname{mean}(\mathbf{g}) = 0.25$; $\mathbf{g}\odot\hat{\mathbf{x}} = (-1, 0, 0, 0)$, mean $-0.25$; so $\partial\mathcal{L}/\partial\mathbf{x} = \frac12\big((1, 0, 0, 0) - 0.25 - (-1, -1, 1, 1)\times(-0.25)\big) = \frac12(0.5, -0.5, 0, 0) = (0.25, -0.25, 0, 0)$.
Raising $x_1$ raises $\hat{x}_1$, but also raises the mean and the spread, which is why the gradient is $0.25$, not $1/\sigma = 0.5$, and why raising
$x_2$ (the other example at $-1$) lowers $\hat{x}_1$. The gradient sums to 0.

```text
== worked example: BatchNorm and LayerNorm by hand ==
batch mean per feature [4.0, 4.0, 2.0], biased variance [9.0, 4.0, 1.0]
BatchNorm output (gamma 1, beta 0, eps 1e-5):
[[-1.     -1.      1.    ]
 [-0.3333 -1.     -1.    ]
 [-0.3333  1.     -1.    ]
 [ 1.6667  1.      1.    ]]
LayerNorm output (gamma 1, beta 0, eps 1e-5):
[[-1.2247  0.      1.2247]
 [ 1.2247  0.     -1.2247]
 [-0.1622  1.2978 -1.1355]
 [ 1.2247  0.     -1.2247]]
running mean after one step: [0.4, 0.4, 0.2]
running var after one step:  [2.1, 1.4333, 1.0333]  (unbiased batch var [12.0, 5.3333, 1.3333])
backward, feature 2, dL/dy = [1.0, 0.0, 0.0, 0.0]: dL/dx = [0.25, -0.25, 0.0, 0.0] (sum 0.0)
```

## Key plot

![Left: at initialization, a 20-layer ReLU MLP without normalization has activations shrinking to 0.02 with the default init and about 1 with He init; with BatchNorm both inits give 0.58 at every layer. Right: training loss over 279 steps; without normalization the default init stays at 2.30 and He init at learning rate 0.1 diverges, while both BatchNorm runs train](img/c3_4_batchnorm_deep_mlp.png)

Left: with BatchNorm every layer's ReLU output has the same standard deviation, $0.58$, whatever the initialization: that
is the standard deviation of $\operatorname{relu}(z)$ for a standard normal $z$, $\sqrt{\frac12 - \frac{1}{2\pi}} = 0.584$. Right: without normalization, the PyTorch default
initialization never leaves $\ln 10$ and He initialization diverges at learning rate 0.1; with BatchNorm both inits train,
at either learning rate.

## From scratch in NumPy

**BatchNorm forward**, with the running statistics as a small dict the function updates:

```python
def batchnorm_forward(X, gamma, beta, running, training):
    if training:
        mu, var = X.mean(axis=0), X.var(axis=0)            # (d,), biased variance
        B = X.shape[0]
        running["mean"] = (1 - BN_MOMENTUM) * running["mean"] + BN_MOMENTUM * mu
        running["var"] = (1 - BN_MOMENTUM) * running["var"] + BN_MOMENTUM * var * B / (B - 1)
    else:
        mu, var = running["mean"], running["var"]           # fixed: no dependence on the batch
    sigma = np.sqrt(var + EPS)
    X_hat = (X - mu) / sigma                                # (B, d)
    return gamma * X_hat + beta, (X_hat, sigma, gamma)
```

**One backward for both layers**: the formula above, with the means over `axis=0` (BatchNorm) or `axis=1` (LayerNorm). The
`(d,)`-shaped `sigma` of BatchNorm and the `(B, 1)`-shaped `sigma` of LayerNorm both broadcast correctly against `(B, d)` (A1.2).

```python
def norm_backward(dY, cache, axis):
    X_hat, sigma, gamma = cache
    G = dY * gamma                                          # (B, d): dL/dx_hat
    dX = (G - G.mean(axis=axis, keepdims=True)
           - X_hat * (G * X_hat).mean(axis=axis, keepdims=True)) / sigma
    return dX, (dY * X_hat).sum(axis=0), dY.sum(axis=0)     # dX, dgamma (d,), dbeta (d,)
```

**Checked against `nn.BatchNorm1d` and `nn.LayerNorm`** in float64. For BatchNorm, three training steps on batches of 32
with mean 3 and standard deviation 2, each with a random upstream gradient: the outputs, all three gradients and the
running statistics agree to $10^{-10}$ after every step; then eval mode on a new batch, where predicting example 0 alone or
inside the batch gives the same answer.

```text
== from scratch: BatchNorm and LayerNorm ==
BatchNorm1d, train mode, 3 steps: output, dX, dgamma, dbeta, running mean and var match: OK
  running mean after 3 steps [0.69, 0.8218, 0.8737, 0.7656, 0.9158]
  running var after 3 steps  [1.5628, 1.7622, 1.8129, 2.0285, 1.8188]
BatchNorm1d, eval mode: output uses the running statistics and matches: OK
  eval mode, example 0 alone or in the batch of 4: identical = True
LayerNorm: output, dX, dgamma, dbeta match nn.LayerNorm: OK
  each row of x_hat: mean 4.9e-16, std 1.0000
```

After three steps the running mean is about 0.8, still far from the data's true mean of 3: with $m = 0.1$ the running mean
after $t$ steps is $1 - 0.9^t$ of the way there ($1 - 0.9^3 = 0.271$, and $0.271 \times 3 \approx 0.81$).

## With PyTorch

**The deep MLP of C3.3, with and without BatchNorm.** Each block becomes `Linear(bias=False) → BatchNorm1d → ReLU`. Eight
runs: no normalization or BatchNorm, PyTorch default or He initialization, learning rate 0.01 or 0.1; SGD with momentum
0.9, 3 epochs on 6,000 images, `drop_last=True` so no training batch is tiny.

```python
layers += [nn.Linear(a, b, bias=False), nn.BatchNorm1d(b), nn.ReLU()]
```

```text
== data: Fashion-MNIST ==
train 6000, val 1000; pixel mean 0.2876, std 0.3542

== deep MLP with and without BatchNorm ==
no norm, default init, lr 0.01      layer-20 act std at init 0.0231  train loss (last 50 steps) 2.3034  val acc 0.1100
no norm, He init, lr 0.01           layer-20 act std at init 1.1  train loss (last 50 steps) 0.6335  val acc 0.7310
BatchNorm, default init, lr 0.01    layer-20 act std at init 0.6  train loss (last 50 steps) 0.7863  val acc 0.7160
BatchNorm, He init, lr 0.01         layer-20 act std at init 0.602  train loss (last 50 steps) 0.8383  val acc 0.7260
no norm, default init, lr 0.1       layer-20 act std at init 0.0231  train loss (last 50 steps) 2.3075  val acc 0.1100
no norm, He init, lr 0.1            layer-20 act std at init 1.1  train loss (last 50 steps) nan  val acc 0.0910
BatchNorm, default init, lr 0.1     layer-20 act std at init 0.6  train loss (last 50 steps) 0.9419  val acc 0.6570
BatchNorm, He init, lr 0.1          layer-20 act std at init 0.602  train loss (last 50 steps) 0.8636  val acc 0.6860
```

What this shows, and what it does not:

- BatchNorm *rescues* the default initialization: from a loss stuck at 2.30 to 0.79.
- BatchNorm makes the higher learning rate *survivable*: without it, He at 0.1 diverges to `nan`; with it, training proceeds.
- In this short run BatchNorm did *not* beat a well-initialized plain network at its good learning rate (0.84 versus
  0.63 training loss). Normalization is not free accuracy; it removes two ways for a deep network to fail. Its other
  benefits show up in deeper networks with residual connections and longer schedules (D1.3), not in three epochs of an
  MLP. Each normalized layer also costs time (the lab prints about 20% more per run on `~` lines).

**The classic bug: forgetting `model.eval()`.** The trained BatchNorm model (He, learning rate 0.01), on 256 validation images.
First the right way, then in train mode:

```text
== the bug: predicting in train mode ==
eval mode: accuracy on 256 val images 0.7383; one example at a time gives identical predictions: True
train mode, one example -> ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 256])
train mode, batches of   2: accuracy 0.1367
train mode, batches of   8: accuracy 0.4570
train mode, batches of 256: accuracy 0.7539
those 'predictions' moved the first BatchNorm's running_mean by up to 3.3327 (under no_grad!)
eval mode afterwards: accuracy 0.6250  (the stored statistics are damaged)
after restoring the saved state_dict: accuracy 0.7383
```

Four separate failures from one missing line:

1. *A batch of one crashes*: the variance of one number is 0 and the unbiased variance divides by $B - 1 = 0$, so PyTorch refuses.
2. *Predictions depend on the batch*: each example is normalized with statistics of whatever shares its batch. With
   batches of 2, each feature is normalized to exactly $\pm1$ (two values are always one standard deviation from their mean),
   and accuracy collapses to 14%.
3. *A large batch hides the bug*: at 256 the batch statistics are close to the running ones and accuracy looks normal
   (75%, even slightly above the correct 74%), so an offline evaluation can pass and production, with small batches, fails.
4. *The model is changed by predicting*: every train-mode forward pass updates the running statistics, and `no_grad()` does
   not stop it (they are buffers updated in the forward pass, not gradients). After those few hundred "predictions" the
   correct eval-mode accuracy has dropped to 62.5% until the saved state is restored.

## In practice

- **When to use it:**
  - *BatchNorm* in CNNs (`nn.BatchNorm2d` normalizes each channel over the batch and both spatial axes, D1.3) and deep MLPs
    trained with batches of about 16 or more.
  - *LayerNorm* in transformers (F1.2) and RNNs (E2.1), and whenever batches are small, variable-sized, or examples must
    be processed independently. Many modern LLMs use **RMSNorm**, LayerNorm without the mean subtraction (it divides by the root mean square of the features).
  - Neither for a shallow MLP that already trains well: measure before adding.
- **Failure modes:**
  - *Serving without `model.eval()`*: crashes on single requests or predictions that depend on co-batched requests. Test
    it directly: predict a batch, then the same examples one at a time; the outputs must be identical.
  - *Small training batches with BatchNorm* (fine-tuning large images with batch size 2): noisy statistics, poor
    running averages. Use GroupNorm or LayerNorm, or freeze the BatchNorm layers (keep them in eval mode while training
    the rest).
  - *Evaluating early, or after changing the data*: running statistics lag behind (they move $m = 10\%$ per step). After
    fine-tuning on new data, eval-mode accuracy can be poor while train-mode looks fine.
  - *Weight decay on $\gamma$ and $\beta$* pulls the scale towards 0; put normalization parameters in a no-decay group (C3.1).
  - *Data leakage through BatchNorm*: in train mode the statistics mix all examples in a batch; if a batch mixes
    examples that must not see each other (contrastive pairs, or a time series in which later rows leak into earlier
    ones), BatchNorm leaks information between them.
- **Defaults that work:** `Linear(bias=False) → BatchNorm1d → ReLU` (or `Conv2d(bias=False) → BatchNorm2d → ReLU`); `eps=1e-5`, `momentum=0.1`
  (PyTorch defaults; note PyTorch's `momentum` is the weight of the *new* batch, the opposite of the convention in some other
  libraries); LayerNorm over the last axis, `nn.LayerNorm(d_model)` (VERIFY (as of 2026-11), torch 2.14.1).

## Exercises

Save your work to `my-work/C/c3_4_normalization.md` (or `.py`) and ask for a review.

1. **By hand:** (a) A batch $\mathbf{X} = \begin{pmatrix}0 & 4\\ 2 & 4\\ 4 & 10\end{pmatrix}$ (3 examples, 2 features), $\gamma = 1$, $\beta = 0$, $\epsilon$ ignored. Compute BatchNorm's output, the running
   mean and variance after this one training step (from 0 and 1, $m = 0.1$), and LayerNorm's output for the third row. Why
   does LayerNorm with 2 features always output $\pm1$ (or 0)? (b) For feature 1, with $\gamma = 2$ and upstream gradient $\partial\mathcal{L}/\partial\mathbf{y} = (0, 0, 1)$,
   compute $\partial\mathcal{L}/\partial\gamma$, $\partial\mathcal{L}/\partial\beta$ and $\partial\mathcal{L}/\partial\mathbf{x}$, and check that the last sums to 0. (c) Show, with the formulas, that BatchNorm's training output is
   unchanged when the layer before it is $\mathbf{X}\mathbf{W} + \mathbf{b}$ instead of $\mathbf{X}\mathbf{W}$, and when $\mathbf{W}$ is replaced by $3\mathbf{W}$. What do these mean for that layer's bias and
   for weight decay on $\mathbf{W}$?
2. **Code:** Write `batchnorm2d_forward` and its backward for inputs of shape `(B, C, H, W)`, normalizing each channel over the
   batch and both spatial axes, and check outputs, gradients and running statistics against `nn.BatchNorm2d` in float64 on a
   `(8, 3, 5, 5)` input (hint: move the channel axis last and reshape to `(B·H·W, C)`, then reuse the lesson's functions). Then
   train the lab's 20-layer MLP with BatchNorm and with LayerNorm at batch sizes 4, 16 and 64 for the same number of
   epochs, and report the validation accuracy of each. Explain the pattern.
3. **Think:** A fraud model with BatchNorm scored 0.92 AUC offline, where it was evaluated on the test set in batches of
   1,024. In production it scores one transaction per request and raised `ValueError` on the first day; an engineer "fixed"
   it by sending each transaction twice as a batch of 2. Explain what the fixed service now computes and why its
   scores are wrong, what the real fix is, which test would have caught this before release, and what else must change
   if the team later fine-tunes the model on new data with a batch size of 4.

## Takeaways

1. BatchNorm standardizes each feature over the batch, LayerNorm each example over its features; both then apply a
   learned per-feature scale $\gamma$ and shift $\beta$.
2. BatchNorm uses batch statistics in training and running averages (unbiased variance, update weight 0.1) in eval mode;
   LayerNorm has no running statistics and behaves the same in both modes.
3. The backward pass is "incoming gradient minus its mean minus its component along $\hat{\mathbf{x}}$, divided by $\hat{\sigma}$", the same formula
   for both layers along different axes; it sums to zero because the output ignores shifts and scales of the input.
4. Normalization makes a deep network's scale independent of its initialization and makes higher learning rates
   survivable; it does not by itself make a well-initialized network train better.
5. A BatchNorm model must be served in eval mode: train mode crashes on one example, makes predictions depend on
   the batch, and silently overwrites the running statistics, even under `no_grad()`.

**What builds on this:** [C3.5](c3_5_regularization.md) (dropout, the other layer that differs between train and eval);
[C4.3](c4_3_debugging_training.md) (debugging train/eval mismatches); [D1.3](../D/d1_3_lenet_to_resnet.md) (BatchNorm in
ResNets); [E2.1](../E/e2_1_rnn_bptt.md) (why LayerNorm, not BatchNorm, suits sequences); [F1.2](../F/f1_2_transformer_block.md)
(LayerNorm in the transformer block).

**References:** S. Ioffe, C. Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal
Covariate Shift", ICML 2015, arXiv:1502.03167 (VERIFY link: https://arxiv.org/abs/1502.03167). J. L. Ba, J. R. Kiros, G. E.
Hinton, "Layer Normalization", 2016, arXiv:1607.06450 (VERIFY link). S. Santurkar, D. Tsipras, A. Ilyas, A. Madry, "How Does
Batch Normalization Help Optimization?", NeurIPS 2018, arXiv:1805.11604 (VERIFY link). Y. Wu, K. He, "Group Normalization",
ECCV 2018, arXiv:1803.08494 (VERIFY link). PyTorch documentation, `torch.nn.BatchNorm1d` and `torch.nn.LayerNorm` (VERIFY link:
https://pytorch.org/docs/stable/nn.html#normalization-layers).
