# Answer key: C3.3 Initialization: Xavier and He, vanishing and exploding gradients

Lesson: [`lessons/C/c3_3_initialization.md`](../../../lessons/C/c3_3_initialization.md)

## Exercise 1 (by hand)

**Solution (a).** $d_{\text{in}} = d_{\text{out}} = 512$.

| Initialization | Formula | Value |
|---|---|---|
| Xavier normal, std | $\sqrt{2/(512 + 512)} = \sqrt{0.001953}$ | 0.04419 |
| He normal, std | $\sqrt{2/512} = \sqrt{0.003906}$ | 0.0625 |
| Xavier uniform, bound | $\sqrt{6/1024}$ | 0.07655 |
| He uniform, bound | $\sqrt{6/512}$ | 0.10825 |
| PyTorch default, bound | $1/\sqrt{512}$ | 0.04419 |
| PyTorch default, variance | $b^2/3 = 1/(3 \times 512)$ | $6.51 \times 10^{-4}$ (std 0.02552) |

**(b)** Per-layer factor on the mean square for ReLU: $\frac12 d_{\text{in}}s^2$.

- Default: $\frac12 \times 512 \times \frac{1}{1536} = \frac16$. After 30 layers $(1/6)^{30} = e^{-30\ln 6} = e^{-53.75} \approx 4.6 \times 10^{-24}$; on the standard deviation, the square root,
  $\approx 2.1 \times 10^{-12}$.
- Xavier: $\frac12 \times 512 \times \frac{2}{1024} = 0.5$. After 30 layers $0.5^{30} \approx 9.3 \times 10^{-10}$; standard deviation $\times 3.1 \times 10^{-5}$.
- He: $\frac12 \times 512 \times \frac{2}{512} = 1$. After 30 layers 1: unchanged.

**(c)** $d_{\text{out}}s^2\,\mathbb{E}[f'^2] \le d \cdot \frac{2}{d} \cdot 0.25^2 = 2 \times 0.0625 = 0.125$ per layer, since $f' \le 0.25$ means $f'^2 \le 0.0625$. After 10 layers the backward signal's
variance is at most $0.125^{10} = 9.3 \times 10^{-10}$ times its value at the top (a standard deviation $3 \times 10^{-5}$ times): the early layers learn almost
nothing. Sigmoid's second problem: $\sigma(0) = 0.5$, so its outputs are all positive with mean about 0.5. The next layer's inputs are
not centred: their mean square includes $0.25$ from the mean alone, and because every input to a unit is positive, every
weight of that unit gets a gradient of the same sign ($\partial\mathcal{L}/\partial w_{ji} = a_j\delta_i$, with $a_j > 0$), so the weights can only all go up or all
go down together, which zig-zags (LeCun et al., 1998). Tanh is zero-centred and has derivative 1 at 0, so it has neither
problem near 0.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) All five numbers and the default's variance | 3 |
| (b) The three per-layer factors $\frac16$, $0.5$, $1$ | 2 |
| (b) 30-layer factors on mean square and standard deviation | 2 |
| (c) Bound $0.125$ per layer and its 10-layer consequence | 2 |
| (c) Non-zero-centred outputs (mean 0.5) and the same-sign gradient effect | 1 |

**Likely mistakes:**

- Using fan-out for He, or forgetting the factor $\frac12$ for ReLU and concluding Xavier is already right for ReLU.
- Confusing the bound of a uniform with its standard deviation (the standard deviation is $b/\sqrt3$).
- Giving the 30-layer factor for the mean square and calling it the standard deviation (or the reverse): the standard
  deviation's factor is the square root.
- In (c), using $f'(0) = 0.25$ directly instead of squaring it.

## Exercise 2 (code)

**Solution:** [`c3_3_initialization_ex2.py`](c3_3_initialization_ex2.py). The report function:

```python
def init_report(model, X, y, every=5):
    acts = []
    hooks = [m.register_forward_hook(lambda mod, i, out: acts.append(out.detach()))
             for m in model if isinstance(m, (nn.ReLU, nn.Tanh))]
    model.zero_grad()
    nn.functional.cross_entropy(model(X), y).backward()
    for h in hooks:
        h.remove()
    for l, (a, lin) in enumerate(zip(acts, linears), start=1):
        dead = (a == 0).all(dim=0).float().mean().item()     # 0 for every example
        ...
```

```text
== init_report: 20-layer ReLU MLP ==
He
  layer  1: mean 0.585  std 0.877  dead 0.0%  grad norm 4.88
  layer  5: mean 0.637  std 1.04  dead 7.4%  grad norm 4.49
  layer 10: mean 0.612  std 0.958  dead 15.6%  grad norm 5.36
  layer 15: mean 0.797  std 1.2  dead 19.1%  grad norm 6.61
  layer 20: mean 0.701  std 1.1  dead 28.1%  grad norm 8.86
PyTorch default
  layer  1: mean 0.223  std 0.329  dead 0.0%  grad norm 6.97e-08
  layer  5: mean 0.0203  std 0.025  dead 24.2%  grad norm 3.69e-08
  layer 10: mean 0.0137  std 0.0204  dead 56.2%  grad norm 8.28e-07
  layer 15: mean 0.017  std 0.0226  dead 48.8%  grad norm 0.000104
  layer 20: mean 0.0186  std 0.0231  dead 48.0%  grad norm 0.0085
orthogonal, gain sqrt(2)
  layer  1: mean 0.6  std 0.877  dead 0.0%  grad norm 2.96
  layer  5: mean 0.654  std 0.995  dead 8.2%  grad norm 3.15
  layer 10: mean 0.613  std 0.967  dead 10.5%  grad norm 3.4
  layer 15: mean 0.617  std 0.855  dead 17.6%  grad norm 5.58
  layer 20: mean 0.476  std 0.744  dead 25.0%  grad norm 5.79

== gain sweep for tanh + xavier_normal: kept signal versus saturation ==
  gain   std(l20)/std(l1)   saturated |a| > 0.99: layer 1   layer 20
  1.000       0.251                          4.0%      0.0%
  1.250       0.628                          8.8%      0.0%
  1.500       0.769                         14.8%      0.3%
  1.667       0.822                         19.0%      1.5%
  2.000       0.883                         26.8%      7.0%
  3.000       0.950                         45.4%     29.5%
nn.init.calculate_gain('tanh') = 1.6667
```

Reading it:

- He and orthogonal-with-gain-$\sqrt2$ both keep the standard deviation near 1 through 20 layers. Orthogonal matrices preserve the
  length of every vector exactly, not just on average, so the scale is steadier from example to example; ReLU then halves
  the power, which the gain $\sqrt2$ restores.
- Even with He, the fraction of dead units grows with depth (28% at layer 20 for this batch). ReLU MLPs lose units
  this way; a few percent per layer is normal at initialization, and normalization (C3.4) reduces it.
- The default leaves about half the units dead after layer 10, and its gradient norms in the early layers are around $10^{-7}$:
  nothing will train there.
- For tanh there is no gain that is "right" by the ratio alone: any gain above 1 keeps the signal from dying, because
  saturation caps the growth. The cost of a larger gain is saturation (units at $\pm1$ pass back almost no gradient). Gain
  $5/3$ keeps 82% of the scale over 20 layers with 1.5% of the deep units saturated, a sensible balance; 3 keeps 95% but
  saturates 30%. Layer 1 saturates more than the deeper layers for two reasons: Xavier with $d_{\text{in}} = 784 > d_{\text{out}} = 256$
  gives it $\operatorname{Var}[z] = 784 \times g^2 \cdot \frac{2}{1040} \times 1 = 1.5g^2$, and its inputs have mean square 1, while deeper layers receive tanh outputs whose
  mean square is below 1.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| `init_report` prints mean, std, dead fraction (0 for *every* example) and gradient norm per layer, hooks removed | 4 |
| He, default and orthogonal compared, with the right reading (default dies, He/orthogonal steady) | 3 |
| Gain sweep run with both the scale ratio and saturation | 3 |
| Explains the trade-off and why $5/3$ is reasonable (no single "right" gain) | 2 |
| Readable, typed, shapes stated | 2 |

**Likely mistakes:**

- Counting a unit as dead if it is 0 for *some* example (that is ordinary ReLU sparsity, about half the time).
- Not removing hooks: every later forward pass appends to the list, and memory grows.
- Measuring the standard deviation of the pre-activations in one place and the activations in another.
- Calling `nn.init.orthogonal_` without the gain and concluding orthogonal initialization "vanishes" with ReLU.
- Picking the largest gain because its ratio is closest to 1, ignoring saturation.

## Exercise 3 (think)

**Strong answer:** A loss of exactly $2.3026 = \ln 10$ is the cross-entropy of a uniform prediction over 10 classes (C1.4): the output
does not depend on the input, and the early layers are not learning. With 40 layers, a per-layer gain even slightly
below 1 compounds: with PyTorch's default initialization and ReLU the input's power shrinks by $\frac16$ per layer, $6^{-40} \approx 10^{-31}$ in
total, so the last layers see bias noise, the logits are nearly constant, and the gradients reaching the early layers
are around $10^{-10}$ or smaller (each weight gradient is a vanished forward activation times a vanished backward signal). The
learning rate multiplies the step, but a step of $10\times$ or $0.1\times$ "almost nothing" is still almost nothing at the bottom, while the
top layers can only learn the class frequencies, which for balanced classes is the uniform guess. So both learning rate
changes do nothing.

First measurement: at step 0, per-layer activation standard deviation and weight-gradient norm (the lab's `probe`). Expect
standard deviations falling geometrically (a straight line on a log scale) and gradient norms in the early layers many
orders of magnitude below the top's, or the dead-unit fraction near 100%.

Fixes in order: (1) He initialization for the ReLU layers, which alone makes 40 layers trainable at step 0; (2) add
normalization (BatchNorm or LayerNorm, C3.4) so the scale stays right during training; (3) add residual connections
(D1.3), which give the gradient a path that skips layers; (4) ask whether 40 layers are needed at all: for an MLP on this
kind of data, width usually helps more than depth. Re-measure after each change.

**Weak answer:** "The model is too big and is overfitting, so add dropout" or "try Adam instead of SGD." Overfitting would
show a *low* training loss; a training loss stuck at $\ln K$ is the opposite. Adam rescales tiny gradients, so it may move a
little, but the forward signal is still gone and the model still predicts the same thing for every input.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Recognizes $\ln 10$ as a uniform guess (output independent of input) | 2 |
| Vanishing signal from compounding per-layer factors, with why the learning rate cannot fix it | 2 |
| First measurement and the expected picture (geometric decay, tiny early gradients) | 2 |
| Fixes in a sensible order (He init, normalization, residuals, reconsider depth) | 2 |

## Scoring

Total 32 pts. Pass ≥ 70% (23 pts). Topic ids to revisit for each lost criterion: variance of sums and products → A5.1;
backpropagation through a layer → C1.2; saturation and activation derivatives → C1.1; cross-entropy of a uniform guess →
C1.4; normalization → C3.4.
