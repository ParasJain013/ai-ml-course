# C3.3 Initialization: Xavier and He, vanishing and exploding gradients

**Core** · Part C, week C3 (course week 15) · ~2 h · Lab:
[`labs/C/c3_3_initialization.py`](../../labs/C/c3_3_initialization.py)

## Why it matters

A deep network multiplies its input by one weight matrix per layer, and its gradient by the same matrices on the way
back. If each multiplication scales the signal by 1.4, twenty layers scale it by $1.4^{20} \approx 800$; at 0.7, by $0.0008$. That
is what **exploding gradients** and **vanishing gradients** are: the loss is either `nan` within a few steps, or stuck at the
value of a random guess while every gradient is too small to move anything. Neither is visible in the code; both come
from the scale of the random numbers the weights start with. **Initialization** with the right variance (Xavier for
tanh-like layers, He for ReLU) keeps the signal at a steady scale through any depth, and knowing the one-line variance
argument behind it lets you diagnose a dead deep network in minutes instead of days.

## Prerequisite check

- Can you compute $\operatorname{Var}[aX]$ and the variance of a sum of independent variables? If not, revisit
  [A5.1](../A/a5_1_random_variables_expectation.md).
- Can you say what a variance and a standard deviation measure, and that independent variables have zero covariance?
  If not, revisit [A3.3](../A/a3_3_covariance_matrices.md).
- Can you write backpropagation through one layer, $\boldsymbol{\delta}^{[l-1]} = f'(\mathbf{z}^{[l-1]}) \odot \boldsymbol{\delta}^{[l]}\mathbf{W}^{[l]\top}$, and say why the weight gradient is a product of
  a forward and a backward quantity? If not, revisit [C1.2](c1_2_backprop_by_hand.md).
- Can you say why all weights cannot start at the same value (symmetry)? If not, revisit
  [C1.2](c1_2_backprop_by_hand.md).
- Can you sketch tanh and ReLU and their derivatives? If not, revisit [C1.1](c1_1_perceptron_mlp.md).

## Intuition

Think of a layer as an amplifier. Each unit adds up $d_{\text{in}}$ inputs, each multiplied by a random weight. Adding up more
random terms makes a bigger number (the variance of a sum grows with the number of terms), and bigger weights make
each term bigger. If the two do not cancel, the output of each layer is a fixed factor larger or smaller than its
input, and the factors compound. A 20-layer amplifier chain with a gain of 2 per stage is a megaphone pointed at a
microphone; with a gain of 0.5, a whisper that never arrives.

So pick the weights' variance to make the gain exactly 1: $d_{\text{in}} \times \operatorname{Var}[w] = 1$ for a layer that passes its input through
unchanged. Two corrections make it practical. A ReLU throws away the negative half of its input, halving the signal's
power, so ReLU layers need twice the variance: $\operatorname{Var}[w] = 2/d_{\text{in}}$, **He initialization**. And the backward pass runs
the same matrices the other way, summing over $d_{\text{out}}$ terms instead of $d_{\text{in}}$, so **Xavier (Glorot) initialization** compromises
between the two: $\operatorname{Var}[w] = 2/(d_{\text{in}} + d_{\text{out}})$.

The scale must also be *random*: if every weight in a layer starts equal, every unit computes the same thing and gets
the same gradient, forever (**symmetry breaking**, C1.2). Randomness breaks the symmetry; the variance sets the gain.

> **Bridge:** this is retry backoff with a multiplier. A multiplier of 2 per retry is fine for 5 retries and absurd for
> 50; the same constant compounded over depth decides whether the system is stable. **Where it breaks:** a backoff
> multiplier is a number you choose once; a layer's gain also depends on the data flowing through it and changes as
> the weights train. Initialization only guarantees a good gain at step 0; keeping it good during training is what
> normalization (C3.4) and residual connections (D1.3) are for.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $d_{\text{in}}, d_{\text{out}}$ | a layer's number of inputs (fan-in) and outputs (fan-out) | ints |
| $\mathbf{W}$ | a layer's weights, entries $w_{ij}$ drawn independently with mean 0 and variance $s^2$ | `(d_in, d_out)` (PyTorch stores `(d_out, d_in)`) |
| $\mathbf{x}$ | the layer's input, entries independent of the weights | `(d_in,)` |
| $\mathbf{z}$ | pre-activation, $\mathbf{z} = \mathbf{x}\mathbf{W}$ (bias 0 at initialization) | `(d_out,)` |
| $f$, $\mathbf{a}$ | activation function and its output $\mathbf{a} = f(\mathbf{z})$ | elementwise, `(d_out,)` |
| $s^2$ | variance of each weight, $\operatorname{Var}[w_{ij}]$ | scalar |
| $q^{[l]}$ | mean square of layer $l$'s activations, $\mathbb{E}[(a^{[l]})^2]$: the signal's power | scalar |
| $\boldsymbol{\delta}^{[l]}$ | gradient of the loss with respect to $\mathbf{z}^{[l]}$ (the backward signal) | `(d_out,)` |
| $L$ | number of layers | int |

**One term.** For independent $w$ and $x$ with $\mathbb{E}[w] = 0$: $\mathbb{E}[wx] = \mathbb{E}[w]\mathbb{E}[x] = 0$, so

$$\operatorname{Var}[wx] = \mathbb{E}[w^2x^2] - (\mathbb{E}[wx])^2 = \mathbb{E}[w^2]\,\mathbb{E}[x^2] - 0 = s^2\,\mathbb{E}[x^2].$$

(Independent $w$ and $x$ make $w^2$ and $x^2$ independent too, so $\mathbb{E}[w^2x^2]$ factorizes; and $\mathbb{E}[w^2] = \operatorname{Var}[w] + (\mathbb{E}[w])^2 = s^2$.) Note it is $\mathbb{E}[x^2]$, the input's mean square, not its variance: they are equal only when $x$ has mean 0. This
matters for ReLU outputs, which are never negative.

**One unit.** $z_i = \sum_{j=1}^{d_{\text{in}}} w_{ji}x_j$ is a sum of $d_{\text{in}}$ terms. They are uncorrelated (each has its own independent weight), so the
variance of the sum is the sum of the variances (A5.1), and its mean is 0:

$$\operatorname{Var}[z_i] = d_{\text{in}}\,s^2\,\mathbb{E}[x^2].$$

**Through the activation.**

- *Linear, or tanh near 0* (where $\tanh z \approx z$): $q = \mathbb{E}[a^2] \approx \operatorname{Var}[z]$.
- *ReLU*: $z$ is symmetric around 0 (a sum of symmetric terms), so half the time $z < 0$ and ReLU outputs 0, and half the time
  it outputs $z$ unchanged. Hence $\mathbb{E}[\operatorname{relu}(z)^2] = \frac12\mathbb{E}[z^2] = \frac12\operatorname{Var}[z]$.

**Layer to layer.** Feeding layer $l - 1$'s activations into layer $l$:

$$\text{linear/tanh: } q^{[l]} \approx d_{\text{in}}\,s^2\,q^{[l-1]}, \qquad \text{ReLU: } q^{[l]} = \tfrac12\,d_{\text{in}}\,s^2\,q^{[l-1]}.$$

After $L$ layers the input's power is multiplied by $(d_{\text{in}}s^2)^L$ or $(\frac12 d_{\text{in}}s^2)^L$. Any factor other than 1 compounds exponentially. Setting
it to 1:

$$\text{LeCun (linear/tanh): } s^2 = \frac{1}{d_{\text{in}}}, \qquad \text{He (ReLU): } s^2 = \frac{2}{d_{\text{in}}}.$$

**The backward pass.** Backpropagation through layer $l$ is $\delta^{[l-1]}_j = f'(z^{[l-1]}_j)\sum_{i=1}^{d_{\text{out}}} w_{ji}\,\delta^{[l]}_i$ (C1.2): the same weights, summed over the $d_{\text{out}}$
outputs. The same argument gives

$$\operatorname{Var}[\delta^{[l-1]}] = d_{\text{out}}\,s^2\,\mathbb{E}[f'(z)^2]\,\operatorname{Var}[\delta^{[l]}],$$

with $\mathbb{E}[f'^2] \approx 1$ for tanh near 0 and $\frac12$ for ReLU ($f' = 1$ half the time, 0 otherwise). Keeping the backward signal steady wants
$s^2 = 1/d_{\text{out}}$ (tanh) or $2/d_{\text{out}}$ (ReLU). When $d_{\text{in}} \ne d_{\text{out}}$ both cannot hold; Xavier compromises by using the average fan, $\frac12(d_{\text{in}} + d_{\text{out}})$, in place of
either one, $s^2 = 1/\big(\frac12(d_{\text{in}} + d_{\text{out}})\big)$:

$$\text{Xavier (Glorot): } s^2 = \frac{2}{d_{\text{in}} + d_{\text{out}}}.$$

He uses $d_{\text{in}}$ (PyTorch's `mode="fan_in"`, the default) and accepts a constant, non-compounding mismatch backward: the
per-layer backward factor is $d_{\text{out}}/d_{\text{in}}$, which for equal widths is exactly 1. The weight gradient of layer $l$ is
$\partial\mathcal{L}/\partial w_{ji} = a^{[l-1]}_j\,\delta^{[l]}_i$, a forward signal times a backward one: if either has vanished, so has the gradient.

**Normal or uniform.** A normal $\mathcal{N}(0, s^2)$ has variance $s^2$. A uniform $U(-b, b)$ has mean 0 and density $\frac{1}{2b}$ on $[-b, b]$, so its variance is
$\int_{-b}^{b} x^2\,\frac{1}{2b}\,dx = \frac{1}{2b}\cdot\frac{2b^3}{3} = \frac{b^2}{3}$, and the same variance needs $b = \sqrt{3s^2}$:
Xavier uniform $b = \sqrt{6/(d_{\text{in}} + d_{\text{out}})}$, He uniform $b = \sqrt{6/d_{\text{in}}}$. The variance is what matters, not the shape.

**PyTorch's default.** `nn.Linear` initializes its weight with `kaiming_uniform_(a=√5)`. That function's bound is $\text{gain}\cdot\sqrt{3/d_{\text{in}}}$ with
$\text{gain} = \sqrt{2/(1 + a^2)} = \sqrt{2/6} = \sqrt{1/3}$, so the bound is $1/\sqrt{d_{\text{in}}}$: $U(-1/\sqrt{d_{\text{in}}}, 1/\sqrt{d_{\text{in}}})$, and
$s^2 = \frac{1}{3d_{\text{in}}}$ (and its bias from the same range). For a ReLU stack the per-layer factor is $\frac12 d_{\text{in}} \cdot \frac{1}{3d_{\text{in}}} = \frac16$. That is fine for a
few layers and for networks with normalization or residual connections, which is where the default is meant to be
used; it kills a deep plain MLP, as the lab shows.

**Why tanh drifts down with Xavier.** $\lvert\tanh z\rvert < \lvert z\rvert$ for every $z \neq 0$, so tanh always loses a little power and the factor per layer
is slightly below 1. The loss is small for small $z$, so the signal shrinks slowly rather than exponentially; PyTorch's
`calculate_gain("tanh")` returns $5/3$, a multiplier on the standard deviation that compensates.

## Worked example by hand

**One unit with $d_{\text{in}} = 4$.** Inputs $\mathbf{x} = (1, -2, 0.5, 1.5)$ and one draw of weights $\mathbf{w} = (0.5, 0.25, -1, 0.5)$:
$z = 0.5 - 0.5 - 0.5 + 0.75 = 0.25$. One draw tells you nothing about variance; the formula tells you what $z$ looks like across all
draws when the inputs have $\mathbb{E}[x^2] = 1$:

| Initialization | $s^2$ | $\operatorname{Var}[z] = 4s^2$ | $\mathbb{E}[\operatorname{relu}(z)^2] = 2s^2$ |
|---|---|---|---|
| $\mathcal{N}(0, 1)$ | 1 | 4 | 2 |
| Xavier, $d_{\text{out}} = 4$ | $2/(4 + 4) = 0.25$ | 1 | 0.5 |
| He | $2/4 = 0.5$ | 2 | 1 |

Read the rows as per-layer gains of the signal's power. For a linear/tanh stack, $\mathcal{N}(0, 1)$ multiplies it by 4 per layer; Xavier by 1.
For a ReLU stack, Xavier multiplies it by 0.5 per layer and He by 1. Over 20 layers of width 4: $4^{20} \approx 1.1 \times 10^{12}$ (a standard
deviation $10^6$ times the input's) for $\mathcal{N}(0, 1)$, and $0.5^{20} \approx 9.5 \times 10^{-7}$ (a standard deviation $0.001$ times) for Xavier with ReLU.

The lab checks the table with 200,000 random draws of $\mathbf{x}$ and $\mathbf{w}$:

```text
== worked example: variance through one layer ==
N(0, 1)            Var[w] 1.0000  predicted Var[z] 4.0000  simulated 3.9959  E[relu(z)^2] 1.9941 (predicted 2.0000)
Xavier, d_out = 4  Var[w] 0.2500  predicted Var[z] 1.0000  simulated 0.9946  E[relu(z)^2] 0.5009 (predicted 0.5000)
He                 Var[w] 0.5000  predicted Var[z] 2.0000  simulated 2.0026  E[relu(z)^2] 1.0057 (predicted 1.0000)
one concrete unit: x [1.0, -2.0, 0.5, 1.5], w [0.5, 0.25, -1.0, 0.5] -> z = 0.2500
```

## Key plot

![For a 20-layer, 256-unit MLP: with tanh, N(0, 1) saturates the activations at about 1 and its gradients grow to 1e9 towards layer 1, while N(0, 0.01 squared) shrinks the activations to 1e-16; Xavier and He stay between 0.1 and 1. With ReLU, N(0, 1) grows the activations to 1e21, N(0, 0.01 squared) shrinks them to 1e-19, Xavier shrinks them to 0.001 by layer 20, and only He keeps them near 1](img/c3_3_activation_gradient_scale.png)

Each line is one initialization, measured on a batch of 512 Fashion-MNIST images at step 0. Straight lines on a log
axis are the exponential compounding of the math section. For ReLU, the slopes are the predicted factors: He is flat,
Xavier ($\frac12 \cdot 256 \cdot \frac{2}{512} = 0.5$ in power) falls by $\sqrt{0.5} = 0.71$ in standard deviation per layer, $\mathcal{N}(0, 0.01^2)$ by $\sqrt{\frac12 \cdot 256 \cdot 10^{-4}} = 0.11$, and $\mathcal{N}(0, 1)$ grows by
$\sqrt{128} = 11.3$. Note the right column for $\mathcal{N}(0, 0.01^2)$: the gradient norm is equally tiny at every layer. The weight gradient is
(forward signal) × (backward signal); one shrinks going up and the other going down, so their product is uniform, and
uniformly useless.

## From scratch in NumPy

**The initializers** are one line each. They return PyTorch's `(d_out, d_in)` layout so they can be copied into an
`nn.Linear`:

```python
def xavier_normal(fan_in, fan_out, rng):
    return rng.normal(scale=math.sqrt(2 / (fan_in + fan_out)), size=(fan_out, fan_in))

def xavier_uniform(fan_in, fan_out, rng):
    a = math.sqrt(6 / (fan_in + fan_out))                 # Var = a^2 / 3 = 2 / (fan_in + fan_out)
    return rng.uniform(-a, a, size=(fan_out, fan_in))

def he_normal(fan_in, fan_out, rng):
    return rng.normal(scale=math.sqrt(2 / fan_in), size=(fan_out, fan_in))

def he_uniform(fan_in, fan_out, rng):
    a = math.sqrt(6 / fan_in)
    return rng.uniform(-a, a, size=(fan_out, fan_in))
```

**Compared with `nn.init`.** The random numbers differ (NumPy and PyTorch have different generators), so the check is on
statistics: for a `(256, 784)` weight, both standard deviations must be within 1% of the formula. With 200,704 draws the
sample standard deviation's own relative error is about $1/\sqrt{2 \times 200{,}704} \approx 0.16\%$, so 1% is a safe tolerance. The uniform
versions have the same standard deviation as the normal ones but a hard maximum, $b$:

```text
== from scratch: Xavier and He versus nn.init ==
weight shape (256, 784): fan_in 784, fan_out 256
xavier_normal   theory std 0.04385  mine 0.04382  nn.init 0.04386  max |w| mine 0.1914 nn.init 0.2043
xavier_uniform  theory std 0.04385  mine 0.04382  nn.init 0.04385  max |w| mine 0.0760 nn.init 0.0760
he_normal       theory std 0.05051  mine 0.05058  nn.init 0.05049  max |w| mine 0.2380 nn.init 0.2233
he_uniform      theory std 0.05051  mine 0.05050  nn.init 0.05049  max |w| mine 0.0875 nn.init 0.0875
nn.Linear default    theory std 0.02062  measured 0.02062  (U(-1/sqrt(fan_in), 1/sqrt(fan_in)): Var = 1 / (3 fan_in))
all within 1% of the theoretical std: OK
```

Check by hand: Xavier $\sqrt{2/(784 + 256)} = \sqrt{0.001923} = 0.04385$; He $\sqrt{2/784} = 0.05051$; Xavier uniform's bound $\sqrt{6/1040} = 0.0760$; default
$1/\sqrt{3 \times 784} = 0.02062$.

## With PyTorch

**Measuring the signal through 20 layers.** The lab builds a `784 → 256 × 20 → 10` MLP, applies an initializer to every
`nn.Linear` weight (biases set to 0), and uses **forward hooks** (`module.register_forward_hook(fn)`, which calls `fn(module, input,
output)` after every forward of that module) to record each activation layer's output. One backward pass of the
cross-entropy fills each layer's `weight.grad`. The input is standardized to mean 0 and standard deviation 1 with the
training-set pixel statistics (B1.4), so $q^{[0]} = 1$.

```python
nn.init.xavier_normal_(w)                                   # Var = 2 / (fan_in + fan_out)
nn.init.kaiming_normal_(w, nonlinearity="relu")            # He: Var = 2 / fan_in (mode="fan_in")
hooks = [m.register_forward_hook(lambda mod, inp, out: acts.append(out.detach()))
         for m in model if isinstance(m, (nn.Tanh, nn.ReLU))]
```

```text
== data: Fashion-MNIST ==
pixel mean 0.2876, std 0.3542 (training images); probe batch X (512, 784), std after standardizing 1.0061

== activations and gradients through 20 layers ==
tanh N(0, 1)         act std: layer 1 0.985, 10 0.974, 20 0.974   grad norm: layer 1 2.86e+09, 10 1.39e+05, 20 2.69
tanh N(0, 0.01^2)    act std: layer 1 0.262, 10 1.84e-08, 20 2.26e-16   grad norm: layer 1 6.53e-16, 10 6.08e-16, 20 5.77e-16
tanh Xavier          act std: layer 1 0.676, 10 0.231, 20 0.17   grad norm: layer 1 1.13, 10 0.669, 20 0.632
tanh He              act std: layer 1 0.712, 10 0.558, 20 0.556   grad norm: layer 1 3.99, 10 1.65, 20 1.31
tanh PyTorch default act std: layer 1 0.444, 10 0.0405, 20 0.0458   grad norm: layer 1 5.39e-05, 10 8.32e-05, 20 0.0205
relu N(0, 1)         act std: layer 1 17.4, 10 5.76e+10, 20 2.27e+21   grad norm: layer 1 inf, 10 inf, 20 inf
relu N(0, 0.01^2)    act std: layer 1 0.174, 10 5.76e-10, 20 2.27e-19   grad norm: layer 1 3.32e-19, 10 4.19e-19, 20 3.17e-19
relu Xavier          act std: layer 1 0.762, 10 0.0368, 20 0.00132   grad norm: layer 1 0.00381, 10 0.00338, 20 0.00256
relu He              act std: layer 1 0.877, 10 0.958, 20 1.1   grad norm: layer 1 4.88, 10 5.36, 20 8.86
relu PyTorch default act std: layer 1 0.329, 10 0.0204, 20 0.0231   grad norm: layer 1 6.97e-08, 10 8.28e-07, 20 0.0085
```

What each row shows:

- *tanh, $\mathcal{N}(0, 1)$*: the pre-activations have variance about 256, so almost every tanh is at $\pm1$ (**saturation**): the activation
  standard deviation is 0.97 at every layer, the network's output barely depends on its input. Backward, the factor per layer is $d_{\text{out}}s^2\,\mathbb{E}[f'^2] = 256\,\mathbb{E}[f'^2]$; even with
  most units saturated ($f' \approx 0$) the few that are not keep it above 1 (about 3 per layer in norm here), so the gradient
  explodes to $3 \times 10^9$ at layer 1.
- *$\mathcal{N}(0, 0.01^2)$*, either activation: the signal shrinks to $10^{-16}$ or below. The gradients are not `nan`, just useless.
- *tanh, Xavier*: steady to within a factor of 4 over 20 layers, drifting down as predicted; tanh with He (a
  standard deviation $\sqrt2 = 1.41$ times LeCun's, nearer the recommended gain of $5/3$) holds steadier still.
- *ReLU, Xavier*: a factor $0.5$ in power per layer, a standard deviation of 0.001 by layer 20.
- *ReLU, He*: about 1 at every layer, as designed. The $\mathcal{N}(0, 1)$ ReLU case overflows float32 in the backward pass (`inf`).
- *PyTorch default*: the input signal shrinks by $\sqrt{1/6} = 0.41$ in standard deviation per layer with ReLU. It levels off near 0.02 only
  because the default also draws the *biases* at random (standard deviation $1/\sqrt{3 \times 256} = 0.036$): what is left at layer 20 is bias noise,
  with $0.41^{20} \approx 10^{-8}$ of the input's signal in it.

**Does it train?** Two epochs of SGD with momentum (learning rate 0.01) on 6,000 images from each starting point:

```text
== two epochs of training from each initialization ==
tanh N(0, 1)         train loss 8.7967  val acc 0.1050
tanh N(0, 0.01^2)    train loss 2.3028  val acc 0.1100
tanh Xavier          train loss 0.6029  val acc 0.7930
tanh He              train loss 0.5870  val acc 0.7850
tanh PyTorch default train loss 2.3031  val acc 0.1100
relu N(0, 1)         train loss nan  val acc 0.0910
relu N(0, 0.01^2)    train loss 2.3026  val acc 0.1100
relu Xavier          train loss 1.8226  val acc 0.3560
relu He              train loss 0.8499  val acc 0.6940
relu PyTorch default train loss 2.3029  val acc 0.0990
```

The step-0 measurements predict the outcome. The vanishing cases sit at a training loss of $2.303 = \ln 10$, a uniform guess
over 10 classes (C1.4), and about 10% accuracy: nothing reaches the early layers. The exploding cases are worse than a
guess or `nan`. Xavier with ReLU learns, slowly; He with ReLU and either Xavier or He with tanh train properly. The
PyTorch default does *not* train this 20-layer plain MLP in two epochs, a fact worth remembering the first time a deep
model of yours sits at $\ln K$: deep networks in practice use He initialization, normalization (C3.4) or residual
connections (D1.3), and usually all three.

## In practice

- **When to use it:**
  - *He (`kaiming_normal_` or `kaiming_uniform_`, `nonlinearity="relu"`)* for ReLU and its relatives (leaky ReLU with the `a`
    argument; GELU and SiLU are close enough to use He as a starting point).
  - *Xavier (`xavier_normal_` / `xavier_uniform_`)* for tanh, sigmoid outputs and linear layers, with `gain=nn.init.calculate_gain("tanh")`
    for tanh stacks.
  - *The PyTorch default* is fine for shallow models and for architectures with normalization and residual connections,
    which re-scale the signal themselves. Transformers usually initialize from a small normal (for example
    $\mathcal{N}(0, 0.02^2)$ in GPT-2) and rely on LayerNorm and residuals (F1.2).
- **Failure modes:**
  - *Loss stuck at $\ln K$ from step 1, gradients near zero in early layers:* vanishing. Notice it by printing per-layer
    activation standard deviations and gradient norms at step 0 (the lab's `probe`).
  - *Loss `nan` or `inf` in the first steps, gradient norm in the thousands:* exploding; check the initialization's
    scale before lowering the learning rate. Gradient clipping (C4.3) caps a single bad step but does not fix a
    bad scale.
  - *Dead ReLUs:* units whose pre-activation is negative for every input never get a gradient again. A large negative
    bias or a too-large learning rate causes them; notice by counting units that output 0 for a whole batch.
  - *Saturated tanh or sigmoid:* activations all near $\pm1$ (or 0 and 1); the derivative is near 0 there (C1.1), so learning
    is slow even when nothing is `nan`.
  - *Re-initializing after loading weights:* calling an init function on a pretrained model wipes it. Initialize in the
    constructor, then load.
- **Defaults that work:** He normal with zero biases for ReLU MLPs and CNNs; Xavier uniform for tanh and attention
  projections; measure the per-layer statistics once whenever you build a network deeper than about 10 layers. PyTorch:
  `kaiming_normal_` defaults to `mode="fan_in"`, `nonlinearity="leaky_relu"` with `a=0` (the same gain $\sqrt2$ as ReLU), and `nn.Linear`'s
  default is `kaiming_uniform_(a=√5)` (VERIFY (as of 2026-11), torch 2.14.1).

## Exercises

Save your work to `my-work/C/c3_3_initialization.md` (or `.py`) and ask for a review.

1. **By hand:** (a) For a `512 → 512` linear layer, compute the standard deviation of Xavier normal and He normal weights,
   the bounds $b$ of Xavier uniform and He uniform, and the bound and variance of PyTorch's default. (b) A 30-layer ReLU MLP
   of width 512 with zero biases. By what factor is the activations' mean square multiplied per layer, and after 30
   layers, with PyTorch's default weights, with Xavier, and with He? Give the corresponding factor on the standard
   deviation after 30 layers. (c) A deep network of sigmoid layers with $s^2 = 2/d_{\text{in}}$. The sigmoid's derivative is at most $0.25$.
   Give an upper bound on the backward factor $d_{\text{out}}s^2\,\mathbb{E}[f'^2]$ per layer (equal widths), and what it means after 10 layers. Why does
   sigmoid have a second problem that tanh does not (look at $\sigma(0)$)?
2. **Code:** Write `init_report(model, X)` that prints, for every hidden layer, the activations' mean and standard deviation,
   the fraction of **dead units** (ReLU units that output 0 for every example in `X`) and the weight-gradient norm. Use it on
   the lab's 20-layer ReLU MLP with He, PyTorch's default and orthogonal initialization (`nn.init.orthogonal_(w, gain=math.sqrt(2))`).
   Then, for the tanh version with `xavier_normal_(w, gain=g)` and $g \in \{1, 1.25, 1.5, 5/3, 2, 3\}$, report the ratio of layer 20's to
   layer 1's activation standard deviation and the fraction of saturated units ($\lvert a\rvert > 0.99$) at layers 1 and 20. Explain the
   trade-off you see and whether `nn.init.calculate_gain("tanh")` is a sensible choice.
3. **Think:** A 6-layer MLP trains well. A colleague makes it 40 layers deep "for more capacity", and the training loss
   sits at exactly 2.3026 from the first step to the last on a 10-class problem. They try a 10× higher learning rate and
   then a 10× lower one; nothing changes. Explain what is happening and why the learning rate cannot fix it, say what
   you would measure first and what you expect to see, and list the fixes in the order you would try them.

## Takeaways

1. A layer multiplies the signal's power by $d_{\text{in}}s^2$ (linear/tanh) or $\frac12 d_{\text{in}}s^2$ (ReLU); over $L$ layers the factor compounds, so
   anything but 1 vanishes or explodes exponentially.
2. Xavier, $s^2 = 2/(d_{\text{in}} + d_{\text{out}})$, balances the forward and backward passes for tanh-like layers; He, $s^2 = 2/d_{\text{in}}$, doubles the
   variance to make up for the half of the signal ReLU discards.
3. Normal and uniform initializations with the same variance behave the same; $U(-b, b)$ has variance $b^2/3$.
4. A weight's gradient is (forward activation) × (backward signal): if either has vanished, learning stops, and a loss
   stuck at $\ln K$ is the symptom. Measure per-layer activation standard deviations and gradient norms at step 0.
5. PyTorch's default `nn.Linear` initialization has variance $1/(3d_{\text{in}})$; it suits shallow or normalized networks, not a deep plain
   ReLU stack.

**What builds on this:** [C3.4](c3_4_normalization.md) (normalization keeps the scale right during training, not only at
step 0); [C4.3](c4_3_debugging_training.md) (diagnosing vanishing and exploding gradients in real runs, gradient clipping);
[D1.3](../D/d1_3_lenet_to_resnet.md) (He initialization and residual connections in ResNets); [E2.1](../E/e2_1_rnn_bptt.md)
(vanishing and exploding gradients through time in RNNs); [F1.2](../F/f1_2_transformer_block.md) (initialization in the
transformer block).

**References:** X. Glorot, Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks", AISTATS
2010 (Xavier initialization). K. He, X. Zhang, S. Ren, J. Sun, "Delving Deep into Rectifiers: Surpassing Human-Level
Performance on ImageNet Classification", ICCV 2015, arXiv:1502.01852 (He initialization; VERIFY link:
https://arxiv.org/abs/1502.01852). Y. LeCun, L. Bottou, G. Orr, K.-R. Müller, "Efficient BackProp", in *Neural Networks:
Tricks of the Trade*, 1998. A. Saxe, J. McClelland, S. Ganguli, "Exact solutions to the nonlinear dynamics of learning in
deep linear neural networks", ICLR 2014, arXiv:1312.6120 (orthogonal initialization; VERIFY link). PyTorch documentation,
"torch.nn.init" (VERIFY link: https://pytorch.org/docs/stable/nn.init.html).
