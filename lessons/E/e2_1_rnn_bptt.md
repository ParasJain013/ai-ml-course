# E2.1 Recurrent networks and backpropagation through time; why gradients vanish

**Core** · Part E, week E2 (course week 20) · ~3 h · Lab: [`labs/E/e2_1_rnn_bptt.py`](../../labs/E/e2_1_rnn_bptt.py)

## Why it matters

Text, audio, clickstreams and sensor logs are sequences: their meaning depends on order and their length varies. A
**recurrent neural network** (**RNN**) reads a sequence one step at a time and carries a running summary, the **hidden
state**, from step to step. Transformers have replaced RNNs for most language work, but three things from this lesson
are used everywhere after it: the **character-level language model** and its sampling loop (P6 scales it up),
**gradient clipping** (in every transformer training run), and the reason transformers exist at all: training an RNN
means backpropagating through every time step, and over long sequences those gradients **vanish** or **explode**.
Being able to explain that with a product of matrices is a standard interview question.

## Prerequisite check

- Can you multiply a `(2, 2)` matrix by a `(2,)` vector by hand and state the shape rule? If not, revisit
  [A2.1](../A/a2_1_matrices_as_linear_maps.md).
- Can you apply the chain rule through a composition of three functions, and do you know that a variable used in two
  places gets the *sum* of the two gradients? If not, revisit [A4.3](../A/a4_3_chain_rule_graphs.md) and
  [C1.3](../C/c1_3_autograd_engine.md).
- Do you know that the gradient of softmax + cross-entropy with respect to the logits is $\mathbf{p} - \text{onehot}(y)$?
  If not, revisit [C1.4](../C/c1_4_stable_softmax_cross_entropy.md).
- Can you say why a deep network with badly scaled weights has gradients that vanish or explode layer by layer? If
  not, revisit [C3.3](../C/c3_3_initialization.md).
- Have you built a vocabulary and used `nn.Embedding` ([E1.1](e1_1_text_preprocessing.md),
  [E1.3](e1_3_word2vec.md))?

## Intuition

**A running summary.** To read "the movie was not good", you do not hold all five words in a buffer and look at them
at once; you update a mental state word by word. An RNN does the same with a vector $\mathbf{h}_t$ of $H$ numbers. At
each step it combines the previous state with the new input, using the **same** weights at every step:

$$\mathbf{h}_t = \tanh(\mathbf{W}_{xh}\mathbf{x}_t + \mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{b}).$$

Using the same weights at every step is what lets one model handle any length, the way a convolution (D1.1) reuses
one kernel at every image position.

> **Bridge:** an RNN is `xs.reduce((h, x) => step(h, x), h0)`: a fold over a stream with a fixed-size accumulator.
> Like a streaming aggregate in a database, it needs O(1) memory per step at inference and never looks back.
> **Where it breaks:** your reducer is written by you and exact; this one is *learned*, and its accumulator is $H$
> floats that must squeeze in everything that might matter later. To train it, the whole fold has to be replayed
> backwards, so training memory grows with the sequence length.

**Unrolling.** Draw the loop for a 3-step input and you get three copies of the same cell, wired in a chain:
$\mathbf{h}_0 \to \mathbf{h}_1 \to \mathbf{h}_2 \to \mathbf{h}_3$. An RNN over $T$ steps *is* a $T$-layer deep network whose
layers share their weights. Training it is ordinary backpropagation on the unrolled graph, which is called
**backpropagation through time** (**BPTT**). Everything you learned about deep networks in C3.3 applies, with $T$ in place
of the depth, and $T$ is often in the hundreds.

**Why gradients vanish or explode.** A change in $\mathbf{h}_0$ reaches $\mathbf{h}_T$ through $T$ multiplications by
$\mathbf{W}_{hh}$ (each followed by a tanh, which can only shrink it). Multiply a number by 0.5 twenty times and you get
$10^{-6}$; by 1.5 twenty times and you get 3,300. The same happens to the gradient on its way back: it either fades
until early inputs stop influencing learning, or it blows up and one step wrecks the weights.

**What it is trained to do here.** A **character-level language model**: read text one character at a time and, at
every position, predict the next character. The loss is the cross-entropy of that prediction, measured in **nats per
character**. The baseline is a **bigram model**: count, in the training text, how often each character follows each
other one, and predict from those counts. It needs no training at all, and any sequence model has to beat it.

## The math

**Symbols** (one example; the batch comes in the code)

| Symbol | Meaning | Shape |
|---|---|---|
| $T$ | number of time steps | integer |
| $d_{\text{in}}$ | size of each input vector (a character embedding here) | integer |
| $H$ | hidden size | integer |
| $K$ | number of output classes (the $V = 65$ characters here) | integer |
| $\mathbf{x}_t$ | input at step $t$, $t = 1, \dots, T$ | `(d_in,)` |
| $\mathbf{h}_t$ | hidden state after step $t$; $\mathbf{h}_0$ is given (zeros) | `(H,)` |
| $\mathbf{W}_{xh}$ | input-to-hidden weights | `(H, d_in)` |
| $\mathbf{W}_{hh}$ | hidden-to-hidden (recurrent) weights | `(H, H)` |
| $\mathbf{b}$ | hidden bias | `(H,)` |
| $\mathbf{a}_t$ | pre-activation, $\mathbf{h}_t = \tanh(\mathbf{a}_t)$ | `(H,)` |
| $\mathbf{W}_{hy}$, $\mathbf{c}$ | read-out weights and bias | `(K, H)`, `(K,)` |
| $\mathbf{z}_t$, $\mathbf{p}_t$ | logits and probabilities at step $t$ | `(K,)` |
| $y_t$ | the true next character at step $t$ | integer |
| $\boldsymbol{\delta}_t$ | $\partial\mathcal{L}/\partial\mathbf{a}_t$, the gradient arriving at step $t$'s pre-activation | `(H,)` |

**A note on shapes.** The style guide stores a layer's weights as `(d_in, d_out)`. In this part, recurrent weights are
written the way PyTorch stores them, `(out, in)`, so the math reads $\mathbf{W}\mathbf{x}$ and the lab can copy weights into
`nn.RNN` unchanged. In batched code, rows are examples, so the same product is `X_t @ W_xh.T` with `X_t` of shape `(B,
d_in)`. Steps are numbered from 1 in the math and from 0 in the code.

**Forward pass.** For $t = 1, \dots, T$:

$$\mathbf{a}_t = \mathbf{W}_{xh}\mathbf{x}_t + \mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{b}, \qquad \mathbf{h}_t = \tanh(\mathbf{a}_t),
\qquad \mathbf{z}_t = \mathbf{W}_{hy}\mathbf{h}_t + \mathbf{c}, \qquad \mathbf{p}_t = \operatorname{softmax}(\mathbf{z}_t).$$

Shapes: `(H, d_in) @ (d_in,)` + `(H, H) @ (H,)` + `(H,)` gives `(H,)`; `(K, H) @ (H,)` gives `(K,)`. The loss is the mean
cross-entropy over the steps: $\mathcal{L} = \frac{1}{T}\sum_{t=1}^{T} -\log p_{t, y_t}$.

**Backward pass (BPTT).** Three facts, each from an earlier lesson:

1. Softmax + cross-entropy (C1.4): $\partial\mathcal{L}/\partial\mathbf{z}_t = (\mathbf{p}_t - \text{onehot}(y_t))/T$, shape `(K,)`.
2. The derivative of tanh: $\tanh'(a) = 1 - \tanh^2(a)$, so going back through $\mathbf{h}_t = \tanh(\mathbf{a}_t)$ multiplies
   elementwise by $1 - \mathbf{h}_t^2$ (each entry between 0 and 1).
3. $\mathbf{h}_t$ is used in **two** places: by the read-out at step $t$ and by the next step's $\mathbf{a}_{t+1}$. A
   variable used twice gets the sum of both gradients (A4.3, C1.3).

So, going backwards from $t = T$ to $t = 1$ (with nothing coming from step $T + 1$):

$$\frac{\partial\mathcal{L}}{\partial\mathbf{h}_t} = \underbrace{\mathbf{W}_{hy}^\top\frac{\partial\mathcal{L}}{\partial\mathbf{z}_t}}_{\text{this step's output}}
+ \underbrace{\mathbf{W}_{hh}^\top\boldsymbol{\delta}_{t+1}}_{\text{the future}}, \qquad
\boldsymbol{\delta}_t = \frac{\partial\mathcal{L}}{\partial\mathbf{h}_t}\odot(1 - \mathbf{h}_t^2).$$

Shapes: `(H, K) @ (K,)` and `(H, H) @ (H,)`, both `(H,)`. The weights are shared by every step, so their gradients are
**sums over time** of each step's contribution, each an outer product `(H,) × (in,)`:

$$\frac{\partial\mathcal{L}}{\partial\mathbf{W}_{hh}} = \sum_{t=1}^{T}\boldsymbol{\delta}_t\,\mathbf{h}_{t-1}^\top, \qquad
\frac{\partial\mathcal{L}}{\partial\mathbf{W}_{xh}} = \sum_{t=1}^{T}\boldsymbol{\delta}_t\,\mathbf{x}_t^\top, \qquad
\frac{\partial\mathcal{L}}{\partial\mathbf{b}} = \sum_{t=1}^{T}\boldsymbol{\delta}_t, \qquad
\frac{\partial\mathcal{L}}{\partial\mathbf{h}_0} = \mathbf{W}_{hh}^\top\boldsymbol{\delta}_1.$$

$\partial\mathcal{L}/\partial\mathbf{W}_{hh}$ needs $\mathbf{h}_{t-1}$ for every $t$: the forward pass must **keep every hidden
state**. Training memory grows linearly with $T$.

**Where vanishing comes from.** Follow only the path from $\mathbf{h}_{t-1}$ to $\mathbf{h}_t$. It has two links:
$\mathbf{a}_t = \mathbf{W}_{hh}\mathbf{h}_{t-1} + \dots$ (derivative $\mathbf{W}_{hh}$) and $\mathbf{h}_t = \tanh(\mathbf{a}_t)$, which acts on
each unit separately (derivative $1 - h_{t,j}^2$ for unit $j$, zero across units: the diagonal matrix
$\operatorname{diag}(1 - \mathbf{h}_t^2)$). The chain rule multiplies them, last link on the left, so the Jacobian (A4.2), the
`(H, H)` matrix of partial derivatives, is

$$\frac{\partial\mathbf{h}_t}{\partial\mathbf{h}_{t-1}} = \operatorname{diag}(1 - \mathbf{h}_t^2)\,\mathbf{W}_{hh},$$

and by the chain rule the effect of $\mathbf{h}_0$ on $\mathbf{h}_T$ is the product of $T$ of them:

$$\frac{\partial\mathbf{h}_T}{\partial\mathbf{h}_0} = \prod_{t=T}^{1}\operatorname{diag}(1 - \mathbf{h}_t^2)\,\mathbf{W}_{hh}.$$

Let $\gamma$ be the largest factor by which $\mathbf{W}_{hh}$ can stretch a vector (its largest singular value, A3.2). Each
diagonal factor has entries in $(0, 1]$ and cannot stretch anything, so the product stretches by at most $\gamma^T$. If
$\gamma < 1$, the gradient from step $T$ back to step 0 is **at most** $\gamma^T$ times its size: exponentially small
(**vanishing gradients**). If $\gamma > 1$ there is no such bound, and in the regions where the tanh is not saturated the
product can grow like $\gamma^T$ (**exploding gradients**). In the scalar case ($H = 1$) the product is just
$\prod_t w_{hh}(1 - h_t^2)$, and you can watch it happen with a calculator.

**Gradient clipping.** Concatenate every parameter's gradient into one vector $\mathbf{g}$. If its norm exceeds a
threshold $c$, rescale it:

$$\mathbf{g} \leftarrow \mathbf{g}\cdot\min\Big(1, \frac{c}{\lVert\mathbf{g}\rVert_2}\Big).$$

The direction is kept; only the length is capped. Clipping fixes explosion (one huge step), not vanishing: a gradient
that is $10^{-20}$ is not too long, it carries no information about the early steps, and no rescaling brings that back.
(Fixing vanishing needs a different cell, E2.2.)

**Truncated BPTT.** Backpropagate through at most $k$ steps. Read a long text in chunks of $k$; carry the hidden state
from one chunk to the next (its *value*), but cut the gradient path between chunks (in PyTorch, `h = h.detach()`). The
forward pass still sees the whole past through the state; the gradient only reaches $k$ steps back, so dependencies
longer than $k$ steps get no direct training signal. In return, memory is $O(k)$ instead of $O(T)$, and you get one
update per chunk instead of one per sequence.

**Sampling with a temperature.** To generate text, feed a prompt, then repeatedly draw the next character from
$\operatorname{softmax}(\mathbf{z}/\tau)$ and feed it back. A **temperature** $\tau < 1$ sharpens the distribution (safer,
more repetitive), $\tau > 1$ flattens it (more varied, more errors), $\tau = 1$ samples the model as trained.

**The bigram baseline.** With $n_{ij}$ the number of times character $j$ follows character $i$ in the training text and
add-one smoothing, $\hat{P}(j \mid i) = (n_{ij} + 1)/(\sum_{j'} n_{ij'} + V)$. Its loss on validation text is the bar.

## Worked example by hand

**Forward, $H = 2$, $d_{\text{in}} = 1$, three steps.** $\mathbf{W}_{xh} = \begin{pmatrix}0.5\\-1\end{pmatrix}$ `(2, 1)`,
$\mathbf{W}_{hh} = \begin{pmatrix}0.5 & 0\\0.5 & 0.5\end{pmatrix}$ `(2, 2)`, $\mathbf{b} = (0, 0.25)$, inputs $x_1 = 1$,
$x_2 = 0.5$, $x_3 = -1$, $\mathbf{h}_0 = \mathbf{0}$.

- $t = 1$: $\mathbf{W}_{xh}x_1 = (0.5, -1)$, $\mathbf{W}_{hh}\mathbf{h}_0 = (0, 0)$, so $\mathbf{a}_1 = (0.5, -0.75)$ and
  $\mathbf{h}_1 = (\tanh 0.5, \tanh(-0.75)) = (0.4621, -0.6351)$.
- $t = 2$: $\mathbf{W}_{xh}x_2 = (0.25, -0.5)$; $\mathbf{W}_{hh}\mathbf{h}_1 = (0.5 \cdot 0.4621,\; 0.5 \cdot 0.4621 + 0.5 \cdot (-0.6351)) =
  (0.2311, -0.0865)$; $\mathbf{a}_2 = (0.4811, -0.3365)$, $\mathbf{h}_2 = (0.4471, -0.3244)$.
- $t = 3$: $\mathbf{W}_{xh}x_3 = (-0.5, 1)$; $\mathbf{W}_{hh}\mathbf{h}_2 = (0.2235, 0.0614)$; $\mathbf{a}_3 = (-0.2765, 1.3114)$,
  $\mathbf{h}_3 = (-0.2696, 0.8646)$.

Unit 2's pre-activation at step 2 is a mix: its own input term ($-0.5$), half of both units' previous values ($-0.0865$),
and its bias. That mixing through $\mathbf{W}_{hh}$ is how earlier inputs reach the present.

**BPTT, scalar RNN.** $h_t = \tanh(w_x x_t + w_h h_{t-1})$ with $w_x = 1$, $w_h = 0.5$, inputs $(1, 0, 0)$, $h_0 = 0$, and a
loss on the last state only: $\mathcal{L} = \frac{1}{2}(h_3 - 1)^2$.

1. Forward: $h_1 = \tanh 1 = 0.7616$, $h_2 = \tanh(0.5 \cdot 0.7616) = \tanh 0.3808 = 0.3634$, $h_3 = \tanh 0.1817 = 0.1797$.
   $\mathcal{L} = \frac{1}{2}(0.1797 - 1)^2 = 0.3364$.
2. $t = 3$: $\partial\mathcal{L}/\partial h_3 = h_3 - 1 = -0.8203$; $\delta_3 = -0.8203 \cdot (1 - 0.1797^2) = -0.7938$. It
   adds $\delta_3 h_2 = -0.2885$ to $\partial\mathcal{L}/\partial w_h$ and $\delta_3 x_3 = 0$ to $\partial\mathcal{L}/\partial w_x$.
3. $t = 2$: $\partial\mathcal{L}/\partial h_2 = w_h\delta_3 = -0.3969$; $\delta_2 = -0.3969 \cdot (1 - 0.3634^2) = -0.3445$; adds
   $\delta_2 h_1 = -0.2624$ to $\partial\mathcal{L}/\partial w_h$.
4. $t = 1$: $\partial\mathcal{L}/\partial h_1 = w_h\delta_2 = -0.1722$; $\delta_1 = -0.1722 \cdot (1 - 0.7616^2) = -0.0723$; adds
   $\delta_1 h_0 = 0$ to $\partial\mathcal{L}/\partial w_h$ and $\delta_1 x_1 = -0.0723$ to $\partial\mathcal{L}/\partial w_x$.
5. Totals: $\partial\mathcal{L}/\partial w_h = -0.2885 - 0.2624 = -0.5508$ (the lab prints $-0.5508$; summing the rounded
   terms by hand gives $-0.5509$), $\partial\mathcal{L}/\partial w_x = -0.0723$.

Only $x_1$ carried any signal, and its gradient ($-0.0723$) is eleven times smaller than the error at the output
($-0.8203$): on the way back it was multiplied by $1 - h_3^2 = 0.968$, $w_h = 0.5$, $1 - h_2^2 = 0.868$, $w_h = 0.5$ and
$1 - h_1^2 = 0.420$. The whole path from
$h_0$ to $h_3$ is $\prod_{t=1}^{3} w_h(1 - h_t^2) = 0.5 \cdot 0.42 \cdot 0.5 \cdot 0.868 \cdot 0.5 \cdot 0.968 = 0.0441$. With 30
steps instead of 3 and factors of the same size (about 0.35 per step), it would be about $10^{-14}$.

```text
== worked example by hand: forward, H = 2 ==
t=1: a = W_xh x + W_hh h_prev + b = [0.5, -1.0] + [0.0, 0.0] + [0.0, 0.25] = [0.5, -0.75] -> h = tanh(a) = [0.4621, -0.6351]
t=2: a = W_xh x + W_hh h_prev + b = [0.25, -0.5] + [0.2311, -0.0865] + [0.0, 0.25] = [0.4811, -0.3365] -> h = tanh(a) = [0.4471, -0.3244]
t=3: a = W_xh x + W_hh h_prev + b = [-0.5, 1.0] + [0.2235, 0.0614] + [0.0, 0.25] = [-0.2765, 1.3114] -> h = tanh(a) = [-0.2696, 0.8646]

== worked example by hand: BPTT, H = 1 ==
h = [0.0, 0.7616, 0.3634, 0.1797] (h_0 .. h_3); L = 0.5 (h_3 - y)^2 = 0.3364
t=3: dL/dh_t = -0.8203, delta_t = dL/dh_t * (1 - h_t^2) = -0.7938, adds -0.2885 to dL/dw_h and -0.0000 to dL/dw_x
t=2: dL/dh_t = -0.3969, delta_t = dL/dh_t * (1 - h_t^2) = -0.3445, adds -0.2624 to dL/dw_h and -0.0000 to dL/dw_x
t=1: dL/dh_t = -0.1722, delta_t = dL/dh_t * (1 - h_t^2) = -0.0723, adds -0.0000 to dL/dw_h and -0.0723 to dL/dw_x
dL/dw_h = -0.5508, dL/dw_x = -0.0723, dL/dh_0 = -0.0362
dh_3/dh_0 = product of w_h (1 - h_t^2) over t = 1..3 = 0.0441
autograd: dL/dw_h = -0.5508, dL/dw_x = -0.0723
```

(`-0.0000` is a negative number times an input of exactly 0.)

**Temperature**, logits $(2, 1, 0)$: at $\tau = 1$, $e^2, e^1, e^0 = 7.389, 2.718, 1$, sum 11.107, probabilities $(0.665,
0.245, 0.090)$. At $\tau = 0.5$ the logits become $(4, 2, 0)$ and the top probability rises to 0.867; at $\tau = 2$ they
become $(1, 0.5, 0)$ and it falls to 0.506.

## Key plot

![Left: on a log scale, the norm of the gradient of a loss at step T with respect to h_0 falls as a straight line for the PyTorch default initialization and for recurrent weights with standard deviation 0.5 over root H (to about 1e-29 and 1e-34 at T = 100), falls more slowly for standard deviation 1 over root H (to 1e-8), and rises as a straight line to about 1e13 for standard deviation 3 over root H. Right: the character RNN's training loss falls from about 2.9 below the bigram baseline of 2.48 within about 100 steps and reaches about 1.65 by step 2,000; the final validation loss is 1.76 against the unigram baseline's 3.35](img/e2_1_gradnorm_loss.png)

A straight line on a log scale means exponential: every extra step multiplies the gradient by roughly the same factor.
With the default initialization, a loss 40 steps away sends back a gradient about $10^{-12}$ times the size of one from 1 step away:
the RNN can learn from what happened a few characters ago and essentially nothing from 40 characters ago.

## From scratch in NumPy

The forward pass keeps every state; `Hs[0]` is $\mathbf{h}_0$, `Hs[t]` is $\mathbf{h}_t$:

```python
def rnn_forward(X, h0, W_xh, W_hh, b):                  # X (T, B, d_in), h0 (B, H) -> Hs (T + 1, B, H)
    Hs = np.zeros((X.shape[0] + 1, *h0.shape)); Hs[0] = h0
    for t in range(X.shape[0]):
        Hs[t + 1] = np.tanh(X[t] @ W_xh.T + Hs[t] @ W_hh.T + b)
    return Hs
```

The backward pass is the BPTT equations, batched: `dZ` is $(\mathbf{p}_t - \text{onehot}(y_t))/(TB)$ for every step and
example, and `dh_next` is the gradient flowing back from the future:

```python
dh_next = np.zeros_like(h0)
for t in reversed(range(T)):
    dh = dZ[t] @ W_hy + dh_next              # (B, H): this step's output + the future
    da = dh * (1 - Hs[t + 1] ** 2)           # (B, H): back through tanh (delta_t)
    g["W_xh"] += da.T @ X[t]                 # (H, d_in): summed over time and batch
    g["W_hh"] += da.T @ Hs[t]                # (H, H): needs h_{t-1} from the forward pass
    g["b"] += da.sum(axis=0)
    dh_next = da @ W_hh                      # (B, H): send it to h_{t-1}
```

Checked against PyTorch autograd on the same random weights, in float64, with $T = 6$, $B = 3$, $d_{\text{in}} = 4$,
$H = 5$, $K = 7$; and the forward pass against `nn.RNN` after copying the weights in (`nn.RNN` has two bias vectors,
`bias_ih` and `bias_hh`, which simply add; the lab puts $\mathbf{b}$ in the first and zeros in the second):

```text
== from scratch: RNN forward and BPTT in NumPy ==
X (6, 3, 4), h0 (3, 5), W_xh (5, 4), W_hh (5, 5), W_hy (7, 5); loss 2.250203
autograd loss 2.250203
dW_xh  max |NumPy - autograd| = 6.2e-17
dW_hh  max |NumPy - autograd| = 4.2e-17
db     max |NumPy - autograd| = 2.8e-17
dW_hy  max |NumPy - autograd| = 4.2e-17
dc     max |NumPy - autograd| = 5.6e-17
dh0    max |NumPy - autograd| = 1.4e-17
BPTT matches autograd: OK
nn.RNN output (6, 3, 5), max |NumPy - nn.RNN| = 3.3e-16
```

Differences around $10^{-17}$ are float64 rounding: the hand-written BPTT is exactly what autograd computes. (A wrong
sign or a missing "+ the future" term gives differences near 0.1.)

## With PyTorch

**Data.** Tiny Shakespeare, 1.1 MB of plays in one file. The split is **contiguous**: the first 90% for training, the
last 10% for validation. A random split of lines would put the same speech, or the line before and after, on both
sides: the B1.4 leakage rule applied to text.

```text
== data: tiny Shakespeare ==
1,115,394 characters, vocabulary 65: "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
train 1,003,854 characters, validation 111,540 (the last 10%, a contiguous block)
'First Citizen:\nBefore we proceed any further, hear me speak.'

== baselines: unigram and bigram counts ==
uniform guess: ln 65 = 4.1744 nats/char
unigram (character frequencies): 3.3473 nats/char
bigram  (next char given this char): 2.4819 nats/char  <- the baseline to beat
```

**The model**: `nn.Embedding(65, 64)` → `nn.RNN(64, 128)` → `nn.Linear(128, 65)`, time-major tensors `(T, B)`. Each training
batch is 32 random windows of 64 characters, with the targets shifted by one; the hidden state starts at zero for
every window. Adam with learning rate $2 \times 10^{-3}$, clipping at norm 1. Validation loss is measured over the whole
validation text read in order, with the state carried along (`stream_loss` in the lab), so the model has the context
it would have when generating.

```python
for step in range(STEPS):
    x, y = get_batch(train_ids, SEQ_LEN, BATCH, gen)            # (T, B), (T, B)
    logits, _ = model(x)                                        # (T, B, V)
    loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
    opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), CLIP)          # returns the norm BEFORE clipping
    opt.step()
```

```text
== character RNN language model (nn.RNN) ==
step   500: train loss (mean of last 500) 2.1197, val loss 1.9210
step  1000: train loss (mean of last 500) 1.7726, val loss 1.8260
step  1500: train loss (mean of last 500) 1.6876, val loss 1.7812
step  2000: train loss (mean of last 500) 1.6483, val loss 1.7550
gradient norm above 1.0 (clipped) in 0 of 2000 steps
parameters 37,377; final val loss 1.7550 nats/char against the bigram's 2.4819
```

The RNN beats the bigram by 0.73 nats per character within a minute of CPU. In probability terms, the average
probability it gives the true next character rose from about $e^{-2.48} = 0.08$ to $e^{-1.76} = 0.17$ (a geometric mean,
because the loss averages logarithms). With this model and Adam, the gradient norm never exceeded 1: clipping is a
seatbelt here, not something the run needed. Validation is above training loss (1.755 against about 1.64): the last
10% of the file is different plays, and the model has started to fit the training text.

**Sampling** with three temperatures from the prompt `ROMEO:\n`:

```text
== sampling with temperature ==
logits [2.0, 1.0, 0.0], tau 0.5: softmax(logits / tau) = [0.867, 0.117, 0.016]
logits [2.0, 1.0, 0.0], tau 1.0: softmax(logits / tau) = [0.665, 0.245, 0.09]
logits [2.0, 1.0, 0.0], tau 2.0: softmax(logits / tau) = [0.506, 0.307, 0.186]
--- tau = 0.5 ---
ROMEO:
Thou more that selfed of thee many of the confess come of his true it be sunk be the seem to him.

MENENIUS:
With the consence theer not my father well stone an
--- tau = 1.0 ---
ROMEO:
Thy farms it wiselt Wade a mean's vaid I to the Mecomus you fother reching of bleepell!
Thee,
Plant.

FRIAR I
But we alcose affinder none hath too well you for 
--- tau = 1.5 ---
ROMEO:
thy, mhis kiss! Then, oucu oeshant,
Nakerels fegMe
pourse his tweetre hath Doight,
Whickinged
Plast.
-fory or wake Richcosendy thoer ne-dmitisty!
Hosty ytune.
```

It has learned the format (speaker names in capitals on their own line, then a colon) and short English words; it has
not learned meaning. At $\tau = 0.5$ the words are mostly real and common; at $\tau = 1.5$ the low-probability
characters it would normally avoid start winning and the words fall apart.

**Gradients against distance.** A fresh `nn.RNN(64, 128)` in float64 (so tiny numbers do not round to zero), random
inputs, and a loss that depends only on the last state, $\mathcal{L} = \sum_j h_{T,j}$. The table is $\lVert\partial\mathcal{L}/\partial\mathbf{h}_0\rVert$
(median of 5 random sequences) for the default initialization and for $\mathbf{W}_{hh}$ drawn with standard deviation
$g/\sqrt{H}$:

```text
== gradient norm against sequence length ==
T:             1        2        5       10       20       30       40       60       80      100
PyTorch default init:
         6.0e+00  3.1e+00  3.8e-01  1.1e-02  7.2e-06  1.1e-08  1.3e-11  1.0e-17  5.8e-23  3.5e-29
W_hh std 0.5/sqrt(H):
         5.5e+00  2.4e+00  1.9e-01  2.7e-03  7.3e-07  3.4e-10  1.2e-13  2.1e-20  6.0e-27  1.1e-33
W_hh std 1.0/sqrt(H):
         1.1e+01  9.1e+00  4.6e+00  1.4e+00  1.4e-01  2.7e-02  1.2e-03  5.5e-05  1.1e-06  1.4e-08
W_hh std 3.0/sqrt(H):
         3.3e+01  6.1e+01  1.6e+02  5.7e+02  6.2e+03  7.5e+04  3.0e+06  2.3e+09  3.0e+11  4.6e+13
default init: largest |eigenvalue| of W_hh = 0.604 (< 1, and tanh' <= 1 only shrinks it further)
```

Read it with the Jacobian product in mind. The default initialization draws $\mathbf{W}_{hh}$ uniformly in
$\pm 1/\sqrt{H}$, whose largest eigenvalue magnitude is 0.60: each step multiplies by roughly 0.5, and 100 steps give
$10^{-29}$. With standard deviation $1/\sqrt{H}$, $\mathbf{W}_{hh}$ by itself neither shrinks nor stretches much (its
largest eigenvalue is near 1 for a random matrix of this scale), yet the gradient still vanishes, more slowly: the
inputs push units into the flat part of the tanh, where $1 - h^2$ is small. With standard deviation $3/\sqrt{H}$, each
step multiplies by about 1.3 and the gradient explodes to $10^{13}$. (Why the eigenvalue here, when the bound above used
the largest singular value $\gamma$? For the default matrix $\gamma$ is about 1.2, so the bound $\gamma^T$ says nothing. But
when the *same* matrix is applied many times, the growth per step settles at its largest eigenvalue magnitude: a
vector can be stretched by up to $\gamma$ in one step, but not again and again. So $\gamma < 1$ guarantees vanishing,
and the eigenvalue tells you the rate you actually see.)

**Clipping.** The gain-3 model on one real batch, then plain SGD with learning rate 1 for 300 steps, without and with
clipping:

```text
== gradient clipping ==
gain-3 RNN, one batch: gradient norm 3321475.25 -> 1.0000 after clipping to 1.0; cosine(before, after) = 1.0000
SGD lr 1.0, gain-3 init, clip None: first update moves the weights by 6,859,728.0; loss at steps 1/50/100/200/300 = 4.303 3.025 2.807 2.968 3.018; saturated units at the end 1.00
SGD lr 1.0, gain-3 init, clip 1.0: first update moves the weights by 1.0; loss at steps 1/50/100/200/300 = 4.303 4.418 3.884 2.735 2.629; saturated units at the end 0.60
```

The gradient norm is 3.3 million; clipping divides it by 3.3 million and keeps its direction (cosine 1). Without
clipping, the very first SGD step moves the weights by 6.9 million: every hidden unit ends up pinned at $\pm 1$
("saturated units 1.00"), the RNN's state is frozen, and the loss stalls near 3.0, little better than the unigram
counts (3.35). With clipping, the same run trains, slowly, to 2.63 in 300 steps. Note that the run did not crash with a
`nan`; that is the more common symptom in practice (C4.3), but a model that silently stops learning is the more
dangerous one.

**Truncated BPTT.** Three ways to spend the same 4.1 million training characters: windows of 64 from a zero state
(the main model), windows of 16 from a zero state (four times as many updates), and true truncated BPTT, in which 32
contiguous streams are read in chunks of 16 with the state carried across chunks and detached:

```python
logits, hT = model(x, h)          # h: the state at the end of the previous chunk of the same streams
loss.backward(); opt.step()
h = hT.detach()                   # keep the value, cut the gradient path
```

```text
== truncated BPTT ==
windows of 64, h0 = 0, 2000 steps:            val loss 1.7550
windows of 16, h0 = 0, 8000 steps:            val loss 1.7492
TBPTT, chunks of 16, state carried, 8000 steps: val loss 1.7641
```

The three are within 0.015 nats of each other. That is about the run-to-run noise: re-running the lab with `SEED = 1`
and `SEED = 2` gave 1.7700 / 1.7589 / 1.7562 and 1.7665 / 1.7510 / 1.7576 (in the same order). The one consistent
pattern is that windows of 16 are slightly better than windows of 64 at equal characters, in all three seeds. The
honest reading: for a vanilla RNN on this task, backpropagating 64 steps buys almost nothing over 16, because (as the
key plot shows) the gradient from 40 steps back is already about $10^{-12}$ of the gradient from 1 step back; the shorter
windows simply give four times as many updates. That is exactly the limitation E2.2's gated cells were designed to
remove. Carrying the state (TBPTT) gives the model more context at each position but makes consecutive batches
correlated (the 32 streams move forward together through the text); here it did not help.

## In practice

- **When to use it:** almost never a vanilla RNN; when you need recurrence, use an LSTM or GRU (E2.2). Recurrent
  models still make sense for streaming inputs where you must update a prediction at each step with constant memory
  (on-device keyword spotting, online sensor monitoring), and they are the conceptual basis of newer recurrent
  architectures for long sequences (state-space models; VERIFY (as of 2026-12) their current standing). For text, a
  transformer (F1) is the default.
- **Failure modes:**
  - *Exploding gradients:* loss spikes or `nan`, or the gradient norm (the value `clip_grad_norm_` returns) is orders of
    magnitude above its usual range. Log it every step (C4.3). Fix: clipping, a lower learning rate, a smaller
    $\mathbf{W}_{hh}$ initialization.
  - *Vanishing gradients:* nothing crashes; the model simply never uses long-range context. You notice it only by
    testing for it (E2.2's copy task) or by seeing that longer training windows do not help, as above.
  - *Forgetting to detach a carried state:* the graph grows with every chunk; memory and step time climb until the
    run dies, or PyTorch raises "Trying to backward through the graph a second time".
  - *Carrying state across unrelated documents or users:* the model conditions on someone else's text; reset the state
    at document boundaries.
  - *Comparing losses in different units:* nats against bits (divide by $\ln 2$), per character against per token
    (P6 converts everything to nats per character).
- **Defaults that work:** clip the global gradient norm at 1 (0.25–5 are common), Adam at $10^{-3}$–$3 \times 10^{-3}$,
  windows of 64–256 steps, state reset per window unless you need streaming, an LSTM or GRU instead of `nn.RNN`, and an
  orthogonal initialization of $\mathbf{W}_{hh}$ (`nn.init.orthogonal_`) if you do use a vanilla RNN.

## Exercises

Save your work to `my-work/E/e2_1_rnn_bptt.md` (and `.py`) and ask for a review.

1. **By hand:** a scalar RNN $h_t = \tanh(w_x x_t + w_h h_{t-1})$ with $w_x = 0.5$, $w_h = -1$, inputs $(2, 0, 1)$, $h_0 = 0$,
   and the loss $\mathcal{L} = \frac{1}{2}(h_3 - 0.5)^2$. (a) Run the forward pass and compute $\mathcal{L}$ (4 decimals).
   (b) Run BPTT: $\delta_3, \delta_2, \delta_1$, then $\partial\mathcal{L}/\partial w_h$ and $\partial\mathcal{L}/\partial w_x$. (c) Compute
   $\partial h_3/\partial h_0$. (d) Ignoring the tanh (pretend $1 - h^2 = 1$), what is $\lvert\partial h_{50}/\partial h_0\rvert$ for
   $w_h = 0.9$, $1$ and $1.1$? (e) A gradient vector is $(3, -4, 12)$. Clip it to norm 2 and give the result.
2. **Code:** (a) In NumPy, build $\mathbf{W}_{hh} = \gamma\mathbf{Q}$ with $\mathbf{Q}$ a random `(64, 64)` orthogonal matrix
   (the `Q` of `np.linalg.qr` of a Gaussian matrix) and $\gamma \in \{0.9, 1.0, 1.1\}$. For $T = 1$ to 100, compute the
   largest singular value of the Jacobian product $\partial\mathbf{h}_T/\partial\mathbf{h}_0$ for zero inputs and $\mathbf{h}_0$
   with entries of size 0.01, and again for inputs $\mathbf{W}_{xh}\mathbf{x}_t$ with standard deviation 1. Plot both against
   $T$ with $\gamma^T$ for reference, and explain the difference. (b) Retrain the lab's character model with windows of
   8, 32 and 128 characters at equal training characters. Report validation loss and training time, and explain the
   result in terms of (a).
3. **Think:** A team wants an RNN that reads per-minute server metrics (CPU, memory, error rate) and predicts a failure
   in the next hour. They propose carrying the state forever and training with truncated BPTT at $k = 60$. What patterns
   can the model learn, and which can it not? What breaks when it is deployed (think about restarts, missing minutes,
   a new server), and what would you monitor? Would you start with this, with a gradient-boosted model on lag and
   window features (B6.4), or with a transformer, and why?

## Takeaways

1. An RNN applies one cell at every step: $\mathbf{h}_t = \tanh(\mathbf{W}_{xh}\mathbf{x}_t + \mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{b})$,
   with $\mathbf{W}_{xh}$ `(H, d_in)` and $\mathbf{W}_{hh}$ `(H, H)` shared over time.
2. BPTT is backprop on the unrolled network: $\boldsymbol{\delta}_t = (\mathbf{W}_{hy}^\top\partial_{\mathbf{z}_t}\mathcal{L} +
   \mathbf{W}_{hh}^\top\boldsymbol{\delta}_{t+1})\odot(1 - \mathbf{h}_t^2)$, weight gradients summed over time, every
   $\mathbf{h}_t$ kept in memory. Ours matched autograd to $10^{-17}$.
3. $\partial\mathbf{h}_T/\partial\mathbf{h}_0$ is a product of $T$ Jacobians $\operatorname{diag}(1 - \mathbf{h}_t^2)\mathbf{W}_{hh}$, so
   gradients vanish or explode exponentially in $T$ ($10^{-29}$ at $T = 100$ with the default initialization;
   $10^{13}$ with gain 3).
4. Clipping caps the gradient's length and keeps its direction; it fixes explosion, not vanishing. Truncated BPTT
   caps memory and gives more updates, at the price of no gradient beyond $k$ steps.
5. A 37k-parameter character RNN beats the bigram baseline (1.755 against 2.482 nats/char on tiny Shakespeare);
   temperature trades correctness for variety when sampling.

**What builds on this:** [E2.2](e2_2_lstm_gru.md) (gated cells that keep gradients alive); [E2.3](e2_3_seq2seq.md)
(encoder–decoder RNNs); [F1.4](../F/f1_4_small_gpt.md) (the same character-level training, sampling and clipping for a
GPT); [F2.4](../F/f2_4_decoding.md) (temperature and other decoding rules); P6 (the bigram baseline it must beat).

**References:** J. L. Elman, "Finding Structure in Time", *Cognitive Science*, 1990 (VERIFY). P. J. Werbos,
"Backpropagation Through Time: What It Does and How to Do It", *Proceedings of the IEEE*, 1990 (VERIFY). Y. Bengio,
P. Simard, P. Frasconi, "Learning Long-Term Dependencies with Gradient Descent is Difficult", *IEEE Transactions on
Neural Networks*, 1994 (VERIFY). R. Pascanu, T. Mikolov, Y. Bengio, "On the difficulty of training recurrent neural
networks", ICML 2013, arXiv:1211.5063 (gradient clipping; VERIFY). A. Karpathy, "The Unreasonable Effectiveness of
Recurrent Neural Networks" (blog post, 2015) and the char-rnn repository that hosts the tiny Shakespeare file (VERIFY
link: https://github.com/karpathy/char-rnn).
