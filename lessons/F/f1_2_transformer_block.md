# F1.2 The transformer block: residuals, LayerNorm, MLP, positional encodings (sinusoidal, RoPE)

**Core** · Part F, week F1 (course week 21) · ~2.5 h · Lab:
[`labs/F/f1_2_transformer_block.py`](../../labs/F/f1_2_transformer_block.py)

## Why it matters

Attention (F1.1) lets tokens exchange information, but a model made only of attention layers has no idea of word
order, cannot transform what it gathers, and stops training once it is a few layers deep. The **transformer block**
fixes all three: positional information so order matters, an MLP that processes each token, and residual connections
with LayerNorm so 12, 48 or 96 blocks can be stacked and still train. You will be asked to draw this block, say what
each part is for, and estimate a model's size from its width and depth ("a 7B model with $d = 4096$ has how many
layers?"). And you will meet both pre-LN and post-LN in the wild; one of them needs a learning-rate warmup to train at
all, and this lab shows which.

## Prerequisite check

- Can you write causal multi-head self-attention with its shapes? If not, revisit [F1.1](f1_1_self_attention.md).
- Can you compute LayerNorm by hand for one vector, and say how it differs from BatchNorm? If not, revisit
  [C3.4](../C/c3_4_normalization.md).
- Do you know why a residual connection $\mathbf{x} + f(\mathbf{x})$ helps gradients in a deep network? If not, revisit
  [D1.3](../D/d1_3_lenet_to_resnet.md) and [C3.3](../C/c3_3_initialization.md).
- Can you say what a learning-rate warmup is? If not, revisit [C3.2](../C/c3_2_lr_schedules.md).
- Do you remember $\cos(a - b) = \cos a\cos b + \sin a\sin b$? If not, it is stated below; nothing else from
  trigonometry is needed.

## Intuition

**The residual stream.** Picture each token's vector as a running document that every block may read and append to.
A block reads it (after normalizing), computes something, and *adds* the result back: $\mathbf{x} \leftarrow \mathbf{x} +
f(\mathbf{x})$. Nothing is overwritten. That running sum is called the **residual stream**. It has the same width
$d_{\text{model}}$ all the way up, which is why every block keeps the shape `(B, T, d)`.

**Two sub-layers, two jobs.** Each block has:

1. **Attention: communication.** Tokens read from other tokens (F1.1). This is the only place where positions mix.
2. **MLP: computation.** Each token's vector goes, on its own, through a small two-layer network: widen to $4d$, apply a
   non-linearity, project back to $d$. The same weights are used at every position (it is "position-wise"), like a
   function mapped over the tokens. Roughly two thirds of a block's parameters are here.

**LayerNorm before each sub-layer.** The residual stream's scale drifts as blocks add to it. LayerNorm (C3.4) rescales
each token's vector to mean 0 and variance 1 (then applies learned scale $\boldsymbol{\gamma}$ and shift
$\boldsymbol{\beta}$) before a sub-layer reads it, so every sub-layer sees inputs of a predictable size whatever depth
it is at.

**Pre-LN versus post-LN.** The original 2017 transformer normalized *after* adding: $\operatorname{LN}(\mathbf{x} +
f(\mathbf{x}))$, called **post-LN**. GPT-2 and almost every model since normalize *the input of each sub-layer* and leave
the residual path untouched: $\mathbf{x} + f(\operatorname{LN}(\mathbf{x}))$, called **pre-LN**. The difference looks
cosmetic but is not. In pre-LN, the path from the last block back to the first is a chain of plain additions, so the
gradient of the loss with respect to an early block's output contains the gradient at the top *unchanged*, plus
whatever flows through the sub-layers. In post-LN, every block puts a LayerNorm *on* that path, and the gradient must
pass through all of them. In practice post-LN trains only with a learning-rate warmup and a careful learning rate; the
lab shows a 12-block post-LN model stuck at the unigram loss without warmup, and training fine with it.

> **Bridge:** the residual stream is an append-only event log. Each block reads the current state, computes a delta,
> and appends it; the state at the top is the sum of the deltas. LayerNorm is the read-side normalization, so a
> consumer is not confused by how long the log has grown. **Where it breaks:** a log keeps its events separate and in
> order; the residual stream *adds* the deltas into one vector of $d$ numbers, so later blocks see only their sum, and
> blocks learn to write into different directions of that vector so they interfere as little as possible.

**Positions.** F1.1 showed that attention is blind to order. Three ways to add it:

- **Learned position embeddings** (GPT-2): a second embedding table, one vector per position $0, \dots, T_{\max}-1$,
  added to the token embedding. Simple, but positions beyond $T_{\max}$ have no vector at all.
- **Sinusoidal encodings** (the 2017 paper): a fixed vector per position made of sine and cosine waves of different
  frequencies, added to the token embedding. Like the hands of a clock, the fast waves change from one position to the
  next and the slow waves tell far-apart positions apart; together they give every position a unique pattern.
- **RoPE**, rotary position embeddings (Su et al., 2021; most open models since about 2023): nothing is added to the
  embeddings. Instead, inside every attention layer, each query and key is *rotated* by an angle proportional to its
  position. When two rotated vectors are compared with a dot product, only the *difference* of their angles matters,
  so the score depends on how far apart the two tokens are, not on where they are.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{x}$ | one token's vector in the residual stream | `(d,)`; the whole batch `(B, T, d)` |
| $\mu, \sigma^2$ | mean and variance of $\mathbf{x}$'s $d$ entries | scalars, one pair per token |
| $\boldsymbol{\gamma}, \boldsymbol{\beta}$ | LayerNorm's learned scale and shift | `(d,)` each |
| $\epsilon$ | small constant to avoid dividing by 0 ($10^{-5}$) | scalar |
| $\mathbf{W}_1, \mathbf{b}_1$ | MLP first layer | `(d, 4d)`, `(4d,)` |
| $\mathbf{W}_2, \mathbf{b}_2$ | MLP second layer | `(4d, d)`, `(d,)` |
| $\Phi(z)$ | standard normal CDF: probability a $\mathcal{N}(0, 1)$ draw is $\le z$ | scalar function |
| $L$ | number of blocks (`n_layer`) | integer |
| $\text{pos}$, $m$, $n$ | positions | integers from 0 |
| $\omega_i$, $\theta_i$ | frequency of dimension pair $i$, $10000^{-2i/d}$ | scalar, $i = 0, \dots, d/2 - 1$ |
| $\mathbf{R}(\phi)$ | rotation of a 2-D vector by angle $\phi$ | `(2, 2)` |

**LayerNorm**, per token, over its $d$ features:

$$\mu = \frac{1}{d}\sum_{j=1}^{d}x_j, \qquad \sigma^2 = \frac{1}{d}\sum_{j=1}^{d}(x_j - \mu)^2, \qquad
\operatorname{LN}(\mathbf{x})_j = \gamma_j\,\frac{x_j - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_j.$$

The variance divides by $d$, not $d - 1$: it describes this vector, it does not estimate anything. Each token is
normalized on its own, so LayerNorm does not depend on the batch and behaves the same in training and inference
(unlike BatchNorm, C3.4).

**The MLP** with GELU (Gaussian error linear unit):

$$\operatorname{MLP}(\mathbf{x}) = \operatorname{GELU}(\mathbf{x}\mathbf{W}_1 + \mathbf{b}_1)\,\mathbf{W}_2 + \mathbf{b}_2, \qquad
\operatorname{GELU}(z) = z\,\Phi(z).$$

GELU is a smooth ReLU: for large positive $z$, $\Phi(z) \approx 1$ and GELU $\approx z$; for large negative $z$,
$\Phi(z) \approx 0$ and GELU $\approx 0$; near 0 it bends smoothly and dips slightly below 0. Shapes: `(B, T, d) @ (d, 4d)`
→ `(B, T, 4d)` → GELU → `@ (4d, d)` → `(B, T, d)`.

**The block.** Write $\operatorname{MHA}$ for F1.1's causal multi-head attention.

$$\text{pre-LN:}\quad \mathbf{h} = \mathbf{x} + \operatorname{MHA}(\operatorname{LN}_1(\mathbf{x})), \qquad
\mathbf{y} = \mathbf{h} + \operatorname{MLP}(\operatorname{LN}_2(\mathbf{h})).$$

$$\text{post-LN:}\quad \mathbf{h} = \operatorname{LN}_1(\mathbf{x} + \operatorname{MHA}(\mathbf{x})), \qquad
\mathbf{y} = \operatorname{LN}_2(\mathbf{h} + \operatorname{MLP}(\mathbf{h})).$$

A pre-LN stack ends with one extra **final LayerNorm** before the output layer, because nothing has normalized the
stream since the last addition.

**Why pre-LN keeps the gradient.** Stack $L$ pre-LN blocks, each written $\mathbf{x}_{l+1} = \mathbf{x}_l +
g_l(\mathbf{x}_l)$, where $g_l$ is everything on the side branch. Unroll it:
$\mathbf{x}_L = \mathbf{x}_l + \sum_{k=l}^{L-1}g_k(\mathbf{x}_k)$. The derivative of $\mathbf{x}_L$ with respect to
$\mathbf{x}_l$ is the identity plus the derivatives of the branches (chain rule, C1.2). So the gradient reaching block
$l$ always includes the top gradient, passed down unchanged by the identity; the branches add to it. In post-LN each
step is $\mathbf{x}_{l+1} = \operatorname{LN}(\mathbf{x}_l + g_l(\mathbf{x}_l))$, and the derivative of a LayerNorm is
not the identity: it divides by the standard deviation of its input and removes the component along the mean. $L$ of
them in a row rescale the gradient in ways that depend on the activations. Xiong et al. (2020) analysed this and found
that at initialization post-LN gradients are large near the output, which is why it needs a small learning rate at the
start, i.e. warmup. That is the argument; the lab measures it.

**Sinusoidal encodings.** For position $\text{pos}$ and dimension pair $i$:

$$\operatorname{PE}(\text{pos}, 2i) = \sin(\text{pos}\cdot\omega_i), \qquad \operatorname{PE}(\text{pos}, 2i+1) = \cos(\text{pos}\cdot\omega_i), \qquad
\omega_i = 10000^{-2i/d}.$$

Pair $i = 0$ has frequency 1 (one radian per position, a full cycle every $2\pi \approx 6.3$ positions); the last pair
has frequency about $1/10000$ (a cycle every 63,000 positions). The vector `(T, d)` is added to the token embeddings.
A useful fact: the dot product of two encodings depends only on their offset $k$. For one pair,
$\sin(a)\sin(b) + \cos(a)\cos(b) = \cos(a - b)$, so

$$\operatorname{PE}(\text{pos})\cdot\operatorname{PE}(\text{pos} + k) = \sum_{i=0}^{d/2-1}\cos(k\,\omega_i),$$

which has no $\text{pos}$ in it. But once the encodings are added to token embeddings and projected by $\mathbf{W}_q$ and
$\mathbf{W}_k$, the score mixes token and position terms, and is no longer purely relative (the lab measures this).

**RoPE.** A rotation of a 2-D vector $(a, b)$ by angle $\phi$ is

$$\mathbf{R}(\phi)\begin{pmatrix}a\\ b\end{pmatrix} = \begin{pmatrix}\cos\phi & -\sin\phi\\ \sin\phi & \cos\phi\end{pmatrix}\begin{pmatrix}a\\ b\end{pmatrix}
= \begin{pmatrix}a\cos\phi - b\sin\phi\\ a\sin\phi + b\cos\phi\end{pmatrix}.$$

Rotations have two properties. First, $\mathbf{R}(\phi)^\top = \mathbf{R}(-\phi)$: transposing swaps the two
$\sin\phi$ entries, which is the same as flipping the sign of the angle, since $\cos(-\phi) = \cos\phi$ and
$\sin(-\phi) = -\sin\phi$. Second, $\mathbf{R}(\alpha)\mathbf{R}(\beta) = \mathbf{R}(\alpha + \beta)$: turning by $\beta$ and
then by $\alpha$ is turning by $\alpha + \beta$ (multiply the matrices out and the angle-addition formulas
$\cos(\alpha + \beta) = \cos\alpha\cos\beta - \sin\alpha\sin\beta$ and $\sin(\alpha + \beta) = \sin\alpha\cos\beta +
\cos\alpha\sin\beta$ appear entry by entry). Rotations also keep lengths. RoPE splits each query and key (width $d_k$) into $d_k/2$ pairs and rotates pair $i$ of the vector at position
$m$ by $m\theta_i$, with $\theta_i = 10000^{-2i/d_k}$. For one pair, the score between a query at position $m$ and a key
at position $n$ is

$$(\mathbf{R}(m\theta)\mathbf{q})^\top(\mathbf{R}(n\theta)\mathbf{k}) = \mathbf{q}^\top\mathbf{R}(m\theta)^\top\mathbf{R}(n\theta)\mathbf{k}
= \mathbf{q}^\top\mathbf{R}(-m\theta)\mathbf{R}(n\theta)\mathbf{k} = \mathbf{q}^\top\mathbf{R}\big((n - m)\theta\big)\mathbf{k}.$$

Only $n - m$ appears: the score depends on the content of $\mathbf{q}$ and $\mathbf{k}$ and on their *relative* offset.
The full score is a sum of such terms, one per pair, so the same holds for it. RoPE is applied to queries and keys
only (not values), in every layer, after the projections and before the dot product.

**Parameter count of one block** (biases included, as in GPT-2):

| Part | Weights | Biases | Total |
|---|---|---|---|
| attention: $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$ | $4d^2$ | $4d$ | $4d^2 + 4d$ |
| MLP: $\mathbf{W}_1$ `(d, 4d)`, $\mathbf{W}_2$ `(4d, d)` | $8d^2$ | $4d + d$ | $8d^2 + 5d$ |
| two LayerNorms ($\boldsymbol{\gamma}, \boldsymbol{\beta}$ each) | | | $4d$ |
| **block** | | | $12d^2 + 13d$ |

For a GPT add the token embedding $V d$, learned positions $T_{\max}d$, the final LayerNorm $2d$, and the output layer
$V d$ unless it is **tied** to the token embedding (the same matrix used twice, F1.4). For large $d$ the $12d^2$ term
dominates, so the rule of thumb is **$12 L d^2$ for the blocks plus $V d$ for the embedding**.

## Worked example by hand

**LayerNorm** of $\mathbf{x} = (1, 2, 3, 6)$ with $\boldsymbol{\gamma} = \mathbf{1}$, $\boldsymbol{\beta} = \mathbf{0}$:
$\mu = 12/4 = 3$; deviations $(-2, -1, 0, 3)$, squares $(4, 1, 0, 9)$, $\sigma^2 = 14/4 = 3.5$, $\sigma = 1.8708$; output
$(-2, -1, 0, 3)/1.8708 = (-1.0690, -0.5345, 0, 1.6036)$, which has mean 0 and variance 1.

**GELU** at $z = 1$: $\Phi(1) = 0.8413$ (84% of a standard normal lies below 1), so GELU$(1) = 0.8413$. At $z = -0.5$:
$\Phi(-0.5) = 0.3085$, GELU $= -0.1543$, slightly negative, where ReLU gives exactly 0.

**Sinusoidal**, $d = 4$: the frequencies are $\omega_0 = 10000^0 = 1$ and $\omega_1 = 10000^{-2/4} = 1/100$. Position 1:
$(\sin 1, \cos 1, \sin 0.01, \cos 0.01) = (0.8415, 0.5403, 0.0100, 1.0000)$. Position 2: $(0.9093, -0.4161, 0.0200,
0.9998)$. The first pair has already swung far; the second has barely moved.

**RoPE**, $d = 2$, with a large angle $\theta = 90°$ per position so the arithmetic stays in integers (real RoPE uses
$\theta_0 = 1$ radian for the first pair). Rotating by $90°$ maps $(a, b)$ to $(-b, a)$. Take $\mathbf{q} = (1, 2)$,
$\mathbf{k} = (3, 1)$; unrotated $\mathbf{q}\cdot\mathbf{k} = 3 + 2 = 5$.

- $\mathbf{q}$ at position 1: $(-2, 1)$; $\mathbf{k}$ at 0: $(3, 1)$; score $-6 + 1 = -5$.
- $\mathbf{q}$ at 2 (rotated $180°$): $(-1, -2)$; $\mathbf{k}$ at 1: $(-1, 3)$; score $1 - 6 = -5$.
- $\mathbf{q}$ at 3 ($270°$): $(2, -1)$; $\mathbf{k}$ at 3: $(1, -3)$; score $2 + 3 = 5$, the same as positions 0 and 0.

Offset 1 gives $-5$ wherever the pair sits; offset 0 gives 5.

**Parameters** for the F1.4 CPU model, $L = 4$, $d = 128$, $V = 2000$, $T_{\max} = 128$: per block
$12 \cdot 16384 + 13 \cdot 128 = 196{,}608 + 1{,}664 = 198{,}272$; four blocks $793{,}088$; token embedding
$2000 \cdot 128 = 256{,}000$ (tied, so counted once); positions $16{,}384$; final LayerNorm 256; total **1,065,728**.

```text
== worked example by hand ==
LayerNorm of [1.0, 2.0, 3.0, 6.0]: mean 3.0000, variance 3.5000, std 1.8708
  normalized = [-1.069, -0.5345, 0.0, 1.6036] (mean -0.0000, variance 1.0000)
GELU(-2.0) = -2.0 * Phi(-2.0) = -0.0455   ReLU = +0.0
GELU(-0.5) = -0.5 * Phi(-0.5) = -0.1543   ReLU = +0.0
GELU(+0.0) = +0.0 * Phi(+0.0) = +0.0000   ReLU = +0.0
GELU(+1.0) = +1.0 * Phi(+1.0) = +0.8413   ReLU = +1.0
GELU(+3.0) = +3.0 * Phi(+3.0) = +2.9960   ReLU = +3.0
PE(pos=0) = [0.0, 1.0, 0.0, 1.0]
PE(pos=1) = [0.8415, 0.5403, 0.01, 1.0]
PE(pos=2) = [0.9093, -0.4161, 0.02, 0.9998]
RoPE, d = 2, theta = 90 deg: q = [1.0, 2.0], k = [3.0, 1.0], unrotated q.k = 5
  q at 1: [-2.0, 1.0], k at 0: [3.0, 1.0], score -5.0000  (offset i - j = 1)
  q at 2: [-1.0, -2.0], k at 1: [-1.0, 3.0], score -5.0000  (offset i - j = 1)
  q at 5: [-2.0, 1.0], k at 4: [3.0, 1.0], score -5.0000  (offset i - j = 1)
  q at 0: [1.0, 2.0], k at 0: [3.0, 1.0], score +5.0000  (offset i - j = 0)
  q at 3: [2.0, -1.0], k at 3: [1.0, -3.0], score +5.0000  (offset i - j = 0)
  q at 0: [1.0, 2.0], k at 1: [-1.0, 3.0], score +5.0000  (offset i - j = -1)
parameters, d = 128, V = 2000, 4 blocks, block size 128: per block 12 d^2 + 13 d = 198,272; blocks 793,088; token embedding V d = 256,000; positions 16,384; final LN 256; total 1,065,728
```

(The last RoPE line: offset $-1$ also gives 5 here, the same as offset 0. That is a coincidence of these two vectors
and this large angle. The property RoPE guarantees is that equal offsets give equal scores, not that different offsets
give different ones.)

## Key plot

![Left: heatmap of sinusoidal encodings for 128 positions and 64 dimensions; the left columns alternate quickly between red and blue down the positions, the right columns are almost constant. Middle: gradient norm of each block's parameters at initialization for 12-block stacks; pre-LN stays flat around 0.26 to 0.29, post-LN rises from 0.41 at block 1 to 0.61 at block 12. Right: training loss over 300 steps at learning rate 0.003; pre-LN without warmup falls to about 2.25, post-LN with warmup follows a little behind to about 2.3, post-LN without warmup stays flat near 3.3](img/f1_2_pe_and_layernorm.png)

Left: every row (position) is a distinct pattern of slow and fast waves. Middle and right: at the same learning rate,
the post-LN stack without warmup never leaves about 3.3 nats per character, which is roughly the loss of predicting
character frequencies alone (a unigram model); with warmup, or with pre-LN, it learns.

## From scratch in NumPy

LayerNorm, GELU and the block, in the lab's NumPy (shapes in the comments):

```python
def layer_norm(X, gamma, beta, eps=1e-5):                 # X (..., d)
    mu = X.mean(axis=-1, keepdims=True)                    # (..., 1): one mean per token
    var = ((X - mu) ** 2).mean(axis=-1, keepdims=True)     # population variance
    return gamma * (X - mu) / np.sqrt(var + eps) + beta

def gelu(X):
    return X * 0.5 * (1.0 + erf(X / math.sqrt(2.0)))       # x Phi(x), Phi from the error function

def block_np(X, p, n_heads, pre_ln=True):                  # X (B, T, d) -> (B, T, d)
    if pre_ln:
        X = X + mha_np(layer_norm(X, p["g1"], p["be1"]), p, n_heads)
        return X + mlp_np(layer_norm(X, p["g2"], p["be2"]), p)
    X = layer_norm(X + mha_np(X, p, n_heads), p["g1"], p["be1"])
    return layer_norm(X + mlp_np(X, p), p["g2"], p["be2"])
```

`erf` (from `scipy.special`) is the error function; $\Phi(z) = \frac{1}{2}(1 + \operatorname{erf}(z/\sqrt{2}))$ is just how
the normal CDF is written in terms of it. The lab copies a PyTorch block's weights out (transposing `nn.Linear`'s
`(d_out, d_in)` layout into the course's `(d_in, d_out)`) and checks that the NumPy block gives the same output, for
both variants and with random $\boldsymbol{\gamma}$ and $\boldsymbol{\beta}$ so the check covers them too:

```text
== from scratch: LayerNorm, GELU, and a pre-LN block in NumPy vs PyTorch ==
layer_norm matches nn.LayerNorm: OK
gelu matches F.gelu (exact, erf form): OK
pre-LN block: NumPy matches PyTorch: OK; X (2, 6, 16) -> (2, 6, 16)
post-LN block: NumPy matches PyTorch: OK; X (2, 6, 16) -> (2, 6, 16)
```

(`F.gelu` defaults to the exact erf form; GPT-2 used a tanh approximation, `approximate="tanh"`, which differs by
about $10^{-3}$ at most. Match the one a checkpoint was trained with.)

**Positional encodings.** Sinusoidal is a direct transcription of the formula. RoPE rotates the even/odd pairs:

```python
def rope(X, base=10000.0):                                # X (..., T, d) -> same shape
    T, d = X.shape[-2:]
    theta = base ** (-np.arange(0, d, 2) / d)              # (d/2,)
    ang = np.arange(T)[:, None] * theta                    # (T, d/2): angle for position m, pair i
    cos, sin = np.cos(ang), np.sin(ang)
    x_even, x_odd = X[..., 0::2], X[..., 1::2]
    out = np.empty_like(X)
    out[..., 0::2] = x_even * cos - x_odd * sin            # the 2-D rotation of each pair
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out
```

The lab checks it against a second implementation that treats each pair as a complex number $a + ib$ and multiplies by
$e^{im\theta}$ (a multiplication by $e^{i\phi}$ *is* a rotation by $\phi$), then runs the relative-position test: put
the *same* query vector at all 32 positions and the same key vector at all 32 positions, rotate, and compute the
`(32, 32)` score matrix. If scores depend only on $i - j$, every diagonal is constant.

```text
== positional encodings: sinusoidal and RoPE ==
sinusoidal PE (128, 64); every entry in [-1, 1]: True; |PE[pos]|^2 = d/2 = [32.0, 32.0, 32.0]
PE[pos] . PE[pos + 5] for pos = 0, 20, 90: [23.504, 23.504, 23.504] (depends only on the offset 5)
rope (pairwise rotation) matches the complex-number form: OK
RoPE: score(q at i, k at j) for i, j in 0..31: largest spread along any diagonal i - j = const: 7.1e-15
  offset 0: -11.7243 -11.7243 -11.7243; offset 3: -10.0879 -10.0879 -10.0879; unrotated q.k = -11.7243
additive sinusoidal PE, same test: largest spread along a diagonal 9.1488 (not purely relative)
RoPE keeps vector lengths: max | |rope(q)| - |q| | = 0.0e+00
```

RoPE's diagonals are constant to $10^{-15}$, and offset 0 gives exactly the unrotated score. Adding sinusoidal
encodings to the vectors and then taking dot products is not relative: the spread along a diagonal is 9.1, because the
score picks up cross terms between token and position.

With positions added, the permutation test from F1.1 fails, as it should:

```text
== positions break the permutation symmetry ==
no positions: max |f(x[perm]) - f(x)[perm]| = 1.1e-16; with sinusoidal PE added: 0.1406
```

## With PyTorch: pre-LN versus post-LN, and counting parameters

Two 12-block character models ($d = 64$, learned positions, 4 heads, PyTorch's default initialization), identical
except for where the LayerNorms sit. First the gradient norm of each block's parameters on one batch at
initialization; then 300 steps of AdamW at learning rate $3\times10^{-3}$, without warmup, and for post-LN also with a
100-step linear warmup.

```text
== pre-LN vs post-LN: 12 blocks, d = 64 ==
pre-LN  gradient norm per block at init, block 1 -> 12: [0.266, 0.277, 0.266, 0.253, 0.258, 0.264, 0.266, 0.263, 0.266, 0.29, 0.282, 0.291]
        last / first = 1.09
post-LN gradient norm per block at init, block 1 -> 12: [0.406, 0.45, 0.45, 0.446, 0.463, 0.472, 0.513, 0.519, 0.515, 0.573, 0.584, 0.611]
        last / first = 1.50
unigram entropy of the train characters: 3.3091 nats/char (the loss of a model that ignores context)
pre-LN, no warmup  : mean train loss over steps 1-50 2.8956, last 50 steps 2.2826
post-LN, no warmup : mean train loss over steps 1-50 3.3734, last 50 steps 3.2948
post-LN, warmup    : mean train loss over steps 1-50 3.4454, last 50 steps 2.3251
```

What to read from it:

- **At initialization** the pre-LN gradient is the same size at every depth (ratio 1.09). The post-LN gradient is larger
  and grows towards the output (ratio 1.50). At 12 blocks and $d = 64$ the effect is modest; Xiong et al. (2020) show
  it is the large gradients near the output, at the start of training, that make post-LN unstable without warmup.
- **In training**, without warmup post-LN gets stuck at 3.29 nats per character, the unigram entropy (3.31): it
  predicts how frequent each character is and nothing else. The first large updates knocked it into a state it does
  not recover from in 300 steps. With 100 warmup steps it trains (2.33).
  Pre-LN trains without warmup and slightly faster (2.28).
- **Be honest about the evidence**: at learning rate $10^{-3}$ (set `LR_DEEP = 1e-3`) there is no difference at all:
  all three reach about 2.4 in 300 steps. The instability appears when the learning rate is high relative to what the
  architecture tolerates. One seed, one size: this is a demonstration of the mechanism, not a benchmark. In practice
  people use pre-LN *and* warmup, because warmup also helps Adam's early, noisy second-moment estimates (C3.2).

**`count_params`** against PyTorch's own count, for four configurations including GPT-2 small's (12 layers,
$d = 768$, $V = 50{,}257$, 1,024 positions):

```text
== count_params: formula vs sum(p.numel()) ==
n_layer  4, d 128, V  2,000, block  128, tied True : formula   1,065,728 = PyTorch   1,065,728; blocks 74% of it
n_layer  4, d 128, V  2,000, block  128, tied False: formula   1,321,728 = PyTorch   1,321,728; blocks 60% of it
n_layer  6, d 384, V  2,000, block  256, tied True : formula  11,513,856 = PyTorch  11,513,856; blocks 92% of it
n_layer 12, d 768, V 50,257, block 1024, tied True : formula 124,439,808 = PyTorch 124,439,808; blocks 68% of it
```

124,439,808 is the "124M" in GPT-2 small's name. In small models the embedding is a large share (26% of the 1M model);
in large models the blocks dominate, which is why $12Ld^2$ is a good estimate for them.

## In practice

- **When to use it:** pre-LN blocks for anything you train yourself; a final LayerNorm after the last block. RoPE for
  new decoder models (it is the default in most open LLM families, VERIFY (as of 2026-12)); learned positions are fine
  for small models with a fixed context, and are what GPT-2 checkpoints use.
- **Failure modes:**
  - *Post-LN (or a deep pre-LN model) at a high learning rate without warmup:* the loss sits at the unigram level or
    spikes to `nan` early. Notice it in the first 100 steps of the loss curve; add warmup, lower the learning rate.
  - *No final LayerNorm in a pre-LN stack:* trains, but the output layer sees a residual stream whose scale grows with
    depth; worse loss for no reason.
  - *Positions beyond the trained length:* learned positions have no vector for them (an index error, or garbage if
    you wrap around); RoPE and sinusoidal produce values but the model has never seen those angles, and quality
    degrades. Context-extension methods (F2.5) exist for RoPE; do not assume it extrapolates.
  - *RoPE applied to values, or after the dot product, or with even/odd pairs in one place and first-half/second-half
    pairs in another:* two RoPE conventions exist (interleaved pairs, as here, and "rotate half", used by many Hugging
    Face models). Mixing them when loading weights gives a model that runs but is wrong. Check against the
    reference implementation's outputs, not just shapes.
  - *GELU variant mismatch* (exact versus tanh) when loading a checkpoint: small, systematic differences.
- **Defaults that work:** MLP width $4d$ with GELU (newer models often use a gated variant, SwiGLU, with about
  $\frac{8}{3}d$ width so the parameter count stays the same; VERIFY (as of 2026-12)); LayerNorm $\epsilon = 10^{-5}$;
  RoPE base 10,000 for short contexts (long-context models raise it); dropout 0 to 0.1, and 0 for short runs.
  Some recent models replace LayerNorm with RMSNorm (no mean subtraction, no $\boldsymbol{\beta}$), which is cheaper and
  works about as well.

## Exercises

Save your work to `my-work/F/f1_2_transformer_block.md` (and `.py`) and ask for a review.

1. **By hand:** (a) LayerNorm of $\mathbf{x} = (2, 4, 4, 6)$ with $\boldsymbol{\gamma} = (1, 1, 2, 2)$ and $\boldsymbol{\beta} =
   (0, 0, 0, 1)$ (take $\epsilon = 0$). (b) The sinusoidal encoding of position 3 with $d = 4$, and its dot product with
   the encoding of position 1; check it equals $\cos(2) + \cos(0.02)$ and say why. (c) RoPE with $d = 2$ and
   $\theta = 60°$: rotate $\mathbf{q} = (2, 0)$ to position 2 and $\mathbf{k} = (1, 1)$ to position 1, compute the score, then
   repeat for positions 5 and 4. (d) A model has $L = 32$ blocks, $d = 4096$, $V = 32{,}000$, an untied output layer and
   RoPE (no position table). Estimate its parameter count with the rule of thumb, then with the exact formula. Which
   familiar model size is it close to?
2. **Code:** (a) Write **RMSNorm** from scratch in NumPy, $\operatorname{RMSNorm}(\mathbf{x})_j = \gamma_j x_j /
   \sqrt{\frac{1}{d}\sum_k x_k^2 + \epsilon}$, check it against `torch.nn.RMSNorm` (VERIFY (as of 2026-12) that your
   PyTorch version has it), and say in a sentence what it drops compared with LayerNorm. (b) Show RoPE's practical
   benefit inside attention: build causal single-head attention with RoPE on $\mathbf{q}$ and $\mathbf{k}$, feed the same
   10 token vectors with positions starting at 0 and then starting at 100, and show the outputs are identical. Do the
   same with sinusoidal encodings added to the inputs and show they are not. Explain why this matters for a model
   that reads a document in chunks.
3. **Think:** You inherit a 24-layer post-LN transformer that trains fine with warmup 4,000 steps, and a colleague
   wants to shorten training by removing the warmup. What do you predict, what would you try instead (name two
   options), and what would you watch in the first few hundred steps to know quickly whether it is working?

## Takeaways

1. A block is $\mathbf{h} = \mathbf{x} + \operatorname{MHA}(\operatorname{LN}(\mathbf{x}))$, $\mathbf{y} = \mathbf{h} +
   \operatorname{MLP}(\operatorname{LN}(\mathbf{h}))$: attention communicates between tokens, the MLP ($d \to 4d \to d$,
   GELU) computes per token, and the residual stream keeps the shape `(B, T, d)` all the way up.
2. Pre-LN leaves the residual path an identity, so gradients reach early blocks undiminished; post-LN puts a LayerNorm
   on it. At lr $3\times10^{-3}$, 12 post-LN blocks stuck at 3.29 nats/char without warmup and reached 2.33 with it;
   pre-LN reached 2.28 without.
3. Attention needs positions. Sinusoidal: fixed waves added to the input. Learned: a table added to the input. RoPE:
   rotate $\mathbf{q}$ and $\mathbf{k}$ pairs by position $\times\,\theta_i$, so scores depend only on the offset $n - m$
   (constant diagonals to $10^{-15}$).
4. Parameters: $12d^2 + 13d$ per block, plus $Vd$ (tied embedding) and $T_{\max}d$; $\approx 12Ld^2 + Vd$. GPT-2 small is
   124,439,808.
5. Check every from-scratch piece against the library on random inputs, including $\boldsymbol{\gamma}$ and
   $\boldsymbol{\beta}$; conventions (GELU variant, RoPE pairing, `nn.Linear` layout) cause silent mismatches.

**What builds on this:** [F1.4](f1_4_small_gpt.md) (these blocks stacked into a GPT); [F2.3](f2_3_scaling_laws.md)
(parameter counts in scaling laws and $C \approx 6ND$); [F2.5](f2_5_efficient_attention.md) (memory per block,
long-context RoPE); [G2.1](../G/g2_1_vision_transformers.md) (the same block over image patches).

**References:** A. Vaswani et al., "Attention Is All You Need", NeurIPS 2017, arXiv:1706.03762 (VERIFY link).
R. Xiong et al., "On Layer Normalization in the Transformer Architecture", ICML 2020, arXiv:2002.04745 (VERIFY link).
J. Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding", 2021, arXiv:2104.09864 (VERIFY link).
D. Hendrycks, K. Gimpel, "Gaussian Error Linear Units (GELUs)", 2016, arXiv:1606.08415 (VERIFY link).
A. Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2), OpenAI, 2019 (VERIFY).
