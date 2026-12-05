# F1.1 Scaled dot-product self-attention, multi-head attention and causal masking, from scratch

**Core** · Part F, week F1 (course week 21) · ~3 h (including ~1 h for the paper) · Lab:
[`labs/F/f1_1_self_attention.py`](../../labs/F/f1_1_self_attention.py)

## Why it matters

Every large language model, and every vision transformer, is a stack of one operation: **self-attention**, in which
each position of a sequence builds its new representation as a weighted mix of every position it is allowed to see.
Interviews for ML roles ask you to write it from scratch with every shape right, and checkpoint CP4 gives you 45
minutes to do exactly that. The two bugs that matter most in production are both in this lesson: a missing or
misplaced **causal mask**, which gives a model that looks brilliant in training (loss near zero) and writes garbage
at inference, and a wrong reshape between heads, which trains to something worse without ever raising an error.

## Prerequisite check

- Can you write E2.4's scaled dot-product score $\mathbf{q}^\top\mathbf{k}/\sqrt{d}$ and say why it is divided by $\sqrt{d}$?
  If not, revisit [E2.4](../E/e2_4_bahdanau_attention.md).
- Can you compute a softmax of three numbers by hand, and say what $e^{-\infty}$ is? If not, revisit
  [C1.4](../C/c1_4_stable_softmax_cross_entropy.md).
- Can you give the shape of `A @ B` for `A` of shape `(2, 4, 5, 3)` and `B` of shape `(2, 4, 3, 5)`? If not, revisit
  [A2.2](../A/a2_2_matrix_multiplication_inverse.md) and [A1.2](../A/a1_2_numpy_arrays.md).
- Can you explain teacher forcing: feeding the true previous token instead of the model's own output during training?
  If not, revisit [E2.3](../E/e2_3_seq2seq.md).
- Do you know what `nn.Module`, a training loop and `F.cross_entropy` on `(N, V)` logits do? If not, revisit
  [C2.1](../C/c2_1_tensors_autograd_modules.md) and [C2.2](../C/c2_2_dataset_dataloader_training_loop.md).

## Intuition

**From E2.4 to self-attention.** In E2.4 a *decoder* state looked back at the *encoder's* states: the query came from
one sequence, the keys and values from another. In self-attention all three come from **the same sequence**. Every
token looks at every other token of its own sentence and asks: which of you are relevant to me, and what should I take
from you?

Take "the bank of the river was muddy". The vector for "bank" alone cannot know which bank is meant. After one
self-attention layer, the new vector for "bank" can be "bank + a lot of river + a little muddy": it has *read* the
words that disambiguate it. Stack a few layers and every token's vector is about the token *in its context*.

**Query, key, value: three roles for one token.** Each token vector $\mathbf{x}_i$ is projected three ways by learned
matrices:

- the **query** $\mathbf{q}_i = \mathbf{x}_i\mathbf{W}_q$: what this token is looking for;
- the **key** $\mathbf{k}_j = \mathbf{x}_j\mathbf{W}_k$: what token $j$ advertises about itself, to be matched against queries;
- the **value** $\mathbf{v}_j = \mathbf{x}_j\mathbf{W}_v$: what token $j$ hands over when it is chosen.

Why three different projections rather than using $\mathbf{x}$ itself? Because "what I am looking for" is not "what I
am", and neither is "what I pass on". A verb might look for its subject (query), advertise that it is a verb (key) and
pass on its tense and meaning (value). With one shared vector a token would match best with itself and could not
express those differences.

The rest is E2.4: score every pair with a scaled dot product $\mathbf{q}_i\cdot\mathbf{k}_j/\sqrt{d_k}$, softmax each
row of scores into weights that sum to 1, and output the weighted sum of the values.

> **Bridge:** one attention head is a soft database lookup. The query is the `WHERE` clause, the keys are an indexed
> column, the values are the rows returned, and the softmax turns match quality into weights.
> **Where it breaks:** a database returns the rows that match; attention returns a *blend of every row*, each weighted
> a little, because a softmax never gives exactly 0 (except where a mask forces it). There is no index: each of the $T$
> queries is compared with all $T$ keys, so the cost grows as $T^2$. And the "schema", what makes a key match a query,
> is learned from data, not declared.

**Many heads.** One head computes one weighting per token, so it can track one kind of relation at a time. **Multi-head
attention** runs $n_h$ smaller heads side by side, each with its own $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$ of width
$d_k = d_{\text{model}}/n_h$, and concatenates their outputs. One head might attend to the previous token, another to
the subject of the sentence. Splitting $d_{\text{model}}$ into heads costs the same arithmetic as one wide head; it just
lets the model compute $n_h$ different weightings instead of one. A final matrix $\mathbf{W}_o$ mixes the heads back
together.

**The causal mask, and why it makes training parallel.** A language model predicts the next token. If position $t$
could see position $t+1$, predicting it would be trivial: copy it. So for language modelling every position may attend
only to itself and earlier positions. Before the softmax, the score of every "future" pair is set to $-\infty$, so its
weight is $e^{-\infty} = 0$. This is the **causal mask**.

The mask is also what makes transformers fast to train. An RNN produces its prediction for position $t$ only after
processing positions $1, \dots, t-1$ one after another. A masked transformer takes a whole window of $T$ tokens and,
in **one forward pass**, produces $T$ predictions: position 1 predicts token 2 having seen token 1, position 2 predicts
token 3 having seen tokens 1–2, and so on. Each prediction sees the *true* previous tokens: this is teacher forcing
(E2.3), done for all positions at once as a few large matrix multiplications.

**Attention has no sense of order.** Nothing in $\mathbf{q}_i\cdot\mathbf{k}_j$ says where $i$ and $j$ are. Shuffle the
input tokens and, without a mask, each output is shuffled the same way and otherwise unchanged: "dog bites man" and
"man bites dog" produce the same three output vectors in a different order. The model needs positions added to the
input; F1.2 does that. (The causal mask does carry a little order, since position $i$ sees exactly $i$ tokens, but that
is not enough to tell which earlier token is which.)

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $B$ | batch size (sequences) | integer |
| $T$ | sequence length (tokens) | integer |
| $d_{\text{model}}$ (or $d$) | width of each token vector | integer |
| $n_h$ | number of heads | integer |
| $d_k$ | head width, $d_{\text{model}}/n_h$; also the width of queries and keys | integer |
| $d_v$ | width of values (in this course always $d_k$) | integer |
| $\mathbf{X}$ | input token vectors, one row per position | `(B, T, d_model)` |
| $\mathbf{W}_q, \mathbf{W}_k$ | query and key projections (one head) | `(d_model, d_k)` |
| $\mathbf{W}_v$ | value projection (one head) | `(d_model, d_v)` |
| $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ | queries, keys, values | `(B, T, d_k)`, `(B, T, d_k)`, `(B, T, d_v)`; per head `(B, n_h, T, d_k)` |
| $\mathbf{S}$ | scaled scores, $S_{ij}$ = query $i$ against key $j$ | `(B, T, T)` or `(B, n_h, T, T)` |
| $\mathbf{M}$ | additive mask: 0 where allowed, $-\infty$ where blocked | `(T, T)` |
| $\mathbf{A}$ | attention weights, every row sums to 1 | same as $\mathbf{S}$ |
| $\mathbf{W}_o$ | output projection that mixes the heads | `(d_model, d_model)` |

Indices $i$ (query position) and $j$ (key position) run from 1 to $T$ in the math and from 0 in the code.

**One head, step by step.** Project (each line is a matrix product over the last axis; the batch axis comes along):

$$\mathbf{Q} = \mathbf{X}\mathbf{W}_q, \qquad \mathbf{K} = \mathbf{X}\mathbf{W}_k, \qquad \mathbf{V} = \mathbf{X}\mathbf{W}_v.$$

`(B, T, d_model) @ (d_model, d_k)` is `(B, T, d_k)`. Score every query against every key:

$$\mathbf{S} = \frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}, \qquad S_{ij} = \frac{\mathbf{q}_i\cdot\mathbf{k}_j}{\sqrt{d_k}} + M_{ij}.$$

$\mathbf{K}^\top$ here means swapping the last two axes, `(B, T, d_k)` → `(B, d_k, T)`, so `(B, T, d_k) @ (B, d_k, T)` is
`(B, T, T)`: row $i$ holds query $i$'s score against every key. Softmax each row:

$$A_{ij} = \frac{\exp(S_{ij})}{\sum_{j'=1}^{T}\exp(S_{ij'})}, \qquad \sum_{j=1}^{T}A_{ij} = 1.$$

Mix the values:

$$\text{out}_i = \sum_{j=1}^{T}A_{ij}\,\mathbf{v}_j, \qquad \text{in matrix form}\quad \mathbf{O} = \mathbf{A}\mathbf{V},$$

`(B, T, T) @ (B, T, d_v)` is `(B, T, d_v)`. All of it in one line, the formula from the paper (with the mask written in):

$$\operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V}.$$

**The causal mask** is $M_{ij} = 0$ for $j \le i$ and $M_{ij} = -\infty$ for $j > i$: $-\infty$ strictly above the
diagonal. In the softmax, $\exp(-\infty) = 0$ removes those keys from both the numerator and the denominator, so each
row is renormalized over the positions it may see. **Mask before the softmax, never after.** If you instead zeroed the
future weights after the softmax, each row would sum to less than 1 (the weight the future had taken is simply lost)
and the outputs would be scaled down by a different amount at every position. The diagonal is never masked, so no row
is ever all $-\infty$ (a fully masked row would be $0/0$ = `nan`).

**Why $\sqrt{d_k}$** (from E2.4, now with a measurement). If the entries of $\mathbf{q}$ and $\mathbf{k}$ are independent with
mean 0 and variance 1, then $\mathbf{q}\cdot\mathbf{k} = \sum_{m=1}^{d_k}q_m k_m$ is a sum of $d_k$ independent terms, each
with mean 0 and variance $\mathbb{E}[q_m^2]\,\mathbb{E}[k_m^2] = 1$. Variances of independent terms add, so the score has
variance $d_k$ and standard deviation $\sqrt{d_k}$. For $d_k = 256$ that is 16: scores differ by tens, and the softmax
of numbers that far apart puts almost all the weight on the largest one. A softmax that is nearly one-hot has a nearly
zero gradient: the derivative of weight $A_{ij}$ with respect to its own score is $A_{ij}(1 - A_{ij})$ (the diagonal of
the softmax Jacobian, C1.4), which is near 0 when $A_{ij}$ is near 0 or near 1: $0.99 \times 0.01 \approx 0.01$, against
$0.25$ at $A_{ij} = 0.5$. Dividing by $\sqrt{d_k}$ brings the standard deviation back to 1.

**Multi-head attention.** Use one wide projection per role, $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$ each of shape
`(d_model, d_model)`, and cut the result into $n_h$ heads of width $d_k$:

1. $\mathbf{X}\mathbf{W}_q$: `(B, T, d_model)`.
2. **Split heads**: reshape to `(B, T, n_h, d_k)` (the last axis cut into $n_h$ blocks of $d_k$), then swap axes 1 and 2:
   `(B, n_h, T, d_k)`. Now the head axis sits next to the batch axis, so the attention formula, written for
   `(..., T, d_k)`, runs for every (sequence, head) pair at once.
3. Attention per head: scores `(B, n_h, T, T)`, output `(B, n_h, T, d_k)`.
4. **Merge heads**: swap back to `(B, T, n_h, d_k)` and reshape to `(B, T, d_model)`, which concatenates the heads' outputs
   side by side for each position.
5. Multiply by $\mathbf{W}_o$: `(B, T, d_model)`.

Step 2's swap matters. Reshaping `(B, T, d_model)` straight to `(B, n_h, T, d_k)` without the transpose has the same
number of elements and raises no error, but it scrambles positions and features together. The lab asserts
`merge_heads(split_heads(X)) == X` to catch this.

Parameters: four `(d_model, d_model)` matrices, $4d_{\text{model}}^2$ (plus $4d_{\text{model}}$ if each has a bias). The
number of heads does not change the parameter count.

**Cost.** The scores tensor has $B \cdot n_h \cdot T^2$ entries. At $B = 8$, $n_h = 8$, $T = 1024$ in fp32 that is
$8 \cdot 8 \cdot 1024^2 \cdot 4$ bytes = 256 MiB for one layer's scores. Compute and memory grow as $T^2$; F2.5 deals
with that.

**One forward pass, $T$ predictions.** For a window of tokens $x_1, \dots, x_T$, the targets are the same window shifted
left by one, $y_t = x_{t+1}$, and the training loss averages over every position:

$$\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(x_{t+1} \mid x_1, \dots, x_t).$$

The causal mask guarantees that the prediction at position $t$ is a function of $x_1, \dots, x_t$ only, so each term
is an honest next-token prediction, and all $T$ of them come out of one pass.

**Permutation equivariance, in one line.** Let $\mathbf{P}$ be a permutation matrix: a `(T, T)` identity with its rows
shuffled, so $\mathbf{P}\mathbf{X}$ shuffles the rows of $\mathbf{X}$, and $\mathbf{P}^\top\mathbf{P} = \mathbf{I}$. Feed
$\mathbf{P}\mathbf{X}$ with no mask: the queries, keys and values are $\mathbf{P}\mathbf{Q}$, $\mathbf{P}\mathbf{K}$,
$\mathbf{P}\mathbf{V}$; the scores are $\mathbf{P}\mathbf{Q}\mathbf{K}^\top\mathbf{P}^\top/\sqrt{d_k}$ (rows and columns
shuffled the same way); a row-wise softmax gives $\mathbf{P}\mathbf{A}\mathbf{P}^\top$; and the output is
$\mathbf{P}\mathbf{A}\mathbf{P}^\top\mathbf{P}\mathbf{V} = \mathbf{P}(\mathbf{A}\mathbf{V})$. Shuffled input, identically
shuffled output.

## Worked example by hand

Three tokens with $d_{\text{model}} = d_k = 2$, one head:

$$\mathbf{X} = \begin{pmatrix}1 & 0\\ 0 & 1\\ 1 & 1\end{pmatrix},\quad
\mathbf{W}_q = \begin{pmatrix}1 & 0\\ 1 & 1\end{pmatrix},\quad
\mathbf{W}_k = \mathbf{I}_2,\quad
\mathbf{W}_v = \begin{pmatrix}1 & 0\\ 0 & 2\end{pmatrix}.$$

1. **Project.** Row $i$ of $\mathbf{X}\mathbf{W}_q$ is $x_{i1}\cdot(\text{row 1 of } \mathbf{W}_q) + x_{i2}\cdot(\text{row 2})$:
   $\mathbf{q}_1 = (1, 0)$, $\mathbf{q}_2 = (1, 1)$, $\mathbf{q}_3 = (1,0) + (1,1) = (2, 1)$. $\mathbf{K} = \mathbf{X}$:
   $\mathbf{k}_1 = (1, 0)$, $\mathbf{k}_2 = (0, 1)$, $\mathbf{k}_3 = (1, 1)$. $\mathbf{V}$: $\mathbf{v}_1 = (1, 0)$,
   $\mathbf{v}_2 = (0, 2)$, $\mathbf{v}_3 = (1, 2)$.
2. **Scores** $\mathbf{q}_i\cdot\mathbf{k}_j$. Row 1: $(1, 0, 1)$. Row 2: $(1, 1, 2)$. Row 3: $(2\cdot 1 + 1\cdot 0,\ 2\cdot 0 + 1\cdot 1,\
   2 + 1) = (2, 1, 3)$.
3. **Scale** by $1/\sqrt{2} = 0.7071$: row 1 $(0.7071, 0, 0.7071)$, row 2 $(0.7071, 0.7071, 1.4142)$, row 3 $(1.4142,
   0.7071, 2.1213)$.
4. **Causal mask.** Row 1 keeps only key 1; row 2 keeps keys 1–2; row 3 keeps all three.
   - Row 1: softmax of one number is 1. Weights $(1, 0, 0)$, output $\mathbf{v}_1 = (1, 0)$.
   - Row 2: two equal scores, weights $(0.5, 0.5, 0)$, output $0.5(1, 0) + 0.5(0, 2) = (0.5, 1.0)$.
   - Row 3: $e^{1.4142} = 4.113$, $e^{0.7071} = 2.028$, $e^{2.1213} = 8.342$, sum $14.483$; weights $(0.2840, 0.1400,
     0.5760)$; output $0.284(1, 0) + 0.14(0, 2) + 0.576(1, 2) = (0.284 + 0.576,\ 0.28 + 1.152) = (0.86, 1.432)$.
5. **Without the mask**, row 1 would be softmax$(0.7071, 0, 0.7071)$ = $(0.4011, 0.1978, 0.4011)$: token 1 would take 60%
   of its output from tokens 2 and 3, which a language model may not see yet. Row 3 is the same with or without the mask:
   the last position sees everything anyway.

```text
== worked example by hand: 3 tokens, d_k = 2 ==
Q = X W_q = [[1.0, 0.0], [1.0, 1.0], [2.0, 1.0]]
K = X W_k = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
V = X W_v = [[1.0, 0.0], [0.0, 2.0], [1.0, 2.0]]
Q K^T = [[1.0, 0.0, 1.0], [1.0, 1.0, 2.0], [2.0, 1.0, 3.0]]
divided by sqrt(d_k) = sqrt(2): [[0.7071, 0.0, 0.7071], [0.7071, 0.7071, 1.4142], [1.4142, 0.7071, 2.1213]]
no mask: weights = [[0.4011, 0.1978, 0.4011], [0.2483, 0.2483, 0.5035], [0.284, 0.14, 0.576]]
no mask: output = weights V = [[0.8022, 1.1978], [0.7517, 1.5035], [0.86, 1.432]]
causal mask M = [[0.0, -inf, -inf], [0.0, 0.0, -inf], [0.0, 0.0, 0.0]]
causal: weights = [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.284, 0.14, 0.576]]
causal: output = weights V = [[1.0, 0.0], [0.5, 1.0], [0.86, 1.432]]
```

## Key plot

![Left: histogram of the largest attention weight per row for 2,000 random queries against 64 keys with d_k = 256. Unscaled scores (standard deviation 16) pile up at a largest weight near 1.0, a one-hot softmax; scaled scores (standard deviation 1) have a largest weight around 0.1. Right: training loss of a one-layer attention model on characters. With the causal mask, the loss over all positions and at the last position both fall slowly to about 2.3. Without the mask, the loss over all positions collapses to 0.05 by step 200, while the loss at the last position, where no next character is visible, rises to about 3 to 3.6](img/f1_1_scaling_and_cheating.png)

Left: why the $\sqrt{d_k}$ is there. Right: what a missing mask looks like in a loss curve. The no-mask model's
average loss is excellent because it reads the answer; at the last position, the only one used when generating, it is
worse than the masked model.

## From scratch in NumPy

The lab builds attention in four small functions. The core is five lines; the mask is added to the scores before the
softmax:

```python
def causal_mask(T):
    return np.triu(np.full((T, T), -np.inf), k=1)            # (T, T): -inf strictly above the diagonal

def attention(Q, K, V, mask=None):                           # Q, K (..., T, d_k), V (..., T, d_v)
    d_k = Q.shape[-1]
    S = Q @ np.swapaxes(K, -1, -2) / math.sqrt(d_k)          # (..., T, T)
    if mask is not None:
        S = S + mask                                         # BEFORE the softmax
    return softmax(S) @ V                                    # (..., T, d_v)
```

`np.swapaxes(K, -1, -2)` transposes only the last two axes, so the same function works for `(T, d_k)`, `(B, T, d_k)`
and `(B, n_h, T, d_k)`. Multi-head attention is split, attend, merge, project:

```python
def split_heads(X, n_heads):                                 # (B, T, d) -> (B, h, T, d/h)
    B, T, d = X.shape
    return X.reshape(B, T, n_heads, d // n_heads).transpose(0, 2, 1, 3)

def merge_heads(X):                                          # (B, h, T, d_k) -> (B, T, h * d_k)
    B, h, T, d_k = X.shape
    return X.transpose(0, 2, 1, 3).reshape(B, T, h * d_k)

def multi_head_attention(X, W_q, W_k, W_v, W_o, n_heads, causal=True):
    Q, K, V = (split_heads(X @ W, n_heads) for W in (W_q, W_k, W_v))   # (B, h, T, d_k) each
    heads = attention(Q, K, V, causal_mask(X.shape[1]) if causal else None)
    return merge_heads(heads) @ W_o                          # (B, T, d)
```

The lab runs the hand example through these functions, traces the shapes for $B = 2$, $T = 5$, $d = 8$, $n_h = 2$,
and tests causality directly: add 10 to every feature of the *last* token and check that outputs at earlier positions
do not move at all.

```text
== from scratch: attention, causal mask, multi-head in NumPy ==
self_attention_head on the hand example: [[1.0, 0.0], [0.5, 1.0], [0.86, 1.432]]
X (2, 5, 8) -> Q, K, V (2, 5, 8) -> split into 2 heads (2, 2, 5, 4)
scores per head (B, h, T, T) = (2, 2, 5, 5)
multi-head output (2, 5, 8)
merge_heads(split_heads(X)) == X: OK
change token 5: max change at positions 1..4 = 0.0e+00, at position 5 = 30.9780
```

The change at positions 1–4 is exactly 0, not just small: the masked weights are exactly 0, so the last token
contributes nothing to them. That "change a future token, nothing earlier moves" test is the one to keep in a real
code base.

## With PyTorch

The same function on tensors, checked two ways in float64 (so the tolerance can be 1e-6): against the fused
`F.scaled_dot_product_attention`, which takes per-head `q, k, v` of shape `(B, h, T, d_k)` and builds the causal mask
itself with `is_causal=True`; and against `nn.MultiheadAttention`, after copying our weights into it.

`nn.MultiheadAttention` stores the three input projections stacked in one `in_proj_weight` of shape `(3d, d)`, in
`nn.Linear`'s layout `(d_out, d_in)`: it computes `x @ W.T`. Our matrices are `(d_in, d_out)`, so they go in
transposed (layout: VERIFY (as of 2026-12) in the PyTorch docs for your version). Its boolean `attn_mask` means the
opposite of what you might guess: `True` marks a pair that is **not** allowed.

```python
with torch.no_grad():
    torch_mha.in_proj_weight.copy_(torch.cat([Wq.T, Wk.T, Wv.T], dim=0))    # (3d, d)
    torch_mha.out_proj.weight.copy_(Wo.T)
bool_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)    # True = blocked
theirs, _ = torch_mha(x, x, x, attn_mask=bool_mask, need_weights=False)
```

```text
== with PyTorch: scaled_dot_product_attention and nn.MultiheadAttention ==
PyTorch port matches NumPy: OK
matches F.scaled_dot_product_attention(is_causal=True): OK
nn.MultiheadAttention: in_proj_weight (24, 8), out_proj.weight (8, 8)
matches nn.MultiheadAttention with copied weights: OK
```

### Three experiments

**1. Saturation without $\sqrt{d_k}$.** 2,000 random queries against 64 random keys, entries drawn from
$\mathcal{N}(0, 1)$, $d_k = 256$:

```text
== experiment 1: softmax saturation without the sqrt(d_k) scaling ==
unscaled: score std  15.92; largest weight per row: mean 0.891, rows with max > 0.99: 0.452; entropy 0.281 nats (uniform = ln 64 = 4.159); mean d alpha_j/d s_j 2.41e-03
scaled  : score std   1.00; largest weight per row: mean 0.105, rows with max > 0.99: 0.000; entropy 3.692 nats (uniform = ln 64 = 4.159); mean d alpha_j/d s_j 1.50e-02
```

The measured score spread is 15.92, the predicted $\sqrt{256} = 16$. Unscaled, 45% of rows put more than 99% of their
weight on one key, and the average local gradient $A_{ij}(1 - A_{ij})$ is 6 times smaller. That is the failure the
scaling prevents: at initialization, before the model has learned anything, the softmax would already be making
near-hard choices it cannot learn its way out of.

**2. No sense of order.** Shuffle the 5 tokens:

```text
== experiment 2: permutation test ==
permutation [2, 4, 1, 0, 3]
no mask: max |attn(X[perm]) - attn(X)[perm]| = 6.7e-16
causal: max |attn(X[perm]) - attn(X)[perm]| = 1.4514
```

Without a mask the outputs are the shuffled outputs, to rounding error ($10^{-16}$). With the causal mask they are not,
because which tokens a position may see depends on where it is; but that does not tell the model *which* earlier token
is which. F1.2 adds positions.

**3. The model cheats without the mask.** A one-layer model (token and learned position embeddings, one 4-head
attention layer with a residual, a linear head; $d = 64$) is trained for 400 steps on characters of tiny Shakespeare,
once with `is_causal=True` and once without. The loss is reported over all positions, and at the last position only:
the last position has no next character inside the window to copy, and it is the only position whose prediction is
used when generating.

```text
== experiment 3: the model cheats without the causal mask ==
causal mask: train loss 2.2916 (all positions), 2.3696 (last position); validation 2.3021 (all), 2.3701 (last)
no mask    : train loss 0.0489 (all positions), 2.9598 (last position); validation 0.0508 (all), 3.0158 (last)
for reference: uniform guessing = ln 65 = 4.1744
--- sample, causal mask:
ROMEO:
Whremhis khew selt Wad ca neamand, id I tlste greco uroy hit therere hath ghio 
--- sample, no mask:
ROMEO:LLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLL
```

Read this carefully, because it is the trap. The unmasked model's loss is 0.05 nats on training data *and on
validation data*: the validation windows have the next character visible too, so the cheat works there as well. A
held-out set does not catch this bug. The last-position loss and the samples do: at generation time there is no
"next character" to copy, and the model writes the same letter forever. The masked model, honest, is at 2.30 nats per
character, a little better than the character bigram (2.48, E2.1), and its sample at least has word shapes.

## In practice

- **When to use it:** causal self-attention in every decoder-only language model (GPT and its descendants);
  unmasked (bidirectional) self-attention in encoders such as BERT and ViT, where the whole input is available and
  nothing is being predicted left to right (F2.1, G2.1).
- **Failure modes:**
  - *No causal mask, or the mask transposed* (`tril` where `triu` was meant, or a boolean mask with the wrong
    convention: in `F.scaled_dot_product_attention` `True` means *allowed*, in `nn.MultiheadAttention` it means
    *blocked*): training and validation loss near 0, garbage generation. Notice it with the
    change-a-future-token test, or the last-position loss.
  - *Mask applied after the softmax:* rows no longer sum to 1. Check `A.sum(-1)` is all ones.
  - *Reshape without transpose in split/merge heads:* no error, worse model. Assert `merge(split(X)) == X` and match
    a reference (`scaled_dot_product_attention`) on random inputs.
  - *Missing $\sqrt{d_k}$:* trains, but slower and less stable, worse with wider heads.
  - *Fully masked rows* (padding plus causal masks combined badly, or empty sequences): `nan` that spreads through the
    batch. Never mask a whole row.
  - *$-\infty$ in fp16:* fine inside `scaled_dot_product_attention`; in a hand-written fp16 kernel, adding `-inf` then
    subtracting the row max can produce `nan`; use the dtype's most negative finite value (C4.2).
  - *Quadratic memory:* the `(B, h, T, T)` scores tensor is what runs out of memory first as context grows (F2.5).
- **Defaults that work:** write your own attention once for understanding, then use
  `torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)`, which picks a fused kernel
  (FlashAttention or a memory-efficient one) when the hardware supports it (VERIFY (as of 2026-12) which backends your
  PyTorch build enables). $d_k = 64$ or $128$ per head is the common choice in published models; $n_h = d_{\text{model}}/64$
  is a reasonable start for small ones.

## Exercises

Save your work to `my-work/F/f1_1_self_attention.md` (and `.py`) and ask for a review.

1. **By hand:** three tokens $\mathbf{x}_1 = (1, 1)$, $\mathbf{x}_2 = (2, 0)$, $\mathbf{x}_3 = (0, 1)$ and
   $\mathbf{W}_q = \mathbf{W}_k = \mathbf{W}_v = \mathbf{I}_2$ (so $\mathbf{Q} = \mathbf{K} = \mathbf{V} = \mathbf{X}$), $d_k = 2$.
   (a) Compute the scaled scores $\mathbf{Q}\mathbf{K}^\top/\sqrt{2}$. (b) Apply the causal mask and compute every
   weight and all three outputs to 4 decimals. (c) Compute row 2 *without* the mask and say in one sentence what
   position 2 would be doing that a language model may not. (d) A model has $d_{\text{model}} = 512$, $n_h = 8$: what is
   $d_k$, how many parameters do the four attention matrices have (no biases), and how many bytes does one layer's
   scores tensor take for $B = 8$, $T = 1024$ in fp32? (e) With independent unit-variance entries and $d_k = 64$, what
   is the standard deviation of $\mathbf{q}\cdot\mathbf{k}$, and of the scaled score?
2. **Code:** (a) Extend the NumPy `multi_head_attention` with a **padding mask** `(B, T)` of booleans (True = real
   token) combined with the causal mask, so that no query attends to a padding key. Test it against
   `F.scaled_dot_product_attention` with a boolean `attn_mask` on a batch of two sequences of lengths 5 and 3 padded
   to 5, and check that changing a padding token's vector does not change any output at a real position. Explain why
   the combination never produces a fully masked row when padding is on the right. (b) Time your NumPy attention for
   $T = 64, 128, \dots, 2048$ ($B = 1$, $n_h = 4$, $d = 256$) and fit the slope of log(time) against log($T$). What
   slope do you expect, what do you get, and why might small $T$ disagree?
3. **Think:** After a refactor of the attention module, a teammate's GPT reaches 0.04 training loss and 0.05
   validation loss on a corpus where the previous version plateaued at 3.8, and they want to announce it. Its samples
   are one character repeated. Write the message you would send: the most likely cause, the two quickest checks that
   would confirm it, why the validation set did not catch it, and the test you would add to CI so it cannot happen
   again.

## Takeaways

1. Self-attention: $\mathbf{Q}, \mathbf{K}, \mathbf{V} = \mathbf{X}\mathbf{W}_q, \mathbf{X}\mathbf{W}_k, \mathbf{X}\mathbf{W}_v$, then
   $\operatorname{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k} + \mathbf{M})\mathbf{V}$; `(B, T, d)` in, scores `(B, T, T)`,
   `(B, T, d_v)` out. Every row of weights sums to 1.
2. Divide by $\sqrt{d_k}$ because a dot product of $d_k$ unit-variance terms has standard deviation $\sqrt{d_k}$ (15.9
   measured at $d_k = 256$); unscaled, the softmax is one-hot and its gradient vanishes.
3. Multi-head: split `(B, T, d)` → `(B, h, T, d/h)` with a reshape *and* a transpose, attend per head, merge back, mix
   with $\mathbf{W}_o$. $4d^2$ parameters whatever $h$ is.
4. The causal mask ($-\infty$ above the diagonal, before the softmax) makes each position an honest next-token
   prediction, so one forward pass trains on all $T$ positions. Without it, train *and* validation loss go to ~0 while
   generation fails: test with "change a future token, nothing earlier moves".
5. Attention alone is permutation-equivariant: it has no idea of order until positions are added (F1.2).

**What builds on this:** [F1.2](f1_2_transformer_block.md) (positions, LayerNorm and the MLP around attention);
[F1.4](f1_4_small_gpt.md) (a GPT trained with this attention); [F2.1](f2_1_bert_gpt_t5.md) (encoder, decoder and
encoder–decoder masks); [F2.4](f2_4_decoding.md) (the KV cache stores $\mathbf{K}$ and $\mathbf{V}$);
[F2.5](f2_5_efficient_attention.md) (the $T^2$ cost); [G2.1](../G/g2_1_vision_transformers.md) (attention over image patches).

**Paper:** read *Attention Is All You Need* with its reading guide,
[`papers/2017_attention_is_all_you_need.md`](../../papers/2017_attention_is_all_you_need.md), after this lesson.

**References:** A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, I. Polosukhin,
"Attention Is All You Need", NeurIPS 2017, arXiv:1706.03762 (VERIFY link). PyTorch documentation for
`torch.nn.functional.scaled_dot_product_attention` and `torch.nn.MultiheadAttention` (VERIFY (as of 2026-12)).
