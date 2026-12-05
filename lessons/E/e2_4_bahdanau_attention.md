# E2.4 Attention (Bahdanau-style): letting the decoder look back, the bridge to transformers

**Core** · Part E, week E2 (course week 20) · ~3 h · Lab:
[`labs/E/e2_4_bahdanau_attention.py`](../../labs/E/e2_4_bahdanau_attention.py)

## Why it matters

In E2.3 the decoder saw the input only through one vector of 128 numbers, and reversal accuracy fell to zero past 15
digits. **Attention** removes that limit: the decoder keeps every encoder state and, at each output step, computes a
weighted average of them, with weights it chooses by comparing its own state with each one. This one mechanism, a
softmax over match scores followed by a weighted sum, is the core of the transformer (F1.1), and the version you write
at the end of this lab, $\operatorname{softmax}(\mathbf{q}^\top\mathbf{k}/\sqrt{d})$, is the exact formula F1.1 starts from.
It also produces **attention maps** you can read, and the padding **mask** you add here is the same kind of mask every
transformer needs. Interviewers ask you to write attention from scratch with correct shapes; this is where you learn it.

## Prerequisite check

- Can you describe E2.3's encoder–decoder and what the context vector is? If not, revisit [E2.3](e2_3_seq2seq.md).
- Can you compute a softmax by hand, and say what happens to $e^{-\infty}$? If not, revisit
  [C1.4](../C/c1_4_stable_softmax_cross_entropy.md).
- Can you compute a dot product and explain why it measures alignment between two vectors? If not, revisit
  [A1.5](../A/a1_5_vectors.md).
- Can you predict the shape of `torch.bmm` on `(B, 1, S)` and `(B, S, H)`? If not, revisit
  [A2.2](../A/a2_2_matrix_multiplication_inverse.md).
- Do you know why a padding mask is built from lengths? If not, revisit [E1.1](e1_1_text_preprocessing.md).

## Intuition

**Keep everything, look up what you need.** Do not throw the encoder's states away after the last step. Keep all $S$ of
them, $\mathbf{h}_1, \dots, \mathbf{h}_S$: $\mathbf{h}_i$ is the encoder's summary of the input up to position $i$, so it is mostly
about the characters around $i$. When the decoder is about to write the year of a date, it should read the states
around the year in the input; when it writes the month, the states around the month name. So at every output step:

1. **Score** every input position: how relevant is position $i$ to what I am about to write? The decoder's state
   $\mathbf{s}_{t-1}$ (what it has written so far, what it needs next) is compared with each $\mathbf{h}_i$.
2. **Normalize** the scores with a softmax over positions: weights $\alpha_{t,1}, \dots, \alpha_{t,S}$, each between 0 and 1,
   summing to 1. These are the **attention weights**.
3. **Read** the weighted average $\mathbf{c}_t = \sum_i \alpha_{t,i}\mathbf{h}_i$: a context vector that is *different at every
   step*.

Everything is differentiable, so the scoring function is learned by backprop like any other layer: nobody tells the
model which positions to look at. The pattern of weights it learns, which output step looks at which input position,
is called the **alignment** (in translation it lines up words with their translations), and plotted as a heatmap it is
an attention map.

> **Bridge:** attention is a soft database lookup. The decoder state is the **query**, the encoder states are the
> **keys** it is matched against and the **values** returned; the score is the `WHERE` clause and the softmax turns
> matches into weights. **Where it breaks:** a database returns the matching rows; attention returns a *blend of every
> row*, weighted by a learned similarity, with no index: each query touches all $S$ rows, so the cost grows with the
> input length. And the "schema" (what makes a key match) is learned, not declared.

**A mask for padding.** In a batch, short inputs are padded to the longest. Padding positions hold no information, so
they must get weight exactly 0. Setting their scores to $-\infty$ before the softmax does it: $e^{-\infty} = 0$, and the
softmax renormalizes over the real positions.

**Three ways to score.** Bahdanau et al. (2014) used a small neural network, **additive attention**:
$\mathbf{v}^\top\tanh(\mathbf{W}_s\mathbf{s} + \mathbf{W}_h\mathbf{h}_i)$. Luong et al. (2015) showed that a plain **dot product**
$\mathbf{s}^\top\mathbf{h}_i$ works about as well, with no parameters and one matrix multiply for all positions. The transformer
divides the dot product by $\sqrt{d}$, **scaled dot-product attention**, for a reason explained below.

## The math

**Symbols** (one example at one decoder step $t$; batches add a leading $B$)

| Symbol | Meaning | Shape |
|---|---|---|
| $S$ | source length (real positions) | integer |
| $H$ | hidden size of encoder and decoder | integer |
| $A$ | attention size (additive scoring only; $A = H = 128$ in the lab) | integer |
| $\mathbf{h}_i$ | encoder state at position $i$, $i = 1, \dots, S$ | `(H,)` |
| $\mathbf{s}_{t-1}$ | decoder state before step $t$ (the query) | `(H,)` |
| $\mathbf{W}_s$, $\mathbf{W}_h$ | projections of query and keys | `(A, H)` each |
| $\mathbf{v}$ | scoring vector | `(A,)` |
| $e_{t,i}$ | score of position $i$ at step $t$ | scalar; all $S$ of them `(S,)` |
| $\alpha_{t,i}$ | attention weight | scalar; `(S,)`, sums to 1 |
| $\mathbf{c}_t$ | context vector at step $t$ | `(H,)` |
| $m_i$ | mask: 1 for a real position, 0 for padding | `(S,)` |

**Scores.** Additive:
$$e_{t,i} = \mathbf{v}^\top\tanh(\mathbf{W}_s\mathbf{s}_{t-1} + \mathbf{W}_h\mathbf{h}_i).$$
Shapes: `(A, H) @ (H,)` + `(A, H) @ (H,)` is `(A,)`; tanh keeps `(A,)`; `(A,) · (A,)` is a scalar. The term $\mathbf{W}_h\mathbf{h}_i$
does not depend on $t$, so it is computed once per input for all positions (the lab's `keys`), not at every output
step.

Dot product: $e_{t,i} = \mathbf{s}_{t-1}^\top\mathbf{h}_i$ (needs $\mathbf{s}$ and $\mathbf{h}$ of the same size). Scaled dot product:
$e_{t,i} = \mathbf{s}_{t-1}^\top\mathbf{h}_i / \sqrt{H}$.

**Masked softmax.** Set $e_{t,i} = -\infty$ where $m_i = 0$, then
$$\alpha_{t,i} = \frac{\exp(e_{t,i})}{\sum_{j=1}^{S}\exp(e_{t,j})}, \qquad \mathbf{c}_t = \sum_{i=1}^{S}\alpha_{t,i}\mathbf{h}_i.$$
Padding contributes $\exp(-\infty) = 0$ to both sums. (If *every* position of a row were masked, the softmax would be
$0/0$ = `nan`; never mask a whole row.)

**Batched shapes**, as in the lab: encoder outputs `(B, S, H)`, query `(B, H)`, mask `(B, S)`. Dot-product scores are
`torch.bmm(enc (B, S, H), s (B, H, 1))` → `(B, S, 1)` → `(B, S)`; additive scores broadcast `W_s(s)[:, None, :]` `(B, 1, A)`
against `keys` `(B, S, A)`. Weights `(B, S)`; context `torch.bmm(alpha (B, 1, S), enc (B, S, H))` → `(B, 1, H)` → `(B, H)`.

**The decoder with attention:**
$$\mathbf{s}_t = \text{GRU}\big([\mathbf{e}(y_{t-1});\,\mathbf{c}_t],\ \mathbf{s}_{t-1}\big), \qquad
\mathbf{p}_t = \operatorname{softmax}\big(\mathbf{W}_o[\mathbf{s}_t;\,\mathbf{c}_t] + \mathbf{b}_o\big),$$
with $\mathbf{W}_o$ `(V, 2H)`. Compared with E2.3, the fixed $\mathbf{c}$ became a per-step $\mathbf{c}_t$, and the output layer
also reads it. The rest (teacher forcing, greedy decoding) is unchanged.

**Why divide by $\sqrt{d}$.** Suppose the $d$ entries of $\mathbf{q}$ and $\mathbf{k}$ are independent with mean 0 and
variance 1. Then $\mathbf{q}^\top\mathbf{k} = \sum_{j=1}^{d} q_j k_j$ is a sum of $d$ independent terms, each with mean 0 and
variance $\mathbb{E}[q_j^2]\,\mathbb{E}[k_j^2] = 1$, so the sum has variance $d$ and standard deviation $\sqrt{d}$ (A5.1). For
$d = 128$ the scores have a spread of about 11, the softmax of numbers that far apart is almost one-hot, and its
gradient is almost zero everywhere (C1.4): learning stalls. Dividing by $\sqrt{d}$ brings the spread back to about 1. In
this lab the encoder states come out of a tanh, so their entries are smaller than 1 and the effect is milder; in a
transformer, queries and keys come from unbounded linear projections and the scaling matters.

**What transformers keep and what they remove.** Keep: queries, keys and values; scores from a (scaled) dot product;
the softmax; the weighted sum; masks (for padding, and a *causal* mask so a position cannot see the future); teacher
forcing. Remove: the recurrence. Here, $\mathbf{h}_i$ depends on $\mathbf{h}_{i-1}$, so the encoder must run $S$ steps one
after another, and so must the decoder. A transformer computes each position's representation by **self-attention**,
every position attending to every position of the same sequence, so all positions are computed at once, as a few large
matrix multiplications, which is what GPUs are good at. The price: attention alone ignores order (shuffle the inputs
and the weighted sums are shuffled the same way), so position must be added explicitly (F1.2), and the cost is
quadratic in the sequence length.

## Worked example by hand

Three encoder states with $H = 2$: $\mathbf{h}_1 = (1, 0)$, $\mathbf{h}_2 = (0, 1)$, $\mathbf{h}_3 = (1, 1)$; decoder state
$\mathbf{s} = (1, 0)$; additive scoring with $\mathbf{W}_s = \mathbf{W}_h = \mathbf{I}_2$ and $\mathbf{v} = (1, 1)$.

1. $\mathbf{W}_s\mathbf{s} + \mathbf{W}_h\mathbf{h}_i$: $(2, 0)$, $(1, 1)$, $(2, 1)$.
2. tanh, then the dot product with $\mathbf{v}$ (the sum of the two entries): $\tanh 2 + \tanh 0 = 0.9640 + 0 = 0.9640$;
   $\tanh 1 + \tanh 1 = 0.7616 + 0.7616 = 1.5232$; $\tanh 2 + \tanh 1 = 1.7256$.
3. Softmax: $e^{0.964} = 2.622$, $e^{1.5232} = 4.587$, $e^{1.7256} = 5.616$, sum 12.825; $\boldsymbol{\alpha} = (0.2045, 0.3576,
   0.4379)$.
4. Context: $0.2045(1, 0) + 0.3576(0, 1) + 0.4379(1, 1) = (0.6424, 0.7955)$.

**With position 3 as padding:** its score becomes $-\infty$, so the softmax runs over the first two:
$2.622/(2.622 + 4.587) = 0.3637$ and $0.6363$; weight 0 on position 3; context $(0.3637, 0.6363)$. Left unmasked, that
padding position would have taken 44% of the weight.

**Dot product:** $\mathbf{s}\cdot\mathbf{h}_i = 1, 0, 1$; softmax $(e, 1, e)/(2e + 1) = (0.4223, 0.1554, 0.4223)$. **Scaled** by
$1/\sqrt{2}$: scores $(0.7071, 0, 0.7071)$, weights $(0.4011, 0.1978, 0.4011)$, flatter: dividing the scores pulls the
softmax towards uniform.

```text
== worked example by hand ==
W_s s + W_h h_i = [[2.0, 0.0], [1.0, 1.0], [2.0, 1.0]]
scores e_i = v . tanh(...) = [0.964, 1.5232, 1.7256]
weights alpha = softmax(e) = [0.2045, 0.3576, 0.4379]
context = sum_i alpha_i h_i = [0.6424, 0.7955]
with position 3 masked: alpha = [0.3637, 0.6363, 0.0], context = [0.3637, 0.6363]
dot-product scores s . h_i = [1.0, 0.0, 1.0], alpha = [0.4223, 0.1554, 0.4223]
scaled by 1/sqrt(H) = 1/sqrt(2): scores [0.7071, 0.0, 0.7071], alpha = [0.4011, 0.1978, 0.4011]
```

## Key plot

![Left: exact match on reversal against input length from 4 to 24 digits. The E2.3 model without attention falls from 1.0 to 0 by length 15; the three attention models (additive, dot, scaled dot) stay above 0.9 up to about 10 to 14 digits and end near 0.6 at 24. Middle: the attention map for reversing the 12-digit string 937468527593: a dark anti-diagonal, each output digit looking at one input position, shifted one position to the right of the mirrored digit. Right: the attention map for "thursday, december 23, 1976" written as 1976-12-23: the four year digits look at the year at the end of the input, the month digits look at "december", the day digits at "23"](img/e2_4_attention.png)

Left: the bottleneck curve flattens; attention moves the cliff from about 8 digits to past 20. Middle and right: the
alignments the model found on its own. The reversal map is an anti-diagonal shifted by one position (explained below).

## From scratch in PyTorch

The attention module, with an assertion on every shape. `kind` switches between the three scores:

```python
def forward(self, s, enc, keys, mask):              # s (B, H), enc (B, S, H), keys (B, S, A), mask (B, S)
    B, S, H = enc.shape
    if self.kind == "additive":
        e = self.v(torch.tanh(self.W_s(s)[:, None, :] + keys)).squeeze(-1)    # (B, S)
    else:
        e = torch.bmm(enc, s[:, :, None]).squeeze(-1)                         # (B, S): s . h_i
        if self.kind == "scaled":
            e = e / math.sqrt(H)
    e = e.masked_fill(~mask, float("-inf"))         # padding -> weight 0
    alpha = torch.softmax(e, dim=-1)                # (B, S), rows sum to 1
    ctx = torch.bmm(alpha[:, None, :], enc).squeeze(1)                        # (B, H)
    return ctx, alpha
```

`keys = self.W_h(enc)` is computed once in `start()`, when the encoder has run; the mask is built from the lengths,
`torch.arange(S)[None, :] < src_len[:, None]`, never from the token ids. One decoder step reads a fresh context first:

```python
ctx, alpha = self.attn(s, enc, keys, mask)                  # look back at every encoder position
s = self.cell(torch.cat([self.emb(y_prev), ctx], dim=-1), s)
logits = self.out(torch.cat([s, ctx], dim=-1))
```

```text
== from scratch: additive attention with a padding mask ==
encoder outputs (64, 28, 128), mask (64, 28), decoder state (64, 128)
-> context (64, 128), alpha (64, 28); rows sum to 1: True; weight on padding: 0.0
logits (64, 11, 59)
parameters: without attention 184,955, with additive attention 225,403
```

Additive attention adds $\mathbf{W}_s$, $\mathbf{W}_h$ (128 × 128 each) and $\mathbf{v}$ (128): 32,896 parameters, plus 7,552 for
the wider output layer. Dot-product scoring adds no parameters at all.

## With PyTorch: training and comparison

The data, the encoder, teacher forcing and greedy decoding are E2.3's, copied into the lab. Same seed, same data, same
epochs (6 for reversal, 3 for dates), with and without attention:

```text
== training with and without attention: reversal 6 epochs, dates 3 ==
reversal, no attention, epoch 1: train loss 2.0526, test exact match 0.0485
reversal, no attention, epoch 2: train loss 1.3100, test exact match 0.1345
reversal, no attention, epoch 3: train loss 1.0151, test exact match 0.1590
reversal, no attention, epoch 4: train loss 0.8771, test exact match 0.2385
reversal, no attention, epoch 5: train loss 0.7846, test exact match 0.2670
reversal, no attention, epoch 6: train loss 0.7090, test exact match 0.2930
reversal, additive, epoch 1: train loss 1.6339, test exact match 0.1735
reversal, additive, epoch 2: train loss 0.8187, test exact match 0.4605
reversal, additive, epoch 3: train loss 0.3120, test exact match 0.7195
reversal, additive, epoch 4: train loss 0.1552, test exact match 0.7815
reversal, additive, epoch 5: train loss 0.1153, test exact match 0.9190
reversal, additive, epoch 6: train loss 0.1120, test exact match 0.8940
dates, additive, epoch 1: train loss 0.7822, test exact match 0.7825
dates, additive, epoch 2: train loss 0.0172, test exact match 1.0000
dates, additive, epoch 3: train loss 0.0011, test exact match 1.0000
```

The no-attention model reproduces E2.3's numbers exactly (same code, same seed). With attention, reversal reaches 89%
(against 29%) and dates reach 100% after 2 epochs instead of 99.75% after 3. The dip from 0.919 to 0.894 in epoch 6 is
noise in the training run, not a trend to read into.

```text
== dot-product and scaled dot-product scoring ==
reversal, dot, epoch 1: train loss 1.6868, test exact match 0.1010
reversal, dot, epoch 2: train loss 0.6049, test exact match 0.4610
reversal, dot, epoch 3: train loss 0.4121, test exact match 0.6330
reversal, dot, epoch 4: train loss 0.2942, test exact match 0.8435
reversal, dot, epoch 5: train loss 0.1737, test exact match 0.8375
reversal, dot, epoch 6: train loss 0.1695, test exact match 0.8315
reversal, scaled dot, epoch 1: train loss 1.7588, test exact match 0.0930
reversal, scaled dot, epoch 2: train loss 0.7114, test exact match 0.3345
reversal, scaled dot, epoch 3: train loss 0.2361, test exact match 0.7175
reversal, scaled dot, epoch 4: train loss 0.0959, test exact match 0.7920
reversal, scaled dot, epoch 5: train loss 0.0572, test exact match 0.9365
reversal, scaled dot, epoch 6: train loss 0.0590, test exact match 0.9010
attention parameters: additive 32,896, dot 0
```

All three scores work. Scaled dot (0.901) and additive (0.894) end level; unscaled dot is a little behind (0.832) with
a higher training loss. One seed and one task cannot rank them reliably (an exercise-sized difference), but the result
matches the standard finding: a parameter-free dot product is enough when the query and keys live in a space the
model can shape, and scaling helps it train. The dot-product versions are also cheaper: 50 s against 85 s here.

**Accuracy against length**, all four models on the same 200 strings per length that E2.3 used:

```text
== accuracy against input length (reversal) ==
length:                  4     5     6     7     8     9    10    11    12    13    14    15    16    17    18    19    20    21    22    23    24
no attention (E2.3)   1.00  0.96  0.90  0.79  0.64  0.51  0.35  0.15  0.11  0.05  0.02  0.01  0.00  0.00  0.01  0.00  0.00  0.00  0.00  0.00  0.00
additive              0.99  0.99  0.98  0.98  0.98  0.97  0.98  0.96  0.94  0.94  0.96  0.94  0.92  0.90  0.86  0.84  0.82  0.79  0.70  0.73  0.63
dot                   0.99  0.97  0.96  0.91  0.88  0.93  0.92  0.84  0.85  0.86  0.81  0.84  0.78  0.78  0.80  0.82  0.75  0.72  0.73  0.68  0.59
scaled dot            0.97  0.98  0.97  0.96  0.99  0.96  0.95  0.95  0.94  0.91  0.93  0.87  0.83  0.83  0.87  0.81  0.82  0.78  0.78  0.74  0.60
```

At 12 digits: 0.11 without attention, 0.94 with it. The attention curves still slope down at the far end, for a
different reason: to write output digit $j$ the decoder must also keep track of *where* it is (which position to look
at next), and that counter lives in its own recurrent state, which is harder to keep exact over 24 steps. Exact match
is also harsh: at 24 digits, one slip in 24 fails the whole string.

**Attention maps.** The first 12-digit test string the additive model reverses correctly, and a date:

```text
== attention maps ==
reversal 937468527593 -> 395725864739
output step j looks most at input position: [12, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2]
the mirrored positions would be:            [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
mean weight on the mirrored position 0.108; on the position just after it 0.897
date 'thursday, december 23, 1976' -> 1976-12-23
  output  1 '1': top-3 input positions ['9', '7', '6'], weight 1.00
  output  2 '9': top-3 input positions ['9', '7', '6'], weight 1.00
  output  3 '7': top-3 input positions ['9', '7', '6'], weight 1.00
  output  4 '6': top-3 input positions ['9', '7', '6'], weight 1.00
  output  5 '-': top-3 input positions [' ', '1', '6'], weight 0.79
  output  6 '1': top-3 input positions ['c', 'e', ' '], weight 0.61
  output  7 '2': top-3 input positions ['e', 'm', 'b'], weight 0.92
  output  8 '-': top-3 input positions ['2', ',', ' '], weight 0.63
  output  9 '2': top-3 input positions ['2', ',', ' '], weight 0.85
  output 10 '3': top-3 input positions ['3', ',', ' '], weight 0.99
dates with attention: test exact match 1.0000
```

**Reading the reversal map.** Output digit $j$ should copy input digit $S + 1 - j$. The model puts 90% of its weight one
position to the *right* of that, on $\mathbf{h}_{S+2-j}$. That is not a mistake: the encoder reads left to right, so
$\mathbf{h}_{i+1}$ has just read $x_{i+1}$ and still remembers $x_i$, the digit before it. Looking at $\mathbf{h}_{i+1}$ and
writing "the previous digit" is a solution that works, and the model found it. The lesson: an attention weight says
*which state* was read, and a state is a summary of a neighbourhood, not one input token. A **bidirectional** encoder
(one RNN reading left to right, one right to left, states concatenated) makes $\mathbf{h}_i$ centred on position $i$; that
is what Bahdanau et al. used.

**Reading the date map.** The year's four digits look at the year at the end of the input (with weight 1.00 on its
last three characters, which by the same argument also cover the "1" before them). The month "12" looks at "december"
(the letters "e", "m", "b": the model reads the name, not a number), the day at "23". Nobody labelled these alignments.
Note the separators and `<eos>` look at weaker, more spread-out positions: they do not depend on any particular input
character.

## In practice

- **When to use it:** whenever a decoder needs information from a variable-length input: every encoder–decoder model
  since 2015 uses attention, and transformers (F1) are built from it. For a plain RNN encoder–decoder in 2026 there is
  little reason to skip attention: it costs one extra matrix multiply per step.
- **Failure modes:**
  - *No mask:* padding positions get weight, so the output for an input depends on how long the *other* inputs in its
    batch are (exercise 2). Symptom: different predictions for the same input in different batches, or at batch size 1.
  - *Mask after the softmax:* zeroing padding weights after normalizing leaves rows that sum to less than 1; mask the
    scores, before the softmax.
  - *A fully masked row:* softmax of all $-\infty$ is `nan`, and the `nan` spreads through the whole batch. Happens with
    empty inputs; guard against them.
  - *Mask built from token ids* (`ids != pad_id`) when a real token can share the id; build it from lengths (E1.1).
  - *Shape bugs with `bmm`:* `(B, S, H) @ (B, H, 1)` and `(B, 1, S) @ (B, S, H)`; a transposed context still has the right
    number of elements and silently trains to something worse. Assert shapes.
  - *Reading attention maps as explanations:* a weight shows which state was read, and states mix neighbours (the
    shifted reversal map); different weight patterns can give the same output. Attention maps are a debugging aid, not
    proof of why a model decided something.
- **Defaults that work:** scaled dot-product scoring; masks from lengths, applied to the scores with `-inf` (or a large
  negative number in fp16, C4.2); keys precomputed once per input; a bidirectional encoder when the whole input is
  available; check that each row of weights sums to 1 and padding gets 0.

## Exercises

Save your work to `my-work/E/e2_4_bahdanau_attention.md` (and `.py`) and ask for a review.

1. **By hand:** encoder states $\mathbf{h}_1 = (2, 0)$, $\mathbf{h}_2 = (0, 2)$, $\mathbf{h}_3 = (1, 1)$, $\mathbf{h}_4 = (0, 0)$ (padding),
   decoder state $\mathbf{s} = (0, 1)$. (a) Dot-product attention without a mask: scores, weights, context. (b) The same with
   position 4 masked. (c) Additive attention with $\mathbf{W}_s = \mathbf{W}_h = \mathbf{I}_2$, $\mathbf{v} = (1, -1)$ and position 4
   masked. (d) If the entries of $\mathbf{q}$ and $\mathbf{k}$ are independent with mean 0 and variance 1 and $d = 64$, what is
   the standard deviation of $\mathbf{q}^\top\mathbf{k}$ and of $\mathbf{q}^\top\mathbf{k}/\sqrt{d}$? For two scores 16 apart, what
   is the larger one's softmax weight (2 positions), before and after scaling (scaled, they are 2 apart)?
2. **Code:** (a) **Remove the mask** from the lab's attention (keep everything else), train on reversal as the lab
   does, and find the bug it causes. Hint: decode each of 200 test strings of length 6 twice, once in a batch with only
   other length-6 strings and once in a batch padded to 24 by a long string; count how often the outputs differ, and
   compare with the masked model. Explain the mechanism, and why the training loss alone does not reveal it. (b)
   Implement Luong's "general" score $e_i = \mathbf{s}^\top\mathbf{W}\mathbf{h}_i$ with $\mathbf{W}$ `(H, H)`, train it on reversal, and
   add it to the length plot.
3. **Think:** A colleague says: "Transformers are just attention, so let's delete both GRUs from this model and keep
   only the attention." What breaks if you literally do that (think about order, and about what the decoder knows of
   its own previous outputs)? What does a transformer add to make it work, and why does the result train much faster
   on a GPU? Separately, a product manager wants to show attention heatmaps to customers as "why the model decided
   this". What do you tell them, using what you saw in this lab?

## Takeaways

1. Attention keeps every encoder state; at each output step it scores them, softmaxes the scores into weights, and
   reads $\mathbf{c}_t = \sum_i\alpha_{t,i}\mathbf{h}_i$, a context that changes with every step.
2. Additive scores $\mathbf{v}^\top\tanh(\mathbf{W}_s\mathbf{s} + \mathbf{W}_h\mathbf{h}_i)$, dot $\mathbf{s}^\top\mathbf{h}_i$, scaled dot
   $\mathbf{s}^\top\mathbf{h}_i/\sqrt{d}$ all work (0.89, 0.83, 0.90 on reversal); the scaling keeps the scores' spread near 1
   so the softmax is not saturated.
3. Mask padding by setting its scores to $-\infty$ *before* the softmax; build the mask from lengths.
4. Attention removes the bottleneck: reversal at 12 digits goes from 0.11 to 0.94 exact match; dates reach 100%.
5. Attention maps show learned alignments (an anti-diagonal for reversal, the year read from the year), but a weight
   picks a *state*, which summarizes a neighbourhood: useful for debugging, not proof. Transformers keep the attention
   and drop the recurrence, which makes them parallel.

**What builds on this:** [F1.1](../F/f1_1_self_attention.md) (self-attention: queries, keys and values from the same
sequence, scaled dot product, causal mask); [F1.2](../F/f1_2_transformer_block.md) (positional encodings, because
attention ignores order); [F2.1](../F/f2_1_bert_gpt_t5.md) (cross-attention in encoder–decoder transformers is this
lesson's attention); [F2.5](../F/f2_5_efficient_attention.md) (the cost of attention at long lengths).

**References:** D. Bahdanau, K. Cho, Y. Bengio, "Neural Machine Translation by Jointly Learning to Align and
Translate", ICLR 2015, arXiv:1409.0473 (VERIFY). M.-T. Luong, H. Pham, C. D. Manning, "Effective Approaches to
Attention-based Neural Machine Translation", EMNLP 2015, arXiv:1508.04025 (VERIFY). A. Vaswani et al., "Attention Is
All You Need", NeurIPS 2017, arXiv:1706.03762 (VERIFY; read in F1.1). S. Jain, B. C. Wallace, "Attention is not
Explanation", NAACL 2019, arXiv:1902.10186 (VERIFY).
