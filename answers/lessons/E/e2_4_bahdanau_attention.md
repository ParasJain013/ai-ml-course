# Answer key: E2.4 Bahdanau attention: why the fixed-size bottleneck fails

Lesson: [`lessons/E/e2_4_bahdanau_attention.md`](../../../lessons/E/e2_4_bahdanau_attention.md)

## Exercise 1 (by hand)

**Solution.** Checked in the first cell of [`e2_4_bahdanau_attention_ex2.py`](e2_4_bahdanau_attention_ex2.py).

(a) Dot product, no mask. Scores $\mathbf{s}^\top\mathbf{h}_i = (0, 2, 1, 0)$. Softmax: $e^0 = 1$, $e^2 = 7.389$, $e^1 = 2.718$, $e^0 = 1$,
sum 12.107: weights **(0.0826, 0.6103, 0.2245, 0.0826)**. Context $0.0826(2, 0) + 0.6103(0, 2) + 0.2245(1, 1) + 0.0826(0, 0) = $
**(0.3897, 1.4451)**. The padding position gets as much weight as $\mathbf{h}_1$, and its zero vector pulls the context
towards 0.

(b) Masked: scores $(0, 2, 1, -\infty)$, sum $1 + 7.389 + 2.718 = 11.107$: weights **(0.0900, 0.6652, 0.2447, 0)**, context
**(0.4248, 1.5752)**. The real weights are renormalized among themselves.

(c) Additive with $\mathbf{W}_s = \mathbf{W}_h = \mathbf{I}$: $e_i = \mathbf{v}^\top\tanh(\mathbf{s} + \mathbf{h}_i)$ with $\mathbf{v} = (1, -1)$:

- $\mathbf{h}_1$: $\tanh(2, 1) = (0.9640, 0.7616)$, $e_1 = 0.2024$
- $\mathbf{h}_2$: $\tanh(0, 3) = (0, 0.9951)$, $e_2 = -0.9951$
- $\mathbf{h}_3$: $\tanh(1, 2) = (0.7616, 0.9640)$, $e_3 = -0.2024$
- $\mathbf{h}_4$: masked, $-\infty$

Weights **(0.5079, 0.1534, 0.3388, 0)**, context **(1.3545, 0.6455)**. With these (arbitrary) parameters the additive score
prefers $\mathbf{h}_1$ while the dot product preferred $\mathbf{h}_2$: the score function, and its learned parameters, define
what "relevant" means.

(d) $\mathbf{q}^\top\mathbf{k} = \sum_{j=1}^{64} q_j k_j$; each term has mean 0 and variance $\operatorname{Var}(q_j)\operatorname{Var}(k_j) = 1$, and the
terms are independent, so the variance is 64: standard deviation **8**. Divided by $\sqrt{64} = 8$: standard deviation **1**.
Two positions with scores 16 apart: the larger weight is $\frac{1}{1 + e^{-16}} = \sigma(16) = $ **0.9999999**; 2 apart:
$\sigma(2) = $ **0.881**. Unscaled, the softmax is saturated: the gradient through it is about $\alpha(1 - \alpha) \approx 10^{-7}$,
so the scores barely learn.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Scores, weights and context, and the remark that padding takes weight | 3 |
| (b) Masked weights renormalized over the real positions, context | 2 |
| (c) Additive scores with $\tanh$ applied elementwise before $\mathbf{v}^\top$; weights and context | 3 |
| (d) Variance of a sum of independent products, $\sqrt d$ scaling, both softmax weights | 3 |
| Any remark connecting (d) to saturated softmax gradients | 1 |

**Likely mistakes:**

- (b) Setting the masked weight to 0 *after* the softmax without renormalizing (weights then sum to 0.917).
- (c) Computing $\tanh(\mathbf{v}^\top(\mathbf{s} + \mathbf{h}_i))$, i.e. the tanh after the dot with $\mathbf{v}$.
- (d) Saying the standard deviation is 64 (that is the variance), or dividing by $d$ instead of $\sqrt d$.

## Exercise 2 (code)

**Solution:** [`e2_4_bahdanau_attention_ex2.py`](e2_4_bahdanau_attention_ex2.py). (a) adds a `use_mask` flag to the
lab's attention module (both models start from the same weights, since the mask has no parameters). (b) adds the kind
`"general"`: `keys = W(enc)` once per input, then `e = bmm(keys, s)`, the same code path as the dot product.

```text
additive, masked: exact match 0.980 alone, 0.980 next to a 24-digit string; outputs that differ 0/200; mean attention weight on padding 0.000
additive, NO mask: exact match 0.980 alone, 0.980 next to a 24-digit string; outputs that differ 5/200; mean attention weight on padding 0.023
additive, masked: test exact match (lengths 4-24 mixed) 0.8940
additive, NO mask: test exact match (lengths 4-24 mixed) 0.8925

length:                4     5     6     7     8     9    10    11    12    13    14    15    16    17    18    19    20    21    22    23    24
additive, masked    0.99  0.99  0.98  0.98  0.98  0.97  0.98  0.96  0.94  0.94  0.96  0.94  0.92  0.90  0.86  0.84  0.82  0.79  0.70  0.73  0.63
general             0.99  0.98  0.96  0.95  0.93  0.94  0.96  0.87  0.90  0.92  0.89  0.83  0.79  0.80  0.80  0.71  0.69  0.69  0.59  0.52  0.49
```

Training logs: masked final train loss 0.1120, unmasked 0.2098; general score test exact match 0.8285 after 6 epochs
(0.8655 after epoch 5).

**(a) Reading it.** Without the mask, the same 6-digit string gets a different output in 5 of 200 cases depending on
whether its batch contained a 24-digit string. The masked model: 0 of 200, as it must. The mechanism: the packed
encoder outputs zero vectors at padded positions; an unmasked additive score gives each of them
$\mathbf{v}^\top\tanh(\mathbf{W}_s\mathbf{s} + \mathbf{W}_h\mathbf{0}) = \mathbf{v}^\top\tanh(\mathbf{W}_s\mathbf{s})$, a finite score, so after the softmax
they take weight away from the real positions (2.3% on average here) and mix zeros into the context. How much depends
on how many padded positions there are, which depends on the *other* strings in the batch. The model learned to give
padding low scores (training batches of 64 random lengths are almost always padded to about 24), so the effect is small
and the exact match happens to be equal; that is what makes it dangerous: a silent, batch-dependent result that shows
up as rare unreproducible differences in production (a request served alone vs in a batch). The training loss cannot
reveal it: it is an average over batches that all contain padding, so it measures how well the model copes with
padding, not whether its output is *invariant* to it. (The unmasked loss was higher, 0.21 vs 0.11, but one seed, and
nothing in that number says "batch-dependent".) Only an invariance test like this one finds it, which is why it belongs
in a test suite.

**(b) Reading it.** The general score learned more slowly and less well than the additive one on this budget (0.8285
vs 0.894; at length 24, 0.49 vs 0.63), and its epoch-to-epoch accuracy was noisier (0.8655 then 0.8285). It has
$H^2 = 16{,}384$ attention parameters, the same order as additive. Scores of the form $\mathbf{s}^\top\mathbf{W}\mathbf{h}$ are
unbounded (no tanh), so with $H = 128$ they can grow large and saturate the softmax early, the same problem the
$\sqrt d$ scaling addresses; dividing by $\sqrt H$ or a lower learning rate would be the first things to try. With one
seed and 6 epochs, the conclusion is "general did not beat additive here", not "general is worse".

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Mask removed and nothing else changed; trained as in the lab | 2 |
| (a) The batch-composition test (alone vs padded to 24) for both models, with counts | 3 |
| (a) Mechanism: zero vectors still get finite scores; weight depends on padding count | 2 |
| (a) Why the training loss does not reveal it (averages over padded batches; invariance not tested) | 2 |
| (b) Correct general score with shapes, keys precomputed | 2 |
| (b) Length curve next to the additive one, and an honest reading with the noise level | 3 |

**Likely mistakes:**

- (a) Comparing exact match only: it is equal here, and the bug looks absent.
- (a) Testing with batches where every string is padded to the same length in both conditions (no difference to find).
- (a) Removing packing as well as the mask, so the padded encoder outputs are no longer zero: a second change that
  confounds the first.
- (b) `W` applied to $\mathbf{s}$ in one place and to $\mathbf{h}$ in another (equivalent only with the transpose), or forgetting to
  precompute `W(enc)` (correct but slower).

## Exercise 3 (think)

**Strong answer:** Deleting both GRUs literally leaves embeddings and one attention layer. Two things break. (1)
*Order*: an attention-weighted average is the same whatever the order of the inputs; with embeddings alone, "123" and
"321" give the same set of vectors, so reversal is impossible. (2) *The decoder's state*: the query at each output step
was the decoder GRU's state, which encoded the position in the output and what had been written so far. Without it
every step asks the same question and gets the same answer. A transformer replaces what the GRUs provided: positional
encodings (order), self-attention over the input (each position's vector made contextual, the encoder GRU's job),
*masked* self-attention over the decoder's own previous tokens (its state), cross-attention to the input (exactly the
Bahdanau step, as Q/K/V with scaled dot products), multiple heads, and per-position MLPs with residual connections and
layer normalization, stacked. It trains much faster on a GPU because nothing is recurrent: with teacher forcing and a
causal mask, all positions of a sequence are computed at once as large matrix multiplications, while an RNN must wait
for $\mathbf{h}_{t-1}$ before computing $\mathbf{h}_t$. (Generation is still token by token.)

To the product manager: attention weights say which encoder *states* the model read, not why it decided. In this lab
the reversal map was shifted by one: 90% of the weight sat on the position just after the digit being copied, because
a left-to-right encoder state also remembers the previous digit. A customer reading the heatmap would conclude the
model used the wrong digit, while the output was right. States mix information from their neighbours, and different
weight patterns can produce the same output, so heatmaps can be misleading as explanations. Use them internally as a
debugging aid; if customers need explanations, validate any method with perturbation tests (remove or change the
highlighted input and check that the output changes as claimed), and do not promise more than it shows.

**Weak answer:** "Removing the GRUs makes it a transformer, which is faster and better. Attention heatmaps show what
the model focuses on, so they are good explanations for customers."

**Why the weak one fails:** it misses that attention alone has no notion of order or decoder state, does not say what
a transformer adds, and treats attention weights as faithful explanations despite the lab's shifted map.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Order lost (permutation invariance) and decoder state lost, each explained | 3 |
| What a transformer adds (positions, self-attention, masked self-attention, cross-attention, MLP/residual/norm) | 3 |
| Why GPU training is faster (no recurrence, all positions in parallel under teacher forcing) | 2 |
| Heatmaps: the shifted map as evidence; debugging aid, not a faithful explanation; how to validate | 2 |

## Scoring

Total 36 pts. Pass ≥ 70% (26 pts). Topic ids to revisit for each lost criterion: attention, masks and scores (E2.4);
the encoder–decoder and its bottleneck (E2.3); variance of sums (A5.1); self-attention and the transformer block
(F1.1, F1.2); interpretability and its limits (B3.4).
