# Answer notes: Attention Is All You Need (Vaswani et al., 2017)

Guide: [`papers/2017_attention_is_all_you_need.md`](../../papers/2017_attention_is_all_you_need.md). The answers follow
the paper's section, equation and table numbers in arXiv 1706.03762 (the later revisions keep the same structure);
notation as in F1.1 and F1.2. Numbers quoted from the paper should be checked against the PDF (VERIFY): they orient a
review, they are not to be memorized. When reviewing a learner's answers, check the reasoning, not the wording.

## 1. Encoder and decoder layers (Section 3.1, Figure 1)

An **encoder layer** has two sub-layers: multi-head self-attention, then a position-wise feed-forward network. A
**decoder layer** has three: masked multi-head self-attention, multi-head attention over the encoder's output
(encoder–decoder attention), then the feed-forward network. Each sub-layer is wrapped as
$\operatorname{LayerNorm}(\mathbf{x} + \operatorname{Sublayer}(\mathbf{x}))$: the residual addition first, then the
normalization. That is **post-LN** in F1.2's terms: the LayerNorm sits on the residual path. The base model uses
$N = 6$ layers in each stack and $d_{\text{model}} = 512$ for every sub-layer output and embedding, so the residual
additions always add vectors of the same width.

**What a strong answer adds:** the post-LN placement is why the paper needs its warmup (question 7); the learner's
F1.2 lab showed a 12-block post-LN model stalling without one.

## 2. Why scale by $1/\sqrt{d_k}$ (Section 3.2.1 and footnote 4)

The authors observe that for small $d_k$ additive and dot-product attention perform similarly, but additive attention
outperforms *unscaled* dot-product attention for larger $d_k$. Their explanation: for large $d_k$ the dot products grow
large in magnitude, pushing the softmax into regions with extremely small gradients. The footnote gives the argument:
if the components of $\mathbf{q}$ and $\mathbf{k}$ are independent with mean 0 and variance 1, then $\mathbf{q}\cdot\mathbf{k} =
\sum_{i=1}^{d_k} q_i k_i$ has mean 0 and variance $d_k$. Dividing by $\sqrt{d_k}$ restores unit variance.

Why additive attention suffers less: its score is $\mathbf{v}^\top\tanh(\cdot)$, and the $\tanh$ bounds each component to
$[-1, 1]$, so the score's scale is controlled by $\mathbf{v}$ rather than growing with the dot product's dimension. The F1.1
lab measured the effect: unscaled at $d_k = 256$, the scores' standard deviation was 15.9 and 45% of rows put more than
99% of their weight on one key.

## 3. Multi-head attention (Section 3.2.2)

$$\operatorname{MultiHead}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h)\,\mathbf{W}^O, \qquad
\text{head}_i = \operatorname{Attention}(\mathbf{Q}\mathbf{W}_i^Q, \mathbf{K}\mathbf{W}_i^K, \mathbf{V}\mathbf{W}_i^V).$$

Base model: $h = 8$, $d_k = d_v = d_{\text{model}}/h = 64$. Shapes: $\mathbf{W}_i^Q, \mathbf{W}_i^K$ `(512, 64)`, $\mathbf{W}_i^V$
`(512, 64)`, $\mathbf{W}^O$ `(h·d_v, d_model)` = `(512, 512)`. Stacking the eight $\mathbf{W}_i^Q$ side by side gives one
`(512, 512)` matrix, which is how F1.1's code stores them.

Cost: each head works in 64 dimensions instead of 512, so the eight heads together do about the same multiply-adds as
one 512-wide head (the projections are the same total size; the score computation is $h$ times $T^2 d_k = T^2
d_{\text{model}}$). What changes is that the model computes eight different weightings per position instead of one;
the paper argues a single head would average away the ability to attend to different representation subspaces at
different positions.

## 4. The three uses of attention (Section 3.2.3)

1. **Encoder–decoder attention**: queries from the previous decoder layer; keys and values from the encoder's output.
   Every decoder position can attend to every input position: the E2.4 mechanism.
2. **Encoder self-attention**: queries, keys and values all from the previous encoder layer; every position attends to
   every position of the input (padding aside).
3. **Decoder self-attention**: each position attends to positions up to and including itself.

The third needs the mask. It is implemented inside scaled dot-product attention by setting to $-\infty$ every input of
the softmax that corresponds to an illegal (future) connection, so those weights become 0. It is needed because the
decoder is auto-regressive: at inference it generates one token at a time and the future does not exist yet; in
training the whole target sequence is fed at once (teacher forcing), so without the mask position $t$ could read the
token it is supposed to predict. The paper also notes the output embeddings are offset by one position, so the
prediction for position $i$ depends only on outputs before $i$.

## 5. Embeddings, weight sharing and positional encoding (Sections 3.4–3.5)

The same weight matrix is shared between the two embedding layers (source and target, with a shared BPE vocabulary)
and the pre-softmax linear transformation (weight tying, F1.4), and in the embedding layers the weights are multiplied
by $\sqrt{d_{\text{model}}}$.

$$PE_{(pos, 2i)} = \sin\!\left(pos / 10000^{2i/d_{\text{model}}}\right), \qquad PE_{(pos, 2i+1)} = \cos\!\left(pos / 10000^{2i/d_{\text{model}}}\right).$$

The wavelengths form a geometric progression from $2\pi$ to $10000\cdot2\pi$. The authors chose sinusoids because
they hypothesized it would let the model attend by relative positions easily, since for any fixed offset $k$,
$PE_{pos+k}$ is a linear function of $PE_{pos}$ (a rotation of each sine/cosine pair, as in F1.2), and because it may
let the model extrapolate to sequences longer than those seen in training. Learned positional embeddings gave nearly
identical results (Table 3, row E).

**What a strong answer adds:** the extrapolation hope did not hold up well in practice for absolute encodings; it is
one reason relative schemes and RoPE replaced them. And the $\sqrt{d_{\text{model}}}$ factor matters because the
embeddings and the encodings (entries in $[-1, 1]$) are added: the scaling sets their relative size. GPT-2 does not use
it.

## 6. Why self-attention (Section 4, Table 1)

With $n$ the sequence length, $d$ the representation width and $k$ the convolution kernel size (the paper's notation):

| Layer | Complexity per layer | Sequential operations | Maximum path length |
|---|---|---|---|
| Self-attention | $O(n^2 \cdot d)$ | $O(1)$ | $O(1)$ |
| Recurrent | $O(n \cdot d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional | $O(k \cdot n \cdot d^2)$ | $O(1)$ | $O(\log_k n)$ |

(The table also has a restricted self-attention row with neighbourhood size $r$: $O(r \cdot n \cdot d)$, $O(1)$, $O(n/r)$.)

Self-attention is cheaper per layer than a recurrent layer when $n^2 d < n d^2$, i.e. **when $n < d$**. For
sentence-level translation, sentences are tens of tokens (word-piece or BPE) and $d = 512$ or more, so $n \ll d$ was
the common case. Beyond cost, the $O(1)$ sequential operations are what make training parallel, and the $O(1)$ path
length means a signal between two distant positions passes through one attention step instead of $n$ recurrent steps,
which the authors argue makes long-range dependencies easier to learn.

**What a strong answer adds:** for long contexts ($n$ in the thousands, larger than $d$) the comparison flips, and the
$n^2$ term is the reason for F2.5's efficient-attention methods.

## 7. The learning-rate schedule (Section 5.3, Equation 3)

$$\text{lrate} = d_{\text{model}}^{-0.5}\cdot\min\!\left(\text{step\_num}^{-0.5},\ \text{step\_num}\cdot\text{warmup\_steps}^{-1.5}\right),$$

with $\text{warmup\_steps} = 4000$ and Adam with $\beta_1 = 0.9$, $\beta_2 = 0.98$, $\epsilon = 10^{-9}$. For steps below
4,000 the second argument is smaller: the rate rises linearly. Above 4,000 the first is smaller: it decays as
$1/\sqrt{\text{step}}$. The two meet, and the rate peaks, at step 4,000: $512^{-0.5} \cdot 4000^{-0.5} = 0.04419 \cdot
0.01581 \approx 7.0\times10^{-4}$.

Compared with F1.4: both warm up linearly; the paper then decays as an inverse square root, which never reaches a
floor and does not depend on knowing the total number of steps in advance, while F1.4's cosine decays to 10% at a
planned final step. The paper's scaling by $d_{\text{model}}^{-0.5}$ lowers the peak for wider models, an early version of
the rule that larger models need smaller learning rates.

## 8. Model variations (Section 6.2, Table 3)

Table 3 varies the base model one factor at a time and reports development-set BLEU and perplexity on English-to-German
(newstest2013):

- **(A) Heads at constant computation** ($h$ varied, $d_k = d_v = d_{\text{model}}/h$): a single head is clearly worse
  (about 0.9 BLEU below the best setting), and quality also drops off with too many heads (32 heads of width 16).
- **(B) Smaller $d_k$** hurts quality, which the authors read as a sign that determining compatibility is not easy and
  a more sophisticated compatibility function than the dot product might help.
- **(C) and (D)**: bigger models are better, and dropout is very helpful in avoiding overfitting.
- **(E)**: replacing the sinusoidal encoding with learned positional embeddings gives nearly identical results to the
  base model.

Exact BLEU numbers: read them from the table (VERIFY); the learner's answer should get the directions right, not the
decimals.
