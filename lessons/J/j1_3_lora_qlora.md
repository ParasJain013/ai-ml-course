# J1.3 LoRA and QLoRA

**Core** · Part J, week J1 (course week 28) · ~3.5 h (including the LoRA paper) · Lab:
[`labs/J/j1_3_lora_qlora.py`](../../labs/J/j1_3_lora_qlora.py)

## Why it matters

Full fine-tuning (F3.1) trains every weight. For a 1B-parameter model that means about 16 GB just for weights,
gradients and optimizer state, before any activations, and a full copy of the model for every task you fine-tune.
Most teams cannot afford that, and do not need it. **LoRA** freezes the pretrained weights and trains a small
low-rank correction next to some of them: well under 1% of the parameters, an adapter file of a few megabytes, and
no extra latency once merged. **QLoRA** also stores the frozen model in 4 bits, so a model in the 0.5B–7B range can
be fine-tuned on one free T4 GPU. This is how most open-model fine-tuning is done today, it is how P9 runs, and
interviewers ask about it directly: what LoRA trains, how many parameters, why B starts at zero, what QLoRA adds,
and how much memory each option needs.

## Prerequisite check

- Can you say what the SVD of a matrix is and what a rank-$k$ approximation keeps? If not, revisit
  [A3.2](../A/a3_2_svd.md) and [B5.4](../B/b5_4_pca.md).
- Can you count the parameters of a linear layer and of a transformer block's attention projections? If not, revisit
  [F1.2](../F/f1_2_transformer_block.md).
- Do you know what SFT is, and why the loss is masked to the response? If not, revisit
  [F3.1](../F/f3_1_instruction_tuning.md).
- Can you say what AdamW stores per parameter, and what fp16/bf16 mixed precision is? If not, revisit
  [C3.1](../C/c3_1_optimizers.md) and [C4.2](../C/c4_2_mixed_precision.md).
- Do you remember absmax quantization and block-wise scales? If not, revisit
  [F3.4](../F/f3_4_open_models_cpu.md).

## Intuition

**The change is small, even when the model is big.** Take a pretrained model and fully fine-tune it on a new kind
of text. Every weight matrix $\mathbf{W}$ moves a little, to $\mathbf{W} + \Delta\mathbf{W}$. The lab looks at
$\Delta\mathbf{W}$ for one attention projection and takes its SVD (A3.2): almost all of the change lies along a
handful of directions. A matrix whose content lives in a few directions is close to a **low-rank** matrix, and a
rank-$r$ matrix of shape `(d_out, d_in)` can be written as a product $\mathbf{B}\mathbf{A}$ of a tall thin
`(d_out, r)` matrix and a short wide `(r, d_in)` one.

**So train only the product.** LoRA (Low-Rank Adaptation) keeps $\mathbf{W}$ frozen and learns $\mathbf{B}$ and
$\mathbf{A}$ directly. For a `(2304, 768)` projection with $r = 8$ that is $8 \times (768 + 2304) = 24{,}576$
numbers instead of $1{,}769{,}472$. Three details make it work in practice:

1. **$\mathbf{B}$ starts at zero**, so $\mathbf{B}\mathbf{A} = \mathbf{0}$ and the model at step 0 *is* the pretrained
   model. $\mathbf{A}$ starts small and random, otherwise nothing could ever move (the math section shows why).
2. **A scale $\alpha/r$** multiplies the update, so changing the rank does not mean re-tuning the learning rate.
3. **Merging.** After training, $\mathbf{W} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ is one ordinary matrix of the
   original shape. The merged model has exactly the base model's speed. Or keep the adapter separate and swap
   adapters per task on one base model.

> **Bridge:** an adapter is a patch file, and the base model is the release it applies to. A 30 MB diff against a
> 2 GB base is how you ship many variants: store the base once, keep one small patch per customer or task, apply the
> patch at load time (merge) or on the fly. **Where it breaks:** a code patch is exact and composable; two LoRA
> adapters trained separately do not simply add up to a model that does both tasks, and an adapter only fits the
> exact base weights it was trained against, including the quantized version (an adapter trained on a 4-bit base
> behaves slightly differently on the bf16 base).

**QLoRA** (Dettmers et al., 2023) attacks the remaining cost: the frozen weights themselves. In bf16 a 1B model's
weights take 2 GB. Stored in 4 bits they take about 0.5 GB. QLoRA adds three things:

1. **NF4 ("4-bit NormalFloat").** Weights are split into blocks of 64; each block is divided by its largest absolute
   value (absmax, F3.4) so it lies in $[-1, 1]$; each value is replaced by the nearest of 16 fixed levels. Instead of
   16 evenly spaced levels, NF4 places them at quantiles of a normal distribution: dense near zero, where most
   pretrained weights are, sparse in the tails.
2. **Double quantization.** Each block of 64 needs its own fp32 scale, which costs $32/64 = 0.5$ bits per weight.
   Quantizing those scales to 8 bits (with one fp32 per 256 of them) cuts that to about 0.13 bits.
3. **Paged optimizers.** When a long sequence makes GPU memory spike, the optimizer state is paged to CPU memory
   instead of crashing the run.

The adapters stay in 16-bit; the 4-bit weights are dequantized block by block for each matmul, and gradients flow
through them to $\mathbf{A}$ and $\mathbf{B}$. You train in 16-bit precision with a base model stored in 4 bits.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{W}$ | a frozen pretrained weight matrix (nn.Linear layout) | `(d_out, d_in)` |
| $\mathbf{x}$ | one input vector to that layer | `(d_in,)`; a batch is `(B, T, d_in)` |
| $r$ | the LoRA rank | int, $r \ll \min(d_{\text{in}}, d_{\text{out}})$ |
| $\mathbf{A}$ | the down-projection, trained | `(r, d_in)` |
| $\mathbf{B}$ | the up-projection, trained, initialized to $\mathbf{0}$ | `(d_out, r)` |
| $\alpha$ | the LoRA scaling hyperparameter; the update is multiplied by $s = \alpha/r$ | scalar |
| $\Delta\mathbf{W}$ | the update $s\,\mathbf{B}\mathbf{A}$ | `(d_out, d_in)` |
| $\mathbf{g}$ | the gradient of the loss with respect to the layer output, $\partial\mathcal{L}/\partial\mathbf{h}$ | `(d_out,)` |
| $\sigma_1 \ge \sigma_2 \ge \dots$ | singular values of $\Delta\mathbf{W}$ | — |

**The layer.** With $\mathbf{h}$ the output,

$$\mathbf{h} = \mathbf{W}\mathbf{x} + s\,\mathbf{B}\mathbf{A}\mathbf{x}, \qquad s = \frac{\alpha}{r}.$$

Compute it right to left: $\mathbf{A}\mathbf{x}$ is `(r,)`, then $\mathbf{B}(\mathbf{A}\mathbf{x})$ is `(d_out,)`.
That costs $r(d_{\text{in}} + d_{\text{out}})$ multiply-adds, never forming the `(d_out, d_in)` product. In code, with
rows as examples, `x @ A.T @ B.T`.

**Parameters.** Per adapted matrix, $r(d_{\text{in}} + d_{\text{out}})$ instead of $d_{\text{in}} d_{\text{out}}$.
LoRA saves only when $r < \frac{d_{\text{in}} d_{\text{out}}}{d_{\text{in}} + d_{\text{out}}}$, which for square
`(d, d)` matrices means $r < d/2$: always true in practice, but worth knowing why.

**Why $\mathbf{B} = \mathbf{0}$ and $\mathbf{A}$ random.** The gradients of the loss with respect to the two
matrices (C1.2's rule for $\mathbf{y} = \mathbf{M}\mathbf{z}$: the gradient with respect to $\mathbf{M}$ is the
outer product of the upstream gradient and the input) are

$$\frac{\partial\mathcal{L}}{\partial\mathbf{B}} = s\,\mathbf{g}\,(\mathbf{A}\mathbf{x})^\top \quad \texttt{(d\_out, r)},
\qquad \frac{\partial\mathcal{L}}{\partial\mathbf{A}} = s\,\mathbf{B}^\top\mathbf{g}\,\mathbf{x}^\top \quad
\texttt{(r, d\_in)}.$$

If both were zero, both gradients would be zero forever. With $\mathbf{B} = \mathbf{0}$ and $\mathbf{A}$ random,
$\mathbf{A}\mathbf{x} \ne \mathbf{0}$, so $\mathbf{B}$ gets a gradient at the first step; once $\mathbf{B} \ne
\mathbf{0}$, $\mathbf{A}$ trains too. And since $\Delta\mathbf{W} = \mathbf{0}$ at step 0, the model starts exactly at
the pretrained function.

**Merging.** $\mathbf{W}' = \mathbf{W} + s\,\mathbf{B}\mathbf{A}$ gives $\mathbf{W}'\mathbf{x} = \mathbf{W}\mathbf{x}
+ s\,\mathbf{B}\mathbf{A}\mathbf{x}$ for every $\mathbf{x}$: the same function, one matrix. (GPT-2 stores its
projections transposed, `(d_in, d_out)`, as a `Conv1D`; there you add $(s\,\mathbf{B}\mathbf{A})^\top$.)

**How low-rank is a real change?** For $\Delta\mathbf{W}$ with singular values $\sigma_1 \ge \sigma_2 \ge \dots$, the
squared Frobenius norm is $\lVert\Delta\mathbf{W}\rVert_F^2 = \sum_i \sigma_i^2$ (A3.2), and the best rank-$k$
approximation keeps the share

$$E_k = \frac{\sum_{i=1}^{k}\sigma_i^2}{\sum_i \sigma_i^2}.$$

A related single number is the **stable rank** $\lVert\Delta\mathbf{W}\rVert_F^2 / \sigma_1^2$: about 1 if one
direction dominates, much larger for an unstructured random matrix (for a random `(192, 64)` matrix, about 26, out of
a possible 64: even with no structure, the largest singular value stands somewhat above the rest).

**Memory for fine-tuning** (weights, gradients, AdamW state; activations not counted):

- Full fine-tuning: fp32 weights (4 bytes) + gradients (4) + AdamW's two moments (8) = **16 bytes per parameter**.
  Mixed precision (C4.2) keeps an fp32 master copy and fp32 moments, so it is also about 16.
- LoRA: the frozen base in bf16, **2 bytes per parameter**, no gradients or optimizer state for it; plus 16 bytes per
  *trainable* parameter.
- QLoRA: the frozen base in NF4 with double quantization, **4.127 bits ≈ 0.52 bytes per parameter**; plus 16 bytes
  per trainable parameter.

Bits per weight for block-wise 4-bit: $4$ for the code plus the block's scale spread over its 64 weights,
$4 + 32/64 = 4.5$; with the scales quantized to 8 bits and one fp32 constant per 256 scales,
$4 + 8/64 + 32/(64 \times 256) = 4.127$.

**NF4 levels.** Take the normal distribution's quantile function $\Phi^{-1}$ (scipy's `norm.ppf`): $\Phi^{-1}(q)$
is the value below which a share $q$ of a standard normal lies, so $\Phi^{-1}(0.5) = 0$ and $\Phi^{-1}(0.84) \approx
1$. NF4 takes 8 evenly spaced probabilities from 0.968 down towards 0.5 for the positive side, 7 for the negative side
(mirrored), and an exact zero, so that 0 is representable. It stops at 0.968 rather than 1 because $\Phi^{-1}(1)$ is
infinite. The 16 values are then divided by the largest so they span $[-1, 1]$. The lab computes them
this way and checks them against the table hard-coded in bitsandbytes.

## Worked example by hand

**One LoRA layer** with $d_{\text{in}} = 4$, $d_{\text{out}} = 3$, $r = 1$, $\alpha = 2$, so $s = \alpha/r = 2$:

$$\mathbf{W} = \begin{pmatrix} 1 & 0 & 2 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 \end{pmatrix},\
\mathbf{x} = \begin{pmatrix} 1 \\ 2 \\ 0 \\ 1 \end{pmatrix},\
\mathbf{A} = \begin{pmatrix} 1 & 0 & 1 & 0 \end{pmatrix},\
\mathbf{B} = \begin{pmatrix} 0.5 \\ 0 \\ -1 \end{pmatrix}\ \text{(after some training)}.$$

1. Base output: $\mathbf{W}\mathbf{x} = (1 \cdot 1 + 2 \cdot 0,\ 2 + 1,\ 1 + 2) = (1, 3, 3)$.
2. Cheap route: $\mathbf{A}\mathbf{x} = 1 \cdot 1 + 0 \cdot 2 + 1 \cdot 0 + 0 \cdot 1 = 1$ (a single number because
   $r = 1$). Then $s\,\mathbf{B}(\mathbf{A}\mathbf{x}) = 2 \times (0.5, 0, -1) \times 1 = (1, 0, -2)$.
3. Output: $(1, 3, 3) + (1, 0, -2) = (2, 3, 1)$.
4. The same through the full matrix: $\Delta\mathbf{W} = 2\,\mathbf{B}\mathbf{A} = 2 \begin{pmatrix} 0.5 & 0 & 0.5 & 0
   \\ 0 & 0 & 0 & 0 \\ -1 & 0 & -1 & 0 \end{pmatrix} = \begin{pmatrix} 1 & 0 & 1 & 0 \\ 0 & 0 & 0 & 0 \\ -2 & 0 & -2
   & 0 \end{pmatrix}$, and $\Delta\mathbf{W}\mathbf{x} = (1, 0, -2)$. Same answer; every row of $\Delta\mathbf{W}$ is
   a multiple of $\mathbf{A}$, which is what rank 1 means.
5. At initialization $\mathbf{B} = \mathbf{0}$ and the output is $\mathbf{W}\mathbf{x} = (1, 3, 3)$, unchanged.
6. Counting: the full $\Delta\mathbf{W}$ has $3 \times 4 = 12$ numbers; LoRA trains $r(d_{\text{in}} + d_{\text{out}})
   = 1 \times 7 = 7$. With $r = 2$ it would be 14, more than the full matrix: the break-even rank here is
   $12/7 = 1.71$. Real layers are large, so this never bites, but it shows where the saving comes from.

**GPT-2 small**, $r = 8$ on `c_attn` (the fused q, k, v projection, $768 \to 2304$) in all 12 layers:
$8 \times (768 + 2304) \times 12 = 8 \times 3072 \times 12 = 294{,}912$ trainable parameters, 0.24% of 124M.

**Memory for a 1B-parameter model** with 10M trainable adapter parameters: full $10^9 \times 16 = 16$ GB; LoRA
$10^9 \times 2 + 10^7 \times 16 = 2.16$ GB; QLoRA $10^9 \times 0.516 + 0.16 \times 10^9 = 0.68$ GB.

**One block of 4-bit quantization** (8 weights instead of 64, to fit on paper):
$\mathbf{w} = (0.02, -0.11, 0.05, 0.00, 0.07, -0.03, 0.01, -0.06)$. The absmax is $0.11$, so the scaled block is
$\mathbf{w}/0.11 = (0.18, -1, 0.45, 0, 0.64, -0.27, 0.09, -0.55)$.

- *Uniform int4* has levels $k/7$ for $k = -7, \dots, 7$. The first value $0.18 \times 7 = 1.27$ rounds to $k = 1$, so
  it is stored as $1/7 \times 0.11 = 0.0157$ (error $0.0043$). The seventh, $0.09 \times 7 = 0.64$, also rounds to 1:
  $0.0157$ for a true $0.01$.
- *NF4* has levels $(\dots, 0, 0.0796, 0.1609, 0.2461, \dots)$ near zero. $0.18$ is nearest to $0.1609$: stored as
  $0.1609 \times 0.11 = 0.0177$ (error $0.0023$). $0.09$ is nearest to $0.0796$: $0.0088$ for a true $0.01$.

NF4 has more levels where the weights are, so small weights, the common case, are stored more precisely.

```text
== worked example by hand ==
W x = tensor([1., 3., 3.])
delta W = (alpha/r) B A = 2 x B A =
tensor([[ 1.,  0.,  1.,  0.],
        [ 0.,  0.,  0.,  0.],
        [-2., -0., -2., -0.]])
cheap route: A x = 1; (alpha/r) B (A x) = tensor([ 1.,  0., -2.])
output W x + (alpha/r) B A x = tensor([2., 3., 1.])
with B = 0 (initialization) the output is W x = tensor([1., 3., 3.]): unchanged
trainable numbers: full delta W 12, LoRA r(d_in + d_out) = 1 x (4 + 3) = 7; with r = 2 it would be 14 > 12: LoRA only saves when r < d_in d_out / (d_in + d_out) = 1.71
GPT-2 small, r = 8 on c_attn (768 -> 2304) in 12 layers: 8 x (768 + 2304) x 12 = 294,912 trainable parameters
4-bit blocks of 64 with an fp32 scale each: 4 + 32/64 = 4.5 bits per weight; double quantization (8-bit scales, one fp32 per 256 of them): 4 + 8/64 + 32/(64 x 256) = 4.127 bits
1B-parameter model, full : 16.00 GB (10M trainable adapter parameters for LoRA and QLoRA; activations extra)
1B-parameter model, lora :  2.16 GB (10M trainable adapter parameters for LoRA and QLoRA; activations extra)
1B-parameter model, qlora:  0.68 GB (10M trainable adapter parameters for LoRA and QLoRA; activations extra)
```

(PyTorch prints `-0.` where $-2 \times 0 = -0.0$ in floating point; it equals zero.)

## Key plot

![Left: cumulative share of a full fine-tune's weight change held by the top k singular directions, rising to 92% at k = 8 out of 64, against 26% for a random matrix of the same shape; right: held-out code loss against LoRA rank 1 to 16, falling from 2.89 to 2.64, with the full fine-tune at 2.36 and the base model at 4.62](img/j1_3_lowrank_and_rank_sweep.png)

Left: the full fine-tune's change to one attention projection is concentrated: 8 of 64 directions hold 92% of it, a
random matrix of the same shape only 26%. That is the empirical reason LoRA works. Right: every rank closes most of the
gap between the base model (4.62, dotted line) and the full fine-tune (2.36, dashed). Loss keeps falling slowly with
rank, so on this task and this budget the full fine-tune still learns more.

## From scratch in PyTorch

**The setup.** F1.4's GPT, byte-level (a vocabulary of 256, so no tokenizer is needed), small enough for the laptop:
$d_{\text{model}} = 64$, 4 layers, 4 heads, a context of 64 bytes. It is "pretrained" on Shakespeare for 400 steps,
then adapted to a different kind of text: Python source code, 13 files from Python's own standard library (on disk
already, so nothing is downloaded).

```text
== part 1 data: Shakespeare, then Python source code ==
Shakespeare 1,115,394 bytes; Python source 231,621 bytes from 13 standard-library files (Python 3.12)
code sample: "             continue\n            elif s.startswith('-'):\n  "
base model: 220,544 parameters, 400 steps on Shakespeare
held-out loss: Shakespeare 2.3828, Python code 4.6218 nats/byte
~ pretraining: 32 ms per step
```

The base model has learned some Shakespeare (2.38 nats per byte) and is bad at code (4.62).

**Full fine-tune, then look at the change.** All 220,544 parameters train for 150 steps on code. Then
$\Delta\mathbf{W} = \mathbf{W}_{\text{after}} - \mathbf{W}_{\text{before}}$ for the second block's fused
query-key-value projection, shape `(192, 64)`, and its singular values:

```text
== full fine-tune, and how low-rank the change is ==
full fine-tune, 150 steps, all 220,544 parameters trained: code loss 2.3608, Shakespeare loss 2.8544
~ full fine-tune: 32 ms per step
delta W for blocks.1.attn.qkv.weight: shape (192, 64), rank at most 64
  top  1 singular directions hold  43.8% of the change (a random matrix of the same shape:  3.7%)
  top  4 singular directions hold  77.8% of the change (a random matrix of the same shape: 14.3%)
  top  8 singular directions hold  91.9% of the change (a random matrix of the same shape: 26.2%)
  top 16 singular directions hold  97.6% of the change (a random matrix of the same shape: 46.2%)
stable rank ||dW||_F^2 / s_1^2 = 2.3 (random matrix: 26.9)
```

One direction carries 44% of the change and eight carry 92%. The random matrix (same shape, same scale, no structure)
spreads its energy far more evenly. A stable rank of 2.3 against 26.9 says the same thing in one number. Note also the cost of
full fine-tuning: Shakespeare loss went from 2.38 to 2.85. The model got worse at what it knew (**catastrophic
forgetting**, a milder form of what F3.1 showed).

**The LoRA layer.** `LoRALinear` wraps any existing layer:

```python
class LoRALinear(nn.Module):
    def __init__(self, base_layer, r, alpha):
        ...                                   # freeze base_layer's parameters
        self.A = nn.Parameter(torch.empty(r, d_in)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(d_out, r))
        self.scale = alpha / r

    def forward(self, x):                     # x (..., d_in)
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T   # (..., d_out)
```

It calls the base layer for the frozen part, so it works for `nn.Linear` and for GPT-2's transposed `Conv1D` alike;
only `merge()` needs to know the layout. `A` is initialized the way `nn.Linear` and `peft` initialize weights (Kaiming
uniform, small values). `inject_lora(model, targets, r, alpha)` freezes the whole model, then replaces every submodule
whose name ends with a target (`attn.qkv`, `attn.proj`) by a `LoRALinear` around it.

```text
== from scratch: a LoRA layer ==
wrapped 8 layers; outputs before training equal the base model's exactly: True
trainable parameters: counted 12,288, formula sum of r(d_in + d_out) = 12,288 (5.6% of 220,544)
shapes in attn.qkv: A (8, 64), B (192, 8), scale alpha/r = 2.0
LoRA r = 8, 150 steps: code loss 2.6913, Shakespeare loss 2.8499
compare: base code loss 4.6218; full fine-tune 2.3608 (Shakespeare 2.8544); base Shakespeare 2.3828
~ LoRA: 25 ms per step vs full fine-tune 32 ms (a model this small is not compute-bound; the saving is in optimizer memory)
merged vs unmerged logits: max abs difference 2.4e-06 (< 1e-5): merge OK
```

Read it line by line. Wrapping changes nothing before training (B = 0), checked with exact equality. The trainable
count matches the formula: 4 layers × (qkv: $8 \times (64 + 192)$ + proj: $8 \times (64 + 64)$) $= 4 \times (2048 +
1024) = 12{,}288$. On a model this tiny that is still 5.6% of the parameters; on GPT-2 it is 0.24%, and on a 1B model
with $r = 8$ well under 1%. LoRA with $r = 8$ gets the code loss from 4.62 to 2.69, most of the way to the full
fine-tune's 2.36, with 1/18 of the trainable weights. Here it forgot Shakespeare about as much as the full fine-tune
did (2.85): with attention-only adapters, a high learning rate and a model this small, LoRA is not automatically
gentler. (On large models, LoRA usually forgets less than full fine-tuning; see "What changed since" in the paper
guide.) Merging changes the logits by at most $2.4 \times 10^{-6}$, float32 rounding from adding in a different order.

**How small can $r$ be?** The same run at $r = 1, 2, 4, 8, 16$ with $\alpha = 2r$ (so $s = 2$ throughout and only the
rank changes), each logged to MLflow as in J1.1:

```text
== rank sweep, logged to MLflow ==
r =  1:  1,536 trainable, code loss 2.8871
r =  2:  3,072 trainable, code loss 2.7966
r =  4:  6,144 trainable, code loss 2.7164
r =  8: 12,288 trainable, code loss 2.6832
r = 16: 24,576 trainable, code loss 2.6394
best in MLflow: r=16; full fine-tune for reference 2.3608
```

Even $r = 1$ closes 77% of the gap between the base model and the full fine-tune ($\frac{4.62 - 2.89}{4.62 - 2.36}$).
Each doubling of rank buys less. (The $r = 8$ run lands at 2.6832 here and 2.6913 above because the sweep builds a
fresh model and the random $\mathbf{A}$ is drawn from a different point of the random stream.) On real tasks, ranks of
8–16 on all linear layers are a common starting point; the paper guide connects this to the LoRA paper's Section 7.

## With peft

`peft` is Hugging Face's parameter-efficient fine-tuning library. The lab applies LoRA with $r = 8$, $\alpha = 16$ to
GPT-2 small's `c_attn` with both implementations, copies our $\mathbf{A}$ and $\mathbf{B}$ into peft's adapter (after
giving $\mathbf{B}$ random values, since comparing two models with $\mathbf{B} = \mathbf{0}$ proves nothing), and
compares the logits:

```text
== with peft: LoRA on GPT-2 small ==
GPT-2 c_attn is a Conv1D with weight shape (768, 2304) = (d_in, d_out): transposed vs nn.Linear
trainable: ours 294,912, peft 294,912, formula 8 x (768 + 2304) x 12 = 294,912
logits on a 9-token input: max abs difference 0.0e+00
matches peft: OK
after merging both (ours: W += (alpha/r) (B A)^T for Conv1D; peft: merge_and_unload): max difference 0.0e+00
```

The outputs agree exactly: peft's `lora_A.default.weight` is our $\mathbf{A}$ `(r, d_in)`, its `lora_B.default.weight`
is our $\mathbf{B}$ `(d_out, r)`, and its scaling is $\alpha/r = 2$. The `LoraConfig` needed `fan_in_fan_out=True`,
which tells peft that GPT-2 stores the weight transposed; for most modern models (Llama-style `q_proj`, `v_proj`,
which are `nn.Linear`) you leave it at the default. Module and attribute names change between peft versions
(VERIFY (as of 2026-12)).

## QLoRA from scratch: 4-bit blocks, uniform versus NF4

`nf4_levels()` builds the 16 NF4 values from normal quantiles as described above; `quantize_blockwise` splits a weight
matrix into blocks of 64, divides by each block's absmax and stores the index (0–15) of the nearest level;
`dequantize_blockwise` multiplies back. The same functions with evenly spaced levels $k/7$ give uniform int4.

```text
== from scratch: 4-bit block quantization, uniform vs NF4 ==
NF4 levels from the normal quantiles: [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.091, 0.0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.723, 1.0]
matches the bitsandbytes NF4 table: OK
one block [0.02, -0.11, 0.05, 0.0, 0.07, -0.03, 0.01, -0.06]: absmax 0.11
  uniform codes [8, 0, 10, 7, 11, 5, 8, 3] -> [0.0157, -0.11, 0.0471, 0.0, 0.0629, -0.0314, 0.0157, -0.0629]
  NF4 codes     [9, 0, 12, 7, 13, 4, 8, 2] -> [0.0177, -0.11, 0.0485, 0.0, 0.0619, -0.0313, 0.0088, -0.0578]
Gaussian N(0, 0.02^2)  mean squared error: uniform 4.633e-06, NF4 3.382e-06 (NF4 27% lower)
GPT-2 layer 0 c_attn   mean squared error: uniform 4.725e-04, NF4 3.398e-04 (NF4 28% lower)
storage for 768 x 2304 weights: fp32 6.75 MiB, 4-bit + fp32 scales 0.95 MiB
```

The levels built from the definition match the table in bitsandbytes to $10^{-6}$. The one-block example is the
worked example above. A code is an index into the level list, counted from 0: for uniform int4, code 7 is level 0 and
code 8 is $1/7$; for NF4, code 7 is 0, code 8 is $0.0796$ and code 9 is $0.1609$. On Gaussian weights and on real GPT-2
weights, NF4's error is 27–28% lower than uniform 4-bit at the same storage: 0.95 MiB instead of 6.75 MiB in fp32.

**QLoRA on the GPU.** On a CUDA machine, `transformers` loads a model in NF4 with a `BitsAndBytesConfig`:

```python
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16)          # T4: fp16; Ampere or newer: bf16
model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map={"": 0})
model = prepare_model_for_kbit_training(model)  # norms in fp32, input gradients on, for checkpointing
```

then attaches LoRA and trains exactly as below, with `optim="paged_adamw_8bit"` and gradient checkpointing (C4.2)
in the `SFTConfig`. That path is in the lab behind `GPU_SCALE = True`, sized for a T4 and a 0.5B instruct model. It
was written against the pinned versions but not run when the lab was generated, because the authoring laptop has no
CUDA GPU: VERIFY (as of 2026-12) on your first Colab or Kaggle run, and record `torch.cuda.max_memory_allocated()`
for P9's memory table.

## With trl: LoRA SFT on a classification task

The last part runs the whole recipe P9 uses, on the laptop: `trl`'s `SFTTrainer` (F3.1) with a `peft` `LoraConfig`
on SmolLM2-135M-Instruct, for the six Banking77 intents from I1.2. Each training example is a prompt (the chat
template with a very short system prompt, `Banking intent classifier.`, and the customer's message) and a completion
(the intent name and the end-of-turn token). The prompt never lists the labels: the label set and the answer format
must go into the weights.

The configuration is the usual recipe with one change for the CPU. LoRA with $r = 8$ goes on all seven linear layers
of each block (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), but only in the top
half of the 30 blocks (`layers_to_transform` in the `LoraConfig`). Backpropagation then stops at block 15: nothing
below it has a trainable parameter, so no gradient is needed there. When this lab was written, on this laptop:
attention-only LoRA in all 30 blocks took 4.2 s per step and reached 0.57 accuracy after 24 steps; attention-only
in the top 15 blocks took 3.6 s per step; all seven layers in the top 15 blocks took 4.1 s per step and reached 0.95
after 32 steps. Where the adapter goes, and how many matrices it covers, mattered more than the step count. The
learning rate, 2e-3, is ten times the usual default because the model is small and the run is one pass over 240
examples; on a 0.5B model over a few epochs, 1e-4 to 2e-4 is the place to start. On a GPU (`GPU_SCALE`) the lab
adapts every block with a learning rate of 2e-4, as P9 does.

```text
== with trl: LoRA SFT on a classification task (QLoRA on a GPU) ==
240 training and 60 held-out messages, 6 intents
before fine-tuning, same short prompt (it never names the labels): exact-match accuracy 0.000; first output "I'm sorry for any confusion, but as an"
loss is masked to the completion: 7 of 37 tokens of example 0 have a label ('cash_withdrawal_charge<|im_end|>')
LoRA r = 8 on the 7 linear layers of blocks 15-29 of 0-29: trainable 1,221,120 of 135,736,128 parameters (0.90%)
32 steps of 8: training loss every 8 steps [2.846, 0.449, 0.165, 0.069]
~ SFT: 83 s
after LoRA SFT: exact-match accuracy 0.950 on the same 60 held-out messages; first output 'card_arrival' (gold 'card_arrival')
adapter saved to outputs/j1_3/adapter/: 4.7 MiB (the base model is 518 MiB in fp32)
```

Line by line:

- **Before:** with a prompt that never names the labels, the model has no way to answer with one: it apologizes. 0 of
  60. (J1.4 gives the base model a fair chance, with the labels in the prompt.)
- **Masking:** of the 37 tokens in the first example, only the 7 of the completion carry a label; the other 30 are
  `-100` and cost nothing in the loss (F3.1). The decoded labels are the intent name and `<|im_end|>`: the model also
  learns to *stop*.
- **Trainable:** 1,221,120 parameters, 0.90% of the model (the total includes the adapter). Each of the 15 blocks
  adds $8 \times [(576 + 576) \times 2 + (576 + 192) \times 2 + (576 + 1536) \times 3] = 8 \times 10{,}176 =
  81{,}408$; times 15 is 1,221,120. (SmolLM2-135M has $d_{\text{model}} = 576$, 3 KV heads of 64 for `k_proj` and
  `v_proj`, and an MLP width of 1536.)
- **Loss:** from 2.85 to 0.07 nats per completion token in one pass over the data.
- **After:** 57 of 60 held-out messages exactly right (0.950), with a 4.7 MiB adapter. Accuracy on 60 items is
  uncertain by about ±0.06 at this level (A6.2); J1.4 puts an interval on it and compares it with prompting.

Run with `GPU_SCALE = True` on a T4, the same cell loads Qwen2.5-0.5B-Instruct in NF4 and prints the peak GPU memory:
the number P9 asks for.

## In practice

- **When to use it:** when prompting cannot reliably produce a behaviour or format you can demonstrate with a few
  hundred to a few thousand examples (J1.4), and you need a model you control: self-hosted, cheap per request,
  private. QLoRA when the base model's bf16 weights do not fit your GPU with room for activations.
- **Failure modes:**
  - *Adapter not applied at eval:* scores identical to the base model. Print a few generations and check the model
    class (a `PeftModel`, or merged weights that differ from the base).
  - *Template mismatch:* trained with one chat template or system prompt, evaluated with another; quality drops for no
    visible reason. Use one function to build prompts for training and inference.
  - *Loss not masked:* the model spends its capacity learning to reproduce prompts. Check that most label positions are
    `-100`.
  - *Learning rate too low for LoRA:* the loss barely moves. LoRA typically wants about 10× the full fine-tuning rate.
  - *Forgetting:* general ability drops (P9 checks perplexity on general text before and after).
  - *A precision the hardware does not have:* `trl`'s `SFTConfig` turns `bf16` on by default (VERIFY (as of 2026-12)).
    On a CPU without bf16 units, or a T4, that runs every matmul in slow emulation. When this lab was written, the
    default made 8 steps take over 10 minutes on the laptop (which was also short of RAM); with `bf16=False` a step
    took about 4 s. There is no error message, only slowness. Set `bf16=False` there (with `fp16=True` on a T4) and
    time one step before launching a long run.
  - *QLoRA environment errors:* `bitsandbytes`, `transformers`, `peft` and `trl` versions that do not match, or a GPU
    without bf16 (use fp16 on a T4). Pin versions in the notebook's first cell.
  - *Merging into a 4-bit model:* merge into a 16-bit copy of the base, not into the quantized weights, or keep the
    adapter separate.
- **Defaults that work** (VERIFY (as of 2026-12) against the peft and trl docs):
  - $r$ = 8–16, $\alpha = 2r$, dropout 0.05, target all linear layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`,
    `gate_proj`, `up_proj`, `down_proj` for Llama-style models), learning rate 1e-4 to 2e-4 for 1B+ models,
    1–3 epochs, loss on completions only.
  - QLoRA: NF4, double quantization, fp16 compute on a T4 (bf16 on newer GPUs), paged 8-bit AdamW, gradient
    checkpointing; if memory runs out, cut sequence length first, then batch size (with gradient accumulation), then
    model size.
  - Log every run (J1.1) with the data snapshot id (J1.2); register the adapter, not a merged copy, and record which
    base model revision it belongs to.

## Exercises

Save your work to `my-work/J/j1_3_lora_qlora.md` (and `.py`) and ask for a review.

1. **By hand:** (a) A Llama-style model has 16 layers, $d_{\text{model}} = 2048$, and per layer `q_proj` and `o_proj`
   of shape `(2048, 2048)`, `k_proj` and `v_proj` of shape `(512, 2048)` (grouped-query attention, F2.5), and MLP
   matrices `gate_proj` and `up_proj` of shape `(8192, 2048)` and `down_proj` of shape `(2048, 8192)`. Count the LoRA
   parameters with $r = 16$ on (i) the four attention projections only, (ii) all seven matrices. (b) For a
   1.5B-parameter model with 20M trainable parameters, estimate the memory of weights, gradients and optimizer state
   for full fine-tuning, LoRA and QLoRA. Will QLoRA's fit a 16 GB T4 with room for activations? (c) Quantize the
   block $(0.04, -0.01, 0.12, -0.06)$ by hand to uniform int4 (levels $k/7$) and to NF4 (use the level list in the
   lesson), and compute the squared error of each.
2. **Code:** Copy the lab's part 1. (a) Add `"mlp.0"` and `"mlp.2"` to the targets and rerun the $r = 8$ LoRA: how
   many trainable parameters (check against the formula), and how much does the code loss move? (b) Initialize
   $\mathbf{B}$ randomly (`torch.randn(...) * 0.02`) instead of at zero: print the code and Shakespeare losses of the
   wrapped model *before* training, and train it; compare with the zero initialization. (c) Take the SVD of the
   trained LoRA update $s\,\mathbf{B}\mathbf{A}$ for the same layer as the full fine-tune's $\Delta\mathbf{W}$ and
   compute the cosine similarity between the two matrices' top singular vectors (left and right). Does LoRA learn the
   same dominant direction as full fine-tuning?
3. **Think:** Your company wants one support model per enterprise customer (200 customers), each fine-tuned on that
   customer's tickets. Compare three designs: 200 merged models, one base model with 200 LoRA adapters loaded per
   request, and one model fine-tuned on all customers with the customer id in the prompt. Discuss GPU memory, latency,
   cost, data isolation between customers, how you retrain one customer, and what you would monitor.

## Takeaways

1. LoRA freezes $\mathbf{W}$ `(d_out, d_in)` and trains $\mathbf{B}$ `(d_out, r)` and $\mathbf{A}$ `(r, d_in)`; the
   layer computes $\mathbf{W}\mathbf{x} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}\mathbf{x}$ with $r(d_{\text{in}} +
   d_{\text{out}})$ trainable numbers per matrix.
2. $\mathbf{B} = \mathbf{0}$ at the start makes the model exactly the pretrained one; $\mathbf{A}$ random lets
   $\mathbf{B}$ get a gradient. Merging $\frac{\alpha}{r}\mathbf{B}\mathbf{A}$ into $\mathbf{W}$ costs no latency.
3. It works because fine-tuning changes are concentrated: 8 of 64 directions held 92% of a full fine-tune's change,
   and $r = 1$ closed 77% of the gap to the full fine-tune.
4. Training memory: about 16 bytes per parameter for full fine-tuning, 2 for a bf16 LoRA base, about 0.52 for a QLoRA
   base, plus 16 per trainable parameter and the activations.
5. QLoRA = NF4 (normal-quantile levels, 27–28% lower error than uniform 4-bit here) + double quantization (4.127 bits
   per weight) + paged optimizers; the adapters stay 16-bit and train through the dequantized weights.

**What builds on this:** [J1.4](j1_4_prompt_rag_finetune.md) (when a fine-tune beats prompting or RAG, using this
adapter); P9 (QLoRA on a free GPU against prompted baselines); [J2.1](j2_1_model_serving.md) (serving a merged model or
many adapters); the LoRA paper guide (`papers/2021_lora.md`).
