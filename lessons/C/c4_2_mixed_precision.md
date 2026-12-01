# C4.2 Mixed precision (fp16/bf16, autocast, loss scaling), gradient accumulation and checkpointing

**Depth** · Part C, week C4 (course week 16) · ~2 h · Lab:
[`labs/C/c4_2_mixed_precision.py`](../../labs/C/c4_2_mixed_precision.py)

## Why it matters

In C4.1 you budgeted training memory as $16P + Ba$ and saw that "CUDA out of memory" is fixed first by a smaller batch.
This lesson covers the three standard tools for going further without changing the model. **Mixed precision** runs most
of the arithmetic in 16-bit floats: on a GPU with tensor cores that is several times faster, and it roughly halves the
activation memory. **Gradient accumulation** gets the gradient of a large batch from several small ones. **Activation
checkpointing** recomputes activations instead of storing them. All three show up in every LLM fine-tuning script
(F1.4, J1.3). Each can break a run quietly: fp16 without loss scaling loses small gradients, accumulation without the
right division multiplies the learning rate, and BatchNorm makes accumulation inexact.

## Prerequisite check

- Can you say what machine epsilon is, and why `1e16 + 1 == 1e16` in float64? If not, revisit
  [A3.4](../A/a3_4_numerical_stability.md).
- Can you write C4.1's memory formula for Adam in float32 and say which term grows with the batch? If not, revisit
  [C4.1](c4_1_gpu_training.md).
- Can you say why `loss.backward()` called twice without `zero_grad()` doubles `.grad`? If not, revisit
  [C2.1](c2_1_tensors_autograd_modules.md).
- Can you say what BatchNorm computes from the batch in training mode? If not, revisit [C3.4](c3_4_normalization.md).
- Can you apply the chain rule to $(wx - t)^2$ with respect to $w$? If not, revisit [C1.2](c1_2_backprop_by_hand.md).

## Intuition

**A float is a number in scientific notation with a fixed budget of digits.** $1.2345 \times 10^{-6}$ has a *significand*
(1.2345: how precise) and an *exponent* (−6: how big or small). A binary float spends its bits the same way. float32
spends 8 bits on the exponent and 23 on the significand. The two 16-bit formats split their 16 bits differently:

- **float16 (fp16):** 5 exponent bits, 10 significand bits. Fairly precise (about 3 decimal digits) but a tiny range: nothing
  above 65,504, and nothing below about $6 \times 10^{-8}$ except zero.
- **bfloat16 (bf16):** 8 exponent bits, the same as float32, and only 7 significand bits. It has float32's range and about 2
  decimal digits of precision. Google designed it for training, because in training range matters more than precision.

**Why fp16 needs loss scaling.** Gradients are often tiny. A gradient of $2 \times 10^{-9}$ is perfectly meaningful, but in fp16 it
rounds to 0, so that weight stops learning. The fix exploits the chain rule: multiply the loss by a big constant $S$
(say $2^{16}$) before `backward()`. Every gradient in the backward pass is then $S$ times larger and lands inside fp16's
range. Before the optimizer step, divide the gradients by $S$ again, in float32, where small numbers are fine. If $S$ is so
big that something overflows to `inf`, skip that step and halve $S$. This is **dynamic loss scaling**, and bf16 usually does
not need it, because its range reaches $10^{-38}$.

**Why "mixed".** Not everything can be 16-bit. A weight update like $1 + 10^{-4}$ disappears in fp16, because the next
number after 1 is about $1.001$. So the weights stay in float32 (the **master weights**), and only the operations that are
fast and safe in 16 bits run in 16 bits: matrix multiplies and convolutions. Sums over many numbers (losses, softmax,
norms) stay in float32. `torch.autocast` makes that choice operation by operation.

**Gradient accumulation** uses a fact you already know: `backward()` *adds* into `.grad`. Run four **micro-batches** of 32,
call `backward()` on each, then step once. The summed gradient is the gradient of one batch of 128, provided each micro-batch
loss is divided by 4.

**Activation checkpointing** trades compute for memory. Instead of keeping every layer's output for the backward pass,
keep only a few of them ("checkpoints"). During backward, rerun the forward pass from the nearest checkpoint to rebuild
the missing outputs.

> **Bridge:** activation checkpointing is a cache eviction policy. Storing every activation is caching every
> intermediate result of a request pipeline; checkpointing keeps a few snapshots and recomputes the rest on a miss,
> trading CPU for RAM the way you might drop a Redis cache layer and recompute from Postgres. **Where it breaks:** a cache
> miss in a web service is unpredictable; here the "misses" are known in advance (every recomputed segment is needed
> exactly once, in reverse order), so the cost is a fixed, predictable ~one extra forward pass.

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $p$ | significand bits of a format (10 for fp16, 7 for bf16, 23 for fp32) | int |
| $\varepsilon$ | machine epsilon, $2^{-p}$: the gap between 1 and the next float | scalar |
| $S$ | loss scale | scalar |
| $\ell_i$ | loss of example $i$ | scalar |
| $B$ | batch size; $k$ the number of micro-batches; $b = B/k$ the micro-batch size | int |
| $\mathcal{L}_j$ | mean loss of micro-batch $j$ | scalar |
| $L$ | number of layers (in the checkpointing part) | int |
| $A$ | bytes of one layer's saved activation for the whole batch | bytes |

**What a float can hold.** A normal float is $(1 + f) \times 2^{e}$, where $f = m/2^{p}$ for a whole number $m$ from 0 to $2^{p} - 1$ (the $p$
stored significand bits) and $e$ is the exponent. For fp16, with $p = 10$, the exponent runs from $-14$ to $15$, so:

- the largest value is $(2 - 2^{-10}) \times 2^{15} = 65{,}504$;
- the smallest normal value is $2^{-14} \approx 6.1 \times 10^{-5}$;
- below that are the **subnormals**, $f \times 2^{-14}$ with no leading 1, down to $2^{-10} \times 2^{-14} = 2^{-24} \approx 6.0 \times 10^{-8}$. A subnormal has fewer
  significant bits the smaller it is, so it is imprecise. Anything below half of $2^{-24}$ rounds to 0 (**underflow**).

Between consecutive powers of two the floats are evenly spaced, $\varepsilon \times 2^{e}$ apart. Near 1 the fp16 spacing is
$2^{-10} \approx 9.8 \times 10^{-4}$, so $1 + 10^{-4}$ rounds back to 1. bf16 has $\varepsilon = 2^{-7} \approx 7.8 \times 10^{-3}$, coarser still, but its exponent range is
float32's.

**Loss scaling is exact algebra.** For any parameter $w$, $\frac{\partial (S\mathcal{L})}{\partial w} = S \frac{\partial \mathcal{L}}{\partial w}$. Backpropagating $S\mathcal{L}$ multiplies *every* intermediate gradient by $S$,
including the activation gradients, which under autocast are fp16 tensors. Dividing by $S$ in float32 recovers $\partial\mathcal{L}/\partial w$. With $S$
a power of two, multiplying and dividing only change the exponent, so no precision is lost on the way.

**The dynamic scaler.** Start at $S = 2^{16}$. After each backward pass: if any gradient is `inf` or `NaN`, skip the update and set
$S \leftarrow S/2$; otherwise unscale, step, and after `growth_interval` consecutive good steps (2,000 by default) set $S \leftarrow 2S$. The
scale settles just below the overflow point, as large as it can safely be.

**Gradient accumulation.** The batch loss is the mean $\mathcal{L} = \frac{1}{B}\sum_{i=1}^{B} \ell_i$. Split the batch into $k$ micro-batches of $b$
examples each, so $B = kb$, with means $\mathcal{L}_j = \frac{1}{b}\sum_{i \in j} \ell_i$. Then

$$\frac{1}{k}\sum_{j=1}^{k} \mathcal{L}_j = \frac{1}{k}\sum_{j=1}^{k}\frac{1}{b}\sum_{i \in j}\ell_i = \frac{1}{kb}\sum_{i=1}^{B}\ell_i = \mathcal{L}.$$

The gradient of a sum is the sum of the gradients, and `backward()` adds into `.grad`. So calling `(L_j / k).backward()` for each
$j$ leaves exactly $\nabla\mathcal{L}$ in `.grad`. Without the $/k$ you get $k\nabla\mathcal{L}$: that is the same as multiplying the learning rate by $k$
(for SGD; Adam divides by the gradient's size and mostly hides the factor, which is why the bug survives). If the
micro-batches have different sizes $b_j$, weight each loss by $b_j/B$ instead of $1/k$.

The derivation assumes each $\ell_i$ depends only on example $i$. **BatchNorm breaks that assumption.** In training mode it
normalizes with the mean and variance of the batch it sees, so $\ell_i$ computed in a micro-batch of 32 is a different
number from $\ell_i$ computed in the full batch of 128. LayerNorm normalizes each example on its own and is unaffected.

**Activation checkpointing.** A chain of $L$ layers saves about $L$ activations, $LA$ bytes. Cut it into $k$ segments and store only
each segment's input. During backward, recompute one segment at a time, which needs its $L/k$ activations briefly. Peak
activation memory is about

$$\left(k + \frac{L}{k}\right)A,$$

smallest at $k = \sqrt{L}$, where it is $2\sqrt{L}\,A$ instead of $LA$. The price is one extra forward pass. Forward is about $2P$ of the
$6P$ FLOP per example (C4.1), so expect roughly 33% more compute per step.

## Worked example by hand

**1. Rounding into fp16 and bf16.**

- $10^{-8}$ is below fp16's $2^{-24} \approx 5.96 \times 10^{-8}$, and below half of it, so it is 0 in fp16. bf16 holds it.
- $10^{-5}$ is subnormal in fp16. The subnormals are multiples of $2^{-24}$: $10^{-5}/5.96 \times 10^{-8} = 167.8$, which rounds to 168, and
  $168 \times 2^{-24} = 1.00136 \times 10^{-5}$. That is a 0.14% error, about three times the worst case for a normal fp16 value ($\varepsilon/2 \approx 0.05\%$).
- $70{,}000 > 65{,}504$, so fp16 overflows to `inf`. bf16 floats between $2^{16}$ and $2^{17}$ are $2^{16} \times 2^{-7} = 512$ apart:
  $70{,}000/512 = 136.7$, which rounds to 137, and $137 \times 512 = 70{,}144$.

**2. Loss scaling on one weight.** Take $w = 1$, input $x = 10^{-4}$, target $t = 9 \times 10^{-5}$, loss $\mathcal{L} = (wx - t)^2$.

- Residual $r = wx - t = 10^{-4} - 9 \times 10^{-5} = 10^{-5}$.
- Gradient $\partial\mathcal{L}/\partial w = 2rx = 2 \times 10^{-5} \times 10^{-4} = 2 \times 10^{-9}$. That is below $2^{-24}/2$, so in fp16 it is 0 and $w$ never moves.
- With $S = 2^{16} = 65{,}536$, backward first computes $\partial(S\mathcal{L})/\partial r = 2Sr = 2 \times 65{,}536 \times 10^{-5} = 1.31$, which is fine in fp16, and then
  multiplies by $x$: $1.31 \times 10^{-4}$. That is above fp16's smallest normal, so it is held to full precision. Divided by $S$ in float32,
  it is $2.0 \times 10^{-9}$ again.
- One trap: $S = 65{,}536$ is itself larger than 65,504, so the loss times the scale must be computed in float32. It
  always is: autocast keeps losses in float32, and `GradScaler` multiplies in float32.

**3. Gradient accumulation with four numbers.** One weight's per-example gradients in a batch of 4 are $1, 2, 3, 6$. The batch
gradient is their mean, $3$. As 2 micro-batches of 2, the means are $1.5$ and $4.5$. Dividing each by $k = 2$ and adding gives
$0.75 + 2.25 = 3$. Without the division you get $6$, twice the true gradient: a factor of $k$.

**4. Counting saved activations.** The lab's deep MLP is 16 blocks of `Linear(512, 512) → ReLU` on a batch of 256. One activation is
$256 \times 512 \times 4 = 524{,}288$ bytes. Without checkpointing, each Linear saves its input and each ReLU saves its output, which
is also the next Linear's input, so it is stored once. That gives the network input plus 16 ReLU outputs, **17 activations**. With
`checkpoint_sequential(..., 4 segments)` each segment is 4 blocks. PyTorch does not checkpoint the last segment, because
its activations are needed as soon as backward starts. So it keeps the inputs of segments 1–3 (3 activations) and the last
segment in full (its input plus 4 ReLU outputs, 5 activations): **8 activations**. The formula $k + L/k = 4 + 4 = 8$ agrees. During
backward, recomputing a segment briefly adds up to 4 more.

```text
== float formats ==
float32   bits 32  max 3.403e+38  smallest normal 1.175e-38  smallest subnormal 1.401e-45  eps 1.192e-07
float16   bits 16  max 6.550e+04  smallest normal 6.104e-05  smallest subnormal 5.960e-08  eps 9.766e-04
bfloat16  bits 16  max 3.390e+38  smallest normal 1.175e-38  smallest subnormal 9.184e-41  eps 7.812e-03
value              float32       float16      bfloat16
1e-08                1e-08             0   1.00117e-08
1e-05                1e-05   1.00136e-05   1.00136e-05
70000                70000           inf         70144
1.001                1.001       1.00098             1

== worked example: loss scaling by hand ==
fp32         residual 1.0000e-05  gradient 2.0000e-09
fp16         residual 1.0014e-05  gradient 0.0000e+00
fp16 x 2^16  residual 1.0014e-05  gradient 2.0027e-09
by hand: 2 r x = 2 x 1e-5 x 1e-4 = 2e-9 < fp16's smallest subnormal 5.960e-08 -> 0
scaled: 2 x 2^16 x 1e-5 x 1e-4 = 1.3107e-04, representable; / 2^16 in fp32 = 2.0e-09
fp16 weight update: 1 + 1e-4 = 1.0 (lost); fp32: 1.0001; bf16: 1.0 for 1 + 1e-3
```

The fp16 residual is $1.0014 \times 10^{-5}$, not exactly $10^{-5}$, because neither $10^{-4}$ nor $9 \times 10^{-5}$ is exact in fp16. Subtracting two
nearly equal numbers magnifies their rounding errors (A3.4's cancellation), so the scaled gradient is off by 0.14%.
`1.001` shows the precision side: fp16 stores it as $1 + 2^{-10} = 1.00098$, and bf16, with only 7 bits, rounds it to 1.

## Key plot

![Left: a histogram of the activation gradients of a Fashion-MNIST MLP after one epoch; the median is near fp16's smallest normal value, so about half would be imprecise subnormals in fp16, and scaling by 2 to the 16 moves almost all of them into the normal range. Right: training-loss curves for fp32, bf16 autocast and fp16 autocast with a gradient scaler lie on top of each other](img/c4_2_fp16_range_training.png)

Left: real activation gradients cluster around $10^{-4}$, right on fp16's normal/subnormal boundary (orange). Scaling by $2^{16}$
moves every bar 4.8 decades to the right, far from both lines. Right: with autocast and a scaler, all three runs follow
the same curve.

## From scratch in NumPy

As in C4.1, "from scratch" here means writing the mechanisms yourself (in PyTorch tensors, because the point is
PyTorch's dtypes) and checking them against the library.

**How many real gradients are at risk?** The lab trains the 784 → 256 → 256 → 10 MLP for one epoch in float32, then looks
at one batch's gradients. Weight gradients sit in `.grad`. Activation gradients ($\partial\mathcal{L}$ with respect to each layer's output) are
never stored, so the lab catches them with two hooks. A forward hook on each layer registers a tensor hook on that
layer's output, and autograd calls the tensor hook with the output's gradient during backward:

```python
def catch_output_grad(module, inputs, out):
    out.register_hook(lambda grad: act_grads.append(grad.detach().flatten()))

handles = [m.register_forward_hook(catch_output_grad) for m in model]
cross_entropy(model(X[:128]), y[:128]).backward()
```

```text
== real gradients in fp16 ==
weight gradients: 210,712 non-zero, median 9.2e-04
  scale       1:   0.1% become 0 in fp16,  10.9% are subnormal (imprecise)
  scale    1024:   0.0% become 0 in fp16,   0.2% are subnormal (imprecise)
  scale   65536:   0.0% become 0 in fp16,   0.0% are subnormal (imprecise)
activation gradients: 109,949 non-zero, median 5.7e-05
  scale       1:   0.4% become 0 in fp16,  51.7% are subnormal (imprecise)
  scale    1024:   0.0% become 0 in fp16,   0.5% are subnormal (imprecise)
  scale   65536:   0.0% become 0 in fp16,   0.1% are subnormal (imprecise)
```

Read it honestly. On this small, young network few gradients underflow to exactly zero (0.4%). But **half the activation
gradients would be subnormal**, carrying only a few significant bits. They are about 16× smaller than the weight gradients,
because the mean loss divides every gradient by the batch size, and cross-entropy's gradient $p_k - [k = y]$ is near zero
for every class the model already gets right (the true class with $p \approx 1$, the others with $p \approx 0$).
Under autocast both kinds pass through fp16 during backward (a weight's gradient is first computed for its 16-bit
copy, then cast to float32), and the activation gradients are the smaller, more fragile ones. In bigger models, the loss is averaged over
thousands of tokens and the gradients shrink with depth and training, so the histogram moves further left and outright
underflow becomes common. That is the case loss scaling was invented for (Micikevicius et al., 2018).

**A dynamic loss scaler** in a dozen lines, run against `torch.amp.GradScaler` on a sequence of steps. A factor of $10^{35}$
stands in for an overflowing batch: $10^{35} \times 2^{16}$ exceeds even float32's maximum, so the gradient is `inf`:

```python
class LossScaler:
    def step(self, params, opt):
        finite = all(torch.isfinite(p.grad).all() for p in params)
        if finite:
            for p in params:
                p.grad.div_(self.scale)            # unscale before the optimizer sees it
            opt.step()
            self.good_steps += 1
            if self.good_steps == self.interval:   # grow after `interval` good steps in a row
                self.scale *= self.growth; self.good_steps = 0
        else:
            self.scale *= self.backoff; self.good_steps = 0   # skip the step, halve the scale
        return finite
```

```text
== dynamic loss scaler, from scratch versus torch.amp.GradScaler ==
gradient factor    1e+00   1e+00   1e+00   1e+35   1e+00   1e+00   1e+00   1e+00   1e+35   1e+35   1e+00   1e+00
scale (mine)       65536   65536   65536  131072   65536   65536   65536  131072  131072   65536   32768   32768
step taken           yes     yes     yes    skip     yes     yes     yes     yes    skip    skip     yes     yes
same scales and skips as torch.amp.GradScaler: OK
```

Trace it with `interval=3`. After three good steps the scale doubles to 131,072. The overflow at step 4 is skipped and the
scale halves. Three more good steps double it again. Two overflows in a row halve it twice, to 32,768.

**Gradient accumulation**, in float64 so that "equal" means equal up to rounding:

```python
def accumulated(model, X, y, micro, divide=True):
    model.zero_grad()
    n_micro = len(X) // micro
    for j in range(n_micro):
        loss = cross_entropy(model(X[j*micro:(j+1)*micro]), y[j*micro:(j+1)*micro])
        (loss / n_micro if divide else loss).backward()   # backward() adds into .grad
    return torch.cat([p.grad.flatten() for p in model.parameters()])
```

```text
== gradient accumulation ==
by hand: per-example gradients [1.0, 2.0, 3.0, 6.0], batch mean 3.0; micro-batch means [1.5, 4.5]; sum / 2 = 3.0; sum without / 2 = 6.0
4 x 32 with loss / 4 equals one batch of 128: max abs difference 6.9e-18: OK
forgetting the / 4: gradient norm ratio 4.0000
with BatchNorm: relative difference between 4 x 32 and 128: 0.2043 (not equal: the statistics differ)
```

The BatchNorm gradient is 20% off. It is not wrong, exactly: it is the gradient of a different model, one normalized
with 32-example statistics. The running averages are also updated 4 times instead of once. If you accumulate, prefer
LayerNorm or GroupNorm, or accept that the effective BatchNorm batch is the micro-batch.

## With PyTorch

**Autocast plus a scaler.** The C2.2 loop changes in three places: the forward pass and the loss run inside
`torch.autocast`, the backward pass goes through the scaler, and the scaler takes the optimizer step:

```python
scaler = torch.amp.GradScaler(DEVICE, enabled=(dtype == torch.float16))   # bf16: no scaler
for X, y in loader:
    opt.zero_grad(set_to_none=True)
    with torch.autocast(DEVICE, dtype=dtype):           # torch.float16 on a T4, torch.bfloat16 on an A100 or CPU
        loss = nn.functional.cross_entropy(model(X), y)  # Linear runs in 16 bits; the loss in float32
    scaler.scale(loss).backward()     # backward of S * loss
    scaler.step(opt)                  # unscale; skip the step if any grad is inf/NaN
    scaler.update()                   # halve or grow S
```

The model's weights stay float32. Autocast casts them to 16 bits for each matrix multiply (and caches the casts inside
the region), so the gradients arrive in float32 and the optimizer updates the float32 master weights. If you clip
gradients, call `scaler.unscale_(opt)` first, or you clip the scaled gradients against an unscaled threshold.

```text
== training: fp32 versus autocast ==
fp32: first-layer output dtype float32   mean loss of the last 20 steps 0.5388
~ fp32: 0.4 s
bf16: first-layer output dtype bfloat16  mean loss of the last 20 steps 0.5362
~ bf16: 6.7 s
fp16: first-layer output dtype float16   mean loss of the last 20 steps 0.5341
~ fp16: 8.0 s
bf16 versus fp32, last 20 steps: largest loss difference 0.0074
fp16 versus fp32, last 20 steps: largest loss difference 0.0230
```

The losses agree to within the noise of a single batch, which is the claim of mixed precision: same training, cheaper
arithmetic. **The timings are the opposite of what you want, and that is real.** The laptop's CPU has no fast 16-bit
matrix units, so autocast on the CPU is 15–20× slower here. Mixed precision is a GPU tool. On a Colab T4 with
`GPU_SCALE = True` (hidden width 2,048), fp16 autocast uses the tensor cores and should be clearly faster than float32.
Measure the ratio on your session instead of trusting a quoted number (VERIFY (as of 2026-12)). bf16 runs on a T4, but
without tensor-core speed (VERIFY (as of 2026-12): T4s are Turing GPUs, and fast bf16 starts with Ampere GPUs such as the
A100).

**What mixed precision saves in memory.** Not the $16P$: the master weights (4 B), float32 gradients (4 B) and Adam state (8 B)
are unchanged, and autocast's cache of 16-bit weight copies adds about $2P$ while it is active. The saving is in the
activations, most of which are stored in 16 bits: roughly $Ba/2$. For activation-dominated runs (large batches, long
sequences, big images) that is most of the memory. Pure 16-bit weights and optimizer states need other tools (8-bit
optimizers, quantization in J1.3).

**Activation checkpointing** with `torch.utils.checkpoint.checkpoint_sequential(model, segments, x, use_reentrant=False)`. The lab counts
the bytes autograd holds between forward and backward with the `saved_tensors_hooks` counter from C4.1:

```text
== activation checkpointing ==
16 x (Linear 512 + ReLU), batch 256: one activation = 524,288 B
no checkpointing: 8,912,896 B held for backward = 17 activations
4 segments:       4,194,304 B held for backward = 8 activations
gradients identical with and without checkpointing: OK
~ time per forward + backward: 36 ms without, 55 ms with (+50%)
```

The gradients are bit-for-bit identical: recomputation runs the same operations on the same inputs (with dropout, PyTorch
saves and restores the random state so the masks match). The extra time is the second forward pass. Expect +20–50% on the
CPU and about +30% on a GPU. On a GPU the lab also prints `torch.cuda.max_memory_allocated()` for both runs.

## In practice

- **When to use it:**
  - Mixed precision: on any GPU training run. bf16 on GPUs that support it (`torch.cuda.is_bf16_supported()`), with no scaler.
    fp16 plus `GradScaler` on older GPUs such as the T4.
  - Gradient accumulation: when the batch size you want does not fit.
  - Checkpointing: when activations dominate memory and you can afford about 30% more time. Transformers apply it per block.
- **Failure modes:**
  - *Pure fp16 (`model.half()` with no master weights).* Updates smaller than about $\varepsilon \times |w|$ vanish, and the loss
    stalls. Notice it from a flat loss while the gradients are non-zero.
  - *A loss scale that keeps falling.* Log `scaler.get_scale()`. A scale that falls step after step, towards 1 or below,
    means something overflows in the *forward* pass (activations above 65,504, for example in attention logits). Loss
    scaling cannot fix that. Switch to bf16 or find the layer, using C4.3's anomaly detection.
  - *A few skipped steps at the start* are normal: the scaler is finding its level.
  - *Clipping before `unscale_`.* The clip threshold is compared with $S$ times the real norm, so every step is clipped
    hard. Notice it from a training run that is much slower than its fp32 twin.
  - *Accumulation without `/ k`*, or with `/ k` but a short last micro-batch: the effective learning rate is wrong, or the
    last examples are over-weighted. With a learning-rate schedule, count *optimizer steps*, not micro-batches.
  - *Accumulation with BatchNorm*: statistics from the micro-batch only (20% gradient difference above).
- **Defaults that work:** `torch.autocast(device_type, dtype=torch.bfloat16)` where supported, otherwise `float16` with
  `torch.amp.GradScaler()` and its defaults (initial scale $2^{16}$, growth interval 2,000, factors 2 and 0.5; VERIFY (as of
  2026-12)). Keep `zero_grad` and `step` at accumulation boundaries only. Checkpoint about $\sqrt{L}$ segments, or one per
  transformer block. On Ampere GPUs and newer, `torch.backends.cuda.matmul.allow_tf32 = True` speeds up float32 matrix
  multiplies almost for free. TF32 keeps float32's 8-bit exponent with fp16's 10-bit significand inside the multiply
  (VERIFY (as of 2026-12) PyTorch's default for this flag).

## Exercises

Save your work to `my-work/C/c4_2_mixed_precision.md` (or `.py`) and ask for a review.

1. **By hand:** (a) For each of $3 \times 10^{-6}$, $2 \times 10^{-8}$, $100{,}000$ and $1 + 2^{-9}$, say what it becomes in fp16 and in bf16, with the
   arithmetic (normal, subnormal, 0 or `inf`; for a rounded value, give the spacing used). (b) A layer's activation gradients
   range from $4 \times 10^{-11}$ to $3 \times 10^{-2}$. What is the smallest power-of-two scale $S$ that puts the smallest one in fp16's normal
   range, and does that scale overflow the largest one? (c) Starting at $S = 2^{16}$ with `growth_interval = 2`, trace the scale and
   the skipped steps for the pattern good, good, overflow, good, good, good, overflow, overflow, good. (d) You accumulate 100
   examples as micro-batches of 32, 32, 32 and 4, dividing each mean loss by 4. Which examples are over-weighted, by
   what factor, and what should each micro-batch loss be multiplied by instead? (e) A 24-block network is checkpointed with
   `checkpoint_sequential` into 6 segments. Using this lesson's counting, how many activations are held for backward?
   What is the best number of segments by the $k + L/k$ formula?
2. **Code:** Write `train_step_accumulate(model, opt, scaler, micro_batches, max_norm)`. It takes a list of `(X, y)`
   micro-batches of possibly different sizes and does one optimizer step under autocast with a `GradScaler`, with correct
   weighting and gradient clipping. Test on the lab's MLP in float32 with the scaler disabled: (i) its gradient, just
   before the step, equals the full-batch gradient for micro-batches of 50, 50 and 28 (assert to 1e-6); (ii) with the scaler
   enabled (fp16 on the CPU is fine), show what the gradient norm passed to `clip_grad_norm_` is *with* and *without* calling
   `scaler.unscale_(opt)` first, and explain the ratio. Then run 3 epochs of accumulation (4 × 32) against 3 epochs with
   batch 128 from the same seed, and report how close the losses are.
3. **Think:** You are fine-tuning a 350-million-parameter model on a free Colab T4 (about 15 GB usable; VERIFY (as of
   2026-12)). In float32 with Adam, batch 32 runs out of memory. A teammate lists four options: (a) `model.half()` and keep
   Adam, (b) fp16 autocast with `GradScaler`, (c) batch 8 with 4 accumulation steps, (d) activation checkpointing. For
   each, say which term of $16P + Ba$ it reduces, by roughly how much, what it costs in speed, and whether it can change
   the result. Work out whether the fixed part alone fits. Then recommend an order to try them in, and say what you would
   log to know each one worked.

## Takeaways

1. fp16 has 10 significand bits and a range of about $6 \times 10^{-8}$ to 65,504. bf16 has float32's range and only 7 bits. Range
   is what training needs, so bf16 usually trains without loss scaling and fp16 does not.
2. Loss scaling multiplies the loss by a power of two so the backward pass's small gradients stay representable, then
   divides in float32. The dynamic scaler halves $S$ and skips the step on `inf`/`NaN`, and doubles $S$ after a run of good steps.
3. Mixed precision keeps float32 master weights and runs matrix multiplies in 16 bits under `torch.autocast`. It is faster
   only on hardware with fast 16-bit units, and it saves activation memory, not the $16P$.
4. Gradient accumulation is exact when each micro-batch's mean loss is weighted by its share of the batch ($1/k$ for equal
   sizes). BatchNorm breaks the equality because its statistics depend on the batch.
5. Activation checkpointing keeps about $k + L/k$ activations instead of $L$ ($2\sqrt{L}$ at best) for about one extra forward
   pass, and gives identical gradients.

**What builds on this:** [C4.4](c4_4_distributed_training.md) (distributed training, where accumulation and bf16 are
standard); [F1.4](../F/f1_4_small_gpt.md) (a small GPT trained with autocast); [F2.2](../F/f2_2_pretraining.md) (pretraining
recipes); [J1.3](../J/j1_3_lora_qlora.md) (QLoRA's 4-bit weights with bf16 compute).

**References:** P. Micikevicius et al., "Mixed Precision Training", ICLR 2018, arXiv:1710.03740 (loss scaling and fp32
master weights; VERIFY link). D. Kalamkar et al., "A Study of BFLOAT16 for Deep Learning Training", 2019, arXiv:1905.12322
(VERIFY link). T. Chen et al., "Training Deep Nets with Sublinear Memory Cost", 2016, arXiv:1604.06174 (the $\sqrt{L}$
checkpointing schedule; VERIFY link). PyTorch documentation, "Automatic Mixed Precision package (torch.amp)" and
"torch.utils.checkpoint" (VERIFY links: https://pytorch.org/docs/stable/amp.html,
https://pytorch.org/docs/stable/checkpoint.html).
