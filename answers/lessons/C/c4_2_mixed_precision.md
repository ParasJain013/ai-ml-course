# Answer key: C4.2 Mixed precision (fp16/bf16, autocast, loss scaling), gradient accumulation and checkpointing

Lesson: [`lessons/C/c4_2_mixed_precision.md`](../../../lessons/C/c4_2_mixed_precision.md)

## Exercise 1 (by hand)

**Solution.** All values below were also checked by running them in PyTorch (`torch.tensor(v, dtype=...)`, a `GradScaler`
with `growth_interval=2`, and the `saved_tensors_hooks` counter).

**(a) Rounding.** fp16: smallest normal $2^{-14} = 6.10 \times 10^{-5}$, subnormal step $2^{-24} = 5.96 \times 10^{-8}$, max 65,504. bf16: spacing $2^{e-7}$
in $[2^e, 2^{e+1})$.

| Value | fp16 | bf16 |
|---|---|---|
| $3 \times 10^{-6}$ | subnormal: $3 \times 10^{-6}/2^{-24} = 50.3 \to 50$, so $50 \times 2^{-24} = 2.980 \times 10^{-6}$ (0.66% error) | normal, in $[2^{-19}, 2^{-18})$, spacing $2^{-26} = 1.49 \times 10^{-8}$: $201.3 \to 201$, so $2.995 \times 10^{-6}$ |
| $2 \times 10^{-8}$ | $2 \times 10^{-8}/2^{-24} = 0.34 < 0.5$: **0** (underflow) | normal: $2.002 \times 10^{-8}$ |
| $100{,}000$ | $> 65{,}504$: **inf** | in $[2^{16}, 2^{17})$, spacing 512: $195.3 \to 195$, so $99{,}840$ |
| $1 + 2^{-9}$ | exact, $2^{-9}$ is 2 steps of $2^{-10}$: $1.001953$ | spacing $2^{-7}$; $2^{-9}$ is a quarter step, so it rounds to **1** |

**(b)** We need $S \times 4 \times 10^{-11} \ge 2^{-14} = 6.10 \times 10^{-5}$, so $S \ge 1.53 \times 10^{6}$. $2^{20} = 1{,}048{,}576$ gives $4.19 \times 10^{-5}$ (still subnormal), while
$2^{21} = 2{,}097{,}152$ gives $8.39 \times 10^{-5}$ (normal). The largest gradient becomes $3 \times 10^{-2} \times 2^{21} = 62{,}915 < 65{,}504$, so it fits, with about 4% to
spare; $2^{22}$ would overflow. The point: this layer's gradients span 9 orders of magnitude, close to all of fp16's normal range
($2^{-14}$ to $2^{16}$ is 9.6 decades). One scale only just works for all of them.

**(c)** Scale used at each step, with `growth_interval = 2`:

| Step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Event | good | good | overflow | good | good | good | overflow | overflow | good |
| $S$ used | 65,536 | 65,536 | 131,072 | 65,536 | 65,536 | 131,072 | 131,072 | 65,536 | 32,768 |
| Step taken | yes | yes | skip | yes | yes | yes | skip | skip | yes |

After step 2 (two good steps) $S$ doubles. Each overflow halves it and resets the good-step counter. The scale after step 9 is 32,768.

**(d)** Dividing each micro-batch's *mean* loss by 4 gives every example in a 32-micro-batch a weight of $\frac{1}{4 \times 32} = \frac{1}{128}$, and every
example in the 4-micro-batch $\frac{1}{4 \times 4} = \frac{1}{16}$. The correct weight is $\frac{1}{100}$. So the first 96 examples get $100/128 = 0.78\times$ their weight, and
the last 4 get $100/16 = 6.25\times$. Multiply each micro-batch's mean loss by $b_j/B$ instead: $0.32, 0.32, 0.32, 0.04$. Equivalently, use
`reduction="sum"` and divide by $B = 100$.

**(e)** 24 blocks in 6 segments of 4. Kept: the inputs of segments 1–5 (5 activations), plus the last segment in full (its input
and 4 ReLU outputs, 5 activations), **10** in total, against 25 without checkpointing (the input plus 24 ReLU outputs). The formula
gives $k + L/k = 6 + 4 = 10$. Its minimum is at $k = \sqrt{24} \approx 4.9$; with whole segments, $k = 4$ ($4 + 6 = 10$) and $k = 6$ give the same count.
Measured: 25, 10 (4 segments) and 10 (6 segments).

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) All 8 cells right, with the spacing or threshold used | 4 |
| (b) $S = 2^{21}$, with the check that the largest gradient does not overflow | 2 |
| (c) The scale sequence and the three skips | 3 |
| (d) The over-/under-weighting factors and the $b_j/B$ fix | 3 |
| (e) 10 activations (knowing the last segment is not checkpointed) and $k \approx \sqrt{L}$ | 2 |

**Likely mistakes:**

- Treating $6 \times 10^{-8}$ as the underflow threshold. Values round to the nearest subnormal, so the threshold is half of $2^{-24}$.
  $2 \times 10^{-8}$ is 0, while $4 \times 10^{-8}$ would round up to $5.96 \times 10^{-8}$.
- Thinking bf16 is "more precise because it is newer". It has fewer significand bits than fp16 (7 against 10). $1 + 2^{-9}$ is exact in
  fp16 and lost in bf16.
- In (c), doubling after every good step, or not resetting the counter after an overflow.
- In (d), saying "only the last batch is wrong". Every example's weight is wrong, because the divisor 4 assumes equal sizes.
- In (e), using $L/k$ alone, or forgetting that PyTorch keeps the last segment in full.

## Exercise 2 (code)

**Solution:** [`c4_2_mixed_precision_ex2.py`](c4_2_mixed_precision_ex2.py). The core:

```python
def accumulate(model, scaler, micro_batches, dtype):
    total = sum(len(y) for _, y in micro_batches)
    for X, y in micro_batches:
        with torch.autocast(DEVICE, dtype=dtype, enabled=dtype != torch.float32):
            loss = cross_entropy(model(X), y) * (len(y) / total)     # weight b_j / B, not 1 / k
        scaler.scale(loss).backward()

def train_step_accumulate(model, opt, scaler, micro_batches, max_norm, dtype=torch.float32):
    opt.zero_grad(set_to_none=True)
    accumulate(model, scaler, micro_batches, dtype)
    scaler.unscale_(opt)                                              # real gradients from here on
    norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    scaler.step(opt); scaler.update()
    return float(norm)
```

```text
== (i) ragged micro-batches 50 + 50 + 28 equal one batch of 128 ==
weighted by b_j / B: max abs difference 7.5e-09: OK
divided by 3 instead: relative error 0.1486

== (ii) clipping with and without unscale_ ==
unscale_ first: True   norm seen by clip_grad_norm_       0.4486
unscale_ first: False  norm seen by clip_grad_norm_   29397.1582
ratio 65536.0 = the loss scale 65536

== (iii) 3 epochs: accumulation 4 x 32 versus batch 128, same seed, float32 ==
141 steps; mean loss of the last 20 steps: batch 128 0.5155, 4 x 32 0.5155
largest per-step loss difference 4.2e-05 (float32 rounding: the sums run in a different order)

== done ==
~ elapsed: 2.0 s
```

Explanation of (ii): without `unscale_`, the gradients are still multiplied by $S = 2^{16}$, so the norm is $S$ times the real one.
With `max_norm=1.0`, every step would be clipped to $1/S$ of what was intended, and the run would barely move. `GradScaler` knows
when `unscale_` has already been called and does not unscale twice in `step`. In (iii), the last batch of each epoch has 112
examples (micro-batches 32, 32, 32, 16), and the $b_j/B$ weighting handles it. The two runs agree to float32 rounding over 141 steps.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| Correct $b_j/B$ weighting, so ragged micro-batches match the full batch (assert passes) | 4 |
| `zero_grad` once per optimizer step, `step`/`update` once, `backward` once per micro-batch | 2 |
| `unscale_` before `clip_grad_norm_`; shows the $S$-times norm without it and explains it | 3 |
| Same-seed 3-epoch comparison with a sensible tolerance and an explanation of the residual difference | 3 |
| Readable, typed, shapes or sizes asserted where it matters | 2 |

**Likely mistakes:**

- Dividing by the number of micro-batches (14.9% error on 50/50/28 here).
- Calling `scaler.update()` once per micro-batch. The scale then changes in the middle of an accumulation, and the
  micro-batches are summed at different scales.
- Calling `opt.zero_grad()` inside the micro-batch loop, which throws away the earlier micro-batches.
- Expecting bit-identical float32 losses between the two runs. Summation order differs, so differences of about 1e-5 are
  normal; differences of about 1e-1 mean a bug.
- Comparing gradients after `opt.step()` instead of before it.

## Exercise 3 (think)

**Strong answer.** Fixed part first: $P = 3.5 \times 10^8$, so in float32 with Adam $16P = 5.6$ GB. That fits in about 15 GB, so the out-of-memory
error comes from the activations at batch 32 (more than about 9 GB, plus the CUDA context and allocator headroom). Everything
that targets $Ba$ is therefore the right lever.

- **(a) `model.half()` with Adam:** halves everything (weights, gradients and Adam state in fp16, about $8P = 2.8$ GB, and the activations).
  But it is not mixed precision. Updates below $\varepsilon|w| \approx 10^{-3}|w|$ vanish, gradients underflow with no scaler, Adam's second moment
  $g^2$ underflows (a gradient of $10^{-4}$ squared is $10^{-8}$, which is 0 in fp16), and its default `eps=1e-8` is itself 0 in fp16, so the
  division can produce `inf`. **Likely to change the result for the worse, or produce NaN. Do not use.**
- **(b) fp16 autocast plus `GradScaler`:** the fixed part is unchanged (plus about $2P = 0.7$ GB of cached fp16 weight copies), and the
  activations roughly halve. It is the only option that is also *faster*, because a T4's tensor cores need fp16. The result
  matches fp32 within noise, as long as the scale stays healthy.
- **(c) Batch 8 × 4 accumulation:** activations divided by 4. Mathematically the same gradient, provided there is no BatchNorm
  (a transformer uses LayerNorm, which is fine). Slower per example, because smaller matrix multiplies use the GPU worse
  (C4.1), but the number of optimizer steps and the learning rate are unchanged.
- **(d) Activation checkpointing:** activations from about $L$ layers' worth to about $2\sqrt{L}$, for about +30% time. Identical result.

Order: (b) first, since it saves memory and speeds things up. If it still does not fit, (c), which keeps the effective batch,
or (d) if a micro-batch of 8 is too slow. Combine them if needed. Never (a). Log: `torch.cuda.max_memory_allocated()` per step;
steps or tokens per second; the loss curve over the first few hundred steps against a short fp32 baseline at a batch that
fits; `scaler.get_scale()` and the number of skipped steps; and the global gradient norm. Each change should leave the loss
curve where it was while moving memory and speed as predicted.

**Weak answer:** "Use `model.half()`, it halves memory." It misses that the fixed part already fits and the activations are the
problem. It ignores fp16's update and underflow problems, and it does not quantify anything.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| Computes $16P = 5.6$ GB and concludes the activations are the problem | 2 |
| (a) rejected with concrete reasons (lost updates, underflow, Adam's `eps` and $g^2$) | 2 |
| (b) activations halved, fixed part unchanged, faster on a T4 | 2 |
| (c) activations /4, same gradient, BatchNorm caveat, slower per example | 2 |
| (d) $\sqrt{L}$ saving, about +30% time, identical gradients | 2 |
| A sensible order plus concrete things to log | 2 |

## Scoring

Total 40 pts. Pass ≥ 70% (28 pts). Topic ids to revisit for each lost criterion: float formats and rounding → A3.4, this
lesson's math section; memory terms → C4.1; accumulation and `.grad` adding up → C2.1; BatchNorm → C3.4; clipping → C4.3.
