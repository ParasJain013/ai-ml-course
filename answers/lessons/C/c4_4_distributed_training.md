# Answer key: C4.4 Distributed training concepts: data parallel, DDP, FSDP

Lesson: [`lessons/C/c4_4_distributed_training.md`](../../../lessons/C/c4_4_distributed_training.md)

## Exercise 1 (by hand)

**Solution.** (b), (c) and (d) were also checked with the lab's `ring_allreduce` and `zero_memory`.

**(a)** DDP computes $\frac{1}{4}\sum_k \mathbf{g}_k$, where $\mathbf{g}_k$ is rank $k$'s mean. An example on a 40-rank gets weight $\frac{1}{4 \times 40} = \frac{1}{160}$, and an example on the
8-rank gets $\frac{1}{4 \times 8} = \frac{1}{32}$. The correct weight is $\frac{1}{128}$. So the 120 examples on the first three ranks are at $128/160 = 0.8\times$, and the 8
examples on the last rank are at $128/32 = 4\times$. Fix: rank $k$ multiplies its mean loss by $Kb_k/B$ before `backward()` (DDP still divides by $K$),
which is $4 \times 40/128 = 1.25$ for the first three ranks and $4 \times 8/128 = 0.25$ for the last. Better still, give every rank the same number of
examples (`DistributedSampler` pads; or `drop_last=True`).

**(b)** Gradient: $1.3 \times 10^9 \times 2$ B $= 2.6$ GB. Each GPU sends $2 \times \frac{7}{8} \times 2.6 = 4.55$ GB per step. At 50 GB/s that is $4.55/50 = 0.091$ s, about 91 ms,
if none of it overlaps with backward. DDP's bucketing hides most of it behind the backward pass when backward takes longer
than that.

**(c)** $P = 13 \times 10^9$, $K = 16$:

| Strategy | Formula | GB per GPU | + 10 GB activations | Fits 40 GB? |
|---|---|---|---|---|
| DDP | $16P$ | 208 | 218 | no |
| ZeRO-1 | $4P + 12P/16$ | $52 + 9.75 = 61.75$ | 71.75 | no |
| ZeRO-2 | $2P + 14P/16$ | $26 + 11.375 = 37.375$ | 47.4 | no |
| ZeRO-3 / FSDP | $16P/16$ | 13 | 23 | yes |

ZeRO-3 is the only one that fits, and it also leaves room for the temporary full-size copy of the layer being gathered.

**(d)** Chunks of 2 elements. Reduce-scatter (1 step): $W_0$ sends chunk 0, $[1, 2]$, to $W_1$, giving $W_1 = [11, 22, 30, 40]$; at the same time $W_1$ sends
chunk 1, $[30, 40]$, to $W_0$, giving $W_0 = [1, 2, 33, 44]$. All-gather (1 step): $W_0$ sends its finished chunk 1, $[33, 44]$, so $W_1 = [11, 22, 33, 44]$;
$W_1$ sends its finished chunk 0, $[11, 22]$, so $W_0 = [11, 22, 33, 44]$. Each worker sent 4 numbers: $2(K - 1)N/K = 2 \times 1 \times 4/2 = 4$. With $K = 2$ the ring
is just a swap, in two halves.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) 0.8× and 4×, and the $Kb_k/B$ correction (or equal shards) | 3 |
| (b) 2.6 GB gradient, 4.55 GB sent, about 91 ms | 2 |
| (c) All four rows right, and only ZeRO-3 fits | 4 |
| (d) Both steps traced with simultaneous sends, 4 numbers sent each | 3 |

**Likely mistakes:**

- In (a), only noticing the last rank. Every example's weight is wrong.
- In (b), using 4 bytes per parameter (the gradients are bf16) or $2N$ instead of $2N(1 - 1/K)$; or confusing GB and Gb (network
  links are often quoted in gigabits per second).
- In (c), sharding the 16-bit weights in ZeRO-1 or ZeRO-2 (only stage 3 does), or forgetting the activations.
- In (d), applying the first send before computing the second, so that $W_1$ forwards a value it has only just received.

## Exercise 2 (code)

**Solution:** [`c4_4_distributed_training_ex2.py`](c4_4_distributed_training_ex2.py). The key changes from the lab's ring: the
reduce-scatter is shifted by one chunk so that worker $k$ ends up owning chunk $k$, and the all-gather starts from owned chunks
only. One step of ZeRO-1:

```python
grads = [shard_grad(theta, idx[k::K]) for k in range(K)]                 # each worker: its shard's gradient
owned_g, _ = ring_reduce_scatter([[g[s] for s in slices] for g in grads])  # worker k: summed slice k only
for k in range(K):
    g = owned_g[k] / K                                                    # average
    m[k] = b1 * m[k] + (1 - b1) * g;  v[k] = b2 * v[k] + (1 - b2) * g * g  # Adam state for slice k only
    new_slices.append(theta[slices[k]] - LR * (m[k] / (1 - b1**t)) / (np.sqrt(v[k] / (1 - b2**t)) + eps))
gathered, _ = ring_all_gather(new_slices)                                 # everyone gets the new parameters
```

```text
== ring halves on small arrays ==
reduce-scatter then all-gather = all-reduce: OK (6 + 6 numbers sent per worker, N = 8, K = 4)

== ZeRO-1 versus torch.optim.Adam, 10 steps, float64 ==
P = 1,539 parameters; after 10 steps max abs difference from torch.optim.Adam 5.7e-15: OK
Adam state per worker: 6,160 B (worker 0) versus 24,624 B for plain Adam, 1/4 of it
numbers sent per worker per step: 2,308 (reduce-scatter of gradients + all-gather of parameters) = 2 (K - 1) P / K = 2,308, the same as one all-reduce

== done ==
~ elapsed: 1.4 s
```

The point of the last line: ZeRO-1 cuts optimizer memory by $K$ at *no* extra communication. Instead of all-reducing
gradients (reduce-scatter plus all-gather of gradients), it reduce-scatters the gradients and all-gathers the updated
*parameters*. ($P = 1{,}539$ does not divide by 4, so the slices are 385, 385, 385 and 384, and the count is rounded.)

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| `ring_reduce_scatter` leaves each worker with exactly the summed slice it owns; `ring_all_gather` correct | 4 |
| Adam state kept per slice only, with correct bias correction and a shared step counter | 3 |
| Parameters equal `torch.optim.Adam` after 10 steps in float64, with a tight tolerance | 3 |
| Memory and communication counts reported and interpreted (same traffic as all-reduce) | 2 |
| Readable, typed, shapes stated | 2 |

**Likely mistakes:**

- Dividing by $K$ twice (once in the reduce-scatter, once in the update), or not at all.
- A slice-ownership mismatch: worker $k$ updates slice $k$ but holds the gradient sum for slice $k + 1$. The lab's ring finishes
  one chunk off, which is the reason for the shift.
- Applying the update to a full copy of $\boldsymbol{\theta}$ on every worker. That gives the right numbers but is not ZeRO: the point is
  that each worker touches only its slice of the state.
- Comparing against `AdamW`, or with a different `eps` or `lr`.

## Exercise 3 (think)

**Strong answer.** Two separate problems; treat them separately.

*Speed (3.1× instead of about 8×).* Candidates: (1) communication not hidden. The per-GPU batch of 32 may give a backward pass
shorter than the all-reduce, especially if the GPUs talk over PCIe rather than NVLink. (2) Data loading. 8 processes, each
with its own `DataLoader` workers, competing for the node's CPU cores and disk. (3) Synchronization in the loop: `.item()` or
logging every step, rank 0 doing evaluation or checkpointing while the others wait at the next all-reduce (a straggler).
(4) DDP overhead from `find_unused_parameters=True`, or gradient accumulation without `no_sync()`. Measure before changing
anything: the per-step time on 1 GPU at batch 32 against 8 GPUs at 32 each (a weak-scaling test); a `torch.profiler` trace on
one rank showing NCCL all-reduce time and whether it overlaps backward; a run under `no_sync()` (no communication) as an
upper bound; `nvidia-smi` utilization per GPU; and an epoch of data loading alone. Fixes follow from what you find: a
larger per-GPU batch or gradient bucketing settings, more loader workers (or preprocessed data), removing per-step syncs,
moving rank-0 work off the critical path.

*Accuracy (−1.5 points).* The global batch went from 32 to 256 while the learning rate stayed the same. There are 8× fewer
optimizer steps per epoch at the same step size, so the run is effectively under-trained. Also check: BatchNorm statistics
computed per GPU over 32 (use `SyncBatchNorm` if the batch per GPU is small); `sampler.set_epoch` missing, so every epoch
sees the same order; the validation metric computed on rank 0's shard only, or `DistributedSampler`'s padding counting
duplicated examples. Measure: compare loss against *examples seen* for both runs, and evaluate on one process over the full
validation set. Fix: scale the learning rate with the batch (linear scaling as a starting point) with warmup, and re-tune;
or keep the global batch at 32 (4 per GPU), which is worse for speed.

**Weak answer:** "Distributed training always has overhead; use a faster interconnect." It treats the accuracy drop as noise,
ignores the 8× batch change, and proposes buying hardware without measuring where the time goes.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| Separates the speed and accuracy problems | 1 |
| At least three plausible speed causes (communication, data loading, syncs/stragglers, DDP settings) | 3 |
| Concrete measurements that distinguish them (weak-scaling test, profiler, `no_sync` bound, loader-only epoch) | 3 |
| Identifies the 8× effective batch with an unchanged learning rate as the main accuracy cause | 3 |
| Other accuracy checks (BatchNorm, `set_epoch`, evaluation on the full set) | 2 |
| Sensible fixes tied to the measurements | 2 |

## Scoring

Total 40 pts. Pass ≥ 70% (28 pts). Topic ids to revisit for each lost criterion: averaging and accumulation → C4.2;
memory terms → C4.1; Adam → C3.1; learning rate and batch size → C3.2; BatchNorm → C3.4; samplers and loaders → C2.2;
measuring and synchronization → C4.1.
