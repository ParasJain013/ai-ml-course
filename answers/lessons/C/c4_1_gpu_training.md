# Answer key: C4.1 Training on a Colab/Kaggle GPU: moving work to the device, throughput, memory

Lesson: [`lessons/C/c4_1_gpu_training.md`](../../../lessons/C/c4_1_gpu_training.md)

## Exercise 1 (by hand)

**Solution.** Network 1024 → 2048 → 2048 → 10, ReLU after each hidden layer, Adam, float32, $B = 512$.

**(a) Parameters and state.**

- Layer 1: $1024 \times 2048 + 2048 = 2{,}097{,}152 + 2{,}048 = 2{,}099{,}200$.
- Layer 2: $2048 \times 2048 + 2048 = 4{,}194{,}304 + 2{,}048 = 4{,}196{,}352$.
- Layer 3: $2048 \times 10 + 10 = 20{,}490$.
- $P = 6{,}316{,}042$. Weights + gradients + Adam's $\mathbf{m}$ and $\mathbf{s}$: $16P = 101{,}056{,}672$ bytes $\approx 101.1$ MB.

**(b) Saved activations.** Each linear layer saves its input; each ReLU saves its output, which is the same tensor as
the next layer's input, so it is stored once; cross-entropy saves the log-probabilities and the labels.

| Tensor | Shape | Bytes per example |
|---|---|---|
| input $\mathbf{x}$ (saved by layer 1) | `(512, 1024)` | 4,096 |
| ReLU 1 output (ReLU 1 and layer 2) | `(512, 2048)` | 8,192 |
| ReLU 2 output (ReLU 2 and layer 3) | `(512, 2048)` | 8,192 |
| log-probabilities | `(512, 10)` | 40 |
| labels, int64 | `(512,)` | 8 |

$a = 20{,}528$ bytes per example; for the batch $512 \times 20{,}528 = 10{,}510{,}336$ bytes $\approx 10.5$ MB (plus a 4-byte scalar). Total $\approx 111.6$ MB.
The pre-activations (layer outputs before ReLU) are not saved.

**(c) FLOPs per step:** $6PB = 6 \times 6{,}316{,}042 \times 512 = 19{,}402{,}881{,}024 \approx 19.4$ GFLOP.

**(d)** $19.4 \times 10^9 / (4 \times 10^{12}) = 4.85$ ms per step; $512/0.00485 \approx 105{,}600$ examples per second (exactly $4 \times 10^{12}/(6P) = 105{,}551$).

**(e)** Plain SGD keeps no state: weights + gradients $= 8P = 50{,}528{,}336$ bytes $\approx 50.5$ MB. Activations do not change.

**(f)** First layer: FLOP $= 2 \times B \times 1024 \times 2048$; bytes $= 4(1024B + 1024 \times 2048 + 2048B) = 4(3072B + 2{,}097{,}152)$.

- $B = 512$: $2{,}147{,}483{,}648 / 14{,}680{,}064 = 146.3$ FLOP/byte: compute-bound (above 25).
- $B = 8$: $33{,}554{,}432 / 8{,}486{,}912 = 3.95$ FLOP/byte: memory-bound. Reading the 8.4 MB weight matrix dominates.
- (As $B \to \infty$ the intensity tends to $2 \times 1024 \times 2048/(4 \times 3072) = 341$.)

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) $P = 6{,}316{,}042$ and $16P \approx 101$ MB | 2 |
| (b) Correct list of saved tensors (ReLU output stored once, pre-activations not saved) | 3 |
| (b) $a = 20{,}528$ B, batch ≈ 10.5 MB | 1 |
| (c) $\approx 19.4$ GFLOP with $6PB$ | 2 |
| (d) ≈ 4.85 ms, ≈ 105,600 examples/s | 1 |
| (e) $8P \approx 50.5$ MB | 1 |
| (f) Both intensities and the memory/compute-bound verdicts | 2 |

**Likely mistakes:**

- Forgetting the biases, or counting $6P$ per step instead of per example (off by a factor 512).
- Counting every layer output twice (pre- and post-ReLU, or ReLU output and next layer's input separately).
- Counting the optimizer state as $4P$ for Adam (it keeps two tensors, $\mathbf{m}$ and $\mathbf{s}$).
- Mixing MB ($10^6$) and MiB ($2^{20}$): both are fine if consistent; say which one you use.
- In (f), forgetting that the weight matrix has to be read at all: then the intensity looks constant in $B$.

## Exercise 2 (code)

**Solution:** [`c4_1_gpu_training_ex2.py`](c4_1_gpu_training_ex2.py). The function deep-copies the model, runs one forward
pass under `saved_tensors_hooks`, a backward pass and an optimizer step, then sums bytes of parameters, buffers, gradients,
optimizer state tensors and distinct saved tensors.

```text
== breakdown at batch 64 ==
Adam          weights 1,632,296 B, buffers 4,104 B, grads 1,632,296 B, optimizer 3,264,592 B, activations 736,260 B
SGD momentum  weights 1,632,296 B, buffers 4,104 B, grads 1,632,296 B, optimizer 1,632,296 B, activations 736,260 B
saved tensors (shape dtype: count):
  (64, 784) float32: 1
  (64, 512) float32: 4
  (512,) float32: 4
  (64, 10) float32: 1
  (64,) int64: 1
  () float32: 1

== fixed and per-example parts ==
per example 11,376 B; batch-independent saved tensors 8,196 B; fixed total 6,541,484 B
largest batch within 67,108,864 B (64 MiB): 5,324
measured at batch 5,324: 67,107,308 B -> fits: True
measured at batch 8,192: 99,733,676 B -> fits: False
```

Every byte of the activations: per example, the input (784 × 4 = 3,136), four `(B, 512)` float32 tensors (4 × 2,048 = 8,192),
the log-probabilities (40) and the label (8): 11,376 B. The four `(B, 512)` tensors are the first linear layer's output
(BatchNorm needs its input), the ReLU's output, **dropout's mask** and dropout's output (the second linear layer's input).
On the CPU, dropout is computed as `x * mask` with a float32 mask already scaled by $1/(1 - p)$, so it costs as much as an
activation; on a GPU, PyTorch's fused dropout keeps a 1-byte boolean mask (VERIFY (as of 2026-11), PyTorch 2.14). BatchNorm also
saves four `(512,)` vectors that do not grow with the batch: its running mean and variance and the batch's mean and inverse
standard deviation (8,192 B), plus a scalar. The BatchNorm running statistics are buffers (4,104 B with the batch counter),
not parameters: they have no gradient and no optimizer state. SGD with momentum keeps one buffer per parameter ($4P$),
Adam two ($8P$).

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| Measurement function: one real step on a copy; weights, grads, optimizer state, activations | 4 |
| Distinct saved tensors counted once; parameters excluded | 2 |
| Every activation byte explained, including dropout's mask and BatchNorm's batch-independent tensors | 3 |
| Adam vs SGD-momentum optimizer state ($8P$ vs $4P$) | 1 |
| `largest_batch` from a fixed + per-example model, confirmed by measuring at that batch and above | 3 |
| Readable, typed | 1 |

**Likely mistakes:**

- Measuring on the original model, which leaves gradients and optimizer state behind and changes BatchNorm's running stats.
- Using `untyped_storage().nbytes()`: a slice of a big tensor reports the whole storage (the lab's first draft made this
  exact mistake and over-counted 70×).
- Reading the memory before `opt.step()`: Adam's state does not exist until the first step.
- Forgetting `model.train()`: in eval mode dropout saves nothing and BatchNorm saves different tensors.
- Reporting a GPU `max_memory_allocated()` as "the model's memory" without saying it also contains temporaries; the gap is
  typically 10–30% for small models (VERIFY on your session).

## Exercise 3 (think)

**Strong answer:** Measure before changing anything. (1) *Data loading on the CPU* is the most likely bottleneck: PIL
augmentations in the main process with `num_workers=0`, on a 2-core Colab machine. Confirm by timing one epoch of the
loader alone (iterate it without the model): if that alone takes most of the epoch, it is the bottleneck. Fix:
`num_workers=2` (Colab's core count; VERIFY), `pin_memory=True`, `persistent_workers=True`, tensor-based `transforms.v2` or GPU
augmentation, or pre-decode the images to a uint8 tensor once. (2) *Per-step synchronization*: `loss.item()` and `print`
every step make the CPU wait for the GPU, so the next batch is not queued in advance. Confirm with the PyTorch profiler
or by removing the print and re-timing. Fix: log every 50–100 steps, accumulate `loss.detach()` on the device. (3) *Small
batch*: 32 images of 32×32 is little work per kernel launch; the GPU is underfed. Confirm by timing a repeated single
batch at sizes 32, 128, 512 (pure compute). Fix: batch 128–256, plus float16 mixed precision (C4.2) for the T4's tensor
cores.

Fixes (1) and (2) change only speed (the augmentation must be the same transform, and with workers the random streams
change, so results are not bitwise identical, but statistically the same). Fix (3) changes the training: fewer steps per
epoch and different gradient noise, so the learning rate (often scaled with the batch, then checked with a range test),
the warmup and the schedule's length in steps must be re-tuned (C3.2). Mixed precision changes numerics slightly and
needs a gradient scaler in float16.

**Weak answer:** "Use a bigger GPU or a bigger batch size." It changes the most expensive or most invasive thing first,
measures nothing, and misses that a bigger batch changes the training result while the data loader is the likely
problem.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Data loading identified as the likely bottleneck, with a measurement to confirm it | 2 |
| `.item()`/`print` synchronization identified, with a measurement | 2 |
| Small batch identified, with a measurement | 1 |
| Concrete fixes for each | 1 |
| Says which fixes change the result and what must be re-tuned (LR, warmup, schedule) | 2 |

## Scoring

Total 34 pts. Pass ≥ 70% (24 pts). Topic ids to revisit for each lost criterion: parameter and FLOP counting → this
lesson's math and A2.2; what autograd saves → C1.2, C1.3; optimizer state → C3.1; batch size and learning rate → C3.2;
data loading → C2.2; devices → C2.3.
