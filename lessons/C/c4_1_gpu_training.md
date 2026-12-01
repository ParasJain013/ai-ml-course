# C4.1 Training on a Colab/Kaggle GPU: moving work to the device, throughput, memory

**Core** · Part C, week C4 (course week 16) · ~2.5 h · Lab:
[`labs/C/c4_1_gpu_training.py`](../../labs/C/c4_1_gpu_training.py)

## Why it matters

From Part D on, most training runs need a GPU, and on this course the GPU is a free Colab or Kaggle session that
disconnects, has a fixed amount of memory and a weekly quota. Two skills decide whether that time is used well. The
first is **measuring correctly**: a GPU runs work asynchronously, so a naive timer reports the time to *queue* the
work, not to do it, and every "my GPU code is 1,000× faster" claim you will see in a pull request comes from that. The
second is **budgeting memory**: "CUDA out of memory" is the most common error in deep learning, and you can predict it
on paper from the parameter count, the optimizer and the batch size before you burn a session finding out.

## Prerequisite check

- Can you say what `.to(device)` does to a tensor and to a module, and why the optimizer is built after moving the
  model? If not, revisit [C2.3](c2_3_saving_reproducibility_devices.md).
- Can you write a training loop with a `DataLoader`, and say what `batch_size`, `shuffle` and `num_workers` do? If not,
  revisit [C2.2](c2_2_dataset_dataloader_training_loop.md).
- Can you say how many numbers Adam stores per parameter besides the weight and its gradient? If not, revisit
  [C3.1](c3_1_optimizers.md).
- Can you say which intermediate values backprop needs from the forward pass of `relu(x @ W + b)`? If not, revisit
  [C1.2](c1_2_backprop_by_hand.md).
- Can you count the multiplications in the matrix product of shapes `(n, k)` and `(k, m)`? If not, revisit
  [A2.2](../A/a2_2_matrix_multiplication_inverse.md).

## Intuition

**A GPU is a throughput machine.** A CPU has a dozen cores that are each fast at complicated, branchy work. A GPU has
thousands of simple arithmetic units that are fast only when they all do the same operation on different numbers at
once. A matrix multiply is exactly that, which is why deep learning moved to GPUs. The catch is that small jobs leave
most of the units idle: a GPU multiplying two 64×64 matrices is a 2,000-seat stadium hosting a team meeting.

**Feeding the units is the hard part.** Every number an operation uses has to come from memory. If an operation does
only a few arithmetic steps per number it reads, the arithmetic units wait on memory and the operation is
**memory-bound**; if it does many, it is **compute-bound**. A large matrix multiply reuses each number many times, so it is
compute-bound; adding two vectors uses each number once, so it is memory-bound. Bigger batches turn a layer's matrix
multiply into a bigger one, which is the main reason **throughput** (examples per second) rises with the batch size, up to
the point where the hardware is saturated or the memory runs out.

**The GPU works asynchronously.** When Python executes `y = x @ W` on a CUDA tensor, PyTorch puts a "kernel" (a GPU
function) on a queue and returns immediately; the GPU works through the queue in order while Python carries on. That
is good: the CPU prepares the next batch while the GPU computes. It also means a timer that stops right after the
line measures only the queueing. `torch.cuda.synchronize()` blocks until the queue is empty; anything that needs a value
on the CPU (`loss.item()`, `print(tensor)`, `.cpu()`, `.tolist()`) synchronizes too, as a side effect.

**Host and device memory are separate.** Each batch has to be copied from CPU RAM ("host") to GPU memory ("device")
over the PCIe bus, which is much slower than either memory. Copies are faster from **pinned memory** (RAM the operating
system promises not to move, so the GPU can read it directly), and with `non_blocking=True` they overlap with compute. The
`DataLoader`'s `num_workers` runs the loading and transforms in separate processes so the GPU is not waiting for the CPU
to decode images.

**What fills GPU memory during training.** Four things: the weights; one gradient per weight; the optimizer's state
(two numbers per weight for Adam); and the **activations** saved during the forward pass for use in the backward pass.
The first three depend only on the model; the activations grow linearly with the batch size. That is why "out of
memory" is fixed first by a smaller batch.

> **Bridge:** the asynchronous GPU queue is a message queue in front of a worker service. `launch()` is `queue.add(job)`:
> it returns as soon as the job is accepted, and timing the HTTP handler that enqueues it tells you nothing about how
> long the job takes. `torch.cuda.synchronize()` is awaiting the job's completion. **Where it breaks:** a message queue
> runs jobs on many workers in any order; the default CUDA stream runs kernels strictly in order, one after another,
> so you never need to worry that kernel 2 reads a result kernel 1 has not written yet.

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $P$ | number of trainable parameters | int |
| $B$ | batch size | int |
| $a$ | bytes of activations saved per example for the backward pass | bytes |
| $M$ | training memory | bytes |
| $F$ | floating-point operations (FLOP; a multiply and an add count as 2) | FLOP |
| $I$ | arithmetic intensity: FLOP per byte moved to or from memory | FLOP/byte |
| $\Pi$, $\beta$ | the hardware's peak compute and memory bandwidth (in this lesson only) | FLOP/s, byte/s |
| $N$ | examples processed in a timed interval; $t$ its duration | int, s |

**FLOPs of a matrix product.** For $\mathbf{A}$ of shape `(n, k)` and $\mathbf{B}$ of shape `(k, m)`, each of the $nm$ entries of $\mathbf{A}\mathbf{B}$ is a dot product of
length $k$: $k$ multiplications and $k - 1 \approx k$ additions. So $F = 2nkm$. For two square $n \times n$ matrices, $F = 2n^3$.

**FLOPs of a training step.** A linear layer with weight $\mathbf{W}$ `(d_in, d_out)` on a batch $\mathbf{X}$ `(B, d_in)` costs $2Bd_{\text{in}}d_{\text{out}}$ forward, that is 2
FLOP per weight per example. The backward pass computes two products of the same size (C1.2): $\partial\mathcal{L}/\partial\mathbf{X} = \mathbf{G}\mathbf{W}^\top$ and
$\partial\mathcal{L}/\partial\mathbf{W} = \mathbf{X}^\top\mathbf{G}$, where $\mathbf{G}$ `(B, d_out)` is the gradient arriving from above: 4 FLOP per weight per example. Adding up,

$$F_{\text{train}} \approx 6\,P \text{ FLOP per example.}$$

It ignores activations, biases and the optimizer update, which are small next to the matrix products for any network
dominated by linear or convolutional layers. (A convolution reuses each weight at many positions, so for CNNs count
FLOPs per layer instead; D1.1.)

**Memory of a training step** (float32, 4 bytes per number):

$$M \approx \underbrace{4P}_{\text{weights}} + \underbrace{4P}_{\text{gradients}} + \underbrace{8P}_{\text{Adam } \mathbf{m}, \mathbf{s}} + B\,a = 16P + Ba.$$

With SGD and momentum the optimizer term is $4P$ (one velocity per weight), so $12P$; with plain SGD, $8P$. On a GPU, PyTorch's
allocator rounds every block up and keeps freed blocks for reuse, the CUDA context itself takes several hundred MB that
`torch.cuda.max_memory_allocated()` does not count (but `nvidia-smi` does), and the backward pass needs some temporary
buffers. Budget with the formula, then leave headroom.

**What is in $a$.** Autograd saves exactly the tensors each backward formula needs. For `Linear → ReLU → Linear →
cross-entropy` that is: the input $\mathbf{x}$ (to compute $\partial\mathcal{L}/\partial\mathbf{W}_1 = \mathbf{X}^\top\mathbf{G}$); the ReLU *output* (ReLU's derivative is 1 where the output is
positive, and the second layer needs the same tensor as its input, so it is stored once); the log-probabilities (the
gradient of cross-entropy is $\operatorname{softmax}(\mathbf{z}) - \text{one-hot}(y)$, computed from them); and the integer label. The first layer's output *before* the
ReLU is not saved: no backward formula needs it.

**Arithmetic intensity and the roofline.** An operation that does $F$ FLOP and moves $D$ bytes has intensity $I = F/D$. It
cannot run faster than $\Pi$ (compute) and cannot move bytes faster than $\beta$, so its achieved FLOP/s is at most

$$\min(\Pi,\; \beta I).$$

The **ridge point** $I^* = \Pi/\beta$ separates memory-bound operations ($I < I^*$) from compute-bound ones. For an $n \times n$ float32 matmul,
$F = 2n^3$ and at least $D = 3 \times 4n^2$ bytes move (read both inputs, write the output), so $I = 2n^3/12n^2 = n/6$: it grows with $n$. That is
the first panel of the key plot.

**Throughput.** Examples per second $= N/t$, with $t$ measured between two synchronizations. The achieved FLOP/s of training
is then about $6P \times N/t$, and its ratio to the hardware's peak is the **utilization** of the run.

## Worked example by hand

**The lesson's MLP**, 784 → 256 → 10, trained with Adam in float32.

1. Parameters: $784 \times 256 + 256 + 256 \times 10 + 10 = 200{,}704 + 256 + 2{,}560 + 10 = 203{,}530$.
2. Weights, gradients and Adam state: $16 \times 203{,}530 = 3{,}256{,}480$ bytes $= 3.26$ MB.
3. Saved activations per example: $\mathbf{x}$ (784 floats), ReLU output (256), log-probabilities (10), all float32, plus one int64
   label: $(784 + 256 + 10) \times 4 + 8 = 4{,}208$ bytes.
4. Batch 64: $64 \times 4{,}208 = 269{,}312$ bytes $= 0.27$ MB, total $3.53$ MB. Batch 1,024: $4.31$ MB of activations, total $7.57$ MB. The
   activations overtake the fixed part at $B = 3{,}256{,}480/4{,}208 \approx 774$.
5. FLOPs per training example: $6 \times 203{,}530 = 1.22$ MFLOP.
6. Arithmetic intensity of the first layer, $(B, 784) \,@\, (784, 256)$ in float32: FLOP $= 2 \times B \times 784 \times 256$; bytes $= 4(784B + 784 \times 256 + 256B)$.
   - $B = 16$: $6{,}422{,}528$ FLOP over $4 \times (12{,}544 + 200{,}704 + 4{,}096) = 869{,}376$ bytes: $7.4$ FLOP per byte.
   - $B = 1{,}024$: $411{,}041{,}792$ FLOP over $4 \times (802{,}816 + 200{,}704 + 262{,}144) = 5{,}062{,}656$ bytes: $81.2$ FLOP per byte.

   At $B = 16$ the weight matrix (200,704 numbers) is read for only 16 examples; at 1,024 each weight read is reused 1,024
   times. A Colab T4 has roughly $\Pi = 8$ TFLOP/s in float32 and $\beta = 320$ GB/s (VERIFY (as of 2026-11), NVIDIA's T4
   datasheet), so $I^* \approx 25$: batch 16 is memory-bound, batch 1,024 is compute-bound.

```text
== worked example: memory and FLOPs by hand ==
parameters: 784*256 + 256 + 256*10 + 10 = 203,530
weights + grads + Adam m + Adam s: 16 B x 203,530 = 3,256,480 B = 3.26 MB
activations saved per example: (784 + 256 + 10) x 4 B + 8 B = 4,208 B
  batch   64: activations 0.27 MB, total 3.53 MB
  batch 1024: activations 4.31 MB, total 7.57 MB
training FLOPs per example ~ 6 x params = 1.22 MFLOP
one (n, n) @ (n, n) matmul = 2 n^3 FLOP: n = 1024 -> 2.15 GFLOP
first layer, batch   16: 6,422,528 FLOP / 869,376 B = 7.4 FLOP per byte
first layer, batch 1024: 411,041,792 FLOP / 5,062,656 B = 81.2 FLOP per byte
```

## Key plot

![Left: on the laptop CPU a 128 by 128 matmul achieves about 45 GFLOP/s and a 2048 by 2048 one over 300, because small matrices leave the hardware idle. Right: training throughput rises from about 9,000 examples per second at batch 16 to about 70,000 at batch 1,024](img/c4_1_flops_throughput.png)

Both panels say the same thing: small units of work waste the hardware. This run is the laptop CPU; on a GPU the
effect is far larger (a GPU has many more units to keep busy), and with `GPU_SCALE = True` the left panel adds a
"no sync" line that climbs to impossible numbers. Your timings will differ; the shape will not.

## From scratch in NumPy

This lesson is about hardware, so "from scratch" means building the two measurement tools yourself: an asynchronous
device, to see why timers need a synchronization, and a memory counter that checks the hand estimate.

**An asynchronous device in 20 lines.** A queue and a worker thread: `launch()` puts a job on the queue and returns,
`synchronize()` waits until the queue is drained. That is the CUDA execution model.

```python
class ToyAsyncDevice:
    def __init__(self):
        self.jobs = queue.Queue()
        self.worker = threading.Thread(target=self._run, daemon=True); self.worker.start()
    def _run(self):
        while (job := self.jobs.get()) is not None:
            job(); self.jobs.task_done()
        self.jobs.task_done()
    def launch(self, job):  self.jobs.put(job)     # returns immediately, like a kernel launch
    def synchronize(self):  self.jobs.join()       # block until every queued job has finished

t = time.perf_counter()
for _ in range(10):
    dev.launch(lambda: A @ A)                      # A is (1024, 1024)
t_launch = time.perf_counter() - t                 # what a timer without synchronize() reports
dev.synchronize()
t_true = time.perf_counter() - t
```

```text
== from scratch: timing an asynchronous device ==
~ 10 launches returned after 0.03 ms; the work finished after 69.5 ms
timer without synchronize() saw less than 10% of the real time: True
```

The ratio is thousands to one. **The correct GPU timer** therefore warms up first (the first call pays for memory
allocation, kernel selection and, on CUDA, creating the context), synchronizes before starting the clock, and
synchronizes again before stopping it:

```python
def time_it(fn, repeats=3):
    fn(); sync()                                   # warm-up
    times = []
    for _ in range(repeats):
        t = time.perf_counter(); fn(); sync()      # sync() = torch.cuda.synchronize() on a GPU
        times.append(time.perf_counter() - t)
    return float(np.median(times))
```

**The matmul benchmark** applies it to square matrices of growing size and divides $2n^3$ by the time:

```text
== matmul benchmark ==
~ cpu  n=  128:     0.09 ms      44.9 GFLOP/s
~ cpu  n=  256:     0.20 ms     170.2 GFLOP/s
~ cpu  n=  512:     1.48 ms     180.9 GFLOP/s
~ cpu  n= 1024:    11.86 ms     181.0 GFLOP/s
~ cpu  n= 2048:    50.73 ms     338.7 GFLOP/s
cuda benchmark skipped: no CUDA device (run on Colab/Kaggle with GPU_SCALE = True)
cpu: n=2048 achieves more FLOP/s than n=128: True
```

Lines starting with `~` are timings; yours will differ. On a T4 in float32 expect the GPU line to rise to a few
TFLOP/s for $n \ge 2048$ and to stay far below that for $n = 256$ (VERIFY (as of 2026-11) on your session). The lab also prints the
same benchmark *without* `synchronize()`: its "TFLOP/s" exceed the chip's peak, which is how you know the number is a lie.

**A memory counter.** `torch.autograd.graph.saved_tensors_hooks(pack, unpack)` calls `pack(t)` for every tensor autograd saves
for the backward pass. Counting their bytes (once per distinct tensor, and leaving out the parameters, which are
already counted as weights) gives $Ba$ exactly. The optimizer's state is in `opt.state`, one dictionary per parameter:

```python
def saved_activation_bytes(model, X, y):
    param_ptrs = {p.data_ptr() for p in model.parameters()}
    seen = {}
    def pack(t):
        if t.data_ptr() not in param_ptrs:
            seen[t.data_ptr()] = t.numel() * t.element_size()   # the same tensor saved twice counts once
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = nn.functional.cross_entropy(model(X), y)
    loss.backward()
    return sum(seen.values())
```

```text
== memory: hand estimate versus measured (CPU) ==
batch   64: weights 814,120 B, grads 814,120 B, Adam state 1,628,240 B, saved activations 269,316 B (4,208 B per example); total 3.53 MB
            hand estimate 3.53 MB; difference 4 B
batch 1024: weights 814,120 B, grads 814,120 B, Adam state 1,628,240 B, saved activations 4,308,996 B (4,208 B per example); total 7.57 MB
            hand estimate 7.57 MB; difference 4 B
```

The 4-byte difference is one float32 scalar that the loss saves (the total weight it divides by). On a GPU, check the
same estimate against `torch.cuda.max_memory_allocated()` after a training step (the lab does this when it finds CUDA);
expect the measurement to be somewhat higher because of the backward pass's temporary buffers and the allocator's
rounding.

## With PyTorch

**The training loop on a GPU** is the C2.2 loop with four changes: move the model once, move each batch, pin the
loader's memory, and synchronize before reading a timer.

```python
model = make_mlp(hidden).to(DEVICE)                # before building the optimizer
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loader = DataLoader(ds, batch_size=batch_size, shuffle=True, pin_memory=DEVICE == "cuda")
torch.cuda.reset_peak_memory_stats()
sync(); t = time.perf_counter()
for X, y in loader:
    X, y = X.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
    opt.zero_grad(set_to_none=True)                # frees the gradient tensors instead of zeroing them
    loss = nn.functional.cross_entropy(model(X), y)
    loss.backward()
    opt.step()
sync(); examples_per_s = len(ds) / (time.perf_counter() - t)
peak = torch.cuda.max_memory_allocated()
```

Note what the loop does *not* do: call `loss.item()` every step. Each `.item()` forces a synchronization, so the CPU waits
for the GPU and cannot queue the next batch. Accumulate the loss on the GPU (`total += loss.detach()`) and read it once per
epoch, or log every 50–100 steps.

```text
== throughput against batch size ==
~ batch    16:  375 steps,      9,453 examples/s
~ batch    64:   94 steps,     25,097 examples/s
~ batch   256:   24 steps,     45,348 examples/s
~ batch  1024:    6 steps,     72,522 examples/s
batch 1024 processes more examples per second than batch 16: True
```

On the CPU, batch 1,024 is about 8× faster per example than batch 16. On a GPU the ratio is larger, because each step
also pays a fixed launch overhead of a few microseconds per kernel that a small batch cannot hide. **Throughput is not
the goal, though**: a larger batch gives fewer optimizer steps per epoch and usually needs a higher learning rate and a
longer warmup (C3.2). Pick the batch size for the hardware, then re-tune the learning rate.

**Pinned memory and workers.** On the laptop these cells print "skipped":

```text
== host-to-device copies ==
skipped: no CUDA device. pin_memory() needs one; run on Colab/Kaggle to compare pageable and pinned

== DataLoader workers ==
skipped on Windows: workers use 'spawn' here, which re-imports this script; run on Colab/Kaggle (Linux)
```

The second message is a real Windows pitfall. Worker processes on Windows and macOS start with `spawn`: each worker
starts a fresh Python and *imports your script* to find the dataset class, so any top-level code (here, the whole lab)
runs again in every worker. A training script that uses `num_workers > 0` must keep its top-level code under
`if __name__ == "__main__":`. Linux uses `fork` by default (VERIFY (as of 2026-11): Python 3.14 changed the Linux
default to `forkserver`, which has the same requirement), so Colab notebooks get away without it.

**Running it on Colab or Kaggle.** Follow the steps in [PART_C.md](../../course/PART_C.md): T4 runtime, `!nvidia-smi`,
clone the repo, run `!python labs/C/c4_1_gpu_training.py` with `GPU_SCALE = True` (which also widens the MLP to 4,096 hidden
units so the GPU has real work), use Colab's preinstalled CUDA build of PyTorch, and save checkpoints to Google Drive
(C2.3), because the session's disk is wiped on disconnect.

## In practice

- **When to use it:** whenever a run takes more than a few minutes on the CPU or the model has more than a few
  million parameters. Tiny MLPs (like this lab's at default size) can be *slower* on a GPU, because launch overhead and
  copies dominate.
- **Failure modes:**
  - *Timing without synchronizing.* Absurd speed-ups; FLOP/s above the chip's peak. Fix: warm up, `torch.cuda.synchronize()` on
    both sides, or `torch.cuda.Event(enable_timing=True)`.
  - *GPU utilization low in `nvidia-smi`* (below ~70% for a large model). The GPU is waiting: data loading on the CPU,
    small batches, `.item()` or `print` every step, or Python-side work between steps. Check by timing an epoch with the
    model removed (pure data loading) and an epoch on one batch repeated (pure compute).
  - *"CUDA out of memory".* Read the message: it reports what is allocated and what was requested. Fixes in order:
    a smaller batch (with gradient accumulation to keep the effective batch, C4.2), mixed precision (C4.2), activation
    checkpointing (C4.2), a smaller model or sequence length. Restart the runtime after an OOM in a notebook; the
    failed step's tensors may still be referenced.
  - *Memory growing every step* ("leak"). Usually a tensor that keeps its graph: `total_loss += loss` instead of
    `loss.detach()` or `loss.item()`. Watch `torch.cuda.memory_allocated()` across steps; it should be flat.
  - *`Expected all tensors to be on the same device`.* A tensor created without `device=`, or a model moved after building
    the optimizer (C2.3).
  - *A session that disconnects mid-run.* Checkpoint to Drive every epoch and resume (C2.3).
- **Defaults that work:** `pin_memory=True` and `num_workers` 2–4 on Colab (VERIFY (as of 2026-11): free Colab sessions have
  2 CPU cores, Kaggle 4); `non_blocking=True` on `.to()`; `zero_grad(set_to_none=True)` (the default since PyTorch 2.0); batch
  sizes that are multiples of 8 (GPU matrix units work in tiles); for datasets that fit in GPU memory (Fashion-MNIST is
  about 190 MB as float32), move the whole tensor to the GPU once and slice batches there. On a T4, use float16 mixed
  precision (C4.2) for its tensor cores; float32 runs at a fraction of their speed (VERIFY (as of 2026-11)).

## Exercises

Save your work to `my-work/C/c4_1_gpu_training.md` (or `.py`) and ask for a review.

1. **By hand:** An MLP 1024 → 2048 → 2048 → 10 with ReLU after each hidden layer is trained with Adam in float32 on
   batches of 512 with cross-entropy. (a) Count its parameters and the bytes of weights, gradients and Adam state.
   (b) List the tensors autograd saves for the backward pass, with their shapes, and compute the activation bytes per
   example and for the batch. (c) Give the training FLOPs per step. (d) If the run achieves 4 TFLOP/s, how long does
   a step take, and how many examples per second is that? (e) The same network trained with plain SGD: what changes
   in (a)? (f) The intensity of the first layer at batch 512 and at batch 8, and which side of a ridge point of 25
   FLOP per byte each falls on.
2. **Code:** Write `training_memory(model, X, y, optimizer_cls)` that runs one real training step on a copy of the
   model and returns a breakdown (weights, gradients, optimizer state, saved activations) by measurement, as in the
   lab. Test it on a model with `BatchNorm1d` and `Dropout` (784 → 512 → BN → ReLU → Dropout → 10) with Adam and with SGD
   with momentum, and explain every byte of the activations per example (what does dropout save? what does BatchNorm
   save?). Then write `largest_batch(model, budget_bytes)` that uses your measurements (fixed part plus per-example part)
   to find the largest batch that fits in 64 MB, and confirm it by measuring at that batch and one power of two above.
   If you have a Colab session, compare with `torch.cuda.max_memory_allocated()` and report the gap.
3. **Think:** A teammate's Colab training run of a ResNet on 32×32 images shows 25–35% GPU utilization in `nvidia-smi`
   and 180 images per second. The loop calls `print(f"{loss.item():.4f}")` every step, uses `num_workers=0`, applies
   PIL-based augmentations in the `Dataset`, and uses batch size 32. Rank the likely bottlenecks, say what measurement
   would confirm each one before you change anything, and the fix for each. Which of your fixes change the training
   result (not just its speed), and what must be re-tuned?

## Takeaways

1. GPU work is asynchronous: time it with a warm-up and `torch.cuda.synchronize()` on both sides, or the number is the
   cost of queueing. `.item()`, `print` and `.cpu()` synchronize too, so keep them out of the inner loop.
2. A matrix product $(n, k) \,@\, (k, m)$ costs $2nkm$ FLOP; training costs about $6P$ FLOP per example. Divide by measured time to get
   achieved FLOP/s and compare with the hardware's peak.
3. Training memory $\approx 16P + Ba$ for Adam in float32: weights, gradients and two optimizer states per parameter, plus the
   activations autograd saves, which grow with the batch. You can measure $a$ exactly with `saved_tensors_hooks`.
4. Bigger batches raise throughput by raising arithmetic intensity, until the hardware saturates or memory runs out;
   a new batch size needs a re-tuned learning rate.
5. Feed the GPU: `pin_memory=True`, `non_blocking=True`, `num_workers` > 0 (under a `__main__` guard on Windows), and data already
   on the device when it fits.

**What builds on this:** [C4.3](c4_3_debugging_training.md) (debugging runs, including on a GPU);
[C4.2](c4_2_mixed_precision.md) (mixed precision, gradient accumulation and checkpointing: the fixes for out-of-memory);
[C4.4](c4_4_distributed_training.md) (training across several GPUs); [D2.1](../D/d2_1_transfer_learning.md) (fine-tuning on a
Colab GPU for P5); [F1.4](../F/f1_4_small_gpt.md) (a small GPT on a GPU); [J1.3](../J/j1_3_lora_qlora.md) (fitting a fine-tune in a
T4's memory).

**References:** PyTorch documentation, "CUDA semantics" (asynchronous execution, memory management) (VERIFY link:
https://pytorch.org/docs/stable/notes/cuda.html). S. Williams, A. Waterman, D. Patterson, "Roofline: An Insightful Visual
Performance Model for Multicore Architectures", Communications of the ACM, 2009 (the roofline model). NVIDIA, "NVIDIA T4
Tensor Core GPU" datasheet (VERIFY link and figures, as of 2026-11). J. Kaplan et al., "Scaling Laws for Neural Language
Models", 2020, arXiv:2001.08361 (the $6P$ FLOPs-per-token rule; VERIFY link).
