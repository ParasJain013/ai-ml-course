# C4.4 Distributed training concepts: data parallel, DDP, FSDP

**Depth** · Part C, week C4 (course week 16) · ~1.5 h · Lab:
[`labs/C/c4_4_distributed_training.py`](../../labs/C/c4_4_distributed_training.py)

## Why it matters

A 7-billion-parameter model trained with Adam needs about 112 GB for its weights, gradients and optimizer state alone.
That is more than any single GPU holds, before counting a single activation. Every large model is therefore trained
across many GPUs, and fine-tuning jobs you will run or review use the same tools: PyTorch's DDP and FSDP, DeepSpeed's
ZeRO, and Hugging Face Accelerate on top of them. You do not need a cluster to understand them. Data parallelism is
C4.2's gradient accumulation run on several devices at once, and sharding is the observation that every GPU is storing
the same 112 GB. Interviewers ask "what is the difference between DDP and FSDP?" and "how much memory does it take to
train a 7B model?". This lesson gives you the arithmetic to answer both.

## Prerequisite check

- Can you write C4.1's memory formula and say what the $16P$ is made of? If not, revisit [C4.1](c4_1_gpu_training.md).
- Can you show that 4 micro-batches with each loss divided by 4 give the gradient of the whole batch? If not, revisit
  [C4.2](c4_2_mixed_precision.md).
- Can you say what Adam stores for each parameter? If not, revisit [C3.1](c3_1_optimizers.md).
- Can you say why BatchNorm behaves differently with a smaller batch? If not, revisit [C3.4](c3_4_normalization.md).
- Can you say what a `DataLoader`'s sampler decides? If not, revisit [C2.2](c2_2_dataset_dataloader_training_loop.md).

## Intuition

**Data parallel: same model, different data.** Put a full copy of the model on each of $K$ GPUs, called **workers** or
**ranks**. Split every batch of $B$ examples into $K$ shards of $B/K$. Each worker runs forward and backward on its shard and gets
its own gradient. The workers then average their gradients, so every worker holds the same averaged gradient and takes
the same optimizer step. The copies never drift apart. Because the average of the shard means is the mean of the whole
batch, this is exactly gradient accumulation, except that the micro-batches run simultaneously on different devices. $K$
workers process $K$ times more examples per second, minus the cost of averaging.

**All-reduce is the averaging.** "Every worker contributes an array, and every worker receives the sum" is a collective
operation called **all-reduce**. The obvious implementation is a central server that receives all $K$ gradients and sends
the sum back, but its network link then carries $K$ gradients each way, and it becomes the bottleneck as $K$ grows. **Ring
all-reduce** arranges the workers in a circle. Each one passes pieces of its array to its right-hand neighbour, and the
pieces are summed as they travel around. Every worker then sends a bit less than 2 gradients' worth of data, *whatever
$K$ is*. That is why data parallelism scales to thousands of GPUs.

**DDP** (`DistributedDataParallel`) is PyTorch's data parallelism: one process per GPU, with gradients all-reduced *during*
`backward()`. As soon as the last layers' gradients are ready, DDP starts sending them while backward is still computing the
earlier layers, so communication hides behind compute.

**Sharding: stop storing the same thing $K$ times.** In plain data parallelism every worker keeps a full copy of the weights,
the gradients and the optimizer state, which is $K$ identical copies. **ZeRO** (the Zero Redundancy Optimizer) splits them
instead. Each worker owns $1/K$ of the optimizer state (stage 1), then also $1/K$ of the gradients (stage 2), then also $1/K$ of the
weights (stage 3). A worker that needs a layer's full weights for its forward pass fetches the missing pieces from the
others just in time, and discards them right after. **FSDP** (Fully Sharded Data Parallel) is PyTorch's implementation of
stage 3. The training is mathematically the same; only where the numbers live changes.

**Other ways to split** (concepts only): **tensor parallelism** splits each big matrix multiply across GPUs, and **pipeline
parallelism** puts different layers on different GPUs. Large pretraining runs combine all three. F2.2 returns to them.

> **Bridge:** ZeRO is database sharding. Instead of every replica holding the full table (plain data parallel = full
> read replicas), each node owns a partition of the rows, and a query fetches rows from their owner. **Where it breaks:** a
> typical database query touches a few shards; an FSDP training step fetches *every* shard of *every* layer, twice (forward
> and backward). So the design question is network bandwidth, not lookup latency, and sharding only pays off on fast
> links between GPUs.

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $K$ | number of data-parallel workers (GPUs, processes); $N_d$ in the ZeRO paper | int |
| $B$ | global batch size; each worker gets $b = B/K$ | int |
| $\mathbf{g}_k$ | mean gradient of worker $k$'s shard | same shape as $\boldsymbol{\theta}$ |
| $\mathbf{g}$ | mean gradient of the whole batch | same shape as $\boldsymbol{\theta}$ |
| $N$ | number of elements in the array being all-reduced | int |
| $P$ | number of parameters | int |

**Averaging shard gradients is exact.** With equal shards, the C4.2 argument applies with micro-batches replaced by workers:

$$\frac{1}{K}\sum_{k=1}^{K}\mathbf{g}_k = \frac{1}{K}\sum_{k=1}^{K}\frac{1}{b}\sum_{i \in k}\nabla\ell_i = \frac{1}{B}\sum_{i=1}^{B}\nabla\ell_i = \mathbf{g}.$$

The middle step uses $B = Kb$: $\frac{1}{K} \cdot \frac{1}{b} = \frac{1}{B}$, and the $K$ shards together contain each of the $B$ examples once. DDP computes
exactly this left-hand side: an all-reduce sum, divided by $K$. The same two caveats as accumulation apply. With
unequal shards the plain average is wrong; `DistributedSampler` avoids that by padding the dataset (repeating a few examples)
so every rank gets the same number. With BatchNorm, each rank normalizes with its own shard's statistics, unless you use
`SyncBatchNorm`, which all-reduces them.

**The global batch grows with $K$.** If each GPU keeps its batch of $b$, the effective batch is $Kb$: 8 GPUs at 64 each is batch 512.
Fewer optimizer steps per epoch with lower-noise gradients usually need a larger learning rate. The common starting point
is the **linear scaling rule**: multiply the learning rate by $K$ and add a warmup (Goyal et al., 2017). It is a heuristic
that breaks down at very large batches, so re-tune.

**Ring all-reduce.** Cut each worker's array into $K$ chunks of $N/K$ elements, and number workers and chunks $0 \ldots K-1$.

1. **Reduce-scatter**, $K - 1$ steps. At step $s$ (counting from 0), worker $i$ sends chunk $(i - s) \bmod K$ to worker $i + 1$, which adds it to its
   own copy of that chunk. After $K - 1$ steps, worker $i$ holds the complete sum of chunk $(i + 1) \bmod K$.
2. **All-gather**, $K - 1$ steps. Each worker passes its completed chunk to the right, and the receiver overwrites its copy, until every
   worker has every completed chunk.

Each worker sends one chunk per step, over $2(K-1)$ steps:

$$\text{sent per worker} = 2(K - 1)\frac{N}{K} = 2N\left(1 - \frac{1}{K}\right) < 2N.$$

A central server sends $KN$ (and receives as much). The ring's per-worker traffic is almost independent of $K$, so its time is
set by the bandwidth of one link.

**Memory with ZeRO** (mixed precision, Adam, per parameter): 2 bytes of 16-bit weights, 2 bytes of 16-bit gradients and 12 bytes
of optimizer state (float32 master weights, $\mathbf{m}$ and $\mathbf{s}$, 4 bytes each). That is $16P$ in total: the same 16 bytes as C4.1's
all-float32 count, split differently. Per GPU:

| Strategy | Weights | Gradients | Optimizer state | Total per GPU |
|---|---|---|---|---|
| DDP (plain data parallel) | $2P$ | $2P$ | $12P$ | $16P$ |
| ZeRO-1 (shard optimizer state) | $2P$ | $2P$ | $12P/K$ | $4P + 12P/K$ |
| ZeRO-2 (+ shard gradients) | $2P$ | $2P/K$ | $12P/K$ | $2P + 14P/K$ |
| ZeRO-3 = FSDP full sharding (+ shard weights) | $2P/K$ | $2P/K$ | $12P/K$ | $16P/K$ |

Activations are not in this table. Each rank still holds the activations of its own shard; C4.2's checkpointing is what
reduces them. As for communication, stages 1 and 2 send what DDP sends (an all-reduce *is* a reduce-scatter plus an all-gather,
and stage 2 simply stops after the first half). Stage 3 adds an all-gather of the weights in the forward pass and another in
the backward pass: about 1.5× DDP's traffic (Rajbhandari et al., 2020).

## Worked example by hand

**1. Data parallel with one weight.** The model is $\hat{y} = wx$ with $w = 1$. The loss is $(wx - t)^2$, whose per-example gradient is $2(wx - t)x$. Four examples:

| $x$ | $t$ | $2(wx - t)x$ |
|---|---|---|
| 1 | 2 | $2(1 - 2)(1) = -2$ |
| 2 | 3 | $2(2 - 3)(2) = -4$ |
| 3 | 5 | $2(3 - 5)(3) = -12$ |
| 4 | 9 | $2(4 - 9)(4) = -40$ |

The full-batch mean is $-58/4 = -14.5$. Worker 0 gets the first two examples (mean $-3$) and worker 1 the last two (mean $-26$). Their
average is $(-3 - 26)/2 = -14.5$, the same number.

**2. Ring all-reduce with $K = 3$.** The workers start with $W_0 = [1, 2, 3]$, $W_1 = [10, 20, 30]$ and $W_2 = [100, 200, 300]$, one element per chunk. The
target is $[111, 222, 333]$ everywhere. All sends in a step happen at the same time, using the values from before the step.

- Reduce-scatter step 1 ($s = 0$, worker $i$ sends chunk $i$): $W_0$ sends its 1 to $W_1$ ($10 + 1 = 11$), $W_1$ sends its 20 to $W_2$ ($200 + 20 = 220$), and $W_2$
  sends its 300 to $W_0$ ($3 + 300 = 303$).
- Reduce-scatter step 2 (worker $i$ sends chunk $i - 1$): $W_0$ sends 303 to $W_1$ ($30 + 303 = 333$), $W_1$ sends 11 to $W_2$ ($100 + 11 = 111$), and $W_2$ sends 220 to
  $W_0$ ($2 + 220 = 222$). Now $W_0$ has the finished chunk 1 (222), $W_1$ chunk 2 (333) and $W_2$ chunk 0 (111).
- All-gather, 2 steps: each finished chunk is copied one worker to the right, then one more.

Each worker sent 4 numbers: $2(K - 1)N/K = 2 \times 2 \times 3/3 = 4$.

**3. Memory for 7B with Adam on 8 GPUs** ($P = 7 \times 10^9$, $K = 8$):

- DDP: $16 \times 7 = 112$ GB per GPU. That does not fit an 80 GB GPU.
- ZeRO-1: $4 \times 7 + 12 \times 7/8 = 28 + 10.5 = 38.5$ GB.
- ZeRO-2: $2 \times 7 + 14 \times 7/8 = 14 + 12.25 = 26.25$ GB.
- ZeRO-3: $112/8 = 14$ GB.

```text
== worked example: data parallel by hand ==
per-example gradients [-2.0, -4.0, -12.0, -40.0]; full-batch mean -14.5
worker 0 mean -3.0, worker 1 mean -26.0; average of the two -14.5
```

## Key plot

![Left: per-worker traffic of ring all-reduce rises from 1 N at 2 workers towards 2 N, while a central server's traffic grows as K times N. Right: model-state memory per GPU for 7B parameters with Adam on 8 GPUs is 112 GB with plain DDP, 38.5 with ZeRO-1, 26.2 with ZeRO-2 and 14 with ZeRO-3, against an 80 GB line](img/c4_4_ring_zero_memory.png)

Left: the ring is why data parallelism scales; the traffic per worker is capped at $2N$. Right: plain DDP keeps 8 copies of
the same 112 GB, and every sharding stage removes some of the copies.

## From scratch in NumPy

**Data parallelism in one process.** The lab builds a 20 → 64 → 3 MLP on synthetic data (float64, so "equal" means equal up
to rounding). It splits a batch of 128 into 4 shards of 32, computes each shard's gradient separately, and averages them:

```python
for k in range(K):
    shard = idx[k::K]                                    # worker k's slice of the global batch
    model.zero_grad()
    cross_entropy(model(X[shard]), y[shard]).backward()
    shard_grads.append(flat_grad(model))
avg = torch.stack(shard_grads).mean(0)                   # the all-reduce, then / K
```

```text
== data parallel, simulated in one process ==
X (512, 20), y (512,), class counts [203, 157, 152]
4 shards of 32: average of shard gradients equals the full-batch gradient, max abs difference 2.1e-17: OK
each shard's gradient alone is noisy: |g_k - g| / |g| = 1.35, 1.20, 1.25, 1.27
```

The last line is a reminder of why averaging matters. A single shard's gradient differs from the full-batch gradient by
more than the gradient's own length: 32 examples give a noisy estimate. Averaging 4 of them gives the gradient of 128.

**Ring all-reduce** in NumPy, simulating the $K$ workers as a list of chunked arrays. "All sends at once" is modelled by
collecting every message before applying any of them:

```python
def ring_allreduce(arrays):
    K = len(arrays)
    bufs = [np.array_split(a, K) for a in arrays]        # bufs[i][c]: worker i, chunk c
    for s in range(K - 1):                               # reduce-scatter
        msgs = [(i, (i - s) % K, bufs[i][(i - s) % K].copy()) for i in range(K)]
        for i, c, data in msgs:
            bufs[(i + 1) % K][c] += data                 # the right-hand neighbour adds
    for s in range(K - 1):                               # all-gather
        msgs = [(i, (i + 1 - s) % K, bufs[i][(i + 1 - s) % K].copy()) for i in range(K)]
        for i, c, data in msgs:
            bufs[(i + 1) % K][c] = data                  # the neighbour overwrites
    return [np.concatenate(b) for b in bufs]
```

```text
== ring all-reduce from scratch ==
K = 3, the lesson's hand trace:
  reduce-scatter step 1: W0=[1.0, 2.0, 303.0]  W1=[11.0, 20.0, 30.0]  W2=[100.0, 220.0, 300.0]
  reduce-scatter step 2: W0=[1.0, 222.0, 303.0]  W1=[11.0, 20.0, 333.0]  W2=[111.0, 220.0, 300.0]
  all-gather step 1:     W0=[111.0, 222.0, 303.0]  W1=[11.0, 222.0, 333.0]  W2=[111.0, 220.0, 333.0]
  all-gather step 2:     W0=[111.0, 222.0, 333.0]  W1=[111.0, 222.0, 333.0]  W2=[111.0, 222.0, 333.0]
every worker holds [111.0, 222.0, 333.0]; each sent 4 numbers = 2 (K - 1) N / K = 4
N = 1,000,000 numbers per worker:
  K =  2: ring sends 1,000,000 per worker (1.000 N); a central server would send  2,000,000 (2 N) and receive as much
  K =  4: ring sends 1,500,000 per worker (1.500 N); a central server would send  4,000,000 (4 N) and receive as much
  K =  8: ring sends 1,750,000 per worker (1.750 N); a central server would send  8,000,000 (8 N) and receive as much
  K = 16: ring sends 1,875,000 per worker (1.875 N); a central server would send 16,000,000 (16 N) and receive as much
ring result equals the sum on every worker: OK
```

Real libraries (NCCL on NVIDIA GPUs, Gloo on CPUs) choose between rings, trees and other schemes depending on the size and
the network, but the $2N(1 - 1/K)$ bound is the number to remember.

**The memory table** is three lines of arithmetic, `zero_memory(P, n_gpus)` in the lab:

```text
== memory table: 7B parameters, Adam, mixed precision ==
N_d = 8: DDP  112.0 GB  ZeRO-1   38.5 GB  ZeRO-2   26.2 GB  ZeRO-3 / FSDP   14.0 GB
N_d = 64: DDP  112.0 GB  ZeRO-1   29.3 GB  ZeRO-2   15.5 GB  ZeRO-3 / FSDP    1.8 GB
by hand, N_d = 8: DDP 16 x 7e9 = 112 GB; ZeRO-1 4 x 7 + 12 x 7 / 8 = 38.5 GB; ZeRO-2 2 x 7 + 14 x 7 / 8 = 26.25 GB; ZeRO-3 16 x 7 / 8 = 14 GB
```

With 64 GPUs, ZeRO-1 and ZeRO-2 level off at the unsharded $4P$ and $2P$ (28 and 14 GB). Only ZeRO-3 keeps shrinking.

## With PyTorch

**Real DDP on the laptop.** Two processes on the CPU, with the `gloo` backend (NVIDIA's `nccl` backend needs GPUs and does
not exist on Windows). Each process runs the same function with a different `rank`:

```python
def ddp_worker(rank, world_size, store, result):
    dist.init_process_group("gloo", init_method=Path(store).as_uri(), rank=rank, world_size=world_size)
    model = DDP(make_model())                            # broadcasts rank 0's weights to every rank
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    for step in range(DDP_STEPS):
        shard = batch_indices(step)[rank::world_size]    # this rank's half of the global batch
        opt.zero_grad(set_to_none=True)
        cross_entropy(model(X[shard]), y[shard]).backward()   # all-reduce happens inside backward
        opt.step()
    ...

if __name__ == "__main__":
    mp.spawn(ddp_worker, args=(2, store, result), nprocs=2, join=True)
```

The processes meet through a **rendezvous**. Here it is a file that both open (`init_method="file:///..."`); on a cluster it is
usually a TCP address that `torchrun` sets up. `mp.spawn` starts fresh Python processes that import the script, so
everything that does work must sit under the `if __name__ == "__main__":` guard (C4.1's `num_workers` pitfall again). The lab
puts each cell under it.

```text
== real DDP: 2 processes, gloo backend, CPU ==
~ 2 processes started, trained and joined in 4.9 s
20 steps of SGD, global batch 128 = 2 x 64
rank 0 and rank 1 weights identical: True
DDP weights equal one process on the full batch: max abs difference 5.6e-17: OK
rank 0's shard loss, step 1 -> 20: 1.1405 -> 0.8788 (full-batch loss 1.1253 -> 0.8748)
```

After 20 steps the two ranks' weights are bit-identical to each other, and equal to one process training on the whole
batch. Each rank's printed loss is its *own shard's* loss, slightly different from the full-batch loss. To log a global
metric, all-reduce it first (`dist.all_reduce(t); t /= world_size`).

**Launching on real GPUs.** On Kaggle's "GPU T4 ×2", write the script to a file and run
`!torchrun --nproc_per_node=2 train.py`. `torchrun` starts one process per GPU and sets the environment variables `RANK`,
`LOCAL_RANK` and `WORLD_SIZE`, so the script calls `dist.init_process_group("nccl")` and
`torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))`. Use a `DistributedSampler` in the `DataLoader` and call
`sampler.set_epoch(epoch)` every epoch, or every epoch repeats the same shuffle. Only rank 0 logs and saves checkpoints.

**Gradient accumulation under DDP.** Wrap every micro-batch except the last in `with model.no_sync():`. Otherwise DDP
all-reduces after every micro-batch, which is correct but sends $k$ times more data than needed.

**FSDP** is not run here, because sharding pays off only on GPUs with fast links. In current PyTorch the entry point is
`torch.distributed.fsdp.fully_shard(module)`, applied to each transformer block and then to the whole model; the older
`FullyShardedDataParallel` wrapper is still common in existing code (VERIFY (as of 2026-12) the API and which one
Accelerate uses by default). DeepSpeed exposes the same ideas as ZeRO stages 1–3 in a config file.

## In practice

- **When to use it:**
  - DDP whenever the model, its gradients and its optimizer state fit on one GPU and you have several GPUs.
  - ZeRO-2 or ZeRO-3/FSDP when they do not fit.
  - On one GPU (this course's usual setup), none of this applies. Use C4.2's tools instead.
- **Failure modes:**
  - *A run that hangs.* One rank took a different code path and the others wait forever at an all-reduce: a rank-dependent
    `if`, ranks with different numbers of batches, an exception on one rank only. Set a timeout in `init_process_group`, and
    make sure every rank gets the same number of steps.
  - *Ranks that drift apart.* Parameters that are not used in some steps need `find_unused_parameters=True`. Otherwise DDP
    raises an error, or the weights silently diverge if you bypass it. Check by comparing a checksum of the weights across ranks.
  - *Poor scaling* (8 GPUs, 3× faster). Communication is not hidden: a slow link between GPUs, a per-GPU batch too small
    to cover the all-reduce, or data loading starved for CPU cores. Measure with `torch.profiler`, and compare with one GPU at
    the same per-GPU batch.
  - *Different results with more GPUs.* The effective batch changed ($Kb$), so the learning rate needs re-tuning. BatchNorm
    without `SyncBatchNorm` sees smaller batches.
  - *Duplicated logs and checkpoints*, or a corrupt checkpoint from two ranks writing the same file. Guard them with
    `if rank == 0`.
- **Defaults that work:** one process per GPU via `torchrun`; `nccl` on NVIDIA GPUs and `gloo` on CPUs; `DistributedSampler`
  with `set_epoch`; scale the learning rate with the global batch and warm up; `no_sync()` for accumulation; FSDP or ZeRO-3
  with activation checkpointing per transformer block for models that do not fit. DDP's default gradient bucket is 25 MB
  (VERIFY (as of 2026-12)).

## Exercises

Save your work to `my-work/C/c4_4_distributed_training.md` (or `.py`) and ask for a review.

1. **By hand:** (a) A global batch of 128 is split across 4 ranks as 40, 40, 40 and 8 examples, and DDP averages the four
   ranks' mean gradients. By what factor is each example over- or under-weighted, and what factor should each rank
   multiply its loss by to fix it? (b) A 1.3-billion-parameter model's bf16 gradients are all-reduced with a ring on 8 GPUs.
   How many bytes does each GPU send per step, and how long does that take over a 50 GB/s link if nothing overlaps?
   (c) Make the ZeRO memory table for a 13B model with Adam in mixed precision on 16 GPUs. With 10 GB of activations per GPU,
   which strategies fit on a 40 GB GPU? (d) Trace a ring all-reduce with $K = 2$ on $W_0 = [1, 2, 3, 4]$ and $W_1 = [10, 20, 30, 40]$: the state after
   each step, and the numbers each worker sends.
2. **Code:** Simulate ZeRO stage 1 in one process. $K = 4$ simulated workers each compute the gradient of their shard of
   the batch. Write `ring_reduce_scatter` and `ring_all_gather` (the two halves of the lab's ring) and use them so that worker
   $k$ ends up with the averaged gradient of only its $1/K$ of the flattened parameters. Each worker keeps Adam's $\mathbf{m}$ and $\mathbf{s}$ for
   its slice only and updates its slice; then all-gather the parameters. Assert that after 10 steps the parameters equal
   `torch.optim.Adam` on the full batch (float64), and report the optimizer-state bytes each worker holds against plain
   Adam. Count the numbers each worker sends per step and compare with a plain all-reduce.
3. **Think:** A team moves a training job from 1 GPU to a node with 8 GPUs using DDP. It keeps the per-GPU batch at 32
   and the learning rate unchanged. Training is 3.1× faster instead of about 8×, and the final validation accuracy is 1.5
   points lower than on one GPU. List the plausible causes of each problem, say what you would measure to tell them
   apart (before changing anything), and what you would change.

## Takeaways

1. Data parallelism averages per-shard gradients, which with equal shards is exactly the full-batch gradient: gradient
   accumulation, run in parallel. Unequal shards and BatchNorm break the equality.
2. Ring all-reduce makes each worker send $2N(1 - 1/K) < 2N$ numbers whatever $K$ is; a central server would send $KN$. That is
   why data parallelism scales.
3. DDP runs one process per device and all-reduces gradients bucket by bucket during `backward()`, overlapping
   communication with compute. Launch with `torchrun` (or `mp.spawn` under a `__main__` guard). `gloo` works on a CPU,
   including on Windows.
4. Training with Adam in mixed precision takes $16P$ bytes of model state per GPU under DDP. ZeRO-1, ZeRO-2 and ZeRO-3/FSDP
   shard the optimizer state, then the gradients, then the weights, down to $16P/K$. ZeRO-3 costs about 1.5× DDP's
   communication.
5. More GPUs mean a bigger effective batch. Re-tune the learning rate (linear scaling plus warmup as a starting point),
   and log global metrics after an all-reduce.

**What builds on this:** [F2.2](../F/f2_2_pretraining.md) (pretraining compute, and tensor and pipeline parallelism);
[F2.3](../F/f2_3_scaling_laws.md) (scaling laws and compute budgets); [J1.3](../J/j1_3_lora_qlora.md) (fitting a fine-tune
on one GPU instead).

**References:** S. Li et al., "PyTorch Distributed: Experiences on Accelerating Data Parallel Training", VLDB 2020,
arXiv:2006.15704 (DDP's bucketing and overlap; VERIFY link). S. Rajbhandari, J. Rasley, O. Ruwase, Y. He, "ZeRO: Memory
Optimizations Toward Training Trillion Parameter Models", SC 2020, arXiv:1910.02054 (VERIFY link). P. Goyal et al.,
"Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour", 2017, arXiv:1706.02677 (linear scaling and warmup; VERIFY
link). A. Sergeev, M. Del Balso, "Horovod: fast and easy distributed deep learning in TensorFlow", 2018, arXiv:1802.05799
(ring all-reduce for deep learning; VERIFY link). Y. Zhao et al., "PyTorch FSDP: Experiences on Scaling Fully Sharded Data
Parallel", VLDB 2023, arXiv:2304.11277 (VERIFY link). Hugging Face, "The Ultra-Scale Playbook" (VERIFY link:
https://huggingface.co/spaces/nanotron/ultrascale-playbook).
