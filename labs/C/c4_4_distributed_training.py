# %% [markdown]
# # C4.4 Distributed training concepts: data parallel, DDP, FSDP — lab
# Lesson: lessons/C/c4_4_distributed_training.md
# Run: uv run python labs/C/c4_4_distributed_training.py   (CPU, defaults: ~30 s, most of it starting
#      the two DDP processes)
# GPU: no (helpful: on Kaggle "GPU T4 x2", launch a DDP script with `torchrun --nproc_per_node=2`)
#
# Every cell's work sits under `if __name__ == "__main__":`. The real-DDP cell starts worker processes
# with torch.multiprocessing "spawn", and a spawned worker re-imports this file to find its function
# (C4.1's Windows pitfall). The guard keeps the workers from re-running the whole lab.

# %%
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

FloatArray = npt.NDArray[np.float64]
SEED = 0
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()


def repo_root() -> Path:
    """Find the course folder (works under `uv run` and in VS Code cells)."""
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run labs from inside the ai-ml-course folder.")


ROOT = repo_root()
OUT = ROOT / "outputs" / "c4_4"  # scratch files (the DDP rendezvous file, results), gitignored
IMG = ROOT / "lessons" / "C" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings. Nothing here needs a GPU; GPU_SCALE only makes the simulation bigger.
# Real multi-GPU DDP runs from a .py file with torchrun on Kaggle's "GPU T4 x2" (see the lesson).
GPU_SCALE = False
N_EXAMPLES = 4_096 if GPU_SCALE else 512  # synthetic classification data
D_IN, HIDDEN, N_CLASSES = 20, 64, 3
BATCH_SIZE = 128
K_SIM = 8 if GPU_SCALE else 4  # simulated workers in the one-process data-parallel check
WORLD_SIZE = 2  # real DDP processes (gloo backend, CPU)
DDP_STEPS = 20
LR = 0.1
if __name__ == "__main__":
    print(f"~ torch {torch.__version__}, device {DEVICE}, gloo available: {dist.is_gloo_available()}")

# %%
# Shared pieces, defined at the top level so spawned DDP workers can import them.


def make_data() -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic 3-class data from a random linear teacher. X (n, d) float64, y (n,) int64."""
    g = torch.Generator().manual_seed(SEED)
    X = torch.randn(N_EXAMPLES, D_IN, generator=g, dtype=torch.float64)
    W_teacher = torch.randn(D_IN, N_CLASSES, generator=g, dtype=torch.float64)
    y = (X @ W_teacher + 0.5 * torch.randn(N_EXAMPLES, N_CLASSES, generator=g, dtype=torch.float64)).argmax(1)
    return X, y


def make_model() -> nn.Sequential:
    """d-64-3 MLP in float64, seeded: every caller (every rank) gets the same initial weights."""
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Linear(D_IN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, N_CLASSES)).double()


def batch_indices(step: int) -> torch.Tensor:
    """The global batch of `step`: the same on every rank (a shared seed, like DistributedSampler)."""
    g = torch.Generator().manual_seed(SEED + step)
    return torch.randperm(N_EXAMPLES, generator=g)[:BATCH_SIZE]


def flat_grad(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.grad.flatten() for p in model.parameters()])


# %%
# Worked example by hand: one weight, four examples, two workers.
if __name__ == "__main__":
    section("worked example: data parallel by hand")
    x = np.array([1.0, 2.0, 3.0, 4.0])
    t = np.array([2.0, 3.0, 5.0, 9.0])
    w = 1.0
    g_i = 2 * (w * x - t) * x  # d/dw (w x - t)^2 per example
    shards = [g_i[:2], g_i[2:]]
    print(f"per-example gradients {g_i.tolist()}; full-batch mean {g_i.mean():.1f}")
    print(f"worker 0 mean {shards[0].mean():.1f}, worker 1 mean {shards[1].mean():.1f}; "
          f"average of the two {np.mean([s.mean() for s in shards]):.1f}")

# %%
# Data parallelism simulated in one process: K shards, K gradients, average them.
if __name__ == "__main__":
    section("data parallel, simulated in one process")
    X, y = make_data()
    print(f"X {tuple(X.shape)}, y {tuple(y.shape)}, class counts {torch.bincount(y).tolist()}")
    idx = batch_indices(0)
    model = make_model()
    model.zero_grad()
    nn.functional.cross_entropy(model(X[idx]), y[idx]).backward()
    full = flat_grad(model)
    shard_grads = []
    for k in range(K_SIM):
        shard = idx[k::K_SIM]  # worker k's slice of the global batch: B / K examples
        model.zero_grad()
        nn.functional.cross_entropy(model(X[shard]), y[shard]).backward()
        shard_grads.append(flat_grad(model))
    avg = torch.stack(shard_grads).mean(0)
    torch.testing.assert_close(avg, full, rtol=1e-12, atol=1e-14)
    print(f"{K_SIM} shards of {BATCH_SIZE // K_SIM}: average of shard gradients equals the full-batch gradient, "
          f"max abs difference {(avg - full).abs().max().item():.1e}: OK")
    rel = [((sg - full).norm() / full.norm()).item() for sg in shard_grads]
    print("each shard's gradient alone is noisy: |g_k - g| / |g| = " + ", ".join(f"{r:.2f}" for r in rel))

# %%
# Ring all-reduce from scratch: K workers each hold an array; at the end every worker holds the sum.
# Reduce-scatter (K - 1 steps), then all-gather (K - 1 steps). Each step, every worker sends one chunk
# to its right-hand neighbour. Count what each worker sends.


def ring_allreduce(arrays: list[FloatArray], trace: bool = False) -> tuple[list[FloatArray], int]:
    """Sum K arrays of length N with a ring. Return (one result per worker, elements sent per worker)."""
    K = len(arrays)
    bufs = [np.array_split(a.astype(np.float64), K) for a in arrays]  # bufs[i][c]: worker i, chunk c
    sent = 0
    for s in range(K - 1):  # reduce-scatter: worker i sends chunk (i - s) mod K, the receiver adds it
        msgs = [(i, (i - s) % K, bufs[i][(i - s) % K].copy()) for i in range(K)]  # all send at once
        for i, c, data in msgs:
            bufs[(i + 1) % K][c] += data
        sent += len(msgs[0][2])
        if trace:
            print(f"  reduce-scatter step {s + 1}: " + "  ".join(f"W{i}={np.concatenate(b).tolist()}"
                                                                for i, b in enumerate(bufs)))
    for s in range(K - 1):  # all-gather: worker i sends its finished chunk (i + 1 - s) mod K, receiver copies
        msgs = [(i, (i + 1 - s) % K, bufs[i][(i + 1 - s) % K].copy()) for i in range(K)]
        for i, c, data in msgs:
            bufs[(i + 1) % K][c] = data
        sent += len(msgs[0][2])
        if trace:
            print(f"  all-gather step {s + 1}:     " + "  ".join(f"W{i}={np.concatenate(b).tolist()}"
                                                                for i, b in enumerate(bufs)))
    return [np.concatenate(b) for b in bufs], sent


if __name__ == "__main__":
    section("ring all-reduce from scratch")
    hand = [np.array([1.0, 2, 3]), np.array([10.0, 20, 30]), np.array([100.0, 200, 300])]
    print("K = 3, the lesson's hand trace:")
    out, sent = ring_allreduce(hand, trace=True)
    print(f"every worker holds {out[0].tolist()}; each sent {sent} numbers = 2 (K - 1) N / K = {2 * 2 * 3 // 3}")
    rng = np.random.default_rng(SEED)
    N = 1_000_000  # a 1M-parameter gradient
    print(f"N = {N:,} numbers per worker:")
    ring_rows = []
    for K in (2, 4, 8, 16):
        arrays = [rng.standard_normal(N) for _ in range(K)]
        out, sent = ring_allreduce(arrays)
        total = np.sum(arrays, axis=0)
        assert all(np.allclose(o, total, rtol=1e-12, atol=1e-12) for o in out)
        ring_rows.append((K, sent))
        print(f"  K = {K:>2}: ring sends {sent:>9,} per worker ({sent / N:.3f} N); a central server "
              f"would send {K * N:>10,} ({K} N) and receive as much")
    print("ring result equals the sum on every worker: OK")

# %%
# Real DDP: WORLD_SIZE processes on the CPU with the gloo backend, rendezvous through a shared file.
# Each rank trains on its half of every global batch. DDP all-reduces (averages) the gradients inside
# backward(), so after every step all ranks hold the same weights, and those weights equal one process
# training on the whole batch.


def ddp_worker(rank: int, world_size: int, store: str, result: str) -> None:
    """One DDP process: train DDP_STEPS steps on its shard; rank 0 saves the results for the parent."""
    dist.init_process_group("gloo", init_method=Path(store).as_uri(), rank=rank, world_size=world_size)
    X, y = make_data()
    model = DDP(make_model())  # DDP also broadcasts rank 0's weights to every rank at construction
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    losses = []
    for step in range(DDP_STEPS):
        shard = batch_indices(step)[rank::world_size]  # this rank's B / world_size examples
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(X[shard]), y[shard])
        loss.backward()  # gradients are averaged across ranks here, bucket by bucket
        opt.step()
        losses.append(loss.item())
    flat = nn.utils.parameters_to_vector(model.module.parameters()).detach()
    gathered = [torch.zeros_like(flat) for _ in range(world_size)]
    dist.all_gather(gathered, flat)  # collect every rank's weights to compare them
    if rank == 0:
        torch.save({"weights": gathered, "losses": losses}, result)
    dist.barrier()
    dist.destroy_process_group()


def single_process_reference() -> tuple[torch.Tensor, list[float]]:
    """The same DDP_STEPS steps in one process on the whole global batch."""
    X, y = make_data()
    model = make_model()
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    losses = []
    for step in range(DDP_STEPS):
        idx = batch_indices(step)
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return nn.utils.parameters_to_vector(model.parameters()).detach(), losses


if __name__ == "__main__":
    section("real DDP: 2 processes, gloo backend, CPU")
    if "ipykernel" in sys.modules:
        print("skipped in a notebook kernel: spawned workers must import this file. Run it with `uv run`.")
    else:
        store, result = OUT / "ddp_store", OUT / "ddp_result.pt"
        for f in (store, result):
            f.unlink(missing_ok=True)  # the rendezvous file must not exist before the run
        t = time.perf_counter()
        mp.spawn(ddp_worker, args=(WORLD_SIZE, str(store), str(result)), nprocs=WORLD_SIZE, join=True)
        print(f"~ {WORLD_SIZE} processes started, trained and joined in {time.perf_counter() - t:.1f} s")
        res = torch.load(result)
        ref_w, ref_losses = single_process_reference()
        w0, w1 = res["weights"]
        print(f"{DDP_STEPS} steps of SGD, global batch {BATCH_SIZE} = {WORLD_SIZE} x {BATCH_SIZE // WORLD_SIZE}")
        print(f"rank 0 and rank 1 weights identical: {torch.equal(w0, w1)}")
        torch.testing.assert_close(w0, ref_w, rtol=1e-12, atol=1e-12)
        print(f"DDP weights equal one process on the full batch: max abs difference "
              f"{(w0 - ref_w).abs().max().item():.1e}: OK")
        print(f"rank 0's shard loss, step 1 -> {DDP_STEPS}: {res['losses'][0]:.4f} -> {res['losses'][-1]:.4f} "
              f"(full-batch loss {ref_losses[0]:.4f} -> {ref_losses[-1]:.4f})")

# %%
# Memory per GPU for a 7B model trained with Adam in mixed precision, on N_d data-parallel GPUs.
# Bytes per parameter (Rajbhandari et al., 2020): 2 (fp16/bf16 weights) + 2 (16-bit gradients)
# + 12 (fp32 master weights, Adam m, Adam s). ZeRO stage 1 shards the 12, stage 2 also the gradients,
# stage 3 (= FSDP's full sharding) also the weights. Activations are not included.


def zero_memory(P: float, n_gpus: int) -> dict[str, float]:
    """Bytes per GPU for model state under plain DP and ZeRO stages 1-3."""
    w, g, o = 2 * P, 2 * P, 12 * P
    return {"DDP": w + g + o, "ZeRO-1": w + g + o / n_gpus, "ZeRO-2": w + (g + o) / n_gpus,
            "ZeRO-3 / FSDP": (w + g + o) / n_gpus}


if __name__ == "__main__":
    section("memory table: 7B parameters, Adam, mixed precision")
    P7 = 7e9
    for n_gpus in (8, 64):
        mem = zero_memory(P7, n_gpus)
        print(f"N_d = {n_gpus}: " + "  ".join(f"{k} {v / 1e9:6.1f} GB" for k, v in mem.items()))
    print(f"by hand, N_d = 8: DDP 16 x 7e9 = {16 * 7:.0f} GB; ZeRO-1 4 x 7 + 12 x 7 / 8 = {28 + 84 / 8:.1f} GB; "
          f"ZeRO-2 2 x 7 + 14 x 7 / 8 = {14 + 98 / 8:.2f} GB; ZeRO-3 16 x 7 / 8 = {112 / 8:.0f} GB")
    mem8 = zero_memory(P7, 8)

# %%
# Key plot: what the ring sends against a central server, and the memory table.
if __name__ == "__main__":
    section("key plot")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=120)
    Ks = np.array([k for k, _ in ring_rows])
    axes[0].plot(Ks, [s / N for _, s in ring_rows], "o-", label="ring: sent by each worker")
    axes[0].plot(Ks, Ks, "s--", label="central server: sent by the server")
    axes[0].axhline(2, color="gray", ls=":", label="2 N (the ring's limit)")
    axes[0].set(title="Ring all-reduce: per-worker traffic stays below 2N", xlabel="workers K",
                ylabel="numbers sent per step (multiples of N)", ylim=(0, None))
    axes[0].set_xticks(Ks)
    axes[0].legend(loc="upper left")
    names = list(mem8)
    bars = axes[1].bar(names, [mem8[k] / 1e9 for k in names], color="tab:blue")
    axes[1].bar_label(bars, fmt="%.1f GB")
    axes[1].axhline(80, color="tab:red", ls="--", label="one 80 GB GPU")
    axes[1].set(title="7B with Adam on 8 GPUs: plain DDP does not fit, sharding does",
                ylabel="model-state memory per GPU (GB)", ylim=(0, 125))
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    key_path = IMG / "c4_4_ring_zero_memory.png"
    fig.savefig(key_path, dpi=120, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Make WORLD_SIZE 4 (and BATCH_SIZE divisible by it): the DDP weights still equal the full-batch run.
# - Give the ranks shards of different sizes (rank 0 gets 80 examples, rank 1 gets 48): the equality
#   breaks, because DDP averages the ranks' mean gradients with equal weights.
# - Add nn.BatchNorm1d to make_model(): DDP alone no longer matches the full batch; wrap the model with
#   nn.SyncBatchNorm.convert_sync_batchnorm (it needs a GPU process group in practice).

# %%
if __name__ == "__main__":
    section("done")
    print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
