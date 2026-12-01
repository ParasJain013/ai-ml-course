# %% [markdown]
# # C4.1 Training on a Colab/Kaggle GPU: moving work to the device, throughput, memory — lab
# Lesson: lessons/C/c4_1_gpu_training.md
# Run: uv run python labs/C/c4_1_gpu_training.py   (CPU, defaults: ~60 s; uses the Fashion-MNIST files
#      in data/fashion_mnist/, downloading them if they are missing)
# GPU: required for the GPU measurements (Colab T4 or Kaggle). On the laptop the GPU-only cells print
#      "skipped" and everything else runs on the CPU.

# %%
from __future__ import annotations

import math
import platform
import queue
import sys
import threading
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision.transforms import v2

SEED = 0
rng = np.random.default_rng(SEED)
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
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "c4_1"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "C" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4, 16 GB). Defaults fit the
# laptop CPU in < 5 min.
GPU_SCALE = False
MATMUL_SIZES = [256, 512, 1024, 2048, 4096, 8192] if GPU_SCALE else [128, 256, 512, 1024, 2048]
N_TRAIN = 60_000 if GPU_SCALE else 6_000  # Fashion-MNIST images used for the throughput runs
BATCH_SIZES = [16, 64, 256, 1024, 4096, 16384] if GPU_SCALE else [16, 64, 256, 1024]
HIDDEN = 4096 if GPU_SCALE else 256  # a wider MLP on the GPU, so the GPU has work to do
COPY_MB = 256 if GPU_SCALE else 64  # size of the host-to-device copy test
print(f"~ torch {torch.__version__}, device {DEVICE}, {torch.get_num_threads()} CPU threads")
if DEVICE == "cuda":
    print(f"~ GPU: {torch.cuda.get_device_name()}")


def sync() -> None:
    """Wait for every queued GPU kernel to finish (a no-op on the CPU, which is synchronous)."""
    if DEVICE == "cuda":
        torch.cuda.synchronize()


# %%
# Worked example by hand: the memory and FLOP budget of the lesson's MLP, 784-256-10, trained with Adam.
section("worked example: memory and FLOPs by hand")
d_in, d_h, k = 784, 256, 10
n_params = d_in * d_h + d_h + d_h * k + k
bytes_states = 4 * n_params * 4  # float32 weights, gradients, Adam's m and s: 16 bytes per parameter
act_per_example = (d_in + d_h + k) * 4 + 8  # saved for backward: x, relu output, log-probs (fp32), label (int64)
print(f"parameters: {d_in}*{d_h} + {d_h} + {d_h}*{k} + {k} = {n_params:,}")
print(f"weights + grads + Adam m + Adam s: 16 B x {n_params:,} = {bytes_states:,} B = {bytes_states / 1e6:.2f} MB")
print(f"activations saved per example: ({d_in} + {d_h} + {k}) x 4 B + 8 B = {act_per_example:,} B")
for b in (64, 1024):
    tot = bytes_states + b * act_per_example
    print(f"  batch {b:>4}: activations {b * act_per_example / 1e6:.2f} MB, total {tot / 1e6:.2f} MB")
print(f"training FLOPs per example ~ 6 x params = {6 * n_params / 1e6:.2f} MFLOP")
print(f"one (n, n) @ (n, n) matmul = 2 n^3 FLOP: n = 1024 -> {2 * 1024**3 / 1e9:.2f} GFLOP")
for b in (16, 1024):  # arithmetic intensity of the first layer, (b, 784) @ (784, 256), in float32
    flops = 2 * b * d_in * d_h
    moved = 4 * (b * d_in + d_in * d_h + b * d_h)  # read X and W, write the output
    print(f"first layer, batch {b:>4}: {flops:,} FLOP / {moved:,} B = {flops / moved:.1f} FLOP per byte")

# %%
# From scratch: why a GPU timer needs synchronize(). A toy "device" with a work queue and a worker
# thread behaves like CUDA: launch() returns as soon as the job is queued; the work happens later.


class ToyAsyncDevice:
    """A queue + worker thread: launch() is asynchronous, synchronize() waits for the queue to drain."""

    def __init__(self) -> None:
        self.jobs: queue.Queue[Callable[[], object] | None] = queue.Queue()
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def _run(self) -> None:
        while (job := self.jobs.get()) is not None:
            job()
            self.jobs.task_done()
        self.jobs.task_done()

    def launch(self, job: Callable[[], object]) -> None:
        self.jobs.put(job)  # returns immediately, like a CUDA kernel launch

    def synchronize(self) -> None:
        self.jobs.join()  # block until every queued job has finished

    def close(self) -> None:
        self.jobs.put(None)
        self.worker.join()


section("from scratch: timing an asynchronous device")
A = torch.randn(1024, 1024)
dev = ToyAsyncDevice()
t = time.perf_counter()
for _ in range(10):
    dev.launch(lambda: A @ A)
t_launch = time.perf_counter() - t  # what a timer without synchronize() reports
dev.synchronize()
t_true = time.perf_counter() - t  # the real time for the 10 matmuls
dev.close()
print(f"~ 10 launches returned after {1e3 * t_launch:.2f} ms; the work finished after {1e3 * t_true:.1f} ms")
print(f"timer without synchronize() saw less than 10% of the real time: {t_launch < 0.1 * t_true}")

# %%
# The matmul benchmark: achieved FLOP/s for growing square matrices, timed correctly.


def time_it(fn: Callable[[], object], repeats: int = 3, synchronize: bool = True) -> float:
    """Median seconds per call of fn, after one warm-up call; synchronize() around each timing."""
    fn()
    sync()  # warm-up: first calls pay for memory allocation, kernel selection, CUDA context
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        if synchronize:
            sync()
        times.append(time.perf_counter() - t)
    return float(np.median(times))


section("matmul benchmark")
bench: dict[str, list[float]] = {"cpu": []}
for n in MATMUL_SIZES:
    Xc = torch.randn(n, n)
    sec = time_it(lambda: Xc @ Xc)
    bench["cpu"].append(2 * n**3 / sec)
    print(f"~ cpu  n={n:>5}: {1e3 * sec:8.2f} ms  {2 * n**3 / sec / 1e9:8.1f} GFLOP/s")
if DEVICE == "cuda":
    bench["cuda"], bench["cuda, no sync"] = [], []
    for n in MATMUL_SIZES:
        Xg = torch.randn(n, n, device="cuda")
        sec = time_it(lambda: Xg @ Xg)
        sec_bad = time_it(lambda: Xg @ Xg, synchronize=False)
        bench["cuda"].append(2 * n**3 / sec)
        bench["cuda, no sync"].append(2 * n**3 / sec_bad)
        print(f"~ cuda n={n:>5}: {1e3 * sec:8.2f} ms  {2 * n**3 / sec / 1e9:8.1f} GFLOP/s   "
              f"without synchronize: {2 * n**3 / sec_bad / 1e12:8.1f} 'TFLOP/s' (wrong)")
else:
    print("cuda benchmark skipped: no CUDA device (run on Colab/Kaggle with GPU_SCALE = True)")
print(f"cpu: n={MATMUL_SIZES[-1]} achieves more FLOP/s than n={MATMUL_SIZES[0]}: {bench['cpu'][-1] > bench['cpu'][0]}")

# %%
# Host-to-device copies: pageable versus pinned memory, and the CPU-side cost of the DataLoader.
section("host-to-device copies")
if DEVICE == "cuda":
    n_floats = COPY_MB * 2**20 // 4
    pageable = torch.randn(n_floats)
    pinned = pageable.pin_memory()
    for name, src in (("pageable", pageable), ("pinned", pinned)):
        sec = time_it(lambda s=src: s.to("cuda", non_blocking=True))
        print(f"~ {name:<8} {COPY_MB} MB: {1e3 * sec:7.2f} ms  {COPY_MB / 1024 / sec:6.2f} GB/s")
else:
    print("skipped: no CUDA device. pin_memory() needs one; run on Colab/Kaggle to compare pageable and pinned")

# %%
# Data: Fashion-MNIST as one in-memory tensor (no per-image transform cost), and the MLP.
section("data: Fashion-MNIST")
fm_root = DATA / "fashion_mnist"
to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
fm_train = torchvision.datasets.FashionMNIST(fm_root, train=True, download=True, transform=to_tensor)
idx = torch.randperm(len(fm_train), generator=torch.Generator().manual_seed(SEED))[:N_TRAIN]
X_all = fm_train.data[idx].float().div(255).reshape(-1, 784)  # (n, 784), already scaled to [0, 1]
y_all = fm_train.targets[idx]  # (n,)
print(f"X {tuple(X_all.shape)} {X_all.dtype}, y {tuple(y_all.shape)} {y_all.dtype}")


def make_mlp(hidden: int) -> nn.Module:
    """784-hidden-10 MLP, seeded."""
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Linear(784, hidden), nn.ReLU(), nn.Linear(hidden, 10))


# %%
# Measured memory on the CPU: count the bytes autograd saves for backward with saved_tensors_hooks,
# and the bytes of the weights, gradients and Adam state. This checks the hand estimate exactly.


def train_state_bytes(model: nn.Module, opt: torch.optim.Optimizer) -> dict[str, int]:
    """Bytes held by parameters, their .grad, and the optimizer's per-parameter state tensors."""
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    grads = sum(p.grad.numel() * p.grad.element_size() for p in model.parameters() if p.grad is not None)
    opt_state = sum(v.numel() * v.element_size() for s in opt.state.values() for v in s.values()
                    if torch.is_tensor(v) and v.ndim > 0)  # skip Adam's scalar step counter
    return {"weights": weights, "grads": grads, "optimizer": opt_state}


def saved_activation_bytes(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> int:
    """Bytes of the distinct tensors autograd saves for backward in one forward pass (parameters excluded)."""
    param_ptrs = {p.data_ptr() for p in model.parameters()}
    seen: dict[int, int] = {}

    def pack(t: torch.Tensor) -> torch.Tensor:
        if t.data_ptr() not in param_ptrs:
            seen[t.data_ptr()] = t.numel() * t.element_size()  # the same tensor saved twice counts once
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = nn.functional.cross_entropy(model(X), y)
    loss.backward()
    return sum(seen.values())


section("memory: hand estimate versus measured (CPU)")
model = make_mlp(256)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for b in (64, 1024):
    opt.zero_grad()
    act = saved_activation_bytes(model, X_all[:b], y_all[:b])
    opt.step()  # creates Adam's m and s
    st = train_state_bytes(model, opt)
    total = sum(st.values()) + act
    print(f"batch {b:>4}: weights {st['weights']:,} B, grads {st['grads']:,} B, Adam state {st['optimizer']:,} B, "
          f"saved activations {act:,} B ({act / b:,.0f} B per example); total {total / 1e6:.2f} MB")
    hand = bytes_states + b * act_per_example
    print(f"            hand estimate {hand / 1e6:.2f} MB; difference {total - hand:,} B")

# %%
# Throughput: train one epoch at several batch sizes and count examples per second; on a GPU, also
# record the peak memory allocated by PyTorch.


def epoch_throughput(batch_size: int, hidden: int) -> tuple[float, float, int]:
    """Train one epoch with Adam; return (examples per second, final batch loss, peak GPU bytes or 0)."""
    model = make_mlp(hidden).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(X_all, y_all), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED), pin_memory=DEVICE == "cuda")
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync()
    t = time.perf_counter()
    for X, y in loader:
        X, y = X.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(X), y)
        loss.backward()
        opt.step()
    sync()  # without this the GPU may still be working when the timer stops
    sec = time.perf_counter() - t
    peak = torch.cuda.max_memory_allocated() if DEVICE == "cuda" else 0
    return len(X_all) / sec, loss.item(), peak


section("throughput against batch size")
tput: list[float] = []
peaks: list[int] = []
for b in BATCH_SIZES:
    ex_s, last_loss, peak = epoch_throughput(b, HIDDEN)
    tput.append(ex_s)
    peaks.append(peak)
    steps = math.ceil(N_TRAIN / b)
    peak_txt = f"  peak GPU memory {peak / 1e6:.1f} MB" if DEVICE == "cuda" else ""
    print(f"~ batch {b:>5}: {steps:>4} steps, {ex_s:>10,.0f} examples/s{peak_txt}")
print(f"batch {BATCH_SIZES[-1]} processes more examples per second than batch {BATCH_SIZES[0]}: "
      f"{tput[-1] > tput[0]}")

# %%
# DataLoader workers. On Windows (and macOS) worker processes are started with "spawn", which
# re-imports this script in every worker; a lab without an `if __name__ == "__main__":` guard would
# re-run itself. So the workers comparison runs on Linux (Colab, Kaggle) only.
section("DataLoader workers")
if platform.system() == "Linux" and "ipykernel" not in sys.modules:
    slow_ds = Subset(fm_train, range(min(N_TRAIN, 6_000)))  # per-image PIL decode + transform: real CPU work
    for workers in (0, 2, 4):
        loader = DataLoader(slow_ds, batch_size=256, num_workers=workers, pin_memory=DEVICE == "cuda")
        t = time.perf_counter()
        for X, y in loader:
            X.to(DEVICE, non_blocking=True)
        sync()
        print(f"~ num_workers={workers}: {len(slow_ds) / (time.perf_counter() - t):,.0f} images/s")
else:
    print(f"skipped on {platform.system()}: workers use 'spawn' here, which re-imports this script; "
          "run on Colab/Kaggle (Linux)")

# %%
# Key plot: achieved FLOP/s against matrix size, and throughput against batch size.
section("key plot")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=120)
for (name, vals), st in zip(bench.items(), ["o-", "s-", "x--"]):
    axes[0].plot(MATMUL_SIZES, np.array(vals) / 1e9, st, label=name)
axes[0].set_xscale("log", base=2)
axes[0].set_yscale("log")
axes[0].set(title="Small matmuls leave the hardware idle", xlabel="matrix size n (log scale)",
            ylabel="achieved GFLOP/s (log scale)")
axes[0].legend(loc="best")
axes[1].plot(BATCH_SIZES, tput, "o-", label=f"{DEVICE}: examples/s")
axes[1].set_xscale("log", base=2)
axes[1].set_yscale("log")
axes[1].set(title="Bigger batches: more examples per second", xlabel="batch size (log scale)",
            ylabel="training examples per second (log scale)")
if DEVICE == "cuda":
    ax2 = axes[1].twinx()
    ax2.plot(BATCH_SIZES, np.array(peaks) / 1e6, "s--", color="tab:orange", label="peak GPU memory")
    ax2.set_ylabel("peak GPU memory (MB)")
    ax2.legend(loc="lower right")
axes[1].legend(loc="upper left")
fig.tight_layout()
key_path = IMG / "c4_1_flops_throughput.png"
fig.savefig(key_path, dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - On Colab, set GPU_SCALE = True and compare the "without synchronize" column with the real one.
# - Move the whole dataset to the GPU once (X_all.to("cuda")) and index batches there instead of
#   using a DataLoader: for small datasets this removes host-to-device copies from the loop.
# - Call loss.item() only every 100 steps instead of every step and re-measure throughput on a GPU:
#   .item() forces a synchronization.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
