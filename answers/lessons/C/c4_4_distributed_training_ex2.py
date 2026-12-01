# %% [markdown]
# # Answer key C4.4, exercise 2: ZeRO stage 1 simulated in one process
# Run: uv run python answers/lessons/C/c4_4_distributed_training_ex2.py   (CPU, ~5 s)

# %%
from __future__ import annotations

import time

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

FloatArray = npt.NDArray[np.float64]
SEED = 0
T0 = time.perf_counter()
K = 4
N_EXAMPLES, D_IN, HIDDEN, N_CLASSES, BATCH_SIZE, STEPS, LR = 512, 20, 64, 3, 128, 10, 1e-2


def section(name: str) -> None:
    print(f"\n== {name} ==")


# from labs/C/c4_4_distributed_training.py
def make_data() -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic 3-class data from a random linear teacher. X (n, d) float64, y (n,) int64."""
    g = torch.Generator().manual_seed(SEED)
    X = torch.randn(N_EXAMPLES, D_IN, generator=g, dtype=torch.float64)
    W_teacher = torch.randn(D_IN, N_CLASSES, generator=g, dtype=torch.float64)
    y = (X @ W_teacher + 0.5 * torch.randn(N_EXAMPLES, N_CLASSES, generator=g, dtype=torch.float64)).argmax(1)
    return X, y


def make_model() -> nn.Sequential:
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Linear(D_IN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, N_CLASSES)).double()


def batch_indices(step: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(SEED + step)
    return torch.randperm(N_EXAMPLES, generator=g)[:BATCH_SIZE]


# %%
def ring_reduce_scatter(chunks: list[list[FloatArray]]) -> tuple[list[FloatArray], int]:
    """chunks[i][c]: worker i's chunk c. Return (worker i's fully summed chunk i, numbers sent per worker).

    The lab's ring leaves worker i with chunk (i + 1) mod K; starting each worker one chunk later
    (send chunk (i - s - 1) mod K at step s) makes worker i own chunk i, which is the ZeRO layout.
    """
    K = len(chunks)
    bufs = [[c.copy() for c in w] for w in chunks]
    sent = 0
    for s in range(K - 1):
        msgs = [(i, (i - s - 1) % K, bufs[i][(i - s - 1) % K].copy()) for i in range(K)]
        for i, c, data in msgs:
            bufs[(i + 1) % K][c] += data
        sent += len(msgs[0][2])
    return [bufs[i][i] for i in range(K)], sent


def ring_all_gather(owned: list[FloatArray]) -> tuple[list[list[FloatArray]], int]:
    """owned[i]: worker i's chunk i. Return (every worker's full list of chunks, numbers sent per worker)."""
    K = len(owned)
    bufs: list[list[FloatArray | None]] = [[None] * K for _ in range(K)]
    for i in range(K):
        bufs[i][i] = owned[i].copy()
    sent = 0
    for s in range(K - 1):
        msgs = [(i, (i - s) % K, bufs[i][(i - s) % K].copy()) for i in range(K)]
        for i, c, data in msgs:
            bufs[(i + 1) % K][c] = data
        sent += len(msgs[0][2])
    return bufs, sent  # type: ignore[return-value]


# %%
section("ring halves on small arrays")
arrays = [np.arange(8.0) * 10**i for i in range(K)]
owned, s1 = ring_reduce_scatter([np.array_split(a, K) for a in arrays])
full, s2 = ring_all_gather(owned)
total = np.sum(arrays, axis=0)
assert all(np.array_equal(np.concatenate(f), total) for f in full)
print(f"reduce-scatter then all-gather = all-reduce: OK ({s1} + {s2} numbers sent per worker, N = 8, K = {K})")

# %%
section("ZeRO-1 versus torch.optim.Adam, 10 steps, float64")
X, y = make_data()
model = make_model()
params = list(model.parameters())
theta = nn.utils.parameters_to_vector(params).detach().numpy().copy()  # (P,)
P = theta.size
slices = np.array_split(np.arange(P), K)  # worker k owns theta[slices[k]]
m = [np.zeros(len(s)) for s in slices]  # Adam state, 1/K of it per worker
v = [np.zeros(len(s)) for s in slices]
b1, b2, eps = 0.9, 0.999, 1e-8
sent_per_step = 0


def shard_grad(theta_full: FloatArray, shard: torch.Tensor) -> FloatArray:
    """Gradient of one worker's mean loss at parameters theta_full. -> (P,)."""
    nn.utils.vector_to_parameters(torch.from_numpy(theta_full.copy()), params)
    model.zero_grad()
    nn.functional.cross_entropy(model(X[shard]), y[shard]).backward()
    return torch.cat([p.grad.flatten() for p in params]).numpy().copy()


for t in range(1, STEPS + 1):
    idx = batch_indices(t)
    grads = [shard_grad(theta, idx[k::K]) for k in range(K)]  # every worker has the full theta
    owned_g, sa = ring_reduce_scatter([[g[s] for s in slices] for g in grads])
    new_slices = []
    for k in range(K):  # each worker: average, Adam on its slice only
        g = owned_g[k] / K
        m[k] = b1 * m[k] + (1 - b1) * g
        v[k] = b2 * v[k] + (1 - b2) * g * g
        m_hat, v_hat = m[k] / (1 - b1**t), v[k] / (1 - b2**t)
        new_slices.append(theta[slices[k]] - LR * m_hat / (np.sqrt(v_hat) + eps))
    gathered, sb = ring_all_gather(new_slices)
    theta = np.concatenate(gathered[0])  # every worker now has the same updated parameters
    sent_per_step = sa + sb

ref = make_model()
opt = torch.optim.Adam(ref.parameters(), lr=LR)
for t in range(1, STEPS + 1):
    idx = batch_indices(t)
    opt.zero_grad()
    nn.functional.cross_entropy(ref(X[idx]), y[idx]).backward()
    opt.step()
ref_theta = nn.utils.parameters_to_vector(ref.parameters()).detach().numpy()
np.testing.assert_allclose(theta, ref_theta, rtol=1e-10, atol=1e-12)
print(f"P = {P:,} parameters; after {STEPS} steps max abs difference from torch.optim.Adam "
      f"{np.abs(theta - ref_theta).max():.1e}: OK")
print(f"Adam state per worker: {sum(len(s) for s in slices[:1]) * 2 * 8:,} B (worker 0) versus "
      f"{P * 2 * 8:,} B for plain Adam, 1/{K} of it")
print(f"numbers sent per worker per step: {sent_per_step:,} (reduce-scatter of gradients + all-gather of "
      f"parameters) = 2 (K - 1) P / K = {2 * (K - 1) * P // K:,}, the same as one all-reduce")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
