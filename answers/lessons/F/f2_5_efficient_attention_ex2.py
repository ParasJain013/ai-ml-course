# %% [markdown]
# # F2.5 exercise 2 — solution: merging partial attention with log-sum-exp; what makes the CPU kernel fast
# Run: uv run python answers/lessons/F/f2_5_efficient_attention_ex2.py   (CPU, ~1 min)

# %%
from __future__ import annotations

import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

sys.stdout.reconfigure(encoding="utf-8")
SEED = 0
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)
T0 = time.perf_counter()
D_HEAD, TILE = 64, 128


def section(name: str) -> None:
    print(f"\n== {name} ==")


def naive_attention(Q, K, V, causal, q_offset=0):
    """Full-matrix attention. q_offset: the position of Q's first row in the sequence (for causal masks when Q and
    K are different slices)."""
    S = Q @ K.T / math.sqrt(Q.shape[1])
    if causal:
        qi = np.arange(q_offset, q_offset + len(Q))[:, None]
        S = np.where(np.arange(len(K))[None, :] <= qi, S, -np.inf)
    A = np.exp(S - S.max(axis=1, keepdims=True))
    return (A / A.sum(axis=1, keepdims=True)) @ V


# %%
# (a) The lab's tiled attention, extended: also return the log-sum-exp m + log(l) of each query's scores, and
# take a key offset so a device can attend to its own slice of keys with the right causal positions.
section("(a) attend to each half of the keys separately, then merge with the log-sum-exp")


def tiled_attention_lse(Q, K, V, causal, tile, k_offset=0):
    """Q (T, d) at positions 0..T-1; K, V (Tk, d) at positions k_offset..k_offset+Tk-1.
    -> (output (T, d), lse (T,)). A query that sees no key gets output 0 and lse -inf."""
    T, d = Q.shape
    O, lse = np.zeros_like(Q), np.full(T, -np.inf)
    for qs in range(0, T, tile):
        q = Q[qs : qs + tile]
        m, l_, acc = np.full(len(q), -np.inf), np.zeros(len(q)), np.zeros((len(q), d))
        for ks in range(0, len(K), tile):
            s_ = q @ K[ks : ks + tile].T / math.sqrt(d)
            if causal:
                qi = np.arange(qs, qs + len(q))[:, None]
                ki = np.arange(k_offset + ks, k_offset + ks + s_.shape[1])[None, :]
                s_ = np.where(ki <= qi, s_, -np.inf)
            m_new = np.maximum(m, s_.max(axis=1))
            safe = np.where(np.isinf(m_new), 0.0, m_new)  # rows with nothing visible yet: avoid inf - inf
            scale = np.exp(m - safe)
            p = np.exp(s_ - safe[:, None])
            l_ = l_ * scale + p.sum(axis=1)
            acc = acc * scale[:, None] + p @ V[ks : ks + tile]
            m = m_new
        seen = l_ > 0
        O[qs : qs + tile][seen] = acc[seen] / l_[seen, None]
        lse[qs : qs + tile][seen] = m[seen] + np.log(l_[seen])
    return O, lse


def merge(o1, lse1, o2, lse2):
    """Exact combination of two attention results over disjoint key sets.
    Each o_i = sum_{j in set i} e^{s_j} v_j / e^{lse_i}; the full softmax divides by e^{lse}, lse = logaddexp."""
    lse = np.logaddexp(lse1, lse2)
    w1 = np.exp(np.where(np.isinf(lse1), -np.inf, lse1 - lse))[:, None]  # share of the probability mass in set 1
    w2 = np.exp(np.where(np.isinf(lse2), -np.inf, lse2 - lse))[:, None]
    return w1 * o1 + w2 * o2, lse


T = 1_024
Q, K, V = (rng.standard_normal((T, D_HEAD)) for _ in range(3))
h = T // 2
for causal in (False, True):
    ref = naive_attention(Q, K, V, causal)
    o1, l1 = tiled_attention_lse(Q, K[:h], V[:h], causal, TILE, k_offset=0)  # "device 1": keys 0..511
    o2, l2 = tiled_attention_lse(Q, K[h:], V[h:], causal, TILE, k_offset=h)  # "device 2": keys 512..1023
    merged, lse = merge(o1, l1, o2, l2)
    S = Q @ K.T / math.sqrt(D_HEAD)
    if causal:
        S = np.where(np.tril(np.ones((T, T), dtype=bool)), S, -np.inf)
    lse_ref = np.log(np.exp(S - S.max(1, keepdims=True)).sum(1)) + S.max(1)
    print(f"causal={causal}: max |merged - naive| = {np.abs(merged - ref).max():.1e}; max |lse - direct| = "
          f"{np.abs(lse - lse_ref).max():.1e}; queries that see no key on device 2: {int(np.isinf(l2).sum())}")
naive_avg = 0.5 * (o1 + o2)
print(f"for contrast, averaging the two halves' outputs (causal): max error {np.abs(naive_avg - ref).max():.2f}")

# %%
# (b) Where the CPU speed comes from: the mask, and how it is passed.
section("(b) timing: manual with/without the mask; SDPA with is_causal, a boolean mask, or no mask")


def manual(q, k, v, mask):
    S = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if mask is not None:
        S = S.masked_fill(~mask, float("-inf"))
    return torch.softmax(S, dim=-1) @ v


def timeit(fn, reps=3):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps * 1e3


for T_ in [512, 1_024, 2_048, 4_096]:
    q, k, v = (torch.randn(1, 8, T_, D_HEAD) for _ in range(3))
    mask = torch.ones(T_, T_, dtype=torch.bool).tril()
    with torch.no_grad():
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        b = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        res = {
            "manual, no mask": timeit(lambda: manual(q, k, v, None)),
            "manual, causal mask": timeit(lambda: manual(q, k, v, mask)),
            "SDPA, no mask": timeit(lambda: F.scaled_dot_product_attention(q, k, v)),
            "SDPA, is_causal=True": timeit(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)),
            "SDPA, boolean attn_mask": timeit(lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=mask)),
        }
    print(f"T {T_:5d}: is_causal and the boolean mask agree to {(a - b).abs().max().item():.1e}")
    print(f"~ T {T_:5d}: " + "; ".join(f"{name} {ms:.1f} ms" for name, ms in res.items()))

q = torch.randn(1, 8, 1_024, D_HEAD)
mask = torch.ones(1_024, 1_024, dtype=torch.bool).tril()
for name, kw in [("is_causal=True", {"is_causal": True}), ("boolean attn_mask", {"attn_mask": mask})]:
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        F.scaled_dot_product_attention(q, q, q, **kw)
    ops = sorted({e.key for e in prof.key_averages() if e.key.startswith("aten::")
                  and any(s in e.key for s in ("attention", "softmax", "bmm", "matmul", "baddbmm"))})
    print(f"aten ops for SDPA with {name}: {ops}")
print(f"\n~ elapsed: {time.perf_counter() - T0:.1f} s")
