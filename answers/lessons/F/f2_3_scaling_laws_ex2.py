# %% [markdown]
# # F2.3 exercise 2 — solution: bootstrap the size-sweep fit; constant-LR checkpoints against matched cosine runs
# Run: uv run python answers/lessons/F/f2_3_scaling_laws_ex2.py   (CPU, ~3 min; uses data/tiny_shakespeare/)

# %%
from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import OptimizeWarning, curve_fit
from torch import nn

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore", category=OptimizeWarning)  # bootstrap resamples with repeated points
SEED = 0
torch.set_num_threads(4)
T0 = time.perf_counter()
ROOT = Path(__file__).resolve().parents[3]
BLOCK, BATCH, WARMUP, LR, EVAL_TOKENS = 64, 32, 50, 1e-2, 16_384  # the lab's settings
TOKENS_PER_STEP = BATCH * BLOCK


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# (a) Bootstrap. The 7 (N, L) points are the lab's size sweep (every model at D = 1,638,400 tokens), copied from
# its output.
section("(a) bootstrap of the size-sweep fit, 1,000 resamples")
Ns = np.array([3_312, 7_272, 12_768, 25_472, 56_640, 100_096, 335_712], dtype=float)
Ls = np.array([2.2328, 2.1453, 2.1065, 2.1017, 2.0023, 1.9672, 1.8611])
rng = np.random.default_rng(SEED)


def power_law(N_, E, A, alpha):
    return E + A * N_ ** (-alpha)


ks, E_at_bound, fails, n_distinct = [], 0, 0, []
for _ in range(1_000):
    j = rng.integers(0, len(Ns), len(Ns))
    n_distinct.append(len(set(j.tolist())))
    if len(set(j.tolist())) < 2:
        continue  # a line needs two distinct N
    ks.append(-np.polyfit(np.log(Ns[j]), np.log(Ls[j]), 1)[0])
    try:
        (E, _, _), _ = curve_fit(power_law, Ns[j], Ls[j], p0=(1.5, 10.0, 0.3),
                                 bounds=([0, 0, 0.01], [5, 1e6, 2]), maxfev=20_000)
        E_at_bound += E < 1e-3 or E > 5 - 1e-3
    except RuntimeError:
        fails += 1
ks = np.array(ks)
k_full = -np.polyfit(np.log(Ns), np.log(Ls), 1)[0]
print(f"straight-line slope k on all 7 points: {k_full:.4f}")
print(f"bootstrap k: median {np.median(ks):.4f}, 90% interval [{np.quantile(ks, 0.05):.4f}, {np.quantile(ks, 0.95):.4f}]")
print(f"resamples with all 7 points distinct: {np.mean(np.array(n_distinct) == 7):.1%}; median distinct points "
      f"{np.median(n_distinct):.0f}")
n_fit = len(ks) - fails
print(f"three-parameter fit: E at a bound (0 or 5) in {E_at_bound} of {n_fit} resamples ({E_at_bound / n_fit:.0%}); "
      f"{fails} did not converge")

# %%
# (b) The lab's constant-LR checkpoints against runs whose cosine schedule ends exactly at each token count.
section("(b) constant-LR checkpoints against cosine runs matched to each D")
text = (ROOT / "data" / "tiny_shakespeare" / "input.txt").read_text(encoding="utf-8")
chars = sorted(set(text))
V = len(chars)
ci = {c: i for i, c in enumerate(chars)}
ids = torch.tensor([ci[c] for c in text])
split = int(0.9 * len(ids))
tr_ids, va_ids = ids[:split], ids[split:]


# from labs/F/f2_3_scaling_laws.py (unchanged)
class Block(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n_heads = n_heads

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.n_heads, d // self.n_heads).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, d))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, n_layer: int, d: int):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(BLOCK, d)
        self.blocks = nn.Sequential(*[Block(d, max(1, d // 32)) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layer))

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        return self.head(self.ln_f(self.blocks(x)))


@torch.no_grad()
def val_loss(m: GPT) -> float:
    m.eval()
    n = EVAL_TOKENS // BLOCK
    x, y = va_ids[: n * BLOCK].view(n, BLOCK), va_ids[1 : n * BLOCK + 1].view(n, BLOCK)
    loss = sum(F.cross_entropy(m(x[i : i + 64]).reshape(-1, V), y[i : i + 64].reshape(-1), reduction="sum").item()
               for i in range(0, n, 64))
    m.train()
    return loss / y.numel()


def train(nl: int, d: int, steps: int, schedule: str, checkpoints: list[int]) -> dict[int, float]:
    """schedule 'constant': warmup then constant (the lab). 'cosine': warmup then cosine decay to 10% at `steps`."""
    torch.manual_seed(SEED)
    m = GPT(nl, d)
    decay = [p for p in m.parameters() if p.dim() >= 2]
    no_decay = [p for p in m.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=LR, betas=(0.9, 0.95))

    def factor(s: int) -> float:
        if s < WARMUP:
            return (s + 1) / WARMUP
        if schedule == "constant":
            return 1.0
        p = (s - WARMUP) / max(1, steps - WARMUP)
        return 0.1 + 0.45 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    g = torch.Generator().manual_seed(SEED)  # the same batches as the lab
    out = {}
    for step in range(1, steps + 1):
        starts = torch.randint(0, len(tr_ids) - BLOCK - 1, (BATCH,), generator=g)
        offs = starts[:, None] + torch.arange(BLOCK)[None]
        loss = F.cross_entropy(m(tr_ids[offs]).reshape(-1, V), tr_ids[offs + 1].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in checkpoints:
            out[step] = val_loss(m)
    return out


STEP_COUNTS = [400, 800, 1_600]
for nl, d in [(1, 24), (2, 48)]:
    t = time.perf_counter()
    const = train(nl, d, max(STEP_COUNTS), "constant", STEP_COUNTS)
    cos = {s: train(nl, d, s, "cosine", [s])[s] for s in STEP_COUNTS}
    print(f"{nl} layer(s), d {d}:")
    for s in STEP_COUNTS:
        print(f"  D {s * TOKENS_PER_STEP:9,}: constant-LR checkpoint {const[s]:.4f}, cosine ending here {cos[s]:.4f}, "
              f"gap {const[s] - cos[s]:+.4f}")
    print(f"~ {time.perf_counter() - t:.0f} s")
print(f"\n~ elapsed: {time.perf_counter() - T0:.1f} s")
