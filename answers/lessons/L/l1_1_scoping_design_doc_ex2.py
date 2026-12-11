# %% [markdown]
# # Answer key, L1.1 exercise 2: model routing and a sensitivity table for the sizing model
# Run: uv run python answers/lessons/L/l1_1_scoping_design_doc_ex2.py   (CPU, ~5 s)

# %%
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, fields, replace

import numpy as np
import numpy.typing as npt

sys.stdout.reconfigure(encoding="utf-8")
FloatArray = npt.NDArray[np.float64]
SEED = 0
T0 = time.perf_counter()
N_SIM = 100_000
DAYS_PER_MONTH = 30
CACHE_HIT_LATENCY_S = 0.02
OUT_TOKENS_SIGMA = 0.6
TTFT_SIGMA = 0.3


# %%
# from labs/L/l1_1_scoping_design_doc.py
@dataclass(frozen=True)
class Workload:
    """What one deployment of an LLM feature has to carry, and what the API charges for it."""

    requests_per_day: float
    in_tokens: float
    out_tokens: float
    cache_hit: float
    price_in: float
    price_out: float
    ttft_s: float
    tok_per_s: float


def cost_per_call(w: Workload) -> float:
    """US$ for one model call."""
    return (w.in_tokens * w.price_in + w.out_tokens * w.price_out) / 1e6


def api_monthly(w: Workload) -> float:
    """US$ a month on the API."""
    return w.requests_per_day * (1 - w.cache_hit) * cost_per_call(w) * DAYS_PER_MONTH


def miss_latency(w: Workload, n: int, gen: np.random.Generator) -> FloatArray:
    """n simulated uncached latencies (s)."""
    mu = math.log(w.out_tokens) - OUT_TOKENS_SIGMA**2 / 2
    out = np.maximum(1.0, gen.lognormal(mu, OUT_TOKENS_SIGMA, size=n))
    return gen.lognormal(math.log(w.ttft_s), TTFT_SIGMA, size=n) + (out - 1) / w.tok_per_s


def latency_samples(w: Workload, n: int, gen: np.random.Generator) -> FloatArray:
    """n simulated end-to-end latencies (s), cache hits included."""
    miss = miss_latency(w, n, gen)
    return np.where(gen.random(n) < w.cache_hit, CACHE_HIT_LATENCY_S, miss)


DOCSQA = Workload(2_000, 1_400, 40, 0.2, 1.00, 5.00, 0.4, 40)


# %%
# (a) Routing: the small model answers every uncached request; a share e also goes to the large one, after the small
# answer has been generated and failed its check, so those requests pay both latencies.
def routed(w: Workload, small: Workload, e: float, gen: np.random.Generator) -> tuple[float, float]:
    """Monthly cost and p95 latency with routing. small: same traffic, the small model's prices and speeds."""
    monthly = w.requests_per_day * (1 - w.cache_hit) * DAYS_PER_MONTH * (cost_per_call(small) + e * cost_per_call(w))
    s_lat = miss_latency(small, N_SIM, gen)
    l_lat = miss_latency(w, N_SIM, gen)
    lat = s_lat + np.where(gen.random(N_SIM) < e, l_lat, 0.0)
    lat = np.where(gen.random(N_SIM) < w.cache_hit, CACHE_HIT_LATENCY_S, lat)
    return monthly, float(np.percentile(lat, 95))


# A quarter of the price; the speeds are illustrative assumptions (a small model is usually faster): VERIFY yours.
SMALL = replace(DOCSQA, price_in=0.25, price_out=1.25, ttft_s=0.3, tok_per_s=80)
gen = np.random.default_rng(SEED)
base_p95 = float(np.percentile(latency_samples(DOCSQA, N_SIM, gen), 95))
print(f"(a) large only: ${api_monthly(DOCSQA):.2f} a month, p95 {base_p95:.2f} s")
for e in [0.1, 0.3, 0.6]:
    m, p95 = routed(DOCSQA, SMALL, e, np.random.default_rng(SEED))
    print(f"    routed, e = {e}: ${m:.2f} a month ({m / api_monthly(DOCSQA):.0%} of large only), p95 {p95:.2f} s")
print(f"    break-even escalation rate 1 - C_s / C_l = {1 - cost_per_call(SMALL) / cost_per_call(DOCSQA):.2f}")

# %%
# (b) Sensitivity: each input at -50% and +50%, one at a time. cache_hit moves 0.2 -> 0.1 and 0.3.
print("\n(b) sensitivity of monthly cost and p95 to each input (one at a time)")
gen = np.random.default_rng(SEED)
base_cost = api_monthly(DOCSQA)
print(f"    {'input':<17}{'-50% cost':>11}{'+50% cost':>11}{'-50% p95':>10}{'+50% p95':>10}")
rows = []
for f in fields(Workload):
    out = []
    for factor in (0.5, 1.5):
        w = replace(DOCSQA, **{f.name: getattr(DOCSQA, f.name) * factor})
        out.append((api_monthly(w), float(np.percentile(latency_samples(w, N_SIM, np.random.default_rng(SEED)), 95))))
    rows.append((f.name, out))
    cells = [f"${out[0][0]:.2f}", f"${out[1][0]:.2f}", f"{out[0][1]:.2f} s", f"{out[1][1]:.2f} s"]
    print(f"    {f.name:<17}{cells[0]:>11}{cells[1]:>11}{cells[2]:>10}{cells[3]:>10}")
by_cost = sorted(rows, key=lambda r: -abs(r[1][1][0] - r[1][0][0]))
by_p95 = sorted(rows, key=lambda r: -abs(r[1][1][1] - r[1][0][1]))
print(f"    base: ${base_cost:.2f}, p95 {base_p95:.2f} s")
print(f"    cost moves most with: {[r[0] for r in by_cost[:3]]}")
print(f"    p95 moves most with: {[r[0] for r in by_p95[:3]]}")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
