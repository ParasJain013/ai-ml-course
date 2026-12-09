# %% [markdown]
# # J2.4 Deployment — answer to exercise 2
# Run: uv run python answers/lessons/J/j2_4_deployment_ex2.py   (CPU, ~40 s; run labs/J/j2_4_deployment.py first)
# (a) a latency rule, (b) a "hold" outcome for short stages, (c) the false-rollback rate of the positive-rate rule.

# %%
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import skops.io
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

SEED = 0
T0 = time.perf_counter()
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
APP, STORE = ROOT / "outputs" / "j2_4" / "app", ROOT / "outputs" / "j2_4" / "model_store"
if not (STORE / "aliases.json").exists():
    raise SystemExit("Run labs/J/j2_4_deployment.py first: it writes the service and the model store.")
spec = importlib.util.spec_from_file_location("service", APP / "service.py")
service = importlib.util.module_from_spec(spec)
spec.loader.exec_module(service)
COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation", "relationship",
        "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"]
adult = pd.read_csv(ROOT / "data" / "adult" / "adult-all.csv", header=None, names=COLS, skipinitialspace=True)
adult = adult.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
traffic = adult.iloc[20_000:30_000][service.X_COLS].reset_index(drop=True)
rows = [{k: (int(v) if isinstance(v, np.integer) else v) for k, v in r.items()} for r in traffic.to_dict("records")]
RULES = {"error_gap": 0.02, "rate_shift": 0.05, "latency_ratio": 1.5, "min_n": 150}


def bucket(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100


def slow_app(delay_s: float) -> FastAPI:
    """Wrap the v2 service so every prediction takes delay_s longer (a slower model)."""
    inner = service.create_app(STORE, "2")
    outer = FastAPI()

    @outer.post("/predict")
    async def predict(request: Request):
        await asyncio.sleep(delay_s)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=inner), base_url="http://v2") as c:
            r = await c.post("/predict", json=await request.json())
        return JSONResponse(r.json(), status_code=r.status_code)

    return outer


async def canary_stage(candidate_app: FastAPI, n_requests: int, weight: float) -> dict:
    """Send one stage of traffic; v1 also scores every canary request. -> the rule's decision and its numbers."""
    tr = lambda app: httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://svc")  # noqa: E731
    pairs = []
    async with tr(service.create_app(STORE, "champion")) as v1, tr(candidate_app) as v2:
        for i, row in enumerate(rows[:n_requests]):
            if bucket(f"user-{i}") >= round(100 * weight):
                continue
            t = time.perf_counter()
            r1 = await v1.post("/predict", json=row)
            l1 = time.perf_counter() - t
            t = time.perf_counter()
            r2 = await v2.post("/predict", json=row)
            l2 = time.perf_counter() - t
            pairs.append((r1.status_code, r1.json().get("probability"), l1, r2.status_code, r2.json().get("probability"), l2))
    n = len(pairs)
    if n < RULES["min_n"]:
        return {"n": n, "decision": f"HOLD: {n} < {RULES['min_n']} paired requests, extend the stage"}
    err = (sum(p[3] != 200 for p in pairs) - sum(p[0] != 200 for p in pairs)) / n
    shift = abs(np.mean([p[4] >= 0.5 for p in pairs]) - np.mean([p[1] >= 0.5 for p in pairs]))
    ratio = np.percentile([p[5] for p in pairs], 95) / np.percentile([p[2] for p in pairs], 95)
    reasons = [name for name, bad in (("errors", err > RULES["error_gap"]), ("positive-rate shift",
               shift > RULES["rate_shift"]), ("p95 latency", ratio > RULES["latency_ratio"])) if bad]
    return {"n": n, "error_gap": err, "shift": float(shift), "latency_ratio": float(ratio),
            "decision": "ROLL BACK: " + ", ".join(reasons) if reasons else "continue"}


# (a) a slower v2 trips the latency rule only
res = asyncio.run(canary_stage(slow_app(0.03), 2_000, 0.10))
print(f"(a) v2 + 30 ms: {res['n']} paired requests, error gap {res['error_gap']:+.3f}, positive-rate shift "
      f"{res['shift']:.3f}, p95 ratio ~{res['latency_ratio']:.0f}x -> {res['decision']}")
# (b) a stage too short for the rule holds instead of deciding
res = asyncio.run(canary_stage(service.create_app(STORE, "2"), 1_000, 0.10))
print(f"(b) 1,000 requests at 10%: {res['decision']}")

# (c) false rollbacks of the GOOD v2: the paired positive-rate rule over 50 different user-to-bucket assignments.
def load(version: str):
    path = STORE / f"{version}.skops"
    return skops.io.load(path, trusted=skops.io.get_untrusted_types(file=path))


p1 = load("1").predict_proba(traffic)[:, 1]
p2 = load("2").predict_proba(traffic)[:, 1]
n_stage = 1_000
print(f"(c) good v2, stages of {n_stage} requests at 10%, 50 salts:")
for tau in (0.03, 0.05, 0.08):
    false_rb, sizes = 0, []
    for salt in range(50):
        idx = np.array([i for i in range(n_stage) if bucket(f"{salt}-user-{i}") < 10])
        sizes.append(len(idx))
        shift = abs(np.mean(p2[idx] >= 0.5) - np.mean(p1[idx] >= 0.5))
        false_rb += shift > tau
    print(f"    tau_r = {tau}: {false_rb} of 50 good canaries rolled back (canary sizes {min(sizes)}-{max(sizes)})")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
