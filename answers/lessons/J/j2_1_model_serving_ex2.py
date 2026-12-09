# %% [markdown]
# # J2.1 Model serving — answer to exercise 2
# Run: uv run python answers/lessons/J/j2_1_model_serving_ex2.py   (CPU, ~1 min; needs data/adult/ from the lab)
# (a) POST /predict_batch, (b) a per-request timeout that never crashes the batcher, (c) the server in its own
# process and the load test in this one.

# %%
from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import skops.io
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

SEED = 0
T0 = time.perf_counter()
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
OUT = ROOT / "outputs" / "j2_1_ex2"
OUT.mkdir(parents=True, exist_ok=True)
NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = ["workclass", "marital_status", "occupation", "relationship", "race", "sex", "native_country"]
X_COLS = NUMERIC + CATEGORICAL
COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation", "relationship",
        "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"]

adult = pd.read_csv(ROOT / "data" / "adult" / "adult-all.csv", header=None, names=COLS, skipinitialspace=True)
adult["income"] = (adult["income"] == ">50K").astype(int)
adult = adult.sample(8_000, random_state=SEED)[X_COLS + ["income"]]
tr, va = train_test_split(adult, test_size=0.2, random_state=SEED)
pipe = Pipeline([("encode", ColumnTransformer([("num", "passthrough", NUMERIC),
                                               ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                                      unknown_value=-1), CATEGORICAL)])),
                 ("model", HistGradientBoostingClassifier(categorical_features=list(range(5, 12)),
                                                          random_state=SEED))]).fit(tr[X_COLS], tr["income"])
skops.io.dump(pipe, OUT / "model.skops")

# The service as a module, so uvicorn can run it as its own process.
SERVICE = textwrap.dedent('''
    import asyncio, os, time
    from contextlib import asynccontextmanager
    import pandas as pd, skops.io
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field

    X_COLS = %r
    MODEL_FILE = os.environ["J21_MODEL"]
    MAX_WAIT_MS = float(os.environ.get("J21_MAX_WAIT_MS", "-1"))  # < 0 = batching off
    SLOW_MS = float(os.environ.get("J21_SLOW_MS", "0"))           # extra time per model call, for (b)
    TIMEOUT_S = 0.2

    class Row(BaseModel):
        age: int = Field(ge=17, le=100); education_num: int = Field(ge=1, le=16)
        capital_gain: int = Field(ge=0, le=100_000); capital_loss: int = Field(ge=0, le=5_000)
        hours_per_week: int = Field(ge=1, le=99)
        workclass: str; marital_status: str; occupation: str; relationship: str; race: str; sex: str
        native_country: str

    class Batch(BaseModel):
        rows: list[Row] = Field(min_length=1, max_length=256)

    state = {}

    def predict_rows(rows):
        if SLOW_MS:
            time.sleep(SLOW_MS / 1000)
        return state["model"].predict_proba(pd.DataFrame(rows, columns=X_COLS))[:, 1].tolist()

    async def batcher(queue):
        loop = asyncio.get_running_loop()
        while True:
            batch = [await queue.get()]
            deadline = loop.time() + MAX_WAIT_MS / 1000
            while len(batch) < 32 and (left := deadline - loop.time()) > 0:
                try:
                    batch.append(await asyncio.wait_for(queue.get(), left))
                except TimeoutError:
                    break
            live = [(r, f) for r, f in batch if not f.done()]  # skip requests that already timed out
            if not live:
                continue
            try:
                probs = await asyncio.to_thread(predict_rows, [r for r, _ in live])
            except Exception as exc:
                for _, f in live:
                    if not f.done():
                        f.set_exception(exc)
                continue
            for (_, f), p in zip(live, probs):
                if not f.done():  # the request may have given up while the model ran
                    f.set_result(p)

    @asynccontextmanager
    async def lifespan(app):
        state["model"] = skops.io.load(MODEL_FILE, trusted=skops.io.get_untrusted_types(file=MODEL_FILE))
        task = None
        if MAX_WAIT_MS >= 0:
            state["queue"] = asyncio.Queue()
            task = asyncio.create_task(batcher(state["queue"]))
        yield
        if task:
            task.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/readyz")
    async def readyz():
        return {"status": "ready"}

    @app.post("/predict")
    async def predict(row: Row):
        if MAX_WAIT_MS < 0:
            return {"probability": (await asyncio.to_thread(predict_rows, [row.model_dump()]))[0]}
        fut = asyncio.get_running_loop().create_future()
        await state["queue"].put((row.model_dump(), fut))
        try:
            return {"probability": await asyncio.wait_for(fut, TIMEOUT_S)}  # cancels fut on timeout
        except TimeoutError:
            return JSONResponse({"detail": f"no answer within {TIMEOUT_S * 1000:.0f} ms"}, status_code=503)

    @app.post("/predict_batch")
    async def predict_batch(batch: Batch):
        probs = await asyncio.to_thread(predict_rows, [r.model_dump() for r in batch.rows])
        return {"probabilities": probs, "model_version": "1"}
''') % (X_COLS,)
(OUT / "service.py").write_text(SERVICE, encoding="utf-8")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(env_extra: dict[str, str]) -> tuple[subprocess.Popen[bytes], str]:
    """Start the service with uvicorn in its own process. -> (process, base URL)."""
    port = free_port()
    env = {**os.environ, "J21_MODEL": str(OUT / "model.skops"), **env_extra}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "service:app", "--app-dir", str(OUT), "--port",
                             str(port), "--log-level", "error"], env=env)
    base = f"http://127.0.0.1:{port}"
    for _ in range(200):
        try:
            if httpx.get(f"{base}/readyz", timeout=1).status_code == 200:
                return proc, base
        except httpx.HTTPError:
            time.sleep(0.1)
    proc.kill()
    raise RuntimeError("service did not start")


rows = [{k: (int(v) if isinstance(v, np.integer) else v) for k, v in r.items()}
        for r in va[X_COLS].iloc[:240].to_dict("records")]
expected = pipe.predict_proba(va[X_COLS].iloc[:240])[:, 1]

# (a) one call, many rows
proc, base = start({})
r = httpx.post(f"{base}/predict_batch", json={"rows": rows[:100]})
np.testing.assert_allclose(r.json()["probabilities"], expected[:100], atol=1e-12)
print(f"(a) /predict_batch with 100 rows -> {r.status_code}, {len(r.json()['probabilities'])} probabilities, "
      f"match the pipeline: OK")
print(f"    empty list -> {httpx.post(f'{base}/predict_batch', json={'rows': []}).status_code}; "
      f"257 rows -> {httpx.post(f'{base}/predict_batch', json={'rows': rows[:1] * 257}).status_code}")
proc.kill()

# (b) a slow model: requests time out with 503, the batcher keeps running
proc, base = start({"J21_MAX_WAIT_MS": "2", "J21_SLOW_MS": "300"})
codes = [httpx.post(f"{base}/predict", json=rows[0], timeout=5).status_code for _ in range(3)]
print(f"(b) model call 300 ms, timeout 200 ms: status codes {codes}")
proc.kill()
proc, base = start({"J21_MAX_WAIT_MS": "2", "J21_SLOW_MS": "50"})
codes = [httpx.post(f"{base}/predict", json=rows[0], timeout=5).status_code for _ in range(3)]
print(f"    model call 50 ms: status codes {codes} (the batcher survived the cancelled futures)")
proc.kill()


async def load_test(base: str, conc: int) -> tuple[float, float]:
    sem, lat = asyncio.Semaphore(conc), []
    async with httpx.AsyncClient(base_url=base, timeout=30) as ac:
        async def one(row: dict) -> None:
            async with sem:
                t = time.perf_counter()
                (await ac.post("/predict", json=row)).raise_for_status()
                lat.append(1000 * (time.perf_counter() - t))
        await asyncio.gather(*(one(r) for r in rows[:16]))
        lat.clear()
        t0 = time.perf_counter()
        await asyncio.gather(*(one(r) for r in rows))
        return len(rows) / (time.perf_counter() - t0), float(np.percentile(lat, 95))


# (c) the server in its own process, the load test here
for label, wait in (("off", "-1"), ("on, wait 2 ms", "2"), ("on, wait 10 ms", "10")):
    proc, base = start({"J21_MAX_WAIT_MS": wait})
    rps, p95 = asyncio.run(load_test(base, 32))
    proc.kill()
    print(f"~ (c) separate processes, concurrency 32, batching {label:14s}: {rps:5.0f} req/s, p95 {p95:6.1f} ms")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
