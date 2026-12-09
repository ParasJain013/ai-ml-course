# %% [markdown]
# # J2.1 Model serving — lab
# Lesson: lessons/J/j2_1_model_serving.md
# Run: uv run python labs/J/j2_1_model_serving.py   (CPU, defaults: ~2 min; downloads UCI Adult (~5 MB) and
#      Fashion-MNIST (~30 MB) into data/ if earlier labs have not, and SmolLM2-135M-Instruct (~270 MB) into the
#      Hugging Face cache if J1.4 has not)
# GPU: no
# Everything this lab writes goes to outputs/j2_1/ (gitignored). The servers it starts listen on 127.0.0.1 only and
# stop at the end of their cell.

# %%
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import logging
import os
import socket
import sys
import threading
import time
import urllib.request
import uuid
import warnings
from collections.abc import AsyncIterator, Callable, Iterator
from importlib.metadata import version
from pathlib import Path
from typing import Any

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # silence an INFO line MLflow prints on import
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import httpx  # noqa: E402
import mlflow  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import skops.io  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402
from openai import OpenAI  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OrdinalEncoder  # noqa: E402
from torch import nn  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

logging.getLogger("mlflow").setLevel(logging.ERROR)
logging.getLogger("onnxruntime").setLevel(logging.ERROR)
logging.getLogger().setLevel(logging.ERROR)  # onnxruntime's quantizer warns through the root logger
hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
ort.set_default_logger_severity(3)
sys.stdout.reconfigure(encoding="utf-8")

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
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
OUT = ROOT / "outputs" / "j2_1"  # the MLflow store, ONNX files and scratch figures, gitignored
IMG = ROOT / "lessons" / "J" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings. The service and ONNX parts are CPU work anyway; on a Colab/Kaggle T4 the bigger
# LLM is the only thing that benefits (and vLLM, which this lab does not install: see the lesson).
GPU_SCALE = False
N_ROWS = 48_842 if GPU_SCALE else 8_000  # UCI Adult rows for the served model
N_REQUESTS = 2_000 if GPU_SCALE else 240  # requests per load-test setting
CONCURRENCY = [1, 8, 32]
MODES = {"off": None, "on, wait 2 ms": 2.0, "on, wait 10 ms": 10.0}  # micro-batching settings (max_wait_ms)
MAX_BATCH = 32
FM_TRAIN = 60_000 if GPU_SCALE else 12_000  # Fashion-MNIST images for the ONNX model
FM_EPOCHS = 5 if GPU_SCALE else 2
LLM = "HuggingFaceTB/SmolLM2-1.7B-Instruct" if GPU_SCALE else "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISIONS = {"HuggingFaceTB/SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac"}
LLM_MAX_TOKENS = 48
torch.set_num_threads(8)  # fixed, so CPU timings do not depend on the machine's core count
print(f"~ fastapi {version('fastapi')}, uvicorn {version('uvicorn')}, onnxruntime {ort.__version__}, "
      f"torch {torch.__version__}")

# %%
section("data")
ADULT_FILE = DATA / "adult" / "adult-all.csv"
ADULT_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv"
ADULT_SHA256 = "21e0ea2f925a00338929a8c86c27354c72ac1c79819bcca81c7d91c3d64218c2"
ADULT_COLUMNS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation",
                 "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country",
                 "income"]
NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = ["workclass", "marital_status", "occupation", "relationship", "race", "sex", "native_country"]
X_COLS = NUMERIC + CATEGORICAL


def load_adult() -> pd.DataFrame:
    """Download (once), verify and parse UCI Adult. -> dataframe (48842, 15)."""
    # from labs/J/j1_2_data_model_versioning.py
    if not ADULT_FILE.exists():
        ADULT_FILE.parent.mkdir(parents=True, exist_ok=True)
        raw = urllib.request.urlopen(ADULT_URL, timeout=60).read()
        ADULT_FILE.write_bytes(raw)
        print(f"~ downloaded {len(raw):,} bytes from {ADULT_URL}")
    raw = ADULT_FILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ADULT_SHA256:
        raise ValueError(f"{ADULT_FILE} has the wrong sha256; delete it and rerun")
    return pd.read_csv(io.BytesIO(raw), header=None, names=ADULT_COLUMNS, skipinitialspace=True)


adult = load_adult()
adult["income"] = (adult["income"] == ">50K").astype(np.int64)
keep, _ = train_test_split(np.arange(len(adult)), train_size=min(N_ROWS, len(adult) - 2),
                           stratify=adult["income"], random_state=SEED)
adult = adult.iloc[np.sort(keep)].reset_index(drop=True)[X_COLS + ["income"]]
train_df, val_df = train_test_split(adult, test_size=0.2, stratify=adult["income"], random_state=SEED)
print(f"UCI Adult: {len(adult):,} rows; train {len(train_df):,}, validation {len(val_df):,}; "
      f"positive rate {adult['income'].mean():.3f}")

# %%
# Worked example by hand: what batching buys, and what waiting for a batch costs.
section("worked example by hand")
o_ms, c_ms = 5.0, 0.05  # fixed cost per model call, extra cost per row in the call
for b in (1, 8, 32):
    one_by_one, batched = b * (o_ms + c_ms), o_ms + b * c_ms
    print(f"{b:2d} requests: one call each {b} x ({o_ms} + {c_ms}) = {one_by_one:6.2f} ms; "
          f"one batched call {o_ms} + {b} x {c_ms} = {batched:5.2f} ms; "
          f"throughput {1000 * b / one_by_one:5.0f} vs {1000 * b / batched:5.0f} requests/s")
w_ms = 10.0
print(f"a lone request with max_wait {w_ms} ms: latency {o_ms + c_ms:.2f} ms -> {w_ms + o_ms + c_ms:.2f} ms "
      f"(it waits for company that never comes)")

# %%
# The model the service will load: train, log and register it, then point the `champion` alias at it (J1.2).
section("registry: the champion the service loads")
STORE = OUT / "mlflow.db"
STORE.unlink(missing_ok=True)  # fresh registry every run, so the version numbers match the lesson
mlflow.set_tracking_uri(f"sqlite:///{STORE.as_posix()}")
exp_id = mlflow.create_experiment(f"j2_1_{uuid.uuid4().hex[:6]}", artifact_location=(OUT / "mlartifacts").as_uri())
mlflow.set_experiment(experiment_id=exp_id)
client = mlflow.MlflowClient()
NAME = "adult-income"
CAT_IDX = list(range(len(NUMERIC), len(X_COLS)))
pipe = Pipeline([
    ("encode", ColumnTransformer([("num", "passthrough", NUMERIC),
                                  ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                                   CATEGORICAL)])),
    ("model", HistGradientBoostingClassifier(categorical_features=CAT_IDX, random_state=SEED)),
])
pipe.fit(train_df[X_COLS], train_df["income"])
val_auc = roc_auc_score(val_df["income"], pipe.predict_proba(val_df[X_COLS])[:, 1])
with mlflow.start_run(run_name="hgb-default"):
    mlflow.log_metric("val_auc", val_auc)
    trusted = skops.io.get_untrusted_types(data=skops.io.dumps(pipe))  # we built it here, so we trust its types
    info = mlflow.sklearn.log_model(pipe, name="model", skops_trusted_types=trusted,
                                    pip_requirements=[f"scikit-learn=={version('scikit-learn')}"])
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        mv = mlflow.register_model(info.model_uri, NAME)
client.set_registered_model_alias(NAME, "champion", mv.version)
MODEL_URI = f"models:/{NAME}@champion"
print(f"registered {NAME} v{mv.version} (val AUC {val_auc:.4f}); alias champion -> v{mv.version}")
print(f"the service will load {MODEL_URI!r} at startup")

# %%
# The service: Pydantic schemas, liveness and readiness, the model version in every response, a JSON log line.
section("the service: schemas, health checks, errors")


class AdultFeatures(BaseModel):
    """One applicant. Field limits are the request contract: anything outside them is a 422, not a 500."""
    age: int = Field(ge=17, le=100)
    education_num: int = Field(ge=1, le=16)
    capital_gain: int = Field(ge=0, le=100_000)
    capital_loss: int = Field(ge=0, le=5_000)
    hours_per_week: int = Field(ge=1, le=99)
    workclass: str = Field(min_length=1, max_length=40)
    marital_status: str = Field(min_length=1, max_length=40)
    occupation: str = Field(min_length=1, max_length=40)
    relationship: str = Field(min_length=1, max_length=40)
    race: str = Field(min_length=1, max_length=40)
    sex: str = Field(min_length=1, max_length=40)
    native_country: str = Field(min_length=1, max_length=40)


class Prediction(BaseModel):
    probability: float
    model_version: str
    request_id: str


class MicroBatcher:
    """Collect single requests into one vectorized call: up to max_batch rows, or max_wait_ms after the first."""

    def __init__(self, predict_rows: Callable[[list[dict[str, Any]]], list[float]], max_batch: int,
                 max_wait_ms: float) -> None:
        self.predict_rows, self.max_batch, self.max_wait_s = predict_rows, max_batch, max_wait_ms / 1000
        self.queue: asyncio.Queue[tuple[dict[str, Any], asyncio.Future[float]]] = asyncio.Queue()
        self.batch_sizes: list[int] = []

    async def submit(self, row: dict[str, Any]) -> float:
        """Queue one row and wait for its result."""
        fut: asyncio.Future[float] = asyncio.get_running_loop().create_future()
        await self.queue.put((row, fut))
        return await fut

    async def run(self) -> None:
        """Background loop: take the first waiting row, gather more until full or the deadline, predict once."""
        loop = asyncio.get_running_loop()
        while True:
            batch = [await self.queue.get()]  # sleep until there is at least one request
            deadline = loop.time() + self.max_wait_s
            while len(batch) < self.max_batch:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), remaining))
                except TimeoutError:
                    break
            self.batch_sizes.append(len(batch))
            try:  # the model call runs in a worker thread, so the event loop keeps accepting requests
                probs = await asyncio.to_thread(self.predict_rows, [row for row, _ in batch])
            except Exception as exc:  # one bad batch must fail its own requests, not kill the loop
                for _, fut in batch:
                    if not fut.done():
                        fut.set_exception(exc)
                continue
            for (_, fut), p in zip(batch, probs):
                if not fut.done():  # the client may have gone away
                    fut.set_result(p)


LOG_LINES: list[str] = []  # where the service's JSON log lines go (stdout or a log shipper in real life)


def create_app(model_uri: str, max_wait_ms: float | None = None, max_batch: int = MAX_BATCH,
               load_delay_s: float = 0.0) -> FastAPI:
    """Build the prediction service. max_wait_ms None = no batching; load_delay_s mimics a slow model load."""
    state: dict[str, Any] = {"model": None, "version": None, "batcher": None}

    def load() -> None:
        time.sleep(load_delay_s)
        alias_mv = mlflow.MlflowClient().get_model_version_by_alias(NAME, "champion")
        state["model"] = mlflow.sklearn.load_model(model_uri)
        state["version"] = str(alias_mv.version)

    def predict_rows(rows: list[dict[str, Any]]) -> list[float]:
        frame = pd.DataFrame(rows, columns=X_COLS)  # (b, 12)
        return state["model"].predict_proba(frame)[:, 1].tolist()  # (b,)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        tasks = [asyncio.create_task(asyncio.to_thread(load))]  # load in the background: liveness answers at once
        if max_wait_ms is not None:
            state["batcher"] = MicroBatcher(predict_rows, max_batch, max_wait_ms)
            tasks.append(asyncio.create_task(state["batcher"].run()))
        yield
        for t in tasks:
            t.cancel()

    app = FastAPI(lifespan=lifespan)
    app.state.service = state

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "alive"}  # the process answers; says nothing about the model

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        if state["model"] is None:
            return JSONResponse({"status": "loading"}, status_code=503)  # keep traffic away until loaded
        return JSONResponse({"status": "ready", "model_version": state["version"]})

    @app.post("/predict", response_model=Prediction)
    async def predict(features: AdultFeatures, request: Request) -> Prediction | JSONResponse:
        if state["model"] is None:
            return JSONResponse({"detail": "model not loaded"}, status_code=503)
        t = time.perf_counter()
        row = features.model_dump()
        if state["batcher"] is not None:
            prob = await state["batcher"].submit(row)
        else:
            prob = (await asyncio.to_thread(predict_rows, [row]))[0]
        request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
        LOG_LINES.append(json.dumps({"event": "prediction", "request_id": request_id, "model": NAME,
                                     "model_version": state["version"], "probability": round(prob, 4),
                                     "latency_ms": round(1000 * (time.perf_counter() - t), 2)}))
        return Prediction(probability=prob, model_version=state["version"], request_id=request_id)

    return app


good = {k: (int(v) if isinstance(v, np.integer) else v) for k, v in val_df[X_COLS].iloc[0].to_dict().items()}
with TestClient(create_app(MODEL_URI, load_delay_s=1.0)) as tc:
    print(f"right after start: /healthz {tc.get('/healthz').status_code}, /readyz {tc.get('/readyz').status_code} "
          f"{tc.get('/readyz').json()}")
    for _ in range(100):  # a load balancer polls readiness; we do the same
        if tc.get("/readyz").status_code == 200:
            break
        time.sleep(0.1)
    print(f"after loading:     /healthz {tc.get('/healthz').status_code}, /readyz {tc.get('/readyz').status_code} "
          f"{tc.get('/readyz').json()}")
    r = tc.post("/predict", json=good, headers={"x-request-id": "demo-001"})
    print(f"POST /predict valid row -> {r.status_code} {r.json()}")
    bad = {**good, "age": 250, "hours_per_week": "forty"}
    bad.pop("occupation")
    r = tc.post("/predict", json=bad)
    print(f"POST /predict bad row   -> {r.status_code}; errors: "
          f"{[(e['loc'][-1], e['type']) for e in r.json()['detail']]}")
    print(f"log line: {json.dumps({**json.loads(LOG_LINES[0]), 'latency_ms': '<varies>'})}")
    served = tc.post("/predict", json=good).json()["probability"]
direct = pipe.predict_proba(pd.DataFrame([good])[X_COLS])[0, 1]
assert abs(served - direct) < 1e-12, (served, direct)
print(f"the service returns the in-memory pipeline's probability {direct:.4f}: matches: OK")

# %%
# A real server and a load test: batching off and on, at concurrency 1, 8 and 32.
section("load test: micro-batching off and on")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def serve(app: FastAPI) -> Iterator[str]:
    """Run app under uvicorn in a background thread on a free local port; stop it on exit. -> base URL."""
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(300):
        with contextlib.suppress(httpx.HTTPError):
            if server.started and httpx.get(f"{base}/readyz", timeout=1).status_code == 200:
                break
        time.sleep(0.05)
    else:
        raise RuntimeError("the server did not become ready")
    try:
        yield base
    finally:
        server.should_exit = True
        thread.join(timeout=10)


async def load_test(base: str, rows: list[dict[str, Any]], concurrency: int) -> dict[str, Any]:
    """Send every row once with at most `concurrency` requests in flight. -> latencies (ms), throughput, probs."""
    sem = asyncio.Semaphore(concurrency)
    lat = np.zeros(len(rows))
    probs = np.zeros(len(rows))
    async with httpx.AsyncClient(base_url=base, timeout=30,
                                 limits=httpx.Limits(max_connections=concurrency)) as ac:
        async def one(i: int) -> None:
            async with sem:
                t = time.perf_counter()
                resp = await ac.post("/predict", json=rows[i])
                lat[i] = 1000 * (time.perf_counter() - t)
                resp.raise_for_status()
                probs[i] = resp.json()["probability"]

        await asyncio.gather(*(one(i) for i in range(min(16, len(rows)))))  # warm-up: connections, first calls
        t0 = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(len(rows))))
        wall = time.perf_counter() - t0
    return {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
            "rps": len(rows) / wall, "probs": probs}


rows = [{k: (int(v) if isinstance(v, np.integer) else v) for k, v in r.items()}
        for r in val_df[X_COLS].iloc[:N_REQUESTS].to_dict("records")]
expected = pipe.predict_proba(val_df[X_COLS].iloc[:N_REQUESTS])[:, 1]
results: dict[str, dict[int, dict[str, Any]]] = {}
mean_batch: dict[str, dict[int, float]] = {}
for mode, wait in MODES.items():
    results[mode], mean_batch[mode] = {}, {}
    for conc in CONCURRENCY:
        app = create_app(MODEL_URI, max_wait_ms=wait)
        with serve(app) as base:
            res = asyncio.run(load_test(base, rows, conc))
        np.testing.assert_allclose(res["probs"], expected, rtol=0, atol=1e-12)
        results[mode][conc] = res
        sizes = app.state.service["batcher"].batch_sizes if wait is not None else [1]
        mean_batch[mode][conc] = float(np.mean(sizes))
        print(f"~ batching {mode:14s} concurrency {conc:2d}: {res['rps']:6.0f} req/s, p50 {res['p50']:6.1f} ms, "
              f"p95 {res['p95']:6.1f} ms, mean batch {mean_batch[mode][conc]:5.1f}")
print(f"all {len(MODES) * len(CONCURRENCY)} runs returned exactly the in-memory pipeline's probabilities: OK")
best = max(results["on, wait 2 ms"][32]["rps"], results["on, wait 10 ms"][32]["rps"])
print(f"~ at concurrency 32 batching raised throughput "
      f"{'more than 2x' if best > 2 * results['off'][32]['rps'] else 'by less than 2x'}; "
      f"at concurrency 1 the 10 ms wait made p50 "
      f"{'slower' if results['on, wait 10 ms'][1]['p50'] > results['off'][1]['p50'] else 'no slower'}")

# %%
# Key plot: throughput and p95 latency against concurrency, batching off and on.
fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=120)
for (mode, by_conc), marker in zip(results.items(), ["o", "s", "^"]):
    axes[0].plot(CONCURRENCY, [by_conc[c]["rps"] for c in CONCURRENCY], marker=marker, label=f"batching {mode}")
    axes[1].plot(CONCURRENCY, [by_conc[c]["p95"] for c in CONCURRENCY], marker=marker, label=f"batching {mode}")
for ax, ylabel in zip(axes, ["throughput (requests per second)", "p95 latency (ms, log scale)"]):
    ax.set_xscale("log", base=2)
    ax.set_xticks(CONCURRENCY, [str(c) for c in CONCURRENCY])
    ax.set_xlabel("concurrent clients (log scale)")
    ax.set_ylabel(ylabel)
    ax.legend(loc="best", fontsize=8)
axes[0].set_ylim(bottom=0)
axes[1].set_yscale("log")
axes[0].set_title("Batching raises throughput under load")
axes[1].set_title("and costs latency when traffic is light")
fig.tight_layout()
fig.savefig(IMG / "j2_1_batching_throughput_latency.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
section("key plot")
print("saved lessons/J/img/j2_1_batching_throughput_latency.png")

# %%
# ONNX: export a small PyTorch MLP, check ONNX Runtime agrees, quantize to int8, compare size, speed, accuracy.
section("ONNX: export, check, quantize")
to_tensor = torchvision.transforms.ToTensor()
fm_root = DATA / "fashion_mnist"
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    fm_train = torchvision.datasets.FashionMNIST(fm_root, train=True, download=True, transform=to_tensor)
    fm_test = torchvision.datasets.FashionMNIST(fm_root, train=False, download=True, transform=to_tensor)
X_tr = (fm_train.data[:FM_TRAIN].float() / 255).unsqueeze(1)  # (n, 1, 28, 28)
y_tr = fm_train.targets[:FM_TRAIN]
X_te = (fm_test.data.float() / 255).unsqueeze(1)  # (10000, 1, 28, 28)
y_te = fm_test.targets
mlp = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                    nn.Linear(128, 10))
opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
gen = torch.Generator().manual_seed(SEED)
for _ in range(FM_EPOCHS):
    for idx in torch.randperm(len(X_tr), generator=gen).split(128):
        loss = nn.functional.cross_entropy(mlp(X_tr[idx]), y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
mlp.eval()
with torch.no_grad():
    torch_logits = mlp(X_te).numpy()  # (10000, 10)
acc_torch = float((torch_logits.argmax(1) == y_te.numpy()).mean())
print(f"MLP 784-256-128-10 ({sum(p.numel() for p in mlp.parameters()):,} parameters) trained on {FM_TRAIN:,} "
      f"Fashion-MNIST images for {FM_EPOCHS} epochs: PyTorch test accuracy {acc_torch:.4f}")

fp32_path, int8_path = OUT / "mlp_fp32.onnx", OUT / "mlp_int8.onnx"
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    # The torch.export-based exporter (dynamo=True) is the default in recent PyTorch; dim 0 is declared dynamic,
    # so one file serves any batch size. external_data=False keeps the weights inside the .onnx file.
    # VERIFY (as of 2026-12): torch.onnx.export's arguments have changed across PyTorch releases.
    torch.onnx.export(mlp, (X_te[:4],), str(fp32_path), dynamo=True, external_data=False,
                      input_names=["x"], output_names=["logits"],
                      dynamic_shapes=({0: torch.export.Dim("batch")},))
sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
print(f"exported {fp32_path.name}: input {sess.get_inputs()[0].name} {sess.get_inputs()[0].shape}, "
      f"output {sess.get_outputs()[0].name} {sess.get_outputs()[0].shape}")
ort_logits = sess.run(None, {"x": X_te.numpy()})[0]
np.testing.assert_allclose(ort_logits, torch_logits, rtol=0, atol=1e-5)
print(f"ONNX Runtime vs PyTorch on 10,000 images: max |difference| {np.abs(ort_logits - torch_logits).max():.1e} "
      f"(< 1e-5): matches onnxruntime: OK")

# Dynamic int8 quantization: weights stored as int8 with a scale, activations quantized on the fly per batch.
# The quantizer re-runs shape inference after transposing weights; the exporter's stored intermediate shapes then
# disagree with it, so drop them first (ONNX Runtime re-infers them). VERIFY (as of 2026-12) for newer versions.
model_proto = onnx.load(str(fp32_path))
del model_proto.graph.value_info[:]
clean_path = OUT / "mlp_fp32_clean.onnx"
onnx.save(model_proto, str(clean_path))
quantize_dynamic(str(clean_path), str(int8_path), weight_type=QuantType.QInt8)
sess8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
int8_logits = sess8.run(None, {"x": X_te.numpy()})[0]
acc_int8 = float((int8_logits.argmax(1) == y_te.numpy()).mean())
agree = float((int8_logits.argmax(1) == ort_logits.argmax(1)).mean())
print(f"file size: fp32 {fp32_path.stat().st_size / 1024:.0f} KiB, int8 {int8_path.stat().st_size / 1024:.0f} KiB "
      f"({fp32_path.stat().st_size / int8_path.stat().st_size:.1f}x smaller)")
print(f"test accuracy: fp32 {acc_torch:.4f}, int8 {acc_int8:.4f} (change {acc_int8 - acc_torch:+.4f}); "
      f"the two agree on {agree:.2%} of predictions")


def median_ms(fn: Callable[[], Any], repeats: int = 30) -> float:
    """Median wall time of fn() in ms, after 3 warm-up calls."""
    for _ in range(3):
        fn()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(1000 * (time.perf_counter() - t))
    return float(np.median(times))


for bs in (1, 256):
    xb = X_te[:bs]
    xb_np = xb.numpy()
    with torch.no_grad():
        t_torch = median_ms(lambda: mlp(xb))
    t_fp32 = median_ms(lambda: sess.run(None, {"x": xb_np}))
    t_int8 = median_ms(lambda: sess8.run(None, {"x": xb_np}))
    print(f"~ batch {bs:3d}: PyTorch {t_torch:.3f} ms, ONNX Runtime fp32 {t_fp32:.3f} ms, int8 {t_int8:.3f} ms")

# %%
# An LLM inference server, from scratch: an OpenAI-compatible /v1/chat/completions on a small local model.
section("LLM inference server: an OpenAI-compatible endpoint on the CPU")
tok = AutoTokenizer.from_pretrained(LLM, revision=REVISIONS.get(LLM))
llm = AutoModelForCausalLM.from_pretrained(LLM, revision=REVISIONS.get(LLM), dtype=torch.float32).to(DEVICE).eval()
cfg = llm.config
EOS_ID = tok.convert_tokens_to_ids("<|im_end|>")
n_params = sum(p.numel() for p in llm.parameters())
head_dim = cfg.hidden_size // cfg.num_attention_heads
kv_bytes = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * 4  # K and V, fp32
print(f"{LLM}: {n_params / 1e6:.0f}M parameters, {cfg.num_hidden_layers} layers, "
      f"{cfg.num_key_value_heads} KV heads x {head_dim} dims")
print(f"KV cache per token = 2 x {cfg.num_hidden_layers} x {cfg.num_key_value_heads} x {head_dim} x 4 bytes = "
      f"{kv_bytes:,} bytes; 32 conversations x 2,048 tokens = {32 * 2048 * kv_bytes / 2**30:.2f} GiB")


@torch.no_grad()
def decode(ids: torch.Tensor, max_tokens: int, use_cache: bool = True) -> Iterator[int]:
    """Greedy decoding, one token at a time (F2.4). ids (1, T) -> yields new token ids until <|im_end|>."""
    past, cur, out = None, ids, []
    for _ in range(max_tokens):
        if use_cache:  # feed only the newest token; the cache holds every earlier key and value
            o = llm(input_ids=cur, past_key_values=past, use_cache=True)
            past = o.past_key_values
        else:  # recompute the whole sequence every step
            o = llm(input_ids=torch.cat([ids, torch.tensor([out], dtype=torch.long)], 1) if out else ids,
                    use_cache=False)
        nxt = int(o.logits[0, -1].argmax())
        if nxt == EOS_ID:
            return
        out.append(nxt)
        cur = torch.tensor([[nxt]])
        yield nxt


def chat_ids(messages: list[dict[str, str]]) -> torch.Tensor:
    enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
    return enc if isinstance(enc, torch.Tensor) else enc["input_ids"]  # (1, T)


class ChatRequest(BaseModel):
    model: str
    messages: list[dict[str, str]]
    max_tokens: int = Field(default=64, ge=1, le=512)
    stream: bool = False


llm_app = FastAPI()
GEN_LOCK = threading.Lock()  # one generation at a time: this toy server has no batching at all


@llm_app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest) -> Any:
    ids = chat_ids(req.messages)
    cid, created = f"chatcmpl-{uuid.uuid4().hex[:8]}", int(time.time())
    if not req.stream:
        def run() -> list[int]:
            with GEN_LOCK:
                return list(decode(ids, req.max_tokens))
        out = await asyncio.to_thread(run)
        return {"id": cid, "object": "chat.completion", "created": created, "model": req.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": tok.decode(out)},
                             "finish_reason": "length" if len(out) == req.max_tokens else "stop"}],
                "usage": {"prompt_tokens": ids.shape[1], "completion_tokens": len(out),
                          "total_tokens": ids.shape[1] + len(out)}}

    def events() -> Iterator[str]:  # server-sent events, the format OpenAI-style clients read
        with GEN_LOCK:
            out, sent = [], ""
            for t in decode(ids, req.max_tokens):
                out.append(t)
                text = tok.decode(out)
                delta, sent = text[len(sent):], text
                chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": req.model,
                         "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}]}
                yield f"data: {json.dumps(chunk)}\n\n"
        end = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": req.model,
               "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        yield f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@llm_app.get("/readyz")
async def llm_ready() -> dict[str, str]:
    return {"status": "ready"}


QUESTION = [{"role": "user", "content": "In one sentence, what does a load balancer do?"}]
with serve(llm_app) as base:
    oa = OpenAI(base_url=f"{base}/v1", api_key="not-needed-locally", max_retries=0, timeout=120)
    resp = oa.chat.completions.create(model="smollm2-135m", messages=QUESTION, max_tokens=LLM_MAX_TOKENS)
    print(f"openai SDK, non-streaming: {resp.choices[0].message.content!r}")
    print(f"usage: {resp.usage.prompt_tokens} prompt + {resp.usage.completion_tokens} completion tokens, "
          f"finish_reason {resp.choices[0].finish_reason!r}")
    t = time.perf_counter()
    first, pieces = None, []
    for chunk in oa.chat.completions.create(model="smollm2-135m", messages=QUESTION, max_tokens=LLM_MAX_TOKENS,
                                            stream=True):
        if chunk.choices and chunk.choices[0].delta.content:
            first = first or time.perf_counter() - t
            pieces.append(chunk.choices[0].delta.content)
    total = time.perf_counter() - t
    streamed = "".join(pieces)
    assert streamed == resp.choices[0].message.content
    print(f"streaming gives the same text in {len(pieces)} chunks: OK")
    n_out = resp.usage.completion_tokens
    print(f"~ streaming: time to first token {1000 * first:.0f} ms, then {(n_out - 1) / (total - first):.1f} tokens/s")

ids_q = chat_ids(QUESTION)
for use_cache in (True, False):
    t = time.perf_counter()
    toks = list(decode(ids_q, LLM_MAX_TOKENS, use_cache=use_cache))
    dt = time.perf_counter() - t
    print(f"~ decode {len(toks)} tokens {'with   ' if use_cache else 'without'} the KV cache: {dt:.2f} s "
          f"({len(toks) / dt:.1f} tokens/s)")
assert list(decode(ids_q, LLM_MAX_TOKENS, use_cache=False)) == toks
print("with and without the KV cache the tokens are identical: OK (the cache saves work, not changes answers)")

# Static batching: 4 prompts at once (left-padded) against one at a time. Same tokens, more tokens per second.
prompts = [[{"role": "user", "content": q}] for q in (
    "In one sentence, what does a load balancer do?", "Name one use of a database index.",
    "What is a container image?", "Why do web services return HTTP status codes?")]
texts = [tok.apply_chat_template(p, add_generation_prompt=True, tokenize=False) for p in prompts]
tok.padding_side = "left"  # decoder-only models pad on the left so every row's last token is real
gen_kw = {"max_new_tokens": 32, "do_sample": False, "eos_token_id": EOS_ID, "pad_token_id": tok.pad_token_id}
with torch.no_grad():
    t = time.perf_counter()
    singles = [llm.generate(**tok([x], return_tensors="pt"), **gen_kw) for x in texts]
    t_seq = time.perf_counter() - t
    batch_in = tok(texts, return_tensors="pt", padding=True)
    t = time.perf_counter()
    batched = llm.generate(**batch_in, **gen_kw)
    t_bat = time.perf_counter() - t
new_tokens = sum(int((s[0, len(tok([x])["input_ids"][0]):] != tok.pad_token_id).sum()) for s, x in zip(singles, texts))
same = all(tok.decode(s[0, len(tok([x])["input_ids"][0]):], skip_special_tokens=True)
           == tok.decode(b[batch_in["input_ids"].shape[1]:], skip_special_tokens=True)
           for s, x, b in zip(singles, texts, batched))
print(f"4 prompts, greedy, up to 32 new tokens each: batched output equals one-at-a-time output: {same}")
print(f"~ one at a time {t_seq:.2f} s ({new_tokens / t_seq:.1f} tokens/s); one padded batch {t_bat:.2f} s "
      f"({new_tokens / t_bat:.1f} tokens/s)")

# %%
# Try this (not graded):
# - Set MAX_BATCH = 4 and rerun the load test: where does throughput stop growing, and why?
# - Make predict_rows sleep 20 ms per call (a slow model) and compare batching off and on at concurrency 32.
# - `uv sync --group local-llm`, download a small GGUF model, run `python -m llama_cpp.server --model <file>` and
#   point the same OpenAI client at http://localhost:8000/v1: compare time to first token and tokens/s.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
