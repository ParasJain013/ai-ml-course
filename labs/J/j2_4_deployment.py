# %% [markdown]
# # J2.4 Deployment — lab
# Lesson: lessons/J/j2_4_deployment.md
# Run: uv run python labs/J/j2_4_deployment.py   (CPU, defaults: ~1 min without Docker; the first Docker build adds
#      ~2 min and pulls python:3.12-slim, ~180 MB; downloads UCI Adult, ~5 MB, into data/adult/ if needed)
# GPU: no
# Writes a deployable project (service, router, Dockerfile, compose file, Space config, deploy workflow) into
# outputs/j2_4/, gitignored. With Docker running it builds the image and runs it on 127.0.0.1; without Docker those
# steps are skipped and everything else still runs. Nothing is deployed anywhere: the deploy job is written, not run.

# %%
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import httpx
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import skops.io
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

sys.stdout.reconfigure(encoding="utf-8")
FloatArray = npt.NDArray[np.float64]
SEED = 0
rng = np.random.default_rng(SEED)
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
OUT = ROOT / "outputs" / "j2_4"  # the deployable project and the model store, gitignored
IMG = ROOT / "lessons" / "J" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: no GPU needed. True sends more traffic through the rollout simulations.
GPU_SCALE = False
N_PER_STAGE = 4_000 if GPU_SCALE else 1_000  # requests per canary stage
STAGES = [0.10, 0.50, 1.00]  # share of traffic sent to v2 at each canary stage
RULES = {"error_gap": 0.02, "rate_shift": 0.05, "psi": 0.25, "min_n_psi": 500}  # the automatic rollback rule
BASE_IMAGE = "python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"  # VERIFY
UV_IMAGE = "ghcr.io/astral-sh/uv:0.13.1"  # VERIFY (as of 2026-12): pin the uv version you use locally
USE_DOCKER = os.environ.get("J2_4_DOCKER", "auto")  # "auto" (use it if the daemon answers), "0" never, "1" always
APP = OUT / "app"
STORE = OUT / "model_store"
for p in (APP, STORE):
    shutil.rmtree(p, ignore_errors=True)
    p.mkdir(parents=True)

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
adult = adult[X_COLS + ["income"]].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
train_v1, train_v2, val = adult.iloc[:6_000], adult.iloc[:16_000], adult.iloc[16_000:20_000]
traffic = adult.iloc[20_000:20_000 + N_PER_STAGE * len(STAGES)].reset_index(drop=True)
print(f"UCI Adult: v1 trains on {len(train_v1):,} rows, v2 on {len(train_v2):,}; validation {len(val):,}; "
      f"{len(traffic):,} rows of simulated traffic")

# %%
# Worked example by hand: how much canary traffic it takes to see a problem, and what rollout stages cost.
section("worked example by hand")
n_total, share = 2_000, 0.10
n_canary = int(n_total * share)
for name, err in (("v1", 0.01), ("v2", 0.05)):
    print(f"{name} error rate {err:.0%}: expected errors in {n_canary} canary requests = {n_canary} x {err} = "
          f"{n_canary * err:.0f}")
print(f"rule 'v2 errors exceed v1 by more than {RULES['error_gap']:.0%}': 0.05 - 0.01 = 0.04 > {RULES['error_gap']} -> roll back")
print("users who saw v2 before the rollback: 10% of 2,000 = 200; with a full rollout it would have been 2,000")
print(f"image layers: base 180 MB + dependencies 350 MB + app 0.1 MB; a code change rebuilds only the last layer "
      f"(0.1 MB) if the dependency layer comes first")

# %%
# The model store: versions as files, aliases in a small JSON document (a stand-in for the J1.2 registry).
section("the model store: versions and a champion alias")


def make_model() -> Pipeline:
    return Pipeline([
        ("encode", ColumnTransformer([("num", "passthrough", NUMERIC),
                                      ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                                       CATEGORICAL)])),
        ("model", HistGradientBoostingClassifier(categorical_features=list(range(len(NUMERIC), len(X_COLS))),
                                                 random_state=SEED)),
    ])


def publish(version: str, pipe: Pipeline, note: str) -> None:
    """Write a model version into the store with its metadata."""
    skops.io.dump(pipe, STORE / f"{version}.skops")
    (STORE / f"{version}.json").write_text(json.dumps({"version": version, "note": note}), encoding="utf-8")


def set_alias(alias: str, version: str) -> None:
    path = STORE / "aliases.json"
    aliases = json.loads(path.read_text()) if path.exists() else {}
    aliases[alias] = version
    path.write_text(json.dumps(aliases), encoding="utf-8")


v1 = make_model().fit(train_v1[X_COLS], train_v1["income"])
v2_good = make_model().fit(train_v2[X_COLS], train_v2["income"])
# A broken v2: trained on hours per *day* (hours_per_week / 5) while the service still sends hours per week.
skewed = train_v2.assign(hours_per_week=train_v2["hours_per_week"] / 5)
v2_bad = make_model().fit(skewed[X_COLS], skewed["income"])
publish("1", v1, "6,000 rows")
publish("2", v2_good, "16,000 rows")
publish("3", v2_bad, "16,000 rows, feature in the wrong unit")
set_alias("champion", "1")
for name, m, X in (("v1", v1, val[X_COLS]), ("v2 good", v2_good, val[X_COLS]),
                   ("v2 bad, offline (its own units)", v2_bad, val[X_COLS].assign(hours_per_week=val["hours_per_week"] / 5)),
                   ("v2 bad, as served", v2_bad, val[X_COLS])):
    print(f"{name:33s} validation AUC {roc_auc_score(val['income'], m.predict_proba(X)[:, 1]):.4f}")
print(f"store: {sorted(p.name for p in STORE.iterdir())}; aliases {json.loads((STORE / 'aliases.json').read_text())}")

# %%
# The deployable project: the service, the router, a lockfile, a multi-stage Dockerfile, compose, Space, workflow.
section("the deployable project")
SERVICE = '''\
"""Prediction service. Loads the model a registry alias points at, from a store mounted read-only."""
import json, os, time, uuid
from pathlib import Path
import pandas as pd
import skops.io
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

X_COLS = %r


def create_app(store: Path, ref: str) -> FastAPI:
    """ref is an alias ('champion') or a version ('2')."""
    app = FastAPI()
    state = {}

    def load() -> None:
        aliases = json.loads((store / "aliases.json").read_text())
        version = aliases.get(ref, ref)
        path = store / f"{version}.skops"
        # Our own training job wrote this file; never load a model file from an untrusted source.
        state["model"] = skops.io.load(path, trusted=skops.io.get_untrusted_types(file=path))
        state["version"] = version

    load()

    @app.get("/healthz")
    def healthz():
        return {"status": "alive"}

    @app.get("/readyz")
    def readyz():
        return {"status": "ready", "model_version": state["version"]}

    @app.post("/admin/reload")  # re-read the alias: roll back or promote without a rebuild or redeploy
    def reload():
        load()
        return {"model_version": state["version"]}

    @app.post("/predict")
    async def predict(request: Request):
        row = await request.json()
        try:
            p = float(state["model"].predict_proba(pd.DataFrame([row], columns=X_COLS))[0, 1])
        except Exception as exc:  # report a model failure as a 500 with a reason, never a stack trace
            return JSONResponse({"detail": f"prediction failed: {type(exc).__name__}"}, status_code=500)
        return {"probability": p, "model_version": state["version"]}

    return app


app = create_app(Path(os.environ["MODEL_STORE"]), os.environ.get("MODEL_REF", "champion")) \\
    if "MODEL_STORE" in os.environ else None
''' % (X_COLS,)
ROUTER = '''\
"""Rollout router in front of two model versions: shadow mode and canary mode, with automatic rollback."""
import hashlib, math
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


def psi(ref, cur, n_bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index of cur against ref, bins from ref's quantiles (J2.2)."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.clip(np.histogram(ref, edges)[0] / len(ref), eps, None)
    q = np.clip(np.histogram(cur, edges)[0] / len(cur), eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def bucket(request_id: str) -> int:
    """Sticky 0-99 bucket per request id (use a user id in real life, so one user sees one version)."""
    return int(hashlib.sha256(request_id.encode()).hexdigest(), 16) % 100


def create_router(stable, candidate, mode: str, weight: float, rules: dict) -> FastAPI:
    """stable, candidate: httpx.AsyncClient for each version. mode 'shadow' or 'canary'.

    In canary mode the stable version also scores every canary request (not returned), so the rule compares the two
    versions on the same requests: paired, like the J2.3 gate, instead of two noisy samples of different users.
    """
    app = FastAPI()
    app.state.weight, app.state.mode, app.state.events, app.state.pairs = weight, mode, [], []

    async def call(client, row):
        resp = await client.post("/predict", json=row)
        return resp.status_code, (resp.json().get("probability") if resp.status_code == 200 else None)

    @app.post("/predict")
    async def predict(request: Request):
        row = await request.json()
        rid = request.headers.get("x-request-id", "")
        if app.state.mode == "shadow" or bucket(rid) < round(100 * app.state.weight):
            code1, p1 = await call(stable, row)
            code2, p2 = await call(candidate, row)
            app.state.pairs.append((p1, code1, p2, code2))
            if app.state.mode == "shadow":  # the candidate's answer is logged, never returned
                return JSONResponse({"probability": p1, "served_by": "stable"}, status_code=code1)
            return JSONResponse({"probability": p2, "served_by": "candidate"}, status_code=code2)
        code1, p1 = await call(stable, row)
        return JSONResponse({"probability": p1, "served_by": "stable"}, status_code=code1)

    def check() -> dict:
        """The rollback rule, on the requests both versions scored since the last check."""
        pairs = app.state.pairs
        n = len(pairs)
        ok = [(p1, p2) for p1, c1, p2, c2 in pairs if c1 == 200 and c2 == 200]
        p1s, p2s = np.array([a for a, _ in ok]), np.array([b for _, b in ok])
        report = {"weight": app.state.weight, "n": n,
                  "error_gap": (sum(c2 != 200 for *_, c2 in pairs) - sum(c1 != 200 for _, c1, _, _ in pairs)) / max(n, 1),
                  "rates": (float(np.mean(p1s >= 0.5)), float(np.mean(p2s >= 0.5))) if ok else (math.nan, math.nan),
                  "psi": psi(p1s, p2s) if len(ok) >= rules["min_n_psi"] else math.nan}
        report["rate_shift"] = abs(report["rates"][1] - report["rates"][0])
        reasons = []
        if report["error_gap"] > rules["error_gap"]:
            reasons.append("errors")
        if report["rate_shift"] > rules["rate_shift"]:
            reasons.append("positive-rate shift")
        if report["psi"] > rules["psi"]:
            reasons.append("prediction PSI")
        report["reasons"] = reasons
        if reasons:
            app.state.weight = 0.0  # automatic rollback: no more traffic to the candidate
        app.state.events.append(report)
        app.state.pairs = []
        return report

    app.state.check = check
    return app
'''
(APP / "service.py").write_text(SERVICE, encoding="utf-8")
(APP / "router.py").write_text(ROUTER, encoding="utf-8")
PINS = ["fastapi==0.143.2", "uvicorn==0.54.0", "scikit-learn==1.9.1", "skops==0.16.0", "pandas==3.0.6",
        "numpy==2.5.4", "scipy==1.18.1"]  # the versions the models were trained with (pyproject.toml)
(APP / "requirements.in").write_text("\n".join(PINS) + "\n", encoding="utf-8")
lock = subprocess.run(["uv", "pip", "compile", "requirements.in", "-o", "requirements.txt", "--python-version", "3.12",
                       "--python-platform", "linux", "--quiet", "--no-header"], cwd=APP, capture_output=True, text=True)
if lock.returncode != 0:
    raise RuntimeError(f"uv pip compile failed: {lock.stderr[-500:]}")
locked = [ln for ln in (APP / "requirements.txt").read_text().splitlines() if ln and not ln.startswith((" ", "#"))]
DOCKERFILE = f"""\
# syntax=docker/dockerfile:1
# Stage 1: install the locked dependencies into a virtual environment with uv.
FROM {BASE_IMAGE} AS build
COPY --from={UV_IMAGE} /uv /usr/local/bin/uv
WORKDIR /app
COPY requirements.txt .
RUN uv venv /opt/venv && uv pip install --python /opt/venv/bin/python --no-cache -r requirements.txt

# Stage 2: the runtime image: the venv and the code, no uv, no build tools, not root.
FROM {BASE_IMAGE}
RUN useradd --create-home --uid 10001 app
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY service.py router.py ./
USER app
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 MODEL_STORE=/models MODEL_REF=champion
EXPOSE 7860
# The model is NOT baked in: it is read at startup from the store mounted at /models, by alias.
CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "7860"]
"""
NAIVE_DOCKERFILE = """\
FROM python:3.12
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "7860"]
"""
(APP / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
(APP / "Dockerfile.naive").write_text(NAIVE_DOCKERFILE, encoding="utf-8")
(APP / ".dockerignore").write_text("**/__pycache__\n*.skops\n.env\nDockerfile.naive\n", encoding="utf-8")
COMPOSE = """\
# Local rollout rehearsal: two versions of the same image and the router in front (docker compose up).
services:
  stable:
    image: adult-income-service:dev
    environment: {MODEL_REF: champion}
    volumes: ["../model_store:/models:ro"]
  candidate:
    image: adult-income-service:dev
    environment: {MODEL_REF: "2"}
    volumes: ["../model_store:/models:ro"]
  router:
    image: adult-income-service:dev
    command: ["uvicorn", "router_app:app", "--host", "0.0.0.0", "--port", "7860"]  # a small wrapper you write
    environment: {STABLE_URL: "http://stable:7860", CANDIDATE_URL: "http://candidate:7860", MODE: canary, WEIGHT: "0.1"}
    ports: ["127.0.0.1:8080:7860"]
    depends_on: [stable, candidate]
"""
(APP / "compose.yaml").write_text(COMPOSE, encoding="utf-8")
SPACE_README = """\
---
title: Adult income model
sdk: docker
app_port: 7860
---
A demo deployment of the course's Adult income model (labs/J/j2_4_deployment.py). Not for real decisions.
"""
(APP / "README.md").write_text(SPACE_README, encoding="utf-8")
DEPLOY_JOB = """\
  deploy:
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    needs: [tests, llm-evals]              # the J2.3 gates must pass first
    runs-on: ubuntu-latest
    environment: production                # optional manual approval in the repository settings
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
      - run: docker build -t adult-income-service:${{ github.sha }} deploy/   # the image must build and start
      - run: docker run -d --name smoke -p 7860:7860 -v $PWD/model_store:/models:ro adult-income-service:${{ github.sha }}
      - run: sleep 5 && curl --fail http://localhost:7860/readyz
      # Upload the Docker context to a Hugging Face Space; the Space builds and runs it. VERIFY (as of 2026-12) the CLI.
      - run: uvx --from huggingface_hub hf upload ${{ vars.HF_SPACE }} deploy/ . --repo-type space
        env:
          HF_TOKEN: ${{ secrets.HF_TOKEN }}
"""
(APP / "deploy_job.yml").write_text(DEPLOY_JOB, encoding="utf-8")
yaml.safe_load(COMPOSE)
yaml.safe_load("jobs:\n" + DEPLOY_JOB)
yaml.safe_load(SPACE_README.split("---")[1])
stages = [ln.split(" AS ")[-1] if " AS " in ln else "runtime" for ln in DOCKERFILE.splitlines() if ln.startswith("FROM")]
print(f"lockfile: {len(PINS)} direct pins -> {len(locked)} locked packages for linux / Python 3.12")
print(f"Dockerfile: stages {stages}, base pinned by digest, runs as uid 10001, model read from /models at startup")
print(f"files: {sorted(p.name for p in APP.iterdir())}; compose, Space header and deploy job parse as YAML: OK")

# %%
# Build and run the image, if Docker is available. Sizes and times vary, so these lines start with "~".
section("Docker: build, size, run")


def docker_ok() -> bool:
    if USE_DOCKER == "0" or shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


def sh(*cmd: str, check: bool = True, timeout: int = 900) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), capture_output=True, text=True, check=check, timeout=timeout)


if docker_ok():
    t = time.perf_counter()
    sh("docker", "build", "-q", "-t", "adult-income-service:dev", str(APP))
    print(f"~ built adult-income-service:dev in {time.perf_counter() - t:.0f} s")
    size = int(sh("docker", "image", "inspect", "adult-income-service:dev", "--format", "{{.Size}}").stdout)
    base = int(sh("docker", "image", "inspect", BASE_IMAGE.split("@")[0], "--format", "{{.Size}}").stdout)
    print(f"~ image size {size / 1e6:.0f} MB (base {base / 1e6:.0f} MB + {(size - base) / 1e6:.0f} MB of venv and code)")
    if os.environ.get("J2_4_NAIVE") == "1":  # optional: the naive image for comparison (pulls python:3.12, ~1 GB)
        sh("docker", "build", "-q", "-f", str(APP / "Dockerfile.naive"), "-t", "adult-income-service:naive", str(APP))
        naive = int(sh("docker", "image", "inspect", "adult-income-service:naive", "--format", "{{.Size}}").stdout)
        print(f"~ naive single-stage image on python:3.12: {naive / 1e6:.0f} MB")
    user = sh("docker", "run", "--rm", "--entrypoint", "id", "adult-income-service:dev", "-u").stdout.strip()
    print(f"~ the container runs as uid {user} (not root)")
    sh("docker", "rm", "-f", "j24", check=False)
    t = time.perf_counter()
    sh("docker", "run", "-d", "--name", "j24", "-p", "127.0.0.1:7861:7860", "-v", f"{STORE}:/models:ro",
       "adult-income-service:dev")
    try:
        for _ in range(120):
            try:
                r = httpx.get("http://127.0.0.1:7861/readyz", timeout=1)
                if r.status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.25)
        print(f"~ container ready in {time.perf_counter() - t:.1f} s: {r.json()}")
        row = {k: (int(v) if isinstance(v, np.integer) else v) for k, v in val[X_COLS].iloc[0].items()}
        served = httpx.post("http://127.0.0.1:7861/predict", json=row, timeout=10).json()
        assert abs(served["probability"] - v1.predict_proba(val[X_COLS].iloc[:1])[0, 1]) < 1e-12
        print(f"~ POST /predict from the container: {served} = the local v1 model: OK")
        set_alias("champion", "2")
        print(f"~ alias champion -> 2, POST /admin/reload: {httpx.post('http://127.0.0.1:7861/admin/reload').json()}")
        set_alias("champion", "1")
        print(f"~ alias champion -> 1 (rollback), reload: {httpx.post('http://127.0.0.1:7861/admin/reload').json()}"
              f" - no rebuild, no redeploy")
    finally:
        sh("docker", "rm", "-f", "j24", check=False)
else:
    print("~ Docker is not available: build and run skipped (start Docker Desktop and rerun to see them)")

# %%
# Rollouts, in-process: two versions of the service and the router, talking over ASGI (no network).
section("shadow mode: v2 sees every request, users only see v1")


def load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


service_mod, router_mod = load_module(APP / "service.py"), load_module(APP / "router.py")


def client_for(ref: str) -> httpx.AsyncClient:
    app = service_mod.create_app(STORE, ref)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://svc")


rows = [{k: (int(v) if isinstance(v, np.integer) else v) for k, v in r.items()}
        for r in traffic[X_COLS].to_dict("records")]


async def send(router: Any, batch: list[dict[str, Any]], offset: int) -> list[dict[str, Any]]:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=router), base_url="http://router") as c:
        out = []
        for i, row in enumerate(batch):
            r = await c.post("/predict", json=row, headers={"x-request-id": f"user-{offset + i}"})
            out.append(r.json())
        return out


for ref, label in (("2", "v2 good"), ("3", "v2 bad")):
    shadow = router_mod.create_router(client_for("champion"), client_for(ref), "shadow", 0.0, RULES)
    answers = asyncio.run(send(shadow, rows[:N_PER_STAGE], 0))
    pairs = np.array([(p1, p2) for p1, _, p2, _ in shadow.state.pairs])  # (n, 2): v1 and v2 probabilities
    agree = float(np.mean((pairs[:, 0] >= 0.5) == (pairs[:, 1] >= 0.5)))
    served = {a["served_by"] for a in answers}
    print(f"{label}: {len(pairs)} mirrored requests, users served by {served}; decisions agree {agree:.1%}; "
          f"mean |p1 - p2| {np.abs(pairs[:, 0] - pairs[:, 1]).mean():.4f}; "
          f"PSI(v2 vs v1) {router_mod.psi(pairs[:, 0], pairs[:, 1]):.3f}; "
          f"predicted positive v1 {np.mean(pairs[:, 0] >= 0.5):.3f}, v2 {np.mean(pairs[:, 1] >= 0.5):.3f}")

# %%
section("canary mode: 10% -> 50% -> 100%, with an automatic rollback rule")
timeline: dict[str, list[float]] = {}
for ref, label in (("2", "v2 good"), ("3", "v2 bad")):
    canary = router_mod.create_router(client_for("champion"), client_for(ref), "canary", STAGES[0], RULES)
    weights = []
    for k, stage_weight in enumerate(STAGES):
        if canary.state.weight == 0.0:  # rolled back: the rest of the traffic all goes to v1
            weights.append(0.0)
            asyncio.run(send(canary, rows[k * N_PER_STAGE:(k + 1) * N_PER_STAGE], k * N_PER_STAGE))
            continue
        canary.state.weight = stage_weight
        weights.append(stage_weight)
        asyncio.run(send(canary, rows[k * N_PER_STAGE:(k + 1) * N_PER_STAGE], k * N_PER_STAGE))
        rep = canary.state.check()
        psi_txt = f"{rep['psi']:.3f}" if rep["psi"] == rep["psi"] else f"n/a (< {RULES['min_n_psi']} requests)"
        print(f"{label}, stage {k + 1} (weight {stage_weight:.0%}): {rep['n']:4d} requests on v2, scored by both; "
              f"error gap {rep['error_gap']:+.3f}; predicted positive v1 {rep['rates'][0]:.3f} v2 {rep['rates'][1]:.3f}"
              f" (shift {rep['rate_shift']:.3f}); PSI {psi_txt}"
              f" -> {'ROLL BACK: ' + ', '.join(rep['reasons']) if rep['reasons'] else 'continue'}")
    timeline[label] = weights
    users_v2 = sum(e["n"] for e in canary.state.events)
    print(f"{label}: {users_v2} of {len(rows)} requests were served by v2; final weight {canary.state.weight:.0%}")
print("rule: roll back when, on the same requests, v2's error rate exceeds v1's by > 2 points, its predicted-positive "
      "rate differs by > 5 points, or (from 500 requests) its prediction PSI against v1 > 0.25")

# %%
# Key plot: share of traffic on v2 through the rollout, good and bad candidate.
fig, ax = plt.subplots(figsize=(7, 3.8), dpi=120)
x = np.arange(len(STAGES) + 1) * N_PER_STAGE
for (label, w), marker, style in zip(timeline.items(), ["o", "s"], ["-", "--"]):
    ax.step(x, [*w, w[-1]], where="post", marker=marker, linestyle=style, label=f"{label}")
ax.set_xlabel("requests served")
ax.set_ylabel("share of traffic on v2")
ax.set_ylim(-0.05, 1.05)
ax.set_xticks(x)
ax.set_title("The good v2 is promoted stage by stage; the bad v2 is rolled back after 10%")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(IMG / "j2_4_canary_rollout.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
section("key plot")
print("saved lessons/J/img/j2_4_canary_rollout.png")

# %%
# Try this (not graded):
# - Give the bad v2 a smaller error (hours_per_week / 1.2 instead of / 5): does the PSI rule still catch it at 10%?
# - Make 3% of v2's predictions fail (return a 500) and check that the error rule fires on its own.
# - With Docker running: `docker compose -f outputs/j2_4/app/compose.yaml up` after writing router_app.py.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
