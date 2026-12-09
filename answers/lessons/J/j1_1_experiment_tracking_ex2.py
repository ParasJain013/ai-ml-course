# %% [markdown]
# # J1.1 Experiment tracking — answer to exercise 2
# Run: uv run python labs/J/j1_1_experiment_tracking.py           (first: it writes the MLflow store this reads)
#      uv run python answers/lessons/J/j1_1_experiment_tracking_ex2.py   (CPU, ~45 s)

# %%
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import shutil
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
import pandas as pd

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OrdinalEncoder  # noqa: E402

logging.getLogger("mlflow").setLevel(logging.ERROR)
SEED = 0
T0 = time.perf_counter()


def repo_root() -> Path:
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run from inside the ai-ml-course folder.")


ROOT = repo_root()
OUT = ROOT / "outputs" / "j1_1_ex2"
STORE = ROOT / "outputs" / "j1_1" / "mlflow.db"
if not STORE.exists():
    sys.exit("Run labs/J/j1_1_experiment_tracking.py first: it writes outputs/j1_1/mlflow.db")

# %%
# Same data, pipeline and 20 configs as the lab (copied, so the run names and scores line up).
ADULT_FILE = ROOT / "data" / "adult" / "adult-all.csv"
ADULT_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv"
ADULT_SHA256 = "21e0ea2f925a00338929a8c86c27354c72ac1c79819bcca81c7d91c3d64218c2"
COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation", "relationship",
        "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"]
NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = ["workclass", "marital_status", "occupation", "relationship", "race", "sex", "native_country"]
if not ADULT_FILE.exists():
    ADULT_FILE.parent.mkdir(parents=True, exist_ok=True)
    ADULT_FILE.write_bytes(urllib.request.urlopen(ADULT_URL, timeout=60).read())
raw = ADULT_FILE.read_bytes()
assert hashlib.sha256(raw).hexdigest() == ADULT_SHA256
adult = pd.read_csv(io.BytesIO(raw), header=None, names=COLS, skipinitialspace=True)
y_all = (adult["income"] == ">50K").to_numpy(dtype=np.int64)
keep, _ = train_test_split(np.arange(len(adult)), train_size=8_000, stratify=y_all, random_state=SEED)
adult, y_all = adult.iloc[np.sort(keep)].reset_index(drop=True), y_all[np.sort(keep)]
X_tr, _, y_tr, _ = train_test_split(adult[NUMERIC + CATEGORICAL], y_all, test_size=0.2, stratify=y_all,
                                    random_state=SEED)


def make_pipeline(cfg: dict[str, Any]) -> Pipeline:
    encode = ColumnTransformer([("num", "passthrough", NUMERIC),
                                ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                                 CATEGORICAL)])
    model = HistGradientBoostingClassifier(
        learning_rate=cfg["learning_rate"], max_leaf_nodes=cfg["max_leaf_nodes"],
        min_samples_leaf=cfg["min_samples_leaf"], l2_regularization=cfg["l2_regularization"], max_iter=300,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, scoring="loss",
        categorical_features=list(range(5, 12)), random_state=SEED)
    return Pipeline([("encode", encode), ("model", model)])


def sample_config(gen: np.random.Generator) -> dict[str, Any]:
    return {"learning_rate": round(float(10 ** gen.uniform(-2, np.log10(0.3))), 4),
            "max_leaf_nodes": int(gen.integers(4, 65)), "min_samples_leaf": int(gen.integers(5, 101)),
            "l2_regularization": round(float(10 ** gen.uniform(-3, 1)), 4)}


gen = np.random.default_rng(SEED + 1)
CONFIGS = [sample_config(gen) for _ in range(20)]


# %%
# (a) The tracker with log_metrics and set_tag.
class Run:
    """One run under root/<run_id>/: meta.json (with tags), params.json, metrics.jsonl."""

    def __init__(self, root: Path, name: str):
        self.dir = root / uuid.uuid4().hex[:12]
        self.meta: dict[str, Any] = {"name": name, "tags": {}}

    def __enter__(self) -> Run:
        self.dir.mkdir(parents=True)
        self.meta["status"] = "RUNNING"
        self._write()
        return self

    def log_params(self, params: dict[str, Any]) -> None:
        (self.dir / "params.json").write_text(json.dumps(params), encoding="utf-8")

    def log_metrics(self, metrics: dict[str, float], step: int = 0) -> None:
        with (self.dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            for name, value in metrics.items():
                f.write(json.dumps({"name": name, "value": float(value), "step": step}) + "\n")

    def set_tag(self, key: str, value: str) -> None:
        self.meta["tags"][key] = str(value)  # tags are strings, as in MLflow
        self._write()

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> bool:
        self.meta["status"] = "FAILED" if exc_type else "FINISHED"
        self._write()
        return True

    def _write(self) -> None:
        (self.dir / "meta.json").write_text(json.dumps(self.meta), encoding="utf-8")


def load_runs(root: Path) -> list[dict[str, Any]]:
    runs = []
    for d in sorted(root.iterdir()):
        last: dict[str, float] = {}
        for line in (d / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            last[rec["name"]] = rec["value"]
        runs.append({"meta": json.loads((d / "meta.json").read_text(encoding="utf-8")),
                     "params": json.loads((d / "params.json").read_text(encoding="utf-8")), "metrics": last})
    return runs


shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
for i, cfg in enumerate(CONFIGS):
    with Run(OUT, f"run-{i:02d}") as run:
        run.log_params(cfg)
        run.set_tag("data_rows", len(X_tr))
        scores = cross_val_score(make_pipeline(cfg), X_tr, y_tr, cv=cv, scoring="roc_auc")
        n_iter = make_pipeline(cfg).fit(X_tr, y_tr).named_steps["model"].n_iter_
        run.log_metrics({"cv_auc_mean": scores.mean(), "cv_auc_std": scores.std(ddof=1), "n_iter": n_iter})
runs = load_runs(OUT)
r00 = next(r for r in runs if r["meta"]["name"] == "run-00")
print(f"(a) {len(runs)} runs; run-00 tags {r00['meta']['tags']}, metrics "
      f"{ {k: round(v, 4) for k, v in r00['metrics'].items()} }")


# %%
# (b) The one-standard-error rule on a leaderboard: the simplest run within one std of the best.
def best_by_rule(runs: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    """Among finished runs whose mean is >= best mean - best std, return the one with the fewest leaves."""
    done = [r for r in runs if r["meta"]["status"] == "FINISHED"]
    best = max(done, key=lambda r: r["metrics"][metric])
    floor = best["metrics"][metric] - best["metrics"]["cv_auc_std"]
    eligible = [r for r in done if r["metrics"][metric] >= floor]
    return min(eligible, key=lambda r: (r["params"]["max_leaf_nodes"], -r["metrics"][metric]))


pick = best_by_rule(runs, "cv_auc_mean")
best = max(runs, key=lambda r: r["metrics"]["cv_auc_mean"])
print(f"(b) best run {best['meta']['name']} ({best['metrics']['cv_auc_mean']:.4f} +/- "
      f"{best['metrics']['cv_auc_std']:.4f}, {best['params']['max_leaf_nodes']} leaves)")
print(f"    one-std rule picks {pick['meta']['name']}: {pick['metrics']['cv_auc_mean']:.4f}, params {pick['params']}")

# %%
# (c) The same rule from MLflow's search_runs dataframe (the lab's store).
mlflow.set_tracking_uri(f"sqlite:///{STORE.as_posix()}")
df = mlflow.search_runs(experiment_names=["j1_1_adult_hgb"], filter_string="attributes.status = 'FINISHED'")
df["leaves"] = df["params.max_leaf_nodes"].astype(int)  # params come back as strings
top = df.loc[df["metrics.cv_auc_mean"].idxmax()]
eligible = df[df["metrics.cv_auc_mean"] >= top["metrics.cv_auc_mean"] - top["metrics.cv_auc_std"]]
ml_pick = eligible.sort_values(["leaves", "metrics.cv_auc_mean"], ascending=[True, False]).iloc[0]
print(f"(c) MLflow picks {ml_pick['tags.mlflow.runName']} ({ml_pick['metrics.cv_auc_mean']:.4f}, "
      f"{ml_pick['leaves']} leaves) from {len(eligible)} eligible runs")
assert ml_pick["tags.mlflow.runName"] == pick["meta"]["name"]
print("both pick the same run: OK")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
