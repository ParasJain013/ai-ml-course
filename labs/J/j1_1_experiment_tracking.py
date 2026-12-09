# %% [markdown]
# # J1.1 Experiment tracking — lab
# Lesson: lessons/J/j1_1_experiment_tracking.md
# Run: uv run python labs/J/j1_1_experiment_tracking.py   (CPU, defaults: ~2 min; downloads UCI Adult, ~4 MB,
#      into data/adult/ on the first run)
# GPU: no
# Look at the runs afterwards: uv run mlflow ui --backend-store-uri sqlite:///outputs/j1_1/mlflow.db
#      then open http://127.0.0.1:5000

# %%
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
import warnings
from importlib.metadata import version
from pathlib import Path
from types import TracebackType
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
import mlflow  # noqa: E402
from mlflow.entities import Metric  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OrdinalEncoder  # noqa: E402

logging.getLogger("mlflow").setLevel(logging.ERROR)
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
OUT = ROOT / "outputs" / "j1_1"  # scratch figures, our runs/ folder and the MLflow store, gitignored
IMG = ROOT / "lessons" / "J" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: no GPU needed. True uses every Adult row, 5 folds and 60 runs (~15 min on a CPU, or a Kaggle CPU box).
GPU_SCALE = False
N_ROWS = 48_842 if GPU_SCALE else 8_000  # rows of Adult used (a stratified sample)
N_FOLDS = 5 if GPU_SCALE else 3
N_RUNS = 60 if GPU_SCALE else 20
TEST_FRAC = 0.2
FRESH = True  # delete this lab's earlier runs first, so the printed tables match the lesson

# %%
# Data: UCI Adult, the same checksummed copy as B4.1 and B4.6 (VERIFY licence and link, as of 2026-12).
section("data")
ADULT_FILE = DATA / "adult" / "adult-all.csv"
ADULT_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv"
ADULT_SHA256 = "21e0ea2f925a00338929a8c86c27354c72ac1c79819bcca81c7d91c3d64218c2"
ADULT_COLUMNS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation",
                 "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country",
                 "income"]
NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = ["workclass", "marital_status", "occupation", "relationship", "race", "sex", "native_country"]


def load_adult() -> pd.DataFrame:
    """Download (once), verify and parse UCI Adult. -> dataframe (48842, 15)."""
    # from labs/B/b4_6_fairness_model_cards.py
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
y_all = (adult["income"] == ">50K").to_numpy(dtype=np.int64)
if N_ROWS < len(adult):
    keep, _ = train_test_split(np.arange(len(adult)), train_size=N_ROWS, stratify=y_all, random_state=SEED)
    adult, y_all = adult.iloc[np.sort(keep)].reset_index(drop=True), y_all[np.sort(keep)]
X_all = adult[NUMERIC + CATEGORICAL]
X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=TEST_FRAC, stratify=y_all, random_state=SEED)
print(f"UCI Adult: {len(adult):,} rows used, {X_all.shape[1]} features ({len(NUMERIC)} numeric, "
      f"{len(CATEGORICAL)} categorical), positive rate {y_all.mean():.3f}")
print(f"train {X_tr.shape} for the sweep (cross-validated), test {X_te.shape} held out until the end")

# %%
# Worked example by hand: three runs, three folds each; is the best one really better? And how many random runs?
section("worked example by hand")
folds = {"A": [0.912, 0.905, 0.918], "B": [0.915, 0.903, 0.922], "C": [0.890, 0.887, 0.896]}
for name, f in folds.items():
    m, s = np.mean(f), np.std(f, ddof=1)
    print(f"run {name}: folds {f} -> mean {m:.4f}, std {s:.4f}, standard error {s / np.sqrt(len(f)):.4f}")
diff = np.array(folds["B"]) - np.array(folds["A"])
print(f"B - A per fold: {diff.round(3).tolist()} -> mean {diff.mean():.4f}, std {diff.std(ddof=1):.4f}: "
      "B wins 2 folds of 3, by a mean margin smaller than the margins' spread")
for n_runs in (20, 60):
    print(f"P(at least one of {n_runs} random configs lands in the top 5% of the space) = 1 - 0.95^{n_runs} = "
          f"{1 - 0.95 ** n_runs:.4f}")

# %%
# The model: one pipeline (B1.3) from the raw dataframe to a probability; gradient boosting from B3.3.
section("the training function every run calls")


def make_pipeline(cfg: dict[str, Any], seed: int | None = SEED) -> Pipeline:
    """Ordinal-encode the categoricals, then histogram gradient boosting with early stopping."""
    encode = ColumnTransformer([("num", "passthrough", NUMERIC),
                                ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                                 CATEGORICAL)])
    model = HistGradientBoostingClassifier(
        learning_rate=cfg["learning_rate"], max_leaf_nodes=cfg["max_leaf_nodes"],
        min_samples_leaf=cfg["min_samples_leaf"], l2_regularization=cfg["l2_regularization"],
        max_iter=300, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, scoring="loss",
        categorical_features=list(range(len(NUMERIC), len(NUMERIC) + len(CATEGORICAL))), random_state=seed)
    return Pipeline([("encode", encode), ("model", model)])


def train_eval(cfg: dict[str, Any], seed: int | None = SEED) -> dict[str, Any]:
    """Cross-validate one config, then fit it on all training rows. -> scores, per-iteration curve, fitted pipe."""
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    scores = cross_val_score(make_pipeline(cfg, seed), X_tr, y_tr, cv=cv, scoring="roc_auc")  # (N_FOLDS,)
    pipe = make_pipeline(cfg, seed).fit(X_tr, y_tr)
    curve = -pipe.named_steps["model"].validation_score_  # log loss on the early-stopping split, per iteration
    return {"cv_auc_mean": float(scores.mean()), "cv_auc_std": float(scores.std(ddof=1)), "folds": scores,
            "n_iter": int(pipe.named_steps["model"].n_iter_), "curve": curve, "pipe": pipe}


def sample_config(gen: np.random.Generator) -> dict[str, Any]:
    """One random-search draw (B4.3): log-uniform rates and penalties, uniform integers."""
    return {"learning_rate": round(float(10 ** gen.uniform(-2, np.log10(0.3))), 4),
            "max_leaf_nodes": int(gen.integers(4, 65)),
            "min_samples_leaf": int(gen.integers(5, 101)),
            "l2_regularization": round(float(10 ** gen.uniform(-3, 1)), 4)}


search_rng = np.random.default_rng(SEED + 1)
CONFIGS = [sample_config(search_rng) for _ in range(N_RUNS)]
print(f"{N_RUNS} configs drawn; first: {CONFIGS[0]}")
t = time.perf_counter()
demo = train_eval(CONFIGS[0])
print(f"config 0: CV AUC {demo['cv_auc_mean']:.4f} +/- {demo['cv_auc_std']:.4f} over {N_FOLDS} folds, "
      f"{demo['n_iter']} boosting iterations before early stopping")
print(f"~ one train_eval: {time.perf_counter() - t:.1f} s")

# %%
# From scratch: a tracker in about 50 lines. A run is a folder: meta.json, params.json, metrics.jsonl, artifacts/.
section("from scratch: a run tracker")


def git_info(repo: Path) -> dict[str, Any]:
    """Current commit and whether the working tree has uncommitted changes (a dirty tree is not reproducible)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True,
                                    check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", True
    return {"git_commit": commit, "git_dirty": dirty}


class Run:
    """A context manager that records one experiment run under root/<run_id>/."""

    def __init__(self, root: Path, name: str, seed: int):
        self.run_id = uuid.uuid4().hex[:12]
        self.dir = root / self.run_id
        self.meta: dict[str, Any] = {"run_id": self.run_id, "name": name, "seed": seed}

    def __enter__(self) -> Run:
        (self.dir / "artifacts").mkdir(parents=True)
        self.meta |= git_info(ROOT) | {
            "python": platform.python_version(), "status": "RUNNING", "start": time.time(),
            "libs": {lib: version(lib) for lib in ("numpy", "pandas", "scikit-learn")}}
        self._write_meta()
        return self

    def log_params(self, params: dict[str, Any]) -> None:
        (self.dir / "params.json").write_text(json.dumps(params, indent=1), encoding="utf-8")

    def log_metric(self, name: str, value: float, step: int = 0) -> None:
        with (self.dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"name": name, "value": float(value), "step": step}) + "\n")

    def log_artifact(self, path: Path) -> None:
        shutil.copy2(path, self.dir / "artifacts" / path.name)

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> bool:
        self.meta |= {"status": "FAILED" if exc_type else "FINISHED", "end": time.time(),
                      "error": f"{type(exc).__name__}: {str(exc).strip().splitlines()[0]}" if exc else None}
        self._write_meta()
        return True  # record the failure and carry on with the sweep (a failed run is data too)

    def _write_meta(self) -> None:
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1), encoding="utf-8")


def load_runs(root: Path) -> list[dict[str, Any]]:
    """Read every run folder back: meta, params and the last value of each metric."""
    runs = []
    for d in sorted(root.iterdir()):
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        params = json.loads((d / "params.json").read_text(encoding="utf-8")) if (d / "params.json").exists() else {}
        last: dict[str, float] = {}
        if (d / "metrics.jsonl").exists():
            for line in (d / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                last[rec["name"]] = rec["value"]  # lines are in step order, so the last one wins
        runs.append({"meta": meta, "params": params, "metrics": last})
    return runs


def compare(runs: list[dict[str, Any]], metric: str, top: int = 5) -> list[dict[str, Any]]:
    """Print the finished runs sorted by a metric (higher is better) and return them in that order."""
    done = sorted((r for r in runs if r["meta"]["status"] == "FINISHED"), key=lambda r: -r["metrics"][metric])
    print(f"{'rank':>4} {'name':>7} {metric:>12} {'std':>7}  params")
    for i, r in enumerate(done[:top], 1):
        print(f"{i:4d} {r['meta']['name']:>7} {r['metrics'][metric]:12.4f} {r['metrics']['cv_auc_std']:7.4f}  "
              f"{r['params']}")
    return done


def plot_curve(curve: FloatArray, path: Path, title: str) -> None:
    """Save the early-stopping validation loss per boosting iteration."""
    fig, ax = plt.subplots(figsize=(5, 3), dpi=80)
    ax.plot(np.arange(len(curve)), curve)
    ax.set_xlabel("boosting iteration")
    ax.set_ylabel("validation log loss (nats)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


RUNS_DIR = OUT / "runs"
if FRESH:
    shutil.rmtree(RUNS_DIR, ignore_errors=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)
t = time.perf_counter()
ours: dict[str, dict[str, Any]] = {}
for i, cfg in enumerate(CONFIGS):
    with Run(RUNS_DIR, name=f"run-{i:02d}", seed=SEED) as run:
        run.log_params(cfg)
        res = train_eval(cfg)
        for step, value in enumerate(res["curve"]):
            run.log_metric("val_loss", value, step)
        run.log_metric("cv_auc_mean", res["cv_auc_mean"])
        run.log_metric("cv_auc_std", res["cv_auc_std"])
        png = OUT / "val_curve.png"
        plot_curve(res["curve"], png, f"run-{i:02d}")
        run.log_artifact(png)
        ours[f"run-{i:02d}"] = res
with Run(RUNS_DIR, name="run-bad", seed=SEED) as run:  # one broken config, to show a failed run is kept
    run.log_params({**CONFIGS[0], "max_leaf_nodes": 1})
    train_eval({**CONFIGS[0], "max_leaf_nodes": 1})
print(f"~ {N_RUNS + 1} runs in {time.perf_counter() - t:.0f} s")
all_runs = load_runs(RUNS_DIR)
statuses = pd.Series([r["meta"]["status"] for r in all_runs]).value_counts().to_dict()
print(f"{len(all_runs)} run folders: {statuses}")
bad = next(r for r in all_runs if r["meta"]["status"] == "FAILED")
print(f"the failed run kept its params and its error: {bad['meta']['error']}")
one = all_runs[0]["meta"]
print(f"each run records: {sorted(one)}")
print(f"~ commit {one['git_commit'][:10]}, dirty tree: {one['git_dirty']}, python {one['python']}, "
      f"scikit-learn {one['libs']['scikit-learn']}")
ranked_ours = compare(all_runs, "cv_auc_mean")

# %%
# With MLflow: the same 20 configs, logged to a local SQLite store; artifacts on disk next to it.
section("with MLflow: the same sweep")
STORE = OUT / "mlflow.db"
ARTIFACTS = OUT / "mlartifacts"
if FRESH:
    STORE.unlink(missing_ok=True)
    shutil.rmtree(ARTIFACTS, ignore_errors=True)
mlflow.set_tracking_uri(f"sqlite:///{STORE.as_posix()}")
EXPERIMENT = "j1_1_adult_hgb"
exp = mlflow.get_experiment_by_name(EXPERIMENT)
exp_id = exp.experiment_id if exp else mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACTS.as_uri())
mlflow.set_experiment(experiment_id=exp_id)
client = mlflow.MlflowClient()
PIP = [f"scikit-learn=={version('scikit-learn')}", f"pandas=={version('pandas')}"]  # skips slow env inference
# MLflow saves scikit-learn models with skops, which refuses to reload types that could run code or read memory
# out of bounds unless you name them. We wrote these files ourselves, so we trust exactly these three (VERIFY).
TRUSTED = ["functools.partial", "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
           "sklearn.utils.validation.check_array"]
t = time.perf_counter()
for i, cfg in enumerate(CONFIGS):
    with mlflow.start_run(run_name=f"run-{i:02d}") as active:
        mlflow.log_params(cfg)
        mlflow.set_tags(git_info(ROOT) | {"seed": SEED})
        res = train_eval(cfg)
        client.log_batch(active.info.run_id, metrics=[Metric("val_loss", float(v), 0, s)
                                                       for s, v in enumerate(res["curve"])])
        mlflow.log_metrics({"cv_auc_mean": res["cv_auc_mean"], "cv_auc_std": res["cv_auc_std"],
                            "n_iter": res["n_iter"]})
        png = OUT / "val_curve.png"
        plot_curve(res["curve"], png, f"run-{i:02d}")
        mlflow.log_artifact(str(png))
        mlflow.sklearn.log_model(res["pipe"], name="model", pip_requirements=PIP, skops_trusted_types=TRUSTED)
        np.testing.assert_allclose(res["folds"], ours[f"run-{i:02d}"]["folds"], rtol=0, atol=0)
print(f"~ {N_RUNS} MLflow runs in {time.perf_counter() - t:.0f} s")
print(f"every config gave bit-identical fold scores in both sweeps: {N_RUNS}/{N_RUNS}")
df = mlflow.search_runs(experiment_ids=[exp_id], order_by=["metrics.cv_auc_mean DESC"])
print(f"mlflow.search_runs -> {len(df)} rows; top 5:")
print(df[["tags.mlflow.runName", "metrics.cv_auc_mean", "metrics.cv_auc_std", "params.learning_rate",
          "params.max_leaf_nodes"]].head(5).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
mine_top = [r["meta"]["name"] for r in ranked_ours[:5]]
theirs_top = df["tags.mlflow.runName"].head(5).tolist()
assert mine_top == theirs_top, (mine_top, theirs_top)
np.testing.assert_allclose(df["metrics.cv_auc_mean"].head(5).to_numpy(),
                           [r["metrics"]["cv_auc_mean"] for r in ranked_ours[:5]], rtol=1e-12)
print("matches MLflow: OK (same top 5, same scores)")
q = mlflow.search_runs(experiment_ids=[exp_id], filter_string="metrics.n_iter < 50")
print(f"runs that stopped before 50 iterations (filter 'metrics.n_iter < 50'): {len(q)}")

# %%
# Reload the best run's model from the store and score the held-out test set once.
section("reload the best model and score the test set once")
best = df.iloc[0]
best_model_uri = mlflow.search_logged_models(experiment_ids=[exp_id], filter_string=f"source_run_id = '{best.run_id}'",
                                             output_format="list")[0].model_uri
reloaded = mlflow.sklearn.load_model(best_model_uri)
p_te = reloaded.predict_proba(X_te)[:, 1]  # (n_test,)
same = np.array_equal(p_te, ours[best["tags.mlflow.runName"]]["pipe"].predict_proba(X_te)[:, 1])
print(f"best run {best['tags.mlflow.runName']}: CV AUC {best['metrics.cv_auc_mean']:.4f}; "
      f"reloaded model's test AUC {roc_auc_score(y_te, p_te):.4f} on {len(y_te):,} rows")
print(f"reloaded predictions identical to the in-memory pipeline: {same}")
history = client.get_metric_history(best.run_id, "val_loss")
print(f"its val_loss history has {len(history)} steps: first {history[0].value:.4f}, last {history[-1].value:.4f}")

# %%
# Reproducibility: the best config twice with every seed fixed, then twice with the seeds left out.
section("reproducibility test")
best_cfg = {k: type(CONFIGS[0][k])(best[f"params.{k}"]) for k in CONFIGS[0]}
a, b = train_eval(best_cfg), train_eval(best_cfg)
assert a["cv_auc_mean"] == b["cv_auc_mean"], (a["cv_auc_mean"], b["cv_auc_mean"])
print(f"seeded: {a['cv_auc_mean']:.6f} and {b['cv_auc_mean']:.6f} -> identical")
c, d = train_eval(best_cfg, seed=None), train_eval(best_cfg, seed=None)
print(f"~ unseeded: {c['cv_auc_mean']:.6f} and {d['cv_auc_mean']:.6f} (differ by "
      f"{abs(c['cv_auc_mean'] - d['cv_auc_mean']):.4f})")
print("without seeds the folds and the early-stopping split change every run, so two 'identical' runs disagree")

# %%
# Key plot: all 20 runs, sorted, with their fold spread.
mean = df["metrics.cv_auc_mean"].to_numpy()
std = df["metrics.cv_auc_std"].to_numpy()
within = int(np.sum(mean >= mean[0] - std[0]))
fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
ax.errorbar(np.arange(1, len(mean) + 1), mean, yerr=std, fmt="o", capsize=3, label="CV AUC, mean +/- 1 std")
ax.axhspan(mean[0] - std[0], mean[0] + std[0], color="tab:orange", alpha=0.15, label="best run +/- 1 std")
ax.set_xlabel("run rank (1 = best mean CV AUC)")
ax.set_ylabel(f"ROC AUC ({N_FOLDS}-fold CV)")
ax.set_xticks(np.arange(1, len(mean) + 1))
ax.set_title(f"{within} of {len(mean)} runs sit within one std of the best: rank 1 is not a clear winner")
ax.legend(loc="lower left")
fig.tight_layout()
fig.savefig(IMG / "j1_1_runs_ranked.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
section("key plot")
print(f"{within} of {len(mean)} runs have a mean within one std of the best run's mean")
print("saved lessons/J/img/j1_1_runs_ranked.png")

# %%
# Try this (not graded):
# - Set N_RUNS = 60: does the best CV AUC move by more than the best run's std?
# - Log the test AUC of every run, then sort by it instead of CV AUC. Why is that a mistake (B4.2)?
# - Run `uv run mlflow ui --backend-store-uri sqlite:///outputs/j1_1/mlflow.db`, tick five runs and press Compare.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
