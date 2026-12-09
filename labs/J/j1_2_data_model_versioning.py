# %% [markdown]
# # J1.2 Data and model versioning — lab
# Lesson: lessons/J/j1_2_data_model_versioning.md
# Run: uv run python labs/J/j1_2_data_model_versioning.py   (CPU, defaults: ~1.5 min; downloads UCI Adult, ~5 MB,
#      into data/adult/ on the first run if J1.1 has not)
# GPU: no
# Everything this lab writes goes to data/j1_2/ (snapshots) and outputs/j1_2/ (a throwaway git + DVC repo, a DVC
# remote and the MLflow store), all gitignored. It never runs git or DVC commands in the course repository itself.

# %%
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import warnings
from collections.abc import Iterator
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
import mlflow  # noqa: E402
import skops.io  # noqa: E402
from dvc.cli import main as dvc_main  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler  # noqa: E402

logging.getLogger("mlflow").setLevel(logging.ERROR)
logging.getLogger("dvc").setLevel(logging.ERROR)
sys.stdout.reconfigure(encoding="utf-8")

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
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
OUT = ROOT / "outputs" / "j1_2"  # scratch figures, the DVC demo repo and the MLflow store, gitignored
IMG = ROOT / "lessons" / "J" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: no GPU needed. True uses every Adult row (~3 min on the laptop).
GPU_SCALE = False
N_ROWS = 48_842 if GPU_SCALE else 8_000
VAL_FRAC, TEST_FRAC = 0.2, 0.2
N_RESPLITS = 5  # random re-splits for the leakage demonstration
SNAP_STORE = DATA / "j1_2" / "store"  # content-addressed snapshot store (objects/ and snapshots/)
WORK = DATA / "j1_2" / "work"  # where the split files are written before they are snapshotted
FRESH = True  # start from an empty store, demo repo and registry, so the printed output matches the lesson


def rm_tree(path: Path) -> None:
    """Delete a folder, including the read-only files git and DVC create (Windows refuses to delete those)."""
    def make_writable(func: Any, p: str, _exc: BaseException) -> None:
        os.chmod(p, 0o700)
        func(p)

    if path.exists():
        shutil.rmtree(path, onexc=make_writable)


if FRESH:
    for p in (DATA / "j1_2", OUT / "dvc_demo", OUT / "dvc_remote", OUT / "mlartifacts"):
        rm_tree(p)
    (OUT / "mlflow.db").unlink(missing_ok=True)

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
LABEL_DEFINITION = "income: 1 if the census record's income field is '>50K' (US dollars, 1994 extract), else 0"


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
adult["income"] = (adult["income"] == ">50K").astype(np.int64)  # the label, as LABEL_DEFINITION says
if N_ROWS < len(adult):
    keep, _ = train_test_split(np.arange(len(adult)), train_size=N_ROWS, stratify=adult["income"],
                               random_state=SEED)
    adult = adult.iloc[np.sort(keep)].reset_index(drop=True)
adult = adult[NUMERIC + CATEGORICAL + ["income"]]
print(f"UCI Adult: {adult.shape[0]:,} rows x {adult.shape[1]} columns (12 features + the label), "
      f"positive rate {adult['income'].mean():.3f}")

# %%
# Worked example by hand: what a re-split does to a test set, and the score it reports.
section("worked example by hand")
old_train, old_test, new_test = set(range(1, 7)), {9, 10}, {3, 9}
print(f"10 rows; old train {sorted(old_train)}, val [7, 8], test {sorted(old_test)}; "
      f"a new split puts {sorted(new_test)} in test")
print(f"rows of the new test set the old model trained on: {sorted(new_test & old_train)} "
      f"-> {len(new_test & old_train)}/{len(new_test)}")
n, train_frac = 10_000, 0.6
print(f"n = {n:,}, a 60/20/20 split, then a fresh one: expected test rows the model trained on = "
      f"{train_frac} x {int(n * 0.2):,} = {train_frac * n * 0.2:,.0f}")
acc_seen, acc_unseen = 0.95, 0.85
print(f"accuracy on seen rows {acc_seen}, on unseen rows {acc_unseen}: the re-split test reports "
      f"0.6 x {acc_seen} + 0.4 x {acc_unseen} = {0.6 * acc_seen + 0.4 * acc_unseen:.2f}, not {acc_unseen}")

# %%
# From scratch: freeze the splits, snapshot them by content hash, and show what changes the id.
section("from scratch: snapshot by content hash")


def train_val_test_split(n: int, val_frac: float, test_frac: float, gen: np.random.Generator,
                         stratify: IntArray) -> tuple[IntArray, IntArray, IntArray]:
    """Shuffle row indices and cut them three ways, per class. n rows -> (train, val, test) index arrays."""
    # from labs/B/b4_6_fairness_model_cards.py
    parts: list[list[IntArray]] = [[], [], []]
    for c in np.unique(stratify):
        rows = gen.permutation(np.flatnonzero(stratify == c))
        n_test, n_val = round(test_frac * len(rows)), round(val_frac * len(rows))
        parts[2].append(rows[:n_test])
        parts[1].append(rows[n_test:n_test + n_val])
        parts[0].append(rows[n_test + n_val:])
    train, val, test = (gen.permutation(np.concatenate(p)) for p in parts)
    return train, val, test


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a CSV with fixed bytes: '\\n' line endings, no index, UTF-8 (so the same table hashes the same)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(df.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes, read in 1 MB chunks so big files never sit in memory at once."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(folder: Path, label_definition: str, store: Path = SNAP_STORE) -> str:
    """Hash every CSV in folder, store the bytes by hash, write a manifest. -> 12-character content id."""
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(folder.glob("*.csv")):
        sha = file_sha256(path)
        df = pd.read_csv(path)
        files[path.name] = {"sha256": sha, "rows": len(df), "bytes": path.stat().st_size,
                            "schema": {c: str(t) for c, t in df.dtypes.items()},
                            "positive_rate": round(float(df["income"].mean()), 4) if "income" in df else None}
        obj = store / "objects" / sha
        if not obj.exists():  # identical bytes are stored once, whatever the file is called
            obj.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, obj)
    content_id = hashlib.sha256("\n".join(sorted(f["sha256"] for f in files.values())).encode()).hexdigest()[:12]
    manifest = {"id": content_id, "files": files, "label_definition": label_definition}
    path = store / "snapshots" / f"{content_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():  # write once: an id always means the manifest it was first written with
        path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return content_id


def restore(content_id: str, dest: Path, store: Path = SNAP_STORE) -> dict[str, Any]:
    """Copy a snapshot's files back under their recorded names and verify every hash. -> the manifest."""
    manifest = json.loads((store / "snapshots" / f"{content_id}.json").read_text(encoding="utf-8"))
    dest.mkdir(parents=True, exist_ok=True)
    for name, meta in manifest["files"].items():
        shutil.copyfile(store / "objects" / meta["sha256"], dest / name)
        if file_sha256(dest / name) != meta["sha256"]:
            raise ValueError(f"{name}: restored bytes do not match the snapshot")
    return manifest


i_tr, i_va, i_te = train_val_test_split(len(adult), VAL_FRAC, TEST_FRAC, np.random.default_rng(SEED),
                                        adult["income"].to_numpy())
v1 = WORK / "v1"
for name, idx in (("train.csv", i_tr), ("val.csv", i_va), ("test.csv", i_te)):
    write_csv(adult.iloc[idx], v1 / name)
data_id = snapshot(v1, LABEL_DEFINITION)
man = json.loads((SNAP_STORE / "snapshots" / f"{data_id}.json").read_text(encoding="utf-8"))
print(f"frozen splits snapshotted: id {data_id}")
for name, meta in man["files"].items():
    print(f"  {name:9s} {meta['rows']:5d} rows  {meta['bytes']:8,d} bytes  positive rate {meta['positive_rate']:.4f}"
          f"  sha256 {meta['sha256'][:12]}")

renamed = WORK / "renamed"
shutil.copytree(v1, renamed)
(renamed / "test.csv").rename(renamed / "holdout.csv")
print(f"rename test.csv -> holdout.csv:        id {snapshot(renamed, LABEL_DEFINITION)} (same bytes, same id)")
edited = WORK / "edited"
shutil.copytree(v1, edited)
tr = pd.read_csv(edited / "train.csv")
tr.loc[0, "age"] += 1
write_csv(tr, edited / "train.csv")
print(f"change one cell (row 0 age +1):        id {snapshot(edited, LABEL_DEFINITION)} (different)")
crlf = WORK / "crlf"
shutil.copytree(v1, crlf)
(crlf / "train.csv").write_bytes(pd.read_csv(v1 / "train.csv").to_csv(index=False, lineterminator="\r\n").encode())
print(f"same table saved with Windows newlines: id {snapshot(crlf, LABEL_DEFINITION)} (different: bytes, not meaning)")
n_objects = len(list((SNAP_STORE / "objects").iterdir()))
print(f"store: 4 snapshot calls -> {len(list((SNAP_STORE / 'snapshots').iterdir()))} distinct ids; "
      f"12 file names -> {n_objects} stored files (identical bytes are stored once)")

# %%
# Why freeze: score one model on the frozen test set, then on test sets from fresh random re-splits.
section("from scratch: frozen split versus re-splitting")
X_cols = NUMERIC + CATEGORICAL
forest = Pipeline([("encode", ColumnTransformer([("num", "passthrough", NUMERIC),
                                                 ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                                        unknown_value=-1), CATEGORICAL)])),
                   ("model", RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1))])
train_df = pd.read_csv(v1 / "train.csv")
forest.fit(train_df[X_cols], train_df["income"])
acc = lambda idx: accuracy_score(adult["income"].iloc[idx], forest.predict(adult[X_cols].iloc[idx]))  # noqa: E731
acc_tr, acc_te = acc(i_tr), acc(i_te)
print(f"random forest trained on the frozen train split: train accuracy {acc_tr:.4f}, frozen test {acc_te:.4f}")
resplit_accs = []
for s in range(1, N_RESPLITS + 1):
    _, _, j_te = train_val_test_split(len(adult), VAL_FRAC, TEST_FRAC, np.random.default_rng(SEED + s),
                                      adult["income"].to_numpy())
    seen = np.isin(j_te, i_tr).mean()
    resplit_accs.append(acc(j_te))
    predicted = seen * acc_tr + (1 - seen) * acc(j_te[~np.isin(j_te, i_tr)])
    print(f"re-split seed {SEED + s}: {seen:.1%} of the new test rows were training rows; "
          f"test accuracy {resplit_accs[-1]:.4f} (mixture formula {predicted:.4f})")
print(f"mean re-split 'test' accuracy {np.mean(resplit_accs):.4f} vs frozen {acc_te:.4f}: "
      f"+{np.mean(resplit_accs) - acc_te:.4f} of pure leakage")

# %%
# With DVC: the same idea, as a tool. A throwaway git repo under outputs/, a local remote outside it.
section("with DVC: version the training file next to the code")
DEMO, REMOTE = OUT / "dvc_demo", OUT / "dvc_remote"


@contextlib.contextmanager
def inside(path: Path) -> Iterator[None]:
    """Run the block with path as the working directory (DVC works on the repo it is called in)."""
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def git(*args: str) -> str:
    """Run git in the demo repo with a throwaway identity. -> stdout."""
    cmd = ["git", "-c", "user.name=lab", "-c", "user.email=lab@example.invalid", "-c", "core.autocrlf=false", *args]
    return subprocess.run(cmd, cwd=DEMO, capture_output=True, text=True, check=True).stdout.strip()


def dvc(*args: str) -> None:
    """Run one DVC command in-process (the same as typing `dvc ...` in the demo repo), quietly; fail on error."""
    with inside(DEMO), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
        code = dvc_main(list(args))
    if code != 0:
        raise RuntimeError(f"dvc {' '.join(args)} failed: {err.getvalue()[-500:]}")


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def dvc_pointer_md5(pointer: Path) -> str:
    """Read the md5 line from a .dvc pointer file."""
    return next(line.split(":")[1].strip() for line in pointer.read_text().splitlines() if "md5:" in line)


(DEMO / "data").mkdir(parents=True)
git("init", "-q")
dvc("init", "-q")
git("add", "-A")
git("commit", "-q", "-m", "init dvc")
shutil.copyfile(v1 / "train.csv", DEMO / "data" / "train.csv")
dvc("add", "data/train.csv")
pointer = DEMO / "data" / "train.csv.dvc"
print("data/train.csv.dvc, the pointer git stores instead of the data:")
print("  " + pointer.read_text().strip().replace("\n", "\n  "))
assert dvc_pointer_md5(pointer) == md5(DEMO / "data" / "train.csv")
print("its md5 equals hashlib.md5 of the file: matches DVC: OK")
dvc("remote", "add", "-d", "local", str(REMOTE))
dvc("push", "-q")
git("add", "data/train.csv.dvc", "data/.gitignore", ".dvc/config")
git("commit", "-q", "-m", "data v1: frozen training split")
print(f"files git tracks: {git('ls-files').split()}")
print(f"data/.gitignore keeps the CSV out of git: {(DEMO / 'data' / '.gitignore').read_text().strip()!r}")
md5_v1 = md5(DEMO / "data" / "train.csv")

shutil.copyfile(edited / "train.csv", DEMO / "data" / "train.csv")  # one cell changed
dvc("add", "data/train.csv")
dvc("push", "-q")
git("commit", "-q", "-am", "data v2: one age corrected")
md5_v2 = md5(DEMO / "data" / "train.csv")
print(f"v1 md5 {md5_v1[:12]}, v2 md5 {md5_v2[:12]}: one commit per data version")

git("checkout", "-q", "HEAD~1", "--", "data/train.csv.dvc")  # the v1 pointer
dvc("checkout", "-q", "data/train.csv.dvc")
print(f"git checkout HEAD~1 -- data/train.csv.dvc; dvc checkout -> md5 {md5(DEMO / 'data' / 'train.csv')[:12]} "
      f"(v1 again: {md5(DEMO / 'data' / 'train.csv') == md5_v1})")
git("checkout", "-q", "HEAD", "--", "data/train.csv.dvc")
rm_tree(DEMO / ".dvc" / "cache")
(DEMO / "data" / "train.csv").unlink()
dvc("pull", "-q")
print(f"deleted the file and the local cache, then dvc pull from the remote -> md5 "
      f"{md5(DEMO / 'data' / 'train.csv')[:12]} (v2: {md5(DEMO / 'data' / 'train.csv') == md5_v2})")
print(f"~ git log: {git('log', '--oneline').splitlines()}")

# %%
# The model registry: four models trained on the frozen snapshot, registered, an alias moved and rolled back.
section("the model registry: versions, a champion alias, rollback")
STORE = OUT / "mlflow.db"
mlflow.set_tracking_uri(f"sqlite:///{STORE.as_posix()}")
exp_id = mlflow.create_experiment("j1_2_adult", artifact_location=(OUT / "mlartifacts").as_uri())
mlflow.set_experiment(experiment_id=exp_id)
client = mlflow.MlflowClient()
NAME = "adult-income"
PIP = [f"scikit-learn=={version('scikit-learn')}", f"pandas=={version('pandas')}"]


def git_commit() -> str:
    """Commit of the course repo (the code that trained the model)."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def ordinal() -> ColumnTransformer:
    return ColumnTransformer([("num", "passthrough", NUMERIC),
                              ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                               CATEGORICAL)])


CAT_IDX = list(range(len(NUMERIC), len(X_cols)))
CANDIDATES = {
    "logistic": Pipeline([("encode", ColumnTransformer([("num", StandardScaler(), NUMERIC),
                                                        ("cat", OneHotEncoder(handle_unknown="ignore"),
                                                         CATEGORICAL)])),
                          ("model", LogisticRegression(C=1.0, max_iter=2000))]),
    "forest": Pipeline([("encode", ordinal()), ("model", RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, random_state=SEED, n_jobs=-1))]),
    "hgb-default": Pipeline([("encode", ordinal()), ("model", HistGradientBoostingClassifier(
        categorical_features=CAT_IDX, random_state=SEED))]),
    "hgb-tuned": Pipeline([("encode", ordinal()), ("model", HistGradientBoostingClassifier(  # J1.1's best run
        learning_rate=0.0578, max_leaf_nodes=21, min_samples_leaf=16, l2_regularization=0.3119, max_iter=300,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, categorical_features=CAT_IDX,
        random_state=SEED))]),
}
work = WORK / "train_from_snapshot"
restore(data_id, work)  # every model reads the snapshot, not an in-memory frame
tr_df, va_df = pd.read_csv(work / "train.csv"), pd.read_csv(work / "val.csv")
for kind, pipe in CANDIDATES.items():
    with mlflow.start_run(run_name=kind) as run:
        pipe.fit(tr_df[X_cols], tr_df["income"])
        auc = roc_auc_score(va_df["income"], pipe.predict_proba(va_df[X_cols])[:, 1])
        mlflow.log_params({"model": kind, "data_id": data_id})
        mlflow.set_tags({"git_commit": git_commit(), "data_id": data_id, "seed": SEED})
        mlflow.log_metric("val_auc", auc)
        # skops refuses types it was not told to trust. We built these pipelines in this process, so we trust
        # exactly the types it reports for them; never do this for a file someone else sent you.
        trusted = skops.io.get_untrusted_types(data=skops.io.dumps(pipe))
        info = mlflow.sklearn.log_model(pipe, name="model", pip_requirements=PIP, skops_trusted_types=trusted)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            mv = mlflow.register_model(info.model_uri, NAME)  # quiet: it prints "Created version ..."
        client.set_model_version_tag(NAME, mv.version, "data_id", data_id)
        print(f"version {mv.version}: {kind:11s} val AUC {auc:.4f}")


def champion() -> str:
    mv = client.get_model_version_by_alias(NAME, "champion")
    return f"v{mv.version} ({client.get_run(mv.run_id).data.tags['mlflow.runName']})"


probe = va_df[X_cols].head(3)
client.set_registered_model_alias(NAME, "champion", "3")
print(f"champion -> {champion()}; models:/{NAME}@champion predicts "
      f"{mlflow.sklearn.load_model(f'models:/{NAME}@champion').predict_proba(probe)[:, 1].round(3)}")
client.set_registered_model_alias(NAME, "champion", "4")
print(f"promote:  champion -> {champion()}; same URI now predicts "
      f"{mlflow.sklearn.load_model(f'models:/{NAME}@champion').predict_proba(probe)[:, 1].round(3)}")
client.set_registered_model_alias(NAME, "champion", "3")
print(f"rollback: champion -> {champion()}; predicts "
      f"{mlflow.sklearn.load_model(f'models:/{NAME}@champion').predict_proba(probe)[:, 1].round(3)}")
print("the serving code loads 'models:/adult-income@champion' and never changes; only the alias moves")

# %%
# Lineage: from a registered version back to the run, the commit, the data snapshot and the split sizes.
section("lineage: model -> run -> commit -> data -> splits")


def lineage(name: str, model_version: str) -> dict[str, Any]:
    """Print and return the chain that produced a registered model version."""
    mv = client.get_model_version(name, model_version)
    run = client.get_run(mv.run_id)
    did = run.data.tags["data_id"]
    manifest = json.loads((SNAP_STORE / "snapshots" / f"{did}.json").read_text(encoding="utf-8"))
    sizes = {k: v["rows"] for k, v in manifest["files"].items()}
    print(f"model   {name} v{mv.version} (aliases {mv.aliases})")
    print(f"run     {run.info.run_name}, val_auc {run.data.metrics['val_auc']:.4f}")
    print(f"~ commit  {run.data.tags['git_commit'][:10]}")
    print(f"data    snapshot {did}: {sizes}")
    print(f"label   {manifest['label_definition']}")
    return {"run": run, "data_id": did, "manifest": manifest}


lin = lineage(NAME, "3")
rebuilt = WORK / "rebuild"
restore(lin["data_id"], rebuilt)
tr2, va2 = pd.read_csv(rebuilt / "train.csv"), pd.read_csv(rebuilt / "val.csv")
again = CANDIDATES[lin["run"].info.run_name].fit(tr2[X_cols], tr2["income"])
auc2 = roc_auc_score(va2["income"], again.predict_proba(va2[X_cols])[:, 1])
assert auc2 == lin["run"].data.metrics["val_auc"], (auc2, lin["run"].data.metrics["val_auc"])
print(f"restored snapshot {lin['data_id']}, retrained from the run's params: val AUC {auc2:.4f} -> identical")

# %%
# Key plot: the frozen test score against the scores a fresh random split would report.
fig, ax = plt.subplots(figsize=(6.5, 4), dpi=120)
labels = ["train\n(seen)", "frozen\ntest"] + [f"re-split\nseed {SEED + s}" for s in range(1, N_RESPLITS + 1)]
values = [acc_tr, acc_te] + resplit_accs
colors = ["tab:gray", "tab:blue"] + ["tab:red"] * N_RESPLITS
bars = ax.bar(labels, values, color=colors)
for b, v in zip(bars, values):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
ax.set_ylim(0, 1.08)
ax.set_ylabel("accuracy (share of rows correct)")
ax.set_title(f"Re-splitting reports {np.mean(resplit_accs):.3f}; the honest test score is {acc_te:.3f}")
fig.tight_layout()
fig.savefig(IMG / "j1_2_frozen_vs_resplit.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
section("key plot")
print("saved lessons/J/img/j1_2_frozen_vs_resplit.png")

# %%
# Try this (not graded):
# - Change LABEL_DEFINITION only (say, '>50K' becomes '>=50K') and snapshot v1 again. Does the id change? Should it?
# - Register a fifth model trained on the 'edited' snapshot and run lineage() on it: what tells you it differs?
# - In the DVC demo repo, run `uv run dvc status` and `uv run dvc diff HEAD~1` from outputs/j1_2/dvc_demo.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
