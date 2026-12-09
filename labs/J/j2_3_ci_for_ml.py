# %% [markdown]
# # J2.3 CI for ML — lab
# Lesson: lessons/J/j2_3_ci_for_ml.md
# Run: uv run python labs/J/j2_3_ci_for_ml.py   (CPU, defaults: ~1 min; downloads UCI Adult, ~5 MB, into data/adult/
#      if an earlier lab has not)
# GPU: no
# The lab writes a small project (data, model artifacts, pytest tests and a GitHub Actions workflow) into
# outputs/j2_3/repo/, gitignored, and runs pytest on it the way CI would, once per scenario.

# %%
from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import sys
import textwrap
import time
import urllib.request
import warnings
import xml.etree.ElementTree as ET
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
OUT = ROOT / "outputs" / "j2_3"  # the throwaway project and scratch files, gitignored
IMG = ROOT / "lessons" / "J" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: no GPU needed. True uses every Adult row and more bootstrap resamples (~3 min).
GPU_SCALE = False
N_ROWS = 48_842 if GPU_SCALE else 10_000
N_BOOT = 2_000 if GPU_SCALE else 500  # bootstrap resamples in the regression gate
MARGIN = 0.005  # the candidate may be at most this much worse in AUC than the champion
REPO = OUT / "repo"

# %%
section("data")
ADULT_FILE = DATA / "adult" / "adult-all.csv"
ADULT_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv"
ADULT_SHA256 = "21e0ea2f925a00338929a8c86c27354c72ac1c79819bcca81c7d91c3d64218c2"
ADULT_COLUMNS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation",
                 "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country",
                 "income"]
NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = ["workclass", "marital_status", "occupation", "relationship", "native_country"]
PROTECTED = ["race", "sex"]  # kept in the data for audits (B4.6), never used as model inputs here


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
adult.insert(0, "id", np.arange(len(adult)))  # a stable row id, so overlap between splits can be tested
keep, _ = train_test_split(np.arange(len(adult)), train_size=min(N_ROWS, len(adult) - 2),
                           stratify=adult["income"], random_state=SEED)
adult = adult.iloc[np.sort(keep)].reset_index(drop=True)[["id"] + NUMERIC + CATEGORICAL + PROTECTED + ["income"]]
train_df, eval_df = train_test_split(adult, test_size=0.3, stratify=adult["income"], random_state=SEED)
print(f"UCI Adult sample: {len(adult):,} rows; train {len(train_df):,}, frozen eval set {len(eval_df):,}")
print(f"model inputs: {len(NUMERIC + CATEGORICAL)} features; {PROTECTED} kept for audits only")

# %%
# Worked example by hand: a paired regression gate on 10 eval items, and an eval budget.
section("worked example by hand")
champ = np.array([1, 1, 1, 0, 1, 1, 0, 1, 1, 1])  # 1 = the champion got item i right
cand = np.array([1, 1, 1, 1, 1, 0, 0, 1, 1, 1])
diff = cand - champ
print(f"champion correct {champ.tolist()} -> accuracy {champ.mean():.1f}")
print(f"candidate correct {cand.tolist()} -> accuracy {cand.mean():.1f}")
print(f"per-item difference {diff.tolist()}: mean {diff.mean():+.1f}; the items that disagree are 4 (+1) and 6 (-1)")
se = diff.std(ddof=1) / np.sqrt(len(diff))
print(f"standard error of the mean difference: sd {diff.std(ddof=1):.3f} / sqrt(10) = {se:.3f}; "
      f"95% interval about {diff.mean():+.1f} +/- 1.96 x {se:.3f} = [{diff.mean() - 1.96 * se:+.2f}, "
      f"{diff.mean() + 1.96 * se:+.2f}]")
print(f"gate with margin 0.005: lower end {diff.mean() - 1.96 * se:+.2f} < -0.005 -> FAIL; "
      f"10 items cannot show two models are within half a point")
print("PR subset 30 cases x 2 runs x $0.004 = $0.24 per push; nightly 300 cases x 3 runs x $0.004 = $3.60; "
      "a re-run with an unchanged prompt costs $0 (every call is a cache hit)")

# %%
# The project CI runs: frozen data with a snapshot id, a champion and a candidate model.
section("the project: data snapshot, champion, candidate")


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a CSV with fixed bytes: '\\n' line endings, no index, UTF-8 (so the same table hashes the same)."""
    # from labs/J/j1_2_data_model_versioning.py
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(df.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def snapshot_id(folder: Path) -> str:
    """Content id of a folder of CSVs: hash of the sorted file hashes (J1.2). -> 12 hex characters."""
    hashes = sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("*.csv"))
    return hashlib.sha256("\n".join(hashes).encode()).hexdigest()[:12]


def make_model(features: list[str], monotonic: bool = True, max_iter: int = 60) -> Pipeline:
    """Gradient boosting on the given features; capital_gain and education_num constrained to raise the score."""
    num = [f for f in features if f in NUMERIC]
    cat = [f for f in features if f not in NUMERIC]
    mono = [1 if (monotonic and f in ("capital_gain", "education_num")) else 0 for f in num] + [0] * len(cat)
    return Pipeline([
        ("encode", ColumnTransformer([("num", "passthrough", num),
                                      ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                                       cat)])),
        ("model", HistGradientBoostingClassifier(categorical_features=list(range(len(num), len(num) + len(cat))),
                                                 monotonic_cst=mono, max_iter=max_iter, random_state=SEED)),
    ])


def save(pipe: Pipeline, path: Path, features: list[str]) -> None:
    """Save a pipeline with skops plus the list of features it reads, which the tests need."""
    path.parent.mkdir(parents=True, exist_ok=True)
    skops.io.dump(pipe, path)
    path.with_suffix(".json").write_text(json.dumps({"features": features}), encoding="utf-8")


FEATURES = NUMERIC + CATEGORICAL
shutil.rmtree(REPO, ignore_errors=True)
write_csv(train_df, REPO / "data" / "train.csv")
write_csv(eval_df, REPO / "data" / "eval.csv")
DATA_ID = snapshot_id(REPO / "data")
(REPO / "data" / "MANIFEST.json").write_text(json.dumps({"id": DATA_ID, "files": ["eval.csv", "train.csv"]}),
                                             encoding="utf-8")
champion = make_model(FEATURES, max_iter=30).fit(train_df[FEATURES], train_df["income"])
save(champion, REPO / "artifacts" / "champion.skops", FEATURES)
good_candidate = make_model(FEATURES).fit(train_df[FEATURES], train_df["income"])
auc = {name: roc_auc_score(eval_df["income"], m.predict_proba(eval_df[FEATURES])[:, 1])
       for name, m in (("champion", champion), ("candidate", good_candidate))}
print(f"data snapshot {DATA_ID}; champion (30 trees) eval AUC {auc['champion']:.4f}; "
      f"candidate (60 trees) eval AUC {auc['candidate']:.4f}")

# %%
# The tests: data, model behaviour, the regression gate and the LLM eval gate, as pytest files in the project.
section("the tests CI runs")
FILES: dict[str, str] = {}
FILES["pytest.ini"] = """\
[pytest]
pythonpath = src
testpaths = tests
"""
FILES["src/project.py"] = f'''\
"""Shared code for the tests: paths, loading, the paired bootstrap gate."""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import skops.io
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
NUMERIC = {NUMERIC!r}
CATEGORICAL = {CATEGORICAL!r}
PROTECTED = {PROTECTED!r}
MARGIN = {MARGIN}
N_BOOT = {N_BOOT}


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / f"{{name}}.csv")


def snapshot_id(folder: Path) -> str:
    hashes = sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("*.csv"))
    return hashlib.sha256("\\n".join(hashes).encode()).hexdigest()[:12]


def load_model(name: str):
    path = ROOT / "artifacts" / f"{{name}}.skops"
    # These files are produced by our own training job in this repository; never trust a model file from elsewhere.
    model = skops.io.load(path, trusted=skops.io.get_untrusted_types(file=path))
    features = json.loads(path.with_suffix(".json").read_text())["features"]
    return model, features


def score(name: str, df: pd.DataFrame) -> np.ndarray:
    model, features = load_model(name)
    return model.predict_proba(df[features])[:, 1]


def paired_auc_gap(y, s_cand, s_champ, n_boot: int = N_BOOT, seed: int = 0):
    """AUC(candidate) - AUC(champion) and its 95% paired bootstrap interval: both scored on the same resample."""
    gen = np.random.default_rng(seed)
    gaps = []
    for _ in range(n_boot):
        i = gen.integers(0, len(y), len(y))
        gaps.append(roc_auc_score(y[i], s_cand[i]) - roc_auc_score(y[i], s_champ[i]))
    return roc_auc_score(y, s_cand) - roc_auc_score(y, s_champ), *np.quantile(gaps, [0.025, 0.975])
'''
FILES["tests/test_data.py"] = '''\
"""Data tests: the frozen data is what the manifest says, and it is clean enough to train on."""
import json
import pytest
from project import CATEGORICAL, NUMERIC, PROTECTED, ROOT, load_split, snapshot_id

COLUMNS = ["id"] + NUMERIC + CATEGORICAL + PROTECTED + ["income"]
RANGES = {"age": (17, 100), "education_num": (1, 16), "capital_gain": (0, 100_000), "capital_loss": (0, 5_000),
          "hours_per_week": (1, 99)}


@pytest.fixture(scope="module", params=["train", "eval"])
def split(request):
    return request.param, load_split(request.param)


def test_snapshot_id_matches_manifest():
    manifest = json.loads((ROOT / "data" / "MANIFEST.json").read_text())
    assert snapshot_id(ROOT / "data") == manifest["id"], "data changed without a new snapshot id"


def test_schema(split):
    name, df = split
    assert list(df.columns) == COLUMNS, f"{name}: columns {list(df.columns)}"
    assert all(df[c].dtype.kind == "i" for c in NUMERIC + ["id", "income"]), f"{name}: a numeric column is not int"


def test_value_ranges(split):
    name, df = split
    for col, (lo, hi) in RANGES.items():
        assert df[col].between(lo, hi).all(), f"{name}.{col} outside [{lo}, {hi}]"
    assert set(df["income"].unique()) <= {0, 1}


def test_null_rates(split):
    name, df = split
    rates = df.isna().mean()
    assert (rates <= 0.01).all(), f"{name}: null rate above 1% in {list(rates[rates > 0.01].index)}"


def test_no_duplicate_ids(split):
    name, df = split
    assert not df["id"].duplicated().any(), f"{name}: {int(df['id'].duplicated().sum())} duplicate ids"


def test_no_train_eval_overlap():
    overlap = set(load_split("train")["id"]) & set(load_split("eval")["id"])
    assert not overlap, f"{len(overlap)} eval rows are also training rows (leakage, B1.4)"
'''
FILES["tests/test_model.py"] = '''\
"""Behaviour tests in the CheckList style: minimum functionality, invariance, direction."""
import numpy as np
import pandas as pd
import pytest
from project import load_split, score

BASE = {"age": 45, "education_num": 13, "capital_gain": 0, "capital_loss": 0, "hours_per_week": 45,
        "workclass": "Private", "marital_status": "Married-civ-spouse", "occupation": "Exec-managerial",
        "relationship": "Husband", "native_country": "United-States", "race": "White", "sex": "Male"}
MFT = [  # (overrides, expected label): cases any acceptable model must get right
    ({"education_num": 16, "capital_gain": 15_024, "hours_per_week": 60}, 1),
    ({"occupation": "Prof-specialty", "education_num": 16, "capital_gain": 7_688}, 1),
    ({"age": 19, "education_num": 9, "marital_status": "Never-married", "relationship": "Own-child",
      "occupation": "Handlers-cleaners", "hours_per_week": 20}, 0),
    ({"age": 23, "education_num": 10, "marital_status": "Never-married", "relationship": "Not-in-family",
      "occupation": "Other-service", "hours_per_week": 30}, 0),
]


@pytest.fixture(scope="module")
def sample():
    return load_split("eval").sample(300, random_state=0).reset_index(drop=True)


@pytest.mark.parametrize("overrides,label", MFT)
def test_minimum_functionality(overrides, label):
    p = score("candidate", pd.DataFrame([{**BASE, **overrides}]))[0]
    assert (p >= 0.5) == bool(label), f"{overrides}: p = {p:.3f}, expected label {label}"


@pytest.mark.parametrize("col,new", [("sex", "Female"), ("race", "Black")])
def test_invariance_to_protected_attributes(sample, col, new):
    changed = sample.assign(**{col: new})
    gap = np.abs(score("candidate", sample) - score("candidate", changed)).max()
    assert gap < 1e-9, f"changing {col} moved a score by {gap:.3f}"


@pytest.mark.parametrize("col,low,high", [("capital_gain", 0, 20_000), ("education_num", 9, 13)])
def test_direction(sample, col, low, high):
    lo, hi = score("candidate", sample.assign(**{col: low})), score("candidate", sample.assign(**{col: high}))
    worse = int((hi < lo - 1e-9).sum())
    assert worse == 0, f"raising {col} from {low} to {high} lowered {worse} of {len(sample)} scores"
'''
FILES["tests/test_gate.py"] = '''\
"""The regression gate: the candidate may not be worse than the champion by more than MARGIN (AUC)."""
from project import MARGIN, load_split, paired_auc_gap, score


def test_candidate_not_worse_than_champion():
    ev = load_split("eval")
    y = ev["income"].to_numpy()
    gap, lo, hi = paired_auc_gap(y, score("candidate", ev), score("champion", ev))
    print(f"AUC gap {gap:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}], margin {MARGIN}")
    assert lo > -MARGIN, f"candidate may be worse: AUC gap {gap:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}]"
'''
FILES["tests/test_llm_evals.py"] = '''\
"""The LLM eval gate (P7/P8 style): a fixed subset on pull requests, everything nightly, cached, with a cost cap."""
import os
import pytest
from llm_eval import run_suite

SUITE = os.environ.get("EVAL_SUITE", "pr")  # "pr" or "nightly"
THRESHOLD = 0.85


def test_golden_set_pass_rate():
    report = run_suite(SUITE)
    print(report)
    assert report["pass_rate"] >= THRESHOLD, f"pass rate {report['pass_rate']:.2f} < {THRESHOLD}"
'''
FILES["src/llm_eval.py"] = '''\
"""A cached, cost-capped eval runner. call_model() stands in for the real API client (I1.1)."""
import hashlib, json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".eval_cache.json"  # in CI: restored and saved with actions/cache, keyed on the prompt file's hash
PRICE_PER_CALL = 0.004  # US$, illustrative; VERIFY your provider's price (as of 2026-12)
GOLDEN = [{"id": f"q{i:02d}", "a": a, "b": b, "answer": a + b} for i, (a, b) in
          enumerate([(i * 7 % 50, i * 13 % 40) for i in range(40)])]


def call_model(prompt: str, model: str, temperature: float) -> str:
    """Fake model: right unless the prompt asks for 'words' and the sum is above 60 (a planted regression)."""
    a, b = [int(t) for t in prompt.split("Q:")[1].split("+")]
    if "words" in prompt and a + b > 60:
        return "about sixty"
    return str(a + b)


def cached_call(prompt: str, model: str, temperature: float, state: dict) -> str:
    key = hashlib.sha256(json.dumps([prompt, model, temperature]).encode()).hexdigest()
    if key in state["cache"]:
        state["hits"] += 1
        return state["cache"][key]
    if state["spent"] + PRICE_PER_CALL > state["cap"]:
        raise RuntimeError(f"cost cap ${state['cap']:.2f} reached after ${state['spent']:.3f}")
    state["spent"] += PRICE_PER_CALL
    state["calls"] += 1
    state["cache"][key] = out = call_model(prompt, model, temperature)
    return out


def run_suite(suite: str) -> dict:
    template = (ROOT / "prompts" / "answer.txt").read_text()
    model = os.environ.get("EVAL_MODEL", "provider-small-model")
    cases = GOLDEN if suite == "nightly" else [c for c in GOLDEN
                                                 if int(hashlib.sha256(c["id"].encode()).hexdigest(), 16) % 4 == 0]
    state = {"cache": json.loads(CACHE.read_text()) if CACHE.exists() else {}, "hits": 0, "calls": 0,
             "spent": 0.0, "cap": float(os.environ.get("EVAL_COST_CAP_USD", "0.50"))}
    try:
        passed = sum(cached_call(template + f"Q:{c['a']}+{c['b']}", model, 0.0, state).strip() == str(c["answer"])
                     for c in cases)
    finally:
        CACHE.write_text(json.dumps(state["cache"]))
    return {"suite": suite, "cases": len(cases), "pass_rate": passed / len(cases), "api_calls": state["calls"],
            "cache_hits": state["hits"], "cost_usd": round(state["spent"], 3)}
'''
FILES["prompts/answer.txt"] = "Answer with the number only.\n"
FILES[".github/workflows/ci.yml"] = """\
# CI for the model repository. Make the 'tests' and 'llm-evals' checks required on main:
# Settings -> Branches (or Rulesets) -> require status checks to pass before merging. VERIFY (as of 2026-12).
name: ci
on:
  pull_request:
  push:
    branches: [main]
  schedule:
    - cron: "0 3 * * *"   # nightly full eval suite, 03:00 UTC
permissions:
  contents: read
jobs:
  tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4          # VERIFY current major versions (as of 2026-12)
      - uses: astral-sh/setup-uv@v6
      - run: uv sync --frozen
      - run: uv run dvc pull data/          # the frozen snapshot from the DVC remote (J1.2)
      - run: uv run python train.py         # writes artifacts/candidate.skops; champion comes from the registry
      - run: uv run pytest tests/test_data.py tests/test_model.py tests/test_gate.py
  llm-evals:
    runs-on: ubuntu-latest
    needs: tests
    env:
      ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}   # repository secret, never in the code (I4.2)
      EVAL_SUITE: ${{ github.event_name == 'schedule' && 'nightly' || 'pr' }}
      EVAL_COST_CAP_USD: ${{ github.event_name == 'schedule' && '5.00' || '0.50' }}
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
      - uses: actions/cache@v4
        with:
          path: .eval_cache.json
          key: evals-${{ hashFiles('prompts/**', 'src/llm_eval.py') }}
          restore-keys: evals-
      - run: uv sync --frozen
      - run: uv run pytest tests/test_llm_evals.py
"""
for rel, text in FILES.items():
    path = REPO / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")
workflow = yaml.safe_load(FILES[".github/workflows/ci.yml"])
triggers = workflow.get("on", workflow.get(True))  # PyYAML reads the bare key `on` as the boolean True
print(f"wrote {len(FILES)} files into outputs/j2_3/repo/: {sorted(FILES)}")
print(f"workflow parses: triggers {sorted(triggers)}, jobs {list(workflow['jobs'])}, "
      f"llm-evals needs {workflow['jobs']['llm-evals']['needs']!r}")


def run_ci(label: str, files: list[str], env: dict[str, str] | None = None) -> dict[str, str]:
    """Run pytest in a fresh process, as a CI job would. -> {test id: 'passed' | 'failed'} from the JUnit report."""
    report = OUT / "report.xml"
    report.unlink(missing_ok=True)
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={report}",
                           *files], cwd=REPO, capture_output=True, text=True,
                          env={**__import__("os").environ, **(env or {})})
    outcomes = {}
    for case in ET.parse(report).getroot().iter("testcase"):
        name = f"{case.get('classname').split('.')[-1]}::{case.get('name')}"
        failure = case.find("failure")
        outcomes[name] = "FAILED: " + failure.get("message", "").split("\n")[0][:110] if failure is not None else "passed"
    n_fail = sum(v != "passed" for v in outcomes.values())
    print(f"[{label}] {len(outcomes)} tests, {n_fail} failed, exit code {proc.returncode}")
    for line in proc.stdout.splitlines():  # the gates print one summary line each (pytest -s shows it)
        if line.lstrip(".F").startswith(("{'suite'", "AUC gap")):
            print(f"    printed: {line.lstrip('.F')}")
    for name, outcome in outcomes.items():
        if outcome != "passed":
            print(f"    {name}: {outcome}")
    return outcomes


ML_TESTS = ["tests/test_data.py", "tests/test_model.py", "tests/test_gate.py"]

# %%
section("scenario 1: a good candidate")
save(good_candidate, REPO / "artifacts" / "candidate.skops", FEATURES)
results: dict[str, dict[str, str]] = {}
results["good candidate"] = run_ci("good candidate", [*ML_TESTS, "-s"])
print(f"    tests run: {sorted({k.split('::')[0] for k in results['good candidate']})}")

# %%
section("scenario 2: a data bug (duplicated rows and leaked eval rows)")
bad_train = pd.concat([train_df, eval_df.iloc[:50], train_df.iloc[:20]])  # someone appended rows by hand
write_csv(bad_train, REPO / "data" / "train.csv")
results["data bug"] = run_ci("data bug", [*ML_TESTS, "-s"])
write_csv(train_df, REPO / "data" / "train.csv")  # restore the frozen snapshot

# %%
section("scenario 3: a candidate that uses sex and race")
leaky = make_model(FEATURES + PROTECTED).fit(train_df[FEATURES + PROTECTED], train_df["income"])
save(leaky, REPO / "artifacts" / "candidate.skops", FEATURES + PROTECTED)
results["uses sex and race"] = run_ci("uses sex and race", [*ML_TESTS, "-s"])

# %%
section("scenario 4: a candidate without the monotonic constraints")
unconstrained = make_model(FEATURES, monotonic=False).fit(train_df[FEATURES], train_df["income"])
save(unconstrained, REPO / "artifacts" / "candidate.skops", FEATURES)
results["no monotonic constraints"] = run_ci("no monotonic constraints", [*ML_TESTS, "-s"])

# %%
section("scenario 5: a weaker candidate (10 trees)")
weak = make_model(FEATURES, max_iter=10).fit(train_df[FEATURES], train_df["income"])
save(weak, REPO / "artifacts" / "candidate.skops", FEATURES)
results["weaker candidate"] = run_ci("weaker candidate", [*ML_TESTS, "-s"])
s_ev = {n: m.predict_proba(eval_df[FEATURES])[:, 1] for n, m in (("weak", weak), ("champion", champion),
                                                                 ("good", good_candidate))}
print(f"    eval AUC: weak {roc_auc_score(eval_df['income'], s_ev['weak']):.4f}, champion {auc['champion']:.4f}")
save(good_candidate, REPO / "artifacts" / "candidate.skops", FEATURES)

# %%
section("scenario 6: the LLM eval gate (cache and cost cap)")
(REPO / ".eval_cache.json").unlink(missing_ok=True)


def llm_report(label: str, env: dict[str, str], rerun: bool = False) -> dict[str, Any]:
    outcomes = run_ci(label, ["tests/test_llm_evals.py", "-s"], env)
    if not rerun:
        return {"outcomes": outcomes}
    out = subprocess.run([sys.executable, "-c", "import json, sys; sys.path.insert(0, 'src'); "
                          "from llm_eval import run_suite; print(json.dumps(run_suite(sys.argv[1])))",
                          env.get("EVAL_SUITE", "pr")], cwd=REPO, capture_output=True, text=True,
                         env={**__import__("os").environ, **env, "EVAL_COST_CAP_USD": "100"})
    return {"outcomes": outcomes, "rerun": json.loads(out.stdout)}


r = llm_report("PR subset, cold cache", {"EVAL_SUITE": "pr"}, rerun=True)
print(f"    then the same suite again: {r['rerun']}")
r = llm_report("nightly full suite", {"EVAL_SUITE": "nightly", "EVAL_COST_CAP_USD": "5.00"})
(REPO / "prompts" / "answer.txt").write_text("Answer in words, briefly.\n", encoding="utf-8")  # a prompt change
r = llm_report("PR with a changed prompt", {"EVAL_SUITE": "pr"})
(REPO / ".eval_cache.json").unlink(missing_ok=True)
r = llm_report("nightly, cap $0.05", {"EVAL_SUITE": "nightly", "EVAL_COST_CAP_USD": "0.05"})
(REPO / "prompts" / "answer.txt").write_text("Answer with the number only.\n", encoding="utf-8")

# %%
# Key plot: which gate catches which change.
fig, ax = plt.subplots(figsize=(8, 3.6), dpi=120)
groups = {"data": "test_data", "behaviour": "test_model", "regression gate": "test_gate"}
scen = ["good candidate", "data bug", "uses sex and race", "no monotonic constraints", "weaker candidate"]
grid = np.full((len(scen), len(groups)), np.nan)
for i, s in enumerate(scen):
    for j, prefix in enumerate(groups.values()):
        tests = [v for k, v in results[s].items() if k.startswith(prefix)]
        if tests:
            grid[i, j] = sum(v != "passed" for v in tests)
colors = matplotlib.colors.ListedColormap(["#d9d9d9", "#a6d96a", "#f46d43"])  # not run, pass, failed
ax.imshow(np.where(np.isnan(grid), 0, np.where(grid > 0, 2, 1)), cmap=colors, vmin=-0.5, vmax=2.5, aspect="auto")
for i in range(len(scen)):
    for j in range(len(groups)):
        txt = "not run" if np.isnan(grid[i, j]) else ("pass" if grid[i, j] == 0 else f"{int(grid[i, j])} failed")
        ax.text(j, i, txt, ha="center", va="center", fontsize=9)
ax.set_xticks(range(len(groups)), list(groups))
ax.set_yticks(range(len(scen)), scen)
ax.set_xlabel("test group")
ax.set_title("Each kind of bad change is caught by one gate, and missed by the others")
fig.tight_layout()
fig.savefig(IMG / "j2_3_gates_matrix.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
section("key plot")
print("saved lessons/J/img/j2_3_gates_matrix.png")

# %%
# Try this (not graded):
# - Set MARGIN = 0.0 and rerun scenario 1 a few times with different seeds in paired_auc_gap: does a candidate that
#   is truly as good as the champion ever fail? That is the flaky-test problem margins solve.
# - Add a test that the candidate's eval AUC on women and on men differ by less than 0.05 (B4.6).
# - Push outputs/j2_3/repo to a new GitHub repository and watch the workflow run (it needs train.py and a DVC remote).

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
