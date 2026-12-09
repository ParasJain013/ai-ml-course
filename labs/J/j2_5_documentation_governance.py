# %% [markdown]
# # J2.5 Documentation and governance — lab
# Lesson: lessons/J/j2_5_documentation_governance.md
# Run: uv run python labs/J/j2_5_documentation_governance.py   (CPU, defaults: ~40 s; downloads UCI Adult, ~5 MB,
#      into data/adult/ if an earlier lab has not)
# GPU: no
# Writes a generated model card, a datasheet and a demo prediction log into outputs/j2_5/ (gitignored).

# %%
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
import warnings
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
from importlib.metadata import version
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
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
OUT = ROOT / "outputs" / "j2_5"  # the generated documents and the demo log, gitignored
IMG = ROOT / "lessons" / "J" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: no GPU needed. True runs more simulation repeats (~2 min).
GPU_SCALE = False
N_REPEATS = 2_000 if GPU_SCALE else 500  # repeats per epsilon in the randomized-response simulation
N_SURVEY = 2_000  # people answering the survey question
TRUE_RATE = 0.30  # the true share of "yes" in the simulation
EPSILONS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
NOISE_MULTIPLIERS = [0.0, 0.5, 1.0, 2.0, 4.0]  # DP-SGD noise sigma, in units of the clipping norm
N_BOOT = 1_000 if GPU_SCALE else 300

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
FEATURES = NUMERIC + CATEGORICAL  # race and sex are audited, not used as inputs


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


raw_adult = load_adult()
adult = raw_adult.copy()
adult["income"] = (adult["income"] == ">50K").astype(np.int64)
train_df, test_df = train_test_split(adult, test_size=0.25, stratify=adult["income"], random_state=SEED)
print(f"UCI Adult: {len(adult):,} rows; train {len(train_df):,}, test {len(test_df):,}")

# %%
# Worked example by hand: randomized response and the Laplace mechanism with small numbers.
section("worked example by hand")
eps = np.log(3)
p_truth = np.exp(eps) / (1 + np.exp(eps))
print(f"randomized response, epsilon = ln 3 = {eps:.4f}: answer truthfully with p = e^eps / (1 + e^eps) = "
      f"{p_truth:.2f}, lie with {1 - p_truth:.2f}")
lam = 0.40
print(f"observed yes share {lam:.2f} = p*pi + (1-p)*(1-pi) -> pi_hat = (lam - (1-p)) / (2p - 1) = "
      f"({lam:.2f} - {1 - p_truth:.2f}) / {2 * p_truth - 1:.2f} = {(lam - (1 - p_truth)) / (2 * p_truth - 1):.2f}")
print(f"P(says yes | yes) / P(says yes | no) = {p_truth:.2f} / {1 - p_truth:.2f} = {p_truth / (1 - p_truth):.1f} "
      f"= e^eps")
b = 1 / 0.5
print(f"Laplace mechanism for a count (sensitivity 1), epsilon 0.5: scale b = 1 / 0.5 = {b:.0f}; "
      f"noise std = sqrt(2) x b = {np.sqrt(2) * b:.2f}")
print(f"a true count of 120 is released as 120 + Laplace(0, {b:.0f}); 95% of releases fall within "
      f"+/- b ln 20 = +/- {b * np.log(20):.1f}")

# %%
# The model card, generated from measured facts (the STYLE_GUIDE section 6.10 template).
section("model card: measured, not typed")
CAT_IDX = list(range(len(NUMERIC), len(FEATURES)))
model = Pipeline([
    ("encode", ColumnTransformer([("num", "passthrough", NUMERIC),
                                  ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                                   CATEGORICAL)])),
    ("model", HistGradientBoostingClassifier(categorical_features=CAT_IDX, random_state=SEED)),
]).fit(train_df[FEATURES], train_df["income"])
scores = model.predict_proba(test_df[FEATURES])[:, 1]
y = test_df["income"].to_numpy()
THRESHOLD = 0.5


def boot_ci(stat: Any, idx: npt.NDArray[np.int64], gen: np.random.Generator) -> tuple[float, float]:
    """95% percentile bootstrap interval of stat(rows) over resamples of the given row indices."""
    vals = [stat(gen.choice(idx, len(idx))) for _ in range(N_BOOT)]
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def group_rows(col: str) -> list[dict[str, Any]]:
    """Per-group size, base rate, selection rate, TPR, FPR with CIs on TPR (B4.6)."""
    out = []
    gen = np.random.default_rng(SEED)
    for g, sub in test_df.groupby(col):
        idx = np.flatnonzero(test_df[col].to_numpy() == g)
        if len(idx) < 100:
            continue  # too small to report a rate honestly; the card says so
        pred = scores[idx] >= THRESHOLD
        yy = y[idx]
        tpr = lambda r: float(np.mean(scores[r][y[r] == 1] >= THRESHOLD)) if (y[r] == 1).any() else np.nan  # noqa
        out.append({"attribute": col, "group": g, "n": len(idx), "base_rate": yy.mean(), "selection_rate": pred.mean(),
                    "tpr": pred[yy == 1].mean(), "tpr_ci": boot_ci(tpr, idx, gen), "fpr": pred[yy == 0].mean()})
    return out


all_idx = np.arange(len(y))
auc = roc_auc_score(y, scores)
auc_ci = boot_ci(lambda r: roc_auc_score(y[r], scores[r]), all_idx, np.random.default_rng(SEED))
base_auc = roc_auc_score(y, LogisticRegression(max_iter=2000).fit(train_df[NUMERIC], train_df["income"])
                         .predict_proba(test_df[NUMERIC])[:, 1])
groups = group_rows("sex") + group_rows("race")
skipped = sorted(set(test_df["race"]) - {r["group"] for r in groups if r["attribute"] == "race"})
facts = {
    "name": "adult-income-hgb", "version": "1", "trained": "2026-12-09",
    "libraries": f"scikit-learn {version('scikit-learn')}, pandas {version('pandas')}",
    "data": f"UCI Adult (1994 US census extract), {len(train_df):,} training rows, {len(test_df):,} test rows",
    "auc": auc, "auc_ci": auc_ci, "baseline_auc": base_auc, "groups": groups, "skipped": skipped,
}


def render_model_card(f: dict[str, Any]) -> str:
    """Fill the course model-card template from measured facts. -> markdown."""
    lines = [f"# Model card: {f['name']}", "", "## Model details",
             f"Gradient-boosted trees (HistGradientBoostingClassifier), version {f['version']}, trained {f['trained']}; "
             f"{f['libraries']}. Owner: the course learner.", "", "## Intended use",
             "Teaching: to show how a tabular classifier is documented. It predicts whether a 1994 census record "
             "reports income above $50K.", "", "## Out-of-scope uses",
             "Any decision about a real person (credit, hiring, benefits): the data are 30 years old, US-only, and "
             "the label is a crude income threshold.", "", "## Data", f"{f['data']}. Race and sex are kept for audits "
             "and are not model inputs; 'fnlwgt' and 'education' (duplicated by education_num) are dropped.", "",
             "## Metrics",
             f"ROC AUC {f['auc']:.3f} (95% bootstrap CI {f['auc_ci'][0]:.3f}-{f['auc_ci'][1]:.3f}) against "
             f"{f['baseline_auc']:.3f} for logistic regression on the numeric features.", "", "## Decision threshold",
             f"{THRESHOLD} on the predicted probability (no cost analysis was done: a real deployment must set it "
             "from the costs of each error).", "", "## Metrics by group",
             "| attribute | group | n | base rate | selection rate | TPR (95% CI) | FPR |", "|---|---|---|---|---|---|---|"]
    for r in f["groups"]:
        lines.append(f"| {r['attribute']} | {r['group']} | {r['n']:,} | {r['base_rate']:.3f} | "
                     f"{r['selection_rate']:.3f} | {r['tpr']:.3f} ({r['tpr_ci'][0]:.3f}-{r['tpr_ci'][1]:.3f}) | "
                     f"{r['fpr']:.3f} |")
    lines += ["", "Groups with fewer than 100 test rows are not reported: "
              f"{', '.join(f['skipped']) if f['skipped'] else 'none in this test set'}. Intervals wider than 0.2 "
              "(Amer-Indian-Eskimo, Other) mean those rates are not known well enough to compare.", "",
              "## Known limitations", "Old data; drift is certain for any present-day population (J2.2). "
              "Proxies for sex remain (relationship = Husband/Wife).", "", "## Ethical considerations",
              "Selection-rate gaps by sex and race follow the base-rate gaps in the data; using this model for real "
              "decisions would reproduce 1994 income inequality."]
    return "\n".join(lines) + "\n"


card = render_model_card(facts)
(OUT / "MODEL_CARD.md").write_text(card, encoding="utf-8")
print(f"wrote outputs/j2_5/MODEL_CARD.md: {card.count(chr(10))} lines, sections "
      f"{[ln[3:] for ln in card.splitlines() if ln.startswith('## ')]}")
print(f"test AUC {auc:.3f} [{auc_ci[0]:.3f}, {auc_ci[1]:.3f}], baseline {base_auc:.3f}")
for r in groups:
    print(f"  {r['attribute']:4s} {r['group']:18s} n {r['n']:5,d}  base {r['base_rate']:.3f}  selected "
          f"{r['selection_rate']:.3f}  TPR {r['tpr']:.3f} [{r['tpr_ci'][0]:.3f}, {r['tpr_ci'][1]:.3f}]  FPR {r['fpr']:.3f}")
print(f"  not reported (< 100 test rows): {skipped}")

# %%
# The datasheet: composition and quality measured from the data, the rest written by a person.
section("datasheet: what the data are")
missing = {c: int((raw_adult[c] == "?").sum()) for c in raw_adult.columns if (raw_adult[c] == "?").any()}
dupes = int(raw_adult.duplicated().sum())
datasheet = {
    "motivation": "Extracted from the 1994 US Census database to study income prediction (UCI repository).",
    "composition": {"rows": len(raw_adult), "columns": raw_adult.shape[1],
                    "positive_rate": round(float(adult["income"].mean()), 4),
                    "sex": raw_adult["sex"].value_counts(normalize=True).round(3).to_dict(),
                    "missing_as_question_mark": missing, "exact_duplicate_rows": dupes},
    "collection": "Census survey responses; the extraction filtered to adults with positive income (see UCI docs).",
    "labelling": "income: '>50K' versus '<=50K' in 1994 US dollars, from the survey answer; no human relabelling.",
    "known_biases": "Women are 1/3 of rows; 'race' has five coarse categories; US residents only.",
    "pii": "No names or ids; quasi-identifiers (age, country, occupation, sex) could single out rare people.",
    "licence": "CC BY 4.0 on the UCI repository (VERIFY (as of 2026-12)).",
    "maintenance": "Static; no updates. This course reads a mirror with a pinned SHA-256.",
}
(OUT / "DATASHEET.json").write_text(json.dumps(datasheet, indent=1), encoding="utf-8")
print(f"rows {len(raw_adult):,}, positive rate {datasheet['composition']['positive_rate']}, sex shares "
      f"{datasheet['composition']['sex']}")
print(f"missing values ('?'): {missing}; exact duplicate rows: {dupes}")

# %%
# Randomized response: privacy for each answer, accuracy for the average.
section("randomized response: error grows as epsilon shrinks")


def randomized_response(truth: npt.NDArray[np.bool_], eps: float, gen: np.random.Generator) -> npt.NDArray[np.bool_]:
    """Each person answers truthfully with probability e^eps / (1 + e^eps), else flips. (n,) -> (n,)."""
    p = np.exp(eps) / (1 + np.exp(eps))
    keep = gen.random(len(truth)) < p
    return np.where(keep, truth, ~truth)


def estimate_rate(answers: npt.NDArray[np.bool_], eps: float) -> float:
    """Unbiased estimate of the true yes-share from randomized answers."""
    p = np.exp(eps) / (1 + np.exp(eps))
    return float((answers.mean() - (1 - p)) / (2 * p - 1))


rr_rmse, rr_theory = [], []
truth = rng.random(N_SURVEY) < TRUE_RATE  # (2000,) the true answers
for e in EPSILONS:
    ests = np.array([estimate_rate(randomized_response(truth, e, rng), e) for _ in range(N_REPEATS)])
    p = np.exp(e) / (1 + np.exp(e))
    # the true answers are fixed; only the coins vary: each answer is flipped with probability 1 - p
    theory = np.sqrt(p * (1 - p) / N_SURVEY) / (2 * p - 1)
    rr_rmse.append(float(np.sqrt(np.mean((ests - truth.mean()) ** 2))))
    rr_theory.append(float(theory))
    print(f"epsilon {e:4.2f}: truthful with p = {p:.3f}; mean estimate {ests.mean():.3f} (truth {truth.mean():.3f}); "
          f"error (RMSE) {rr_rmse[-1]:.4f}, theory {theory:.4f}")

# %%
# The Laplace mechanism for a count query, and the guarantee it gives.
section("Laplace mechanism: a noisy count")
query = lambda df: int(((df["income"] == 1) & (df["age"] >= 60)).sum())  # noqa: E731
true_count = query(adult)
neighbor = adult.drop(adult.index[(adult["income"] == 1) & (adult["age"] >= 60)][0])  # one person removed
print(f"query: how many people aged 60+ earn >50K? true answer {true_count:,}; without one of them "
      f"{query(neighbor):,} (sensitivity 1)")
lap_std = []
for e in EPSILONS:
    releases = true_count + rng.laplace(0.0, 1.0 / e, N_REPEATS)
    lap_std.append(float(releases.std()))
    print(f"epsilon {e:4.2f}: scale {1 / e:5.1f}; one release {releases[0]:8.1f}; std over {N_REPEATS} releases "
          f"{lap_std[-1]:5.2f} (theory sqrt(2)/eps = {np.sqrt(2) / e:5.2f})")
grid = np.linspace(true_count - 20, true_count + 20, 401)
dens = lambda x, c, e: e / 2 * np.exp(-e * np.abs(x - c))  # noqa: E731  Laplace density, scale 1/eps
ratio = dens(grid, true_count, 0.5) / dens(grid, true_count - 1, 0.5)
print(f"epsilon 0.5: density ratio of the two neighbouring datasets' outputs ranges {ratio.min():.3f} to "
      f"{ratio.max():.3f}; e^0.5 = {np.exp(0.5):.3f}: bounded by e^eps: OK")

# %%
# DP-SGD at concept level: clip each example's gradient, add Gaussian noise, see what it costs.
section("DP-SGD idea: per-example clipping and noise")
Xn = train_df[NUMERIC].to_numpy(float)
mu, sd = Xn.mean(0), Xn.std(0)
X_tr = np.c_[(Xn - mu) / sd, np.ones(len(Xn))]  # (n, 6): standardized numeric features and a bias column
y_tr = train_df["income"].to_numpy(float)
X_te = np.c_[(test_df[NUMERIC].to_numpy(float) - mu) / sd, np.ones(len(test_df))]
CLIP, LR, BATCH, STEPS = 1.0, 0.5, 32, 600


def dp_sgd(sigma: float, gen: np.random.Generator) -> FloatArray:
    """Logistic regression trained with per-example clipping (norm CLIP) and N(0, (sigma*CLIP)^2) noise. -> w (6,)."""
    w = np.zeros(X_tr.shape[1])
    for _ in range(STEPS):
        idx = gen.choice(len(X_tr), BATCH, replace=False)
        p = 1 / (1 + np.exp(-X_tr[idx] @ w))  # (B,)
        g = (p - y_tr[idx])[:, None] * X_tr[idx]  # (B, 6): one gradient per example
        norms = np.linalg.norm(g, axis=1, keepdims=True)
        g = g / np.maximum(1.0, norms / CLIP)  # clip: no example can move w by more than CLIP
        noisy = g.sum(0) + gen.normal(0.0, sigma * CLIP, size=w.shape)  # noise hides any one example
        w -= LR * noisy / BATCH
    return w


dp_acc = []
for s in NOISE_MULTIPLIERS:
    w = dp_sgd(s, np.random.default_rng(SEED))
    acc = float(np.mean(((X_te @ w) > 0) == test_df["income"].to_numpy()))
    dp_acc.append(acc)
    print(f"noise multiplier {s:3.1f}: test accuracy {acc:.4f}")
print(f"majority-class accuracy {1 - test_df['income'].mean():.4f}; no privacy accounting here "
      f"(the epsilon of a DP-SGD run needs an accountant, e.g. Opacus: VERIFY (as of 2026-12))")

# %%
# Logging and retention for the J2.1 service: redact, pseudonymize, expire, delete on request.
section("logging policy: redaction, retention, deletion")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"\+?\d[\d -]{7,}\d")
SALT = "rotate-me-and-keep-me-in-a-secret-store"  # a real salt lives in a secret manager, never in code


def redact(text: str) -> str:
    """Replace emails and phone numbers before anything is written (I4.1)."""
    return PHONE.sub("[PHONE]", EMAIL.sub("[EMAIL]", text))


def pseudonym(user_id: str) -> str:
    """Salted hash: logs can be joined per user without storing who the user is."""
    return hashlib.sha256((SALT + user_id).encode()).hexdigest()[:16]


log: list[dict[str, Any]] = []
start = dt.date(2026, 11, 1)
for day in range(40):
    for u in ("alice", "bob"):
        log.append({"date": (start + dt.timedelta(days=day)).isoformat(), "user": pseudonym(u),
                    "model_version": "1", "probability": 0.42,
                    "note": redact(f"user {u}@example.com called from +44 20 7946 0958 about a decision")})
print(f"one log record: {log[0]}")
RETENTION_DAYS = 30
today = dt.date(2026, 12, 10)
kept = [r for r in log if (today - dt.date.fromisoformat(r["date"])).days <= RETENTION_DAYS]
print(f"retention {RETENTION_DAYS} days on {today}: {len(log)} records -> {len(kept)} "
      f"(oldest kept {min(r['date'] for r in kept)})")
after_delete = [r for r in kept if r["user"] != pseudonym("alice")]
print(f"deletion request from alice: {len(kept)} -> {len(after_delete)} records; her pseudonym "
      f"{pseudonym('alice')} no longer appears: {all(r['user'] != pseudonym('alice') for r in after_delete)}")
print("the model trained on data that included her row is unchanged: deleting a log row does not remove it from "
      "the weights (retrain, or document why not)")

# %%
# Key plot: what privacy costs in accuracy, for randomized response and the Laplace mechanism.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=120)
axes[0].plot(EPSILONS, rr_rmse, marker="o", label="simulated")
axes[0].plot(EPSILONS, rr_theory, linestyle="--", label="theory")
axes[0].set_ylabel("error of the estimated yes-share (RMSE)")
axes[0].set_title(f"Randomized response, {N_SURVEY:,} people")
axes[1].plot(EPSILONS, lap_std, marker="s", label="simulated")
axes[1].plot(EPSILONS, [np.sqrt(2) / e for e in EPSILONS], linestyle="--", label="theory sqrt(2)/eps")
axes[1].set_ylabel("std of the released count")
axes[1].set_title("Laplace mechanism, count query")
for ax in axes:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("privacy budget epsilon (log scale; smaller = more private)")
    ax.legend(loc="best")
fig.suptitle("Stronger privacy (smaller epsilon) costs accuracy, as the formulas predict")
fig.tight_layout()
fig.savefig(IMG / "j2_5_privacy_vs_error.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
section("key plot")
print("saved lessons/J/img/j2_5_privacy_vs_error.png")

# %%
# Try this (not graded):
# - Answer the same randomized-response question twice per person with fresh coins: what happens to the privacy?
# - Run the Laplace count query 100 times at epsilon 0.5 and average the releases: what did the average reveal?
# - Fill in render_model_card() for your P9 model from its MLflow run and eval table.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
