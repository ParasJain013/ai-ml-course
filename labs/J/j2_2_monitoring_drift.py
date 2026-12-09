# %% [markdown]
# # J2.2 Monitoring and drift — lab
# Lesson: lessons/J/j2_2_monitoring_drift.md
# Run: uv run python labs/J/j2_2_monitoring_drift.py   (CPU, defaults: ~30 s; downloads UCI Adult, ~5 MB, into
#      data/adult/ if an earlier lab has not)
# GPU: no

# %%
from __future__ import annotations

import hashlib
import io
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
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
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
OUT = ROOT / "outputs" / "j2_2"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "J" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: no GPU needed. True uses bigger windows and more simulation trials (~2 min).
GPU_SCALE = False
N_TRAIN, N_REF = 6_000, 3_000  # model training rows; the reference sample the monitor compares against
WINDOW = 3_000 if GPU_SCALE else 1_500  # production rows per week
N_WEEKS = 12
LABEL_DELAY = 2  # weeks until a week's labels arrive
N_TRIALS = 2_000 if GPU_SCALE else 500  # no-drift simulations for the false-alarm demo
N_BOOT = 1_000 if GPU_SCALE else 300  # bootstrap resamples for the AUC intervals
# The three injected changes, each in its own weeks so their effects can be told apart (1-based weeks).
MEAN_SHIFT_WEEKS = {4, 5}  # hours_per_week + 8
NEW_CATEGORY_WEEKS = {7, 8}  # 40% of occupations become a category the model never saw
CONCEPT_WEEKS = {10, 11, 12}  # inputs unchanged; half the married positives are relabelled 0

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
adult = adult[X_COLS + ["income"]].sample(frac=1.0, random_state=SEED).reset_index(drop=True)  # shuffled once
train = adult.iloc[:N_TRAIN]
reference = adult.iloc[N_TRAIN:N_TRAIN + N_REF].reset_index(drop=True)
pool = adult.iloc[N_TRAIN + N_REF:].reset_index(drop=True)


def make_week(week: int) -> pd.DataFrame:
    """Production rows for one week (1-based), with that week's injected change, if any."""
    w = pool.iloc[(week - 1) * WINDOW:week * WINDOW].copy().reset_index(drop=True)
    g = np.random.default_rng(SEED + week)
    if week in MEAN_SHIFT_WEEKS:  # data drift on one numeric feature
        w["hours_per_week"] = (w["hours_per_week"] + 8).clip(1, 99)
    if week in NEW_CATEGORY_WEEKS:  # a new dominant category (say, a new job code upstream)
        w.loc[g.random(len(w)) < 0.4, "occupation"] = "Gig-platform"
    if week in CONCEPT_WEEKS:  # concept drift: same inputs, a different relationship to the label
        married_pos = (w["marital_status"] == "Married-civ-spouse") & (w["income"] == 1)
        w.loc[married_pos & (g.random(len(w)) < 0.5), "income"] = 0
    return w


weeks = {k: make_week(k) for k in range(1, N_WEEKS + 1)}
print(f"UCI Adult: train {len(train):,} rows, reference {len(reference):,}, {N_WEEKS} production weeks of "
      f"{WINDOW:,} rows; positive rate in the reference {reference['income'].mean():.3f}")
print(f"injected: weeks {sorted(MEAN_SHIFT_WEEKS)} hours_per_week +8; weeks {sorted(NEW_CATEGORY_WEEKS)} new "
      f"occupation 'Gig-platform' (40%); weeks {sorted(CONCEPT_WEEKS)} half the married positives relabelled 0")

# %%
# Worked example by hand: the KS statistic on 10 values and PSI on 4 bins.
section("worked example by hand")
a_small = np.array([1.0, 2, 3, 4, 5])
b_small = np.array([3.0, 4, 5, 6, 7])
grid = np.union1d(a_small, b_small)
Fa = np.searchsorted(np.sort(a_small), grid, side="right") / len(a_small)
Fb = np.searchsorted(np.sort(b_small), grid, side="right") / len(b_small)
print(f"reference {a_small.astype(int).tolist()}, production {b_small.astype(int).tolist()}")
for x, fa, fb in zip(grid, Fa, Fb):
    print(f"  x = {x:.0f}: F_ref {fa:.1f}  F_prod {fb:.1f}  gap {abs(fa - fb):.1f}")
print(f"KS statistic = largest gap = {np.abs(Fa - Fb).max():.1f}")
p_ref = np.array([0.25, 0.25, 0.25, 0.25])
p_cur = np.array([0.10, 0.20, 0.30, 0.40])
terms = (p_cur - p_ref) * np.log(p_cur / p_ref)
print("PSI terms (q - p) ln(q / p): " + ", ".join(f"{t:.4f}" for t in terms) + f"; PSI = {terms.sum():.4f}")

# %%
# From scratch: PSI and the two-sample KS statistic, checked against scipy.
section("from scratch: PSI and KS")
EPS = 1e-4  # stands in for an empty bin's share, so ln(0) never happens


def psi_numeric(ref: FloatArray, cur: FloatArray, n_bins: int = 10) -> float:
    """Population stability index. Bin edges from the reference's quantiles. ref (n,), cur (m,) -> scalar."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))  # ties can merge quantiles
    edges[0], edges[-1] = -np.inf, np.inf  # production values outside the reference range still land in a bin
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    """PSI over categories; a category missing from either side gets share EPS."""
    cats = sorted(set(ref) | set(cur))
    p = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    q = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def ks_statistic(a: FloatArray, b: FloatArray) -> float:
    """Largest gap between the two empirical CDFs, checked at every observed value. a (n,), b (m,) -> scalar."""
    grid = np.union1d(a, b)
    Fa = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    Fb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.abs(Fa - Fb).max())


print(f"hand example: mine KS {ks_statistic(a_small, b_small):.4f}, scipy {stats.ks_2samp(a_small, b_small).statistic:.4f}")
for wk in (1, 4):
    ref_h, cur_h = reference["hours_per_week"].to_numpy(float), weeks[wk]["hours_per_week"].to_numpy(float)
    mine, theirs = ks_statistic(ref_h, cur_h), stats.ks_2samp(ref_h, cur_h)
    np.testing.assert_allclose(mine, theirs.statistic, rtol=1e-12)
    print(f"hours_per_week, week {wk}: KS mine {mine:.4f} = scipy {theirs.statistic:.4f} (p = {theirs.pvalue:.2g}); "
          f"PSI {psi_numeric(ref_h, cur_h):.4f}")
print("KS from scratch matches scipy.stats.ks_2samp: OK")
for wk in (1, 7):
    table = pd.crosstab(np.r_[np.zeros(len(reference)), np.ones(WINDOW)],
                        pd.concat([reference["occupation"], weeks[wk]["occupation"]]).to_numpy())
    chi2, p_value, dof, _ = stats.chi2_contingency(table)
    print(f"occupation, week {wk}: chi-square {chi2:.1f} on {dof} df (p = {p_value:.2g}); "
          f"PSI {psi_categorical(reference['occupation'], weeks[wk]['occupation']):.4f}")

# %%
# Many features, many tests: false alarms on data that did not drift, and two fixes.
section("false alarms: 30 features, no drift")
N_FEATURES, ALPHA = 30, 0.05
any_raw = any_bonf = any_psi = 0
for _ in range(N_TRIALS):
    ref_sim = rng.standard_normal((N_REF, N_FEATURES))  # (3000, 30), same distribution...
    cur_sim = rng.standard_normal((WINDOW, N_FEATURES))  # (1500, 30) ...so every alarm is false
    pvals = np.array([stats.ks_2samp(ref_sim[:, j], cur_sim[:, j]).pvalue for j in range(N_FEATURES)])
    psis = np.array([psi_numeric(ref_sim[:, j], cur_sim[:, j]) for j in range(N_FEATURES)])
    any_raw += (pvals < ALPHA).any()
    any_bonf += (pvals < ALPHA / N_FEATURES).any()
    any_psi += (psis >= 0.25).any()
print(f"{N_TRIALS} simulated weeks, {N_FEATURES} undrifted features, KS at alpha = {ALPHA}:")
print(f"  weeks with at least one alarm: {any_raw / N_TRIALS:.3f} (theory 1 - 0.95^30 = {1 - 0.95**30:.3f})")
print(f"  with Bonferroni (alpha / 30 = {ALPHA / N_FEATURES:.4f}): {any_bonf / N_TRIALS:.3f}")
print(f"  with the rule PSI >= 0.25: {any_psi / N_TRIALS:.3f}")
big_ref, big_cur = rng.standard_normal(50_000), rng.standard_normal(50_000) + 0.05
print(f"a 0.05-standard-deviation shift with 50,000 rows a side: KS p = {stats.ks_2samp(big_ref, big_cur).pvalue:.1g}, "
      f"PSI = {psi_numeric(big_ref, big_cur):.4f} (significant, but too small to act on)")

# %%
# The monitor: one function that compares a window with the reference and returns a report and alerts.
section("the monitor: inputs, predictions, delayed labels")
CAT_IDX = list(range(len(NUMERIC), len(X_COLS)))
model = Pipeline([
    ("encode", ColumnTransformer([("num", "passthrough", NUMERIC),
                                  ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                                   CATEGORICAL)])),
    ("model", HistGradientBoostingClassifier(categorical_features=CAT_IDX, random_state=SEED)),
]).fit(train[X_COLS], train["income"])
ref_scores = model.predict_proba(reference[X_COLS])[:, 1]


def auc_with_ci(y: FloatArray, s: FloatArray, n_boot: int, gen: np.random.Generator) -> tuple[float, float, float]:
    """ROC AUC and a 95% percentile bootstrap interval (A6.2). y, s (n,) -> (auc, low, high)."""
    boots = []
    for _ in range(n_boot):
        i = gen.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():  # a resample needs both classes
            boots.append(roc_auc_score(y[i], s[i]))
    return float(roc_auc_score(y, s)), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


ref_auc = auc_with_ci(reference["income"].to_numpy(), ref_scores, N_BOOT, np.random.default_rng(SEED))
print(f"model trained on {N_TRAIN:,} rows; reference AUC {ref_auc[0]:.3f} [{ref_auc[1]:.3f}, {ref_auc[2]:.3f}]")
PSI_WARN, PSI_ALERT = 0.10, 0.25


def monitor(reference: pd.DataFrame, window: pd.DataFrame) -> dict[str, Any]:
    """Compare one production window with the reference. -> per-feature drift, prediction drift, alerts."""
    rows, alerts = [], []
    d = len(X_COLS)
    for col in X_COLS:
        if col in NUMERIC:
            psi = psi_numeric(reference[col].to_numpy(float), window[col].to_numpy(float))
            p = stats.ks_2samp(reference[col], window[col]).pvalue
        else:
            psi = psi_categorical(reference[col], window[col])
            table = pd.crosstab(np.r_[np.zeros(len(reference)), np.ones(len(window))],
                                pd.concat([reference[col], window[col]]).to_numpy())
            p = stats.chi2_contingency(table)[1]
        rows.append({"feature": col, "psi": psi, "p": p})
        # Alert only when the change is both real (Bonferroni over d features) and big enough to matter (PSI).
        if psi >= PSI_ALERT and p < 0.05 / d:
            alerts.append(f"ALERT {col}: PSI {psi:.2f}")
        elif psi >= PSI_WARN and p < 0.05 / d:
            alerts.append(f"warn {col}: PSI {psi:.2f}")
        unseen = set(window[col]) - set(reference[col]) if col in CATEGORICAL else set()
        share = window[col].isin(unseen).mean() if unseen else 0.0
        if share > 0.01:
            alerts.append(f"ALERT {col}: {share:.0%} unseen categories")
    scores = model.predict_proba(window[X_COLS])[:, 1]
    score_psi = psi_numeric(ref_scores, scores)
    if score_psi >= PSI_ALERT:
        alerts.append(f"ALERT prediction PSI {score_psi:.2f}")
    return {"features": pd.DataFrame(rows), "score_psi": score_psi, "scores": scores,
            "positive_rate_pred": float((scores >= 0.5).mean()), "alerts": alerts}


reports = {k: monitor(reference, w) for k, w in weeks.items()}
perf: dict[int, tuple[float, float, float]] = {}
print("week  largest feature PSI   pred. PSI   AUC, labels 2 weeks late (95% CI)  alerts and warnings")
for k in range(1, N_WEEKS + 1):
    r = reports[k]
    top = r["features"].sort_values("psi", ascending=False).iloc[0]
    # At week k we know the labels of week k - LABEL_DELAY: performance monitoring always looks back.
    lab_wk = k - LABEL_DELAY
    perf_txt = ""
    if lab_wk >= 1:
        perf[lab_wk] = auc_with_ci(weeks[lab_wk]["income"].to_numpy(), reports[lab_wk]["scores"], N_BOOT,
                                   np.random.default_rng(SEED + lab_wk))
        auc, lo, hi = perf[lab_wk]
        flag = " <" if hi < ref_auc[1] else ""
        perf_txt = f"week {lab_wk:2d}: {auc:.3f} [{lo:.3f}, {hi:.3f}]{flag}"
        if flag:
            r["alerts"].append(f"ALERT AUC of week {lab_wk} below the reference interval")
    print(f"{k:4d}  {top['psi']:5.3f} {top['feature']:15s} {r['score_psi']:5.3f}   "
          f"{perf_txt:32s} {'; '.join(r['alerts']) or '-'}")
for k in range(N_WEEKS - LABEL_DELAY + 1, N_WEEKS + 1):  # the last weeks' labels arrive after the report
    perf[k] = auc_with_ci(weeks[k]["income"].to_numpy(), reports[k]["scores"], N_BOOT,
                          np.random.default_rng(SEED + k))
missed = [k for k in sorted(CONCEPT_WEEKS) if not any(("PSI" in a or "unseen" in a) and a.startswith("ALERT")
                                                     for a in reports[k]["alerts"])]
print(f"concept-drift weeks {sorted(CONCEPT_WEEKS)}: input and prediction alerts raised in "
      f"{len(CONCEPT_WEEKS) - len(missed)} of {len(CONCEPT_WEEKS)}; "
      f"AUC on their labels {', '.join(f'{perf[k][0]:.3f}' for k in sorted(CONCEPT_WEEKS))}")

# %%
# Key plot: input drift and performance, week by week, with the injected changes shaded.
fig, axes = plt.subplots(2, 1, figsize=(8, 6), dpi=120, sharex=True)
wk = np.arange(1, N_WEEKS + 1)
for ax in axes:
    for weeks_set, color, label in ((MEAN_SHIFT_WEEKS, "tab:orange", "mean shift"),
                                    (NEW_CATEGORY_WEEKS, "tab:purple", "new category"),
                                    (CONCEPT_WEEKS, "tab:red", "concept drift")):
        for j, k in enumerate(sorted(weeks_set)):
            ax.axvspan(k - 0.5, k + 0.5, color=color, alpha=0.15, label=label if j == 0 else None)
max_psi = [reports[k]["features"]["psi"].max() for k in wk]
axes[0].plot(wk, max_psi, marker="o", label="largest feature PSI")
axes[0].plot(wk, [reports[k]["score_psi"] for k in wk], marker="s", linestyle="--", label="prediction PSI")
axes[0].axhline(PSI_ALERT, color="gray", linestyle=":", label="alert threshold 0.25")
axes[0].set_ylabel("PSI")
axes[0].set_title("Inputs: the new category alerts, the mean shift only warns, concept drift is invisible")
axes[0].legend(loc="upper left", fontsize=7, ncol=2)
aucs = np.array([perf[k] for k in wk])
axes[1].errorbar(wk, aucs[:, 0], yerr=[aucs[:, 0] - aucs[:, 1], aucs[:, 2] - aucs[:, 0]], marker="o", capsize=3,
                 label="weekly AUC, 95% bootstrap CI")
axes[1].axhspan(ref_auc[1], ref_auc[2], color="gray", alpha=0.25, label="reference AUC interval")
axes[1].set_ylabel("ROC AUC (labels 2 weeks late)")
axes[1].set_xlabel("production week")
axes[1].set_xticks(wk)
axes[1].set_title("Only delayed labels reveal the concept drift")
axes[1].legend(loc="lower left", fontsize=7)
fig.tight_layout()
fig.savefig(IMG / "j2_2_drift_vs_performance.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
section("key plot")
print("saved lessons/J/img/j2_2_drift_vs_performance.png")

# %%
# Try this (not graded):
# - Set LABEL_DELAY = 6: how many weeks of a broken model go unnoticed now?
# - Shift hours_per_week by +2 instead of +8: which test notices, KS or PSI? Which one should alert?
# - Make capital_gain drift (multiply by 3): does the model's AUC change? Is that drift worth an alert?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
