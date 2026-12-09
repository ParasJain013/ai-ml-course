# %% [markdown]
# # J1.4 Prompt versus RAG versus fine-tune — lab
# Lesson: lessons/J/j1_4_prompt_rag_finetune.md
# Run: uv run python labs/J/j1_3_lora_qlora.py            (first: it trains and saves the LoRA adapter this lab uses)
#      uv run python labs/J/j1_4_prompt_rag_finetune.py   (CPU, defaults: ~3 min; uses data/banking77/ and
#      SmolLM2-135M-Instruct from the Hugging Face cache, both fetched by J1.3)
# GPU: no (GPU_SCALE runs the same comparison on a larger model and eval set on a Colab/Kaggle T4)
# This is a decision lab. It measures five ways to solve one task on this laptop, prices them, and finds the
# break-even volume. After P9 M2, put your own P7/P9 numbers in MY_OPTIONS (last cells) and re-run.

# %%
from __future__ import annotations

import json
import logging
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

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
import torch
import torch.nn as nn

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
from peft import PeftModel  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
logging.getLogger("transformers").setLevel(logging.ERROR)
sys.stdout.reconfigure(encoding="utf-8")

FloatArray = npt.NDArray[np.float64]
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
OUT = ROOT / "outputs" / "j1_4"  # scratch figures and trl output, gitignored
IMG = ROOT / "lessons" / "J" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: a T4 on Colab/Kaggle, a 0.5B instruct model, 30 eval messages per intent, a longer fine-tune.
GPU_SCALE = False
MODEL = "Qwen/Qwen2.5-0.5B-Instruct" if GPU_SCALE else "HuggingFaceTB/SmolLM2-135M-Instruct"  # VERIFY
REVISIONS = {"HuggingFaceTB/SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
             "Qwen/Qwen2.5-0.5B-Instruct": "main"}  # pin a commit on your GPU run
N_TRAIN_PER_INTENT = 150 if GPU_SCALE else 40
N_EVAL_PER_INTENT = 30 if GPU_SCALE else 10
N_TIMED = 12  # requests timed one at a time per option, for p50/p95 latency
K_RETRIEVED = 6  # labelled examples retrieved per request in the RAG option
ADAPTER = ROOT / "outputs" / "j1_3" / "adapter"  # written by labs/J/j1_3_lora_qlora.py
if not (ADAPTER / "train_info.json").exists():
    sys.exit("Run labs/J/j1_3_lora_qlora.py first: it trains the LoRA adapter this lab compares against.")
TRAIN_INFO = json.loads((ADAPTER / "train_info.json").read_text(encoding="utf-8"))
N_BOOT = 10_000
# Prices. Illustrative, NOT any provider's list price: VERIFY (as of 2026-12) before quoting a number.
PRICE = {"api_in": 0.25, "api_out": 1.25,  # US$ per million tokens: I4.3's "small" tier
         "box_hour": 0.20,  # US$ per hour for a small CPU cloud instance that could host the 135M model
         "gpu_hour": 0.50}  # US$ per hour for a T4-class GPU, for the one-off fine-tuning cost
EVAL_RUNS_PER_RETRAIN = 3  # the fine-tune's fixed cost includes training plus this many eval runs
torch.set_num_threads(4)
print(f"~ torch {torch.__version__}, device {DEVICE}, model {MODEL}")

# %%
section("data: one task, five ways to solve it")
INTENTS = {  # the six Banking77 intents from I1.2, with the descriptions the prompts use
    "card_arrival": "the customer is waiting for a new card to arrive",
    "lost_or_stolen_card": "the customer's card was lost or stolen",
    "exchange_rate": "questions about exchange rates or currency conversion",
    "top_up_failed": "adding money to the account (a top-up) did not work",
    "cash_withdrawal_charge": "a fee for taking cash out of an ATM",
    "card_payment_fee_charged": "a fee for paying with the card",
}
BANK = DATA / "banking77" / "train.csv"
if not BANK.exists():
    BANK.parent.mkdir(parents=True, exist_ok=True)
    url = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv"
    BANK.write_bytes(httpx.get(url, timeout=60, follow_redirects=True).raise_for_status().content)
    print(f"downloaded {url} (Banking77, Casanueva et al., 2020; CC BY 4.0, VERIFY)")
bank = pd.read_csv(BANK)
bank = bank[bank["category"].isin(INTENTS)].drop_duplicates("text").sample(frac=1.0, random_state=SEED)
groups = {c: g for c, g in bank.groupby("category")}
train_df = pd.concat([g.iloc[:N_TRAIN_PER_INTENT] for g in groups.values()]).sample(frac=1.0, random_state=SEED)
eval_df = pd.concat([g.iloc[N_TRAIN_PER_INTENT:N_TRAIN_PER_INTENT + N_EVAL_PER_INTENT] for g in groups.values()])
shots = pd.concat([g.iloc[:1] for g in groups.values()])  # one fixed example per intent, from the training rows
print(f"{len(train_df)} labelled training messages, {len(eval_df)} held-out eval messages, {len(INTENTS)} intents")
y_eval = eval_df["category"].to_numpy()

# %%
# Worked example by hand: cost per 1,000 requests, and when a fine-tune's fixed cost pays for itself.
section("worked example by hand")


def cost_per_request_api(t_in: float, t_out: float, c_in: float, c_out: float) -> float:
    """US$ for one request on a per-token API (prices per million tokens)."""
    return (t_in * c_in + t_out * c_out) / 1e6


few = cost_per_request_api(600, 5, 0.25, 1.25)
ft = cost_per_request_api(80, 5, 0.25, 1.25)
fixed = 20.0
print(f"few-shot: (600 x 0.25 + 5 x 1.25) / 1e6 = ${few:.8f} per request = ${1000 * few:.4f} per 1,000")
print(f"fine-tuned, short prompt: (80 x 0.25 + 5 x 1.25) / 1e6 = ${ft:.8f} per request = ${1000 * ft:.4f} per 1,000")
print(f"fixed cost of the fine-tune ${fixed:.0f}: break-even N* = {fixed:.0f} / ({few:.8f} - {ft:.8f}) = "
      f"{fixed / (few - ft):,.0f} requests")
print(f"at 2,000 requests a day that is {fixed / (few - ft) / 2000:.0f} days")
print(f"self-hosted: a $0.20/hour box serving 2 requests/s costs 0.20 / (2 x 3600) x 1000 = "
      f"${0.20 / (2 * 3600) * 1000:.4f} per 1,000 (if it is kept busy)")

# %%
# Option 1, no LLM at all: TF-IDF + logistic regression (B2.1), the baseline every LLM option must beat.
section("option 1: TF-IDF + logistic regression")
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=10, max_iter=2000))
clf.fit(train_df["text"], train_df["category"])
pred_tfidf = clf.predict(eval_df["text"])
t = time.perf_counter()
for text in eval_df["text"].iloc[:N_TIMED]:
    clf.predict([text])
lat_tfidf = [(time.perf_counter() - t) / N_TIMED] * N_TIMED
print(f"accuracy {np.mean(pred_tfidf == y_eval):.3f}")
print(f"~ {1000 * lat_tfidf[0]:.2f} ms per request")

# %%
# Options 2-4: one small instruct model, three ways to prompt it. Option 5: the same model after a LoRA fine-tune.
section("options 2-4: zero-shot, few-shot and retrieved examples (RAG) on one small model")
tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISIONS[MODEL])
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISIONS[MODEL], dtype=torch.float32).to(DEVICE)
LABELS_TEXT = "\n".join(f"- {name}: {desc}" for name, desc in INTENTS.items())
SYSTEM_LONG = ("Classify the customer's banking message into exactly one intent.\nIntents:\n" + LABELS_TEXT +
               "\nAnswer with the intent name only.")
SYSTEM_SHORT = TRAIN_INFO["system"]  # the fine-tune's prompt from J1.3: short, the label set is in the weights
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(train_df["text"])
train_vecs = vec.transform(train_df["text"])


def retrieve(text: str, k: int = K_RETRIEVED) -> pd.DataFrame:
    """The k most similar labelled training messages (TF-IDF cosine): RAG over the training set."""
    sims = (train_vecs @ vec.transform([text]).T).toarray().ravel()  # (n_train,)
    return train_df.iloc[np.argsort(-sims, kind="stable")[:k]]


def messages(option: str, text: str) -> list[dict[str, str]]:
    """Build the chat for one request under one option."""
    if option == "fine-tuned":
        return [{"role": "system", "content": SYSTEM_SHORT}, {"role": "user", "content": text}]
    msgs = [{"role": "system", "content": SYSTEM_LONG}]
    examples = {"zero-shot": shots.iloc[:0], "few-shot": shots, "RAG examples": retrieve(text)}[option]
    for r in examples.itertuples():
        msgs += [{"role": "user", "content": r.text}, {"role": "assistant", "content": r.category}]
    return msgs + [{"role": "user", "content": text}]


def prompt_text(option: str, text: str) -> str:
    return tok.apply_chat_template(messages(option, text), tokenize=False, add_generation_prompt=True)


def parse(output: str) -> str | None:
    """Exact label, or the one label the output mentions, else None (counted wrong)."""
    out = output.strip().strip("`'\".:").lower()
    if out in INTENTS:
        return out
    found = [name for name in INTENTS if name in output.lower()]
    return found[0] if len(found) == 1 else None


@torch.no_grad()
def run_option(m: nn.Module, option: str) -> dict[str, object]:
    """Predict every eval message (batched, for accuracy), then time N_TIMED requests one at a time."""
    m.eval()
    tok.padding_side = "left"
    prompts = [prompt_text(option, x) for x in eval_df["text"]]
    preds, out_tokens = [], []
    for i in range(0, len(prompts), 16):
        enc = tok(prompts[i: i + 16], return_tensors="pt", padding=True).to(DEVICE)
        gen = m.generate(**enc, do_sample=False, max_new_tokens=10, pad_token_id=tok.pad_token_id)
        new = gen[:, enc.input_ids.shape[1]:]
        for row in new.tolist():
            row = row[: row.index(tok.eos_token_id) + 1] if tok.eos_token_id in row else row
            out_tokens.append(len(row))
            preds.append(parse(tok.decode(row, skip_special_tokens=True)))
    lat = []
    for p in prompts[:N_TIMED]:
        enc = tok(p, return_tensors="pt").to(DEVICE)
        t = time.perf_counter()
        m.generate(**enc, do_sample=False, max_new_tokens=10, pad_token_id=tok.pad_token_id)
        lat.append(time.perf_counter() - t)
    in_tokens = [len(tok(p).input_ids) for p in prompts]
    return {"pred": np.array(preds, dtype=object), "lat": lat, "t_in": float(np.mean(in_tokens)),
            "t_out": float(np.mean(out_tokens))}


results: dict[str, dict[str, object]] = {"TF-IDF + LR": {"pred": pred_tfidf, "lat": lat_tfidf, "t_in": 0.0,
                                                         "t_out": 0.0}}
for option in ("zero-shot", "few-shot", "RAG examples"):
    results[option] = run_option(model, option)
    res = results[option]
    print(f"{option:13s} accuracy {np.mean(res['pred'] == y_eval):.3f}, {res['t_in']:.0f} tokens in, "
          f"{res['t_out']:.1f} out per request; unparseable {np.sum(res['pred'] == None)}")  # noqa: E711
q = eval_df["text"].iloc[0]
print(f"RAG for {q!r}: retrieved labels {retrieve(q)['category'].tolist()}")

# %%
section("option 5: the same model with J1.3's LoRA adapter")
assert TRAIN_INFO["model"] == MODEL and TRAIN_INFO["n_train_per_intent"] == N_TRAIN_PER_INTENT, TRAIN_INFO
train_seconds = TRAIN_INFO["seconds"]
print(f"adapter from J1.3: {TRAIN_INFO['steps']} steps x {TRAIN_INFO['batch']} examples of the same "
      f"{len(train_df)} training messages, system prompt {SYSTEM_SHORT!r}")
print(f"~ it took {train_seconds:.0f} s to train on {TRAIN_INFO['device']}")
ft_model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload()  # merged: the base model's speed (J1.3)
results["fine-tuned"] = run_option(ft_model, "fine-tuned")
res = results["fine-tuned"]
print(f"fine-tuned    accuracy {np.mean(res['pred'] == y_eval):.3f}, {res['t_in']:.0f} tokens in, "
      f"{res['t_out']:.1f} out per request; unparseable {np.sum(res['pred'] == None)}")  # noqa: E711

# %%
# Quality with bootstrap confidence intervals (A6.2), all options on the same eval messages.
section("quality: accuracy with 95% bootstrap intervals")


def bootstrap_ci(correct: npt.NDArray[np.bool_], n_boot: int = N_BOOT) -> tuple[float, float]:
    """Percentile interval for the mean of a 0/1 vector, resampling eval items with replacement."""
    idx = np.random.default_rng(SEED).integers(0, len(correct), size=(n_boot, len(correct)))  # (n_boot, n)
    means = correct[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


acc: dict[str, tuple[float, float, float]] = {}
for name, res in results.items():
    correct = np.asarray(res["pred"] == y_eval, dtype=bool)
    lo, hi = bootstrap_ci(correct)
    acc[name] = (float(correct.mean()), lo, hi)
    print(f"{name:13s} {correct.mean():.3f}  [{lo:.3f}, {hi:.3f}]")
for other in ("few-shot", "TF-IDF + LR"):
    diff = (results["fine-tuned"]["pred"] == y_eval).astype(float) - (results[other]["pred"] == y_eval)
    lo, hi = bootstrap_ci(diff.astype(float))  # paired: the same items resampled for both options
    print(f"fine-tuned minus {other}, paired: {diff.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]")

# %%
# Cost per 1,000 requests from measured inputs, two ways: on a per-token API, and self-hosted on a CPU box.
section("cost per 1,000 requests")


@dataclass
class Option:
    name: str
    t_in: float  # mean prompt tokens per request
    t_out: float  # mean output tokens per request
    p50: float  # median latency, s, measured one request at a time
    p95: float
    fixed: float = 0.0  # one-off cost, US$ (training and evals for a fine-tune)


def cost_per_1k(o: Option, hosting: str) -> float:
    """US$ per 1,000 requests. api: tokens x price. self: box price / measured throughput (one request at a time)."""
    if hosting == "api":
        return 1000 * cost_per_request_api(o.t_in, o.t_out, PRICE["api_in"], PRICE["api_out"])
    requests_per_hour = 3600 / o.p50  # a busy box doing one request at a time; batching would raise this (J2.1)
    return 1000 * PRICE["box_hour"] / requests_per_hour


TRAIN_PRICE = PRICE["gpu_hour"] if TRAIN_INFO["device"] == "cuda" else PRICE["box_hour"]  # where J1.3 trained
fixed_ft = TRAIN_PRICE * train_seconds / 3600 * (1 + EVAL_RUNS_PER_RETRAIN)  # train once, eval a few times
options = [Option(n, r["t_in"], r["t_out"], float(np.median(r["lat"])), float(np.quantile(r["lat"], 0.95)),
                  fixed_ft if n == "fine-tuned" else 0.0) for n, r in results.items()]
print(f"{'option':13s} {'tokens in':>9s} {'p50 s':>6s} {'p95 s':>6s} {'API $/1k':>9s} {'self-host $/1k':>14s}")
for o in options:
    print(f"~ {o.name:13s} {o.t_in:9.0f} {o.p50:6.3f} {o.p95:6.3f} {cost_per_1k(o, 'api'):9.4f} "
          f"{cost_per_1k(o, 'self'):14.4f}")
print(f"~ fine-tune fixed cost: {train_seconds:.0f} s of training x {1 + EVAL_RUNS_PER_RETRAIN} (train + evals) at "
      f"${TRAIN_PRICE}/h = ${fixed_ft:.4f}")
opt = {o.name: o for o in options}
few_api, ft_api = cost_per_1k(opt["few-shot"], "api") / 1000, cost_per_1k(opt["fine-tuned"], "api") / 1000
print(f"tokens in per request: few-shot {opt['few-shot'].t_in:.0f} vs fine-tuned {opt['fine-tuned'].t_in:.0f} "
      f"({opt['few-shot'].t_in / opt['fine-tuned'].t_in:.1f}x): the prompt carries what the weights do not")

# %%
# Break-even volume and the Pareto front (quality up, cost down).
section("break-even volume and the Pareto front")
fixed_realistic = 20.0  # a real P9-size run: ~1 GPU hour + evals + engineer time excluded; VERIFY with your P9


def break_even(fixed_cost: float, per_req_a: float, per_req_b: float) -> float:
    """Requests after which option b (fixed cost, cheaper per request) beats option a. inf if b is never cheaper."""
    return fixed_cost / (per_req_a - per_req_b) if per_req_a > per_req_b else float("inf")


print(f"API pricing, per request: few-shot ${few_api:.8f}, fine-tuned ${ft_api:.8f}")
print(f"~ break-even with this lab's fixed cost (${fixed_ft:.4f}): {break_even(fixed_ft, few_api, ft_api):,.0f} requests")
print(f"break-even with a P9-size fixed cost (${fixed_realistic:.0f}): "
      f"{break_even(fixed_realistic, few_api, ft_api):,.0f} requests")


def pareto(points: list[tuple[str, float, float]]) -> list[str]:
    """Names on the front: sort by cost, keep each option more accurate than every cheaper one."""
    front, best_acc = [], -1.0
    for name, cost, a in sorted(points, key=lambda p: (p[1], -p[2])):
        if a > best_acc:
            front.append(name)
            best_acc = a
    return front


api_points = [(o.name, cost_per_1k(o, "api") if o.name != "TF-IDF + LR" else cost_per_1k(o, "self"), acc[o.name][0])
              for o in options]
print(f"Pareto front (API prices; TF-IDF self-hosted): {pareto(api_points)}")
print(f"Pareto front of the LLM options only: {pareto([p for p in api_points if p[0] != 'TF-IDF + LR'])}")

# %%
# Your numbers. After P9 M2 (and with P7's cost report from I4.3), replace these placeholders and re-run.
section("your P7/P9 numbers (placeholders until P9 M2)")
MY_OPTIONS: list[tuple[str, float, float, float, float]] = [
    # (name, accuracy, ci_low, ci_high, cost per 1,000 requests in US$): from your P9 REPORT.md and I4.3 cost report
]
if MY_OPTIONS:
    print(f"Pareto front of your options: {pareto([(n, c, a) for n, a, _, _, c in MY_OPTIONS])}")
else:
    print("MY_OPTIONS is empty: fill it in after P9 M2 and re-run this cell")

# %%
# The decision framework as code: the questions in the lesson, in order.
section("the decision framework")


def recommend(knowledge_missing: bool, behaviour_missing: bool, spec_and_evals_exist: bool,
              knowledge_changes_often: bool, labelled_examples: int, monthly_requests: int,
              latency_budget_s: float) -> list[str]:
    """Return the recommended steps, in order, with the reason for each."""
    steps = []
    if not spec_and_evals_exist:
        return ["write the spec and an eval set first (I1.2, I2.4): without them no option can be compared"]
    steps.append("baseline: the best prompt you can write, measured on the eval set")
    if labelled_examples >= 100:
        steps.append("classical baseline (TF-IDF + logistic regression, B2.1): with labelled data it may already be "
                     "good enough at almost no cost")
    if knowledge_missing:
        steps.append("RAG: the model lacks facts" + (" that change often; retrieval updates without retraining"
                                                     if knowledge_changes_often else ""))
    if behaviour_missing:
        if labelled_examples < 200:
            steps.append("few-shot or retrieved examples first: too few labelled examples to fine-tune well")
        elif monthly_requests > 100_000 or latency_budget_s < 0.5:
            steps.append("fine-tune (LoRA/QLoRA): the format/behaviour is missing, there is enough data, and volume "
                         "or latency makes a long prompt expensive")
        else:
            steps.append("try few-shot/retrieved examples; fine-tune only if the eval gap stays and volume grows")
    return steps


cases = {"support-ticket classifier, 2M requests/month": dict(
             knowledge_missing=False, behaviour_missing=True, spec_and_evals_exist=True, knowledge_changes_often=False,
             labelled_examples=5_000, monthly_requests=2_000_000, latency_budget_s=0.3),
         "internal policy Q&A, docs change weekly": dict(
             knowledge_missing=True, behaviour_missing=False, spec_and_evals_exist=True, knowledge_changes_often=True,
             labelled_examples=0, monthly_requests=20_000, latency_budget_s=3.0),
         "'make the chatbot better', no eval set": dict(
             knowledge_missing=True, behaviour_missing=True, spec_and_evals_exist=False, knowledge_changes_often=False,
             labelled_examples=50, monthly_requests=50_000, latency_budget_s=2.0)}
for case, kwargs in cases.items():
    print(f"{case}:")
    for i, step in enumerate(recommend(**kwargs), 1):
        print(f"  {i}. {step}")

# %%
# Key plot: quality with CIs against cost per 1,000 requests (log scale), Pareto front joined.
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
markers = ["o", "s", "^", "D", "P"]
for (name, cost, a), mk in zip(api_points, markers):
    _, lo, hi = acc[name]
    ax.errorbar(cost, a, yerr=[[a - lo], [hi - a]], fmt=mk, capsize=3, ms=7, label=name)
front = pareto(api_points)
for name, cost, a in api_points:
    if name in front:  # ring the options on the Pareto front (one point draws no line)
        ax.plot(cost, a, "o", ms=16, mfc="none", mec="gray", lw=1)
ax.plot([], [], "o", ms=10, mfc="none", mec="gray", label="on the Pareto front")
ax.set_xscale("log")
ax.set_xlabel("US$ per 1,000 requests (log scale; illustrative API prices, TF-IDF on a CPU box)")
ax.set_ylabel(f"accuracy on {len(eval_df)} held-out messages (95% CI)")
ax.set_ylim(0, 1.05)
top = max(api_points, key=lambda p: p[2])
cheap = min(api_points, key=lambda p: p[1])
front_text = " and ".join(front) + (" alone" if len(front) == 1 else "")
ax.set_title(f"Most accurate: {top[0]} ({top[2]:.2f}); cheapest: {cheap[0]}; Pareto front: {front_text}",
             fontsize=10)
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(IMG / "j1_4_quality_vs_cost.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
section("key plot")
print("saved lessons/J/img/j1_4_quality_vs_cost.png")

# %%
# Try this (not graded):
# - Raise K_RETRIEVED to 12: does RAG catch up with the fine-tune, and what happens to tokens in?
# - Halve the training data for both TF-IDF and the fine-tune: which degrades faster?
# - Set PRICE["box_hour"] to a GPU price and p50 to a hosted model's latency: does self-hosting still win?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
