# %% [markdown]
# # I1.2 Prompting — lab
# Lesson: lessons/I/i1_2_prompting.md
# Run: uv run python labs/I/i1_2_prompting.py   (CPU, defaults: ~4 min; downloads 0.8 MB of Banking77 into
#      data/banking77/ and SmolLM2-360M-Instruct, ~720 MB, into the Hugging Face cache on first use)
# GPU: no
# Backend: LLM_BACKEND=local (default, SmolLM2-360M-Instruct in-process), api (the real API, ANTHROPIC_API_KEY in
#          .env), or replay (re-read the responses recorded by an earlier local run; free, deterministic, seconds).

# %%
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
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
import torch
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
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
OUT = ROOT / "outputs" / "i1_2"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "I" / "img"  # the lesson's key plot, committed
PROMPTS = ROOT / "labs" / "I" / "prompts"  # versioned prompt files, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


def load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from .env into os.environ (never overwrites a variable already set)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv(ROOT / ".env")

# %%
# GPU_SCALE: the syllabus sizes (50 dev / 150 test) with the 1.7B instruct model on a free T4.
GPU_SCALE = False
BACKEND = os.environ.get("LLM_BACKEND", "local")  # local | api | replay
N_DEV, N_TEST = (50, 150) if GPU_SCALE or BACKEND == "api" else (30, 50)
LOCAL_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct" if GPU_SCALE else "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISIONS = {"HuggingFaceTB/SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951"}
API_MODEL = os.environ.get("LLM_MODEL", "claude-haiku-5-5")  # VERIFY (as of 2026-12)
INTENTS = {  # six Banking77 intents, two of them easy to confuse (both are about fees)
    "card_arrival": "the customer is waiting for a new card to arrive",
    "lost_or_stolen_card": "the customer's card was lost or stolen",
    "exchange_rate": "questions about exchange rates or currency conversion",
    "top_up_failed": "adding money to the account (a top-up) did not work",
    "cash_withdrawal_charge": "a fee for taking cash out of an ATM",
    "card_payment_fee_charged": "a fee for paying with the card",
}
VERSIONS = ["intent_v1_bare", "intent_v2_instructions", "intent_v3_fewshot", "intent_v4_system_turns",
            "intent_v5_reasoning"]
MAX_TOKENS = {"intent_v5_reasoning": 32}  # reasoning needs room; the others answer in a few tokens
N_BOOT = 10_000
torch.set_num_threads(8)
print(f"~ backend {BACKEND}, model {LOCAL_MODEL if BACKEND != 'api' else API_MODEL}, torch {torch.__version__}")

# %%
# Data: Banking77 (Casanueva et al., 2020; CC BY 4.0, VERIFY (as of 2026-12)), six intents, a fixed split.
section("data")
BANK = DATA / "banking77" / "train.csv"
if not BANK.exists():
    BANK.parent.mkdir(parents=True, exist_ok=True)
    url = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv"
    BANK.write_bytes(httpx.get(url, timeout=60, follow_redirects=True).raise_for_status().content)
    print(f"downloaded {url}")
df = pd.read_csv(BANK)
df = df[df["category"].isin(INTENTS)].drop_duplicates("text").reset_index(drop=True)
order = rng.permutation(len(df))
df = df.iloc[order].reset_index(drop=True)
# 200 evaluation rows (about 33 per intent), split 50 dev / 150 test; one example per intent for the few-shot
# prompts; everything else is the pool a supervised baseline may train on.
eval_idx = np.concatenate([np.flatnonzero(df["category"] == c)[:34] for c in INTENTS])[:200]
shot_idx = np.array([np.flatnonzero(df["category"] == c)[34] for c in INTENTS])
pool_idx = np.setdiff1d(np.arange(len(df)), np.concatenate([eval_idx, shot_idx]))
eval_idx = rng.permutation(eval_idx)
dev_all, test_all = df.iloc[eval_idx[:50]], df.iloc[eval_idx[50:200]]
dev, test = dev_all.iloc[:N_DEV], test_all.iloc[:N_TEST]
shots, pool = df.iloc[shot_idx], df.iloc[pool_idx]
print(f"Banking77 rows for these 6 intents: {len(df)} -> dev {len(dev_all)} / test {len(test_all)} / "
      f"few-shot examples {len(shots)} / pool {len(pool)}")
print(f"this run uses dev {len(dev)} and test {len(test)} rows ({BACKEND} backend)")
print(f"test label counts: {test['category'].value_counts().sort_index().to_dict()}")
print(f"dev row 0: {dev.iloc[0]['text']!r} -> {dev.iloc[0]['category']}")
split_file = DATA / "banking77" / "i1_2_split.json"  # the pytest gate below reads the same dev rows
split_file.write_text(json.dumps({"dev": dev[["text", "category"]].to_dict("records"),
                                  "shots": shots[["text", "category"]].to_dict("records")}, indent=1),
                      encoding="utf-8")

# %%
# Worked example by hand: accuracy, a bootstrap interval, and a paired comparison on 10 items.
section("worked example by hand")
a = np.array([1, 1, 0, 1, 1, 1, 0, 1, 1, 0])  # prompt A right (1) or wrong (0) on items 1..10
b = np.array([1, 0, 0, 1, 1, 0, 0, 1, 0, 0])  # prompt B on the same items
print(f"accuracy A = {a.sum()}/10 = {a.mean():.1f}, B = {b.sum()}/10 = {b.mean():.1f}")
pick = np.array([2, 2, 5, 9, 0, 1, 7, 7, 3, 6])  # one bootstrap resample of item indices (0-based)
print(f"one resample of items {(pick + 1).tolist()} -> A right on {a[pick].tolist()} -> accuracy {a[pick].mean():.1f}")
se = np.sqrt(a.mean() * (1 - a.mean()) / 10)
print(f"normal approximation: SE = sqrt(0.7 x 0.3 / 10) = {se:.3f}; 95% interval 0.7 +/- 1.96 x {se:.3f} = "
      f"[{0.7 - 1.96 * se:.2f}, {0.7 + 1.96 * se:.2f}]")
n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
print(f"discordant items: A right & B wrong = {n10}, A wrong & B right = {n01}; items both got right or wrong "
      f"say nothing about which prompt is better")
print(f"exact McNemar p-value = P(Binomial({n10 + n01}, 0.5) >= {n10}) x 2 = {2 * 0.5 ** 3:.3f} "
      f"(scipy: {stats.binomtest(n10, n10 + n01, 0.5).pvalue:.3f})")

# %%
# The LLM backend (copied into every I1 lab; I1.1 builds the HTTP client it condenses).
# One function, llm(), with three interchangeable backends and a cassette that records every response.


@dataclass
class Reply:
    content: list[dict[str, Any]]  # blocks: {"type": "text", "text": ...} or {"type": "tool_use", ...}
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0  # input tokens served from the prompt-prefix cache

    @property
    def text(self) -> str:
        return "".join(b["text"] for b in self.content if b["type"] == "text")


class LocalBackend:
    """A small instruct model in-process, with automatic prompt-prefix caching (a provider's prompt cache)."""

    def __init__(self, name: str) -> None:
        self.tok = AutoTokenizer.from_pretrained(name, revision=REVISIONS.get(name))
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=REVISIONS.get(name),
                                                          dtype=torch.float32).to(DEVICE).eval()
        self.eos = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.cache: list[tuple[list[int], Any]] = []  # (prompt ids, KV cache after the prompt), newest last
        self.calls = 0

    @torch.no_grad()
    def __call__(self, system: str | None, messages: list[dict[str, Any]], max_tokens: int,
                 temperature: float, stop: list[str]) -> Reply:
        chat = ([{"role": "system", "content": system}] if system else []) + [
            {"role": m["role"], "content": m["content"]} for m in messages]
        full = self.tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=True,
                                            return_dict=True)["input_ids"]
        # Reuse the KV cache of the stored prompt that shares the longest prefix with this one (at least 32 tokens),
        # cut back to the shared part; compute only the rest. Keep at least one new token to get logits from.
        best, past = 0, None
        for ids, kv in self.cache:
            n = min(len(ids), len(full) - 1)
            same = np.flatnonzero(np.array(ids[:n]) != np.array(full[:n]))
            lcp = int(same[0]) if len(same) else n
            if lcp > best:
                best, past = lcp, kv
        if best >= 32:
            past = copy.deepcopy(past)
            extra = past.get_seq_length() - best
            if extra > 0:
                past.crop(-extra)  # transformers 5: a negative count removes that many trailing tokens
        else:
            best, past = 0, None
        out = self.model(input_ids=torch.tensor([full[best:]], device=DEVICE), past_key_values=past, use_cache=True)
        self.cache.append((full, copy.deepcopy(out.past_key_values)))
        self.cache = self.cache[-4:]
        self.calls += 1
        hit = best
        gen = torch.Generator().manual_seed(SEED + self.calls)
        new: list[int] = []
        reason = "max_tokens"
        for _ in range(max_tokens):
            logits = out.logits[0, -1].float()  # (V,)
            if temperature == 0:
                nxt = int(logits.argmax())
            else:
                nxt = int(torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=gen))
            if nxt == self.eos:
                reason = "end_turn"
                break
            new.append(nxt)
            if stop and any(self.tok.decode(new).endswith(s) for s in stop):
                reason = "stop_sequence"
                break
            out = self.model(input_ids=torch.tensor([[nxt]], device=DEVICE), past_key_values=out.past_key_values,
                             use_cache=True)
        text = self.tok.decode(new, skip_special_tokens=True)
        return Reply([{"type": "text", "text": text}], reason, len(full), len(new) + (reason == "end_turn"), hit)


class APIBackend:
    """The provider's Messages API over raw HTTP (I1.1), with retries on 429, 5xx and timeouts."""

    def __init__(self, model: str) -> None:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise SystemExit("LLM_BACKEND=api needs ANTHROPIC_API_KEY (put it in .env at the repository root).")
        self.model = model
        self.http = httpx.Client(base_url="https://api.anthropic.com", timeout=httpx.Timeout(60.0, connect=5.0),
                                 headers={"x-api-key": key, "anthropic-version": "2023-06-01"})

    def __call__(self, system: str | None, messages: list[dict[str, Any]], max_tokens: int,
                 temperature: float, stop: list[str]) -> Reply:
        body: dict[str, Any] = {"model": self.model, "max_tokens": max_tokens, "messages": messages,
                                "temperature": temperature}
        if system:
            body["system"] = system
        if stop:
            body["stop_sequences"] = stop
        for attempt in range(5):
            try:
                r = self.http.post("/v1/messages", json=body)
            except httpx.TransportError:
                r = None
            if r is not None and r.status_code == 200:
                d = r.json()
                return Reply(d["content"], d["stop_reason"], d["usage"]["input_tokens"],
                             d["usage"]["output_tokens"], d["usage"].get("cache_read_input_tokens") or 0)
            if r is not None and r.status_code not in {408, 409, 429, 500, 502, 503, 504, 529}:
                raise RuntimeError(f"API error {r.status_code}: {r.text[:300]}")
            ra = r.headers.get("retry-after") if r is not None else None
            time.sleep(max(float(ra) if ra else 0.0, float(rng.uniform(0, min(8.0, 0.5 * 2**attempt)))))
        raise RuntimeError("API still failing after 5 attempts")


@dataclass
class Cassette:
    """Every request -> response, keyed by a hash of the request; `replay` reads it back instead of calling."""

    path: Path
    records: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.records[rec["key"]] = rec["reply"]

    @staticmethod
    def key(request: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:24]

    def put(self, key: str, reply: Reply) -> None:
        self.records[key] = reply.__dict__
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "reply": reply.__dict__}) + "\n")


SOURCE = "api" if BACKEND == "api" else "local"  # replay reads what the local (or api) backend recorded
CASSETTE = Cassette(DATA / "llm_cassettes" / f"i1_2_{os.environ.get('LLM_REPLAY_SOURCE', SOURCE)}.jsonl")
CASSETTE.path.parent.mkdir(parents=True, exist_ok=True)
backend = APIBackend(API_MODEL) if BACKEND == "api" else LocalBackend(LOCAL_MODEL) if BACKEND == "local" else None
USAGE = {"calls": 0, "input": 0, "output": 0, "cached": 0}


def llm(system: str | None, messages: list[dict[str, Any]], max_tokens: int = 64, temperature: float = 0.0,
        stop: list[str] | None = None) -> Reply:
    """Call the configured backend (or the cassette), record the response, and count tokens."""
    request = {"model": API_MODEL if SOURCE == "api" else LOCAL_MODEL, "system": system, "messages": messages,
               "max_tokens": max_tokens, "temperature": temperature, "stop": stop or []}
    k = Cassette.key(request)
    if BACKEND == "replay":
        if k not in CASSETTE.records:
            raise SystemExit(f"replay: no recorded response for request {k}; run once with LLM_BACKEND=local first")
        reply = Reply(**CASSETTE.records[k])
    else:
        reply = backend(system, messages, max_tokens, temperature, stop or [])
        CASSETTE.put(k, reply)
    USAGE["calls"] += 1
    USAGE["input"] += reply.input_tokens
    USAGE["output"] += reply.output_tokens
    USAGE["cached"] += reply.cached_tokens
    return reply


print(f"backend {BACKEND}; cassette data/llm_cassettes/{CASSETTE.path.name} holds {len(CASSETTE.records)} recorded responses")

# %%
# Prompts are files with a version in the name. Load one, fill its placeholders, send it.
section("prompts as versioned files")


def load_prompt(version: str) -> dict[str, str]:
    """Read prompts/<version>.txt into its sections (system, shot_user, shot_assistant, user); # lines are comments."""
    parts: dict[str, list[str]] = {}
    current = None
    for line in (PROMPTS / f"{version}.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") and current is None:
            continue
        m = re.fullmatch(r"\[(system|shot_user|shot_assistant|user)\]", line.strip())
        if m:
            current = m.group(1)
            parts[current] = []
        elif current:
            parts[current].append(line)
    return {k: "\n".join(v).strip() for k, v in parts.items()}


LABELS_TEXT = "\n".join(f"- {name}: {desc}" for name, desc in INTENTS.items())
EXAMPLES_TEXT = "\n".join(f"<message>{r.text}</message> -> {r.category}" for r in shots.itertuples())


def render(version: str, text: str) -> tuple[str | None, list[dict[str, Any]]]:
    """Fill a prompt version for one input -> (system, messages). Example turns come before the real message."""
    p = load_prompt(version)
    fill = {"labels": LABELS_TEXT, "examples": EXAMPLES_TEXT, "text": text}
    system = p["system"].format(**fill) if "system" in p else None
    messages: list[dict[str, Any]] = []
    if "shot_user" in p:
        for r in shots.itertuples():
            shot = {"text": r.text, "label": r.category, "description": INTENTS[r.category].capitalize()}
            messages += [{"role": "user", "content": p["shot_user"].format(**shot)},
                         {"role": "assistant", "content": p["shot_assistant"].format(**shot)}]
    return system, messages + [{"role": "user", "content": p["user"].format(**fill)}]


for v in VERSIONS:
    sysm, msgs = render(v, "{text}")
    print(f"{v:24s} system {len(sysm or ''):4d} chars, {len(msgs):2d} messages, last user turn "
          f"{len(msgs[-1]['content']):4d} chars")
sysm, msgs = render("intent_v2_instructions", dev.iloc[0]["text"])
print("---- intent_v2_instructions, filled for dev row 0 ----")
print(msgs[0]["content"])
print("----")

# %%
# The harness from scratch: run a prompt over a set, parse labels, score.
section("from scratch: the evaluation harness")


def parse_label(output: str, version: str) -> str | None:
    """Map a model output to one intent name, or None if it cannot be parsed."""
    text = output.strip()
    if version == "intent_v5_reasoning":
        m = re.findall(r"intent:\s*([a-z_]+)", text.lower())
        text = m[-1] if m else ""
    else:
        text = text.splitlines()[0] if text else ""
    text = text.strip().strip("`'\".:").lower()
    if text in INTENTS:
        return text
    found = [name for name in INTENTS if name in output.lower()]
    return found[0] if len(found) == 1 else None  # exactly one intent name mentioned: accept it


def run_prompt(version: str, rows: pd.DataFrame) -> pd.DataFrame:
    """Run one prompt version over rows -> one row per item with output, parsed label and correctness."""
    out = []
    for r in rows.itertuples():
        system, messages = render(version, r.text)
        reply = llm(system, messages, max_tokens=MAX_TOKENS.get(version, 12))
        label = parse_label(reply.text, version)
        out.append({"text": r.text, "gold": r.category, "output": reply.text, "pred": label,
                    "correct": int(label == r.category), "parsed": label is not None,
                    "in_tokens": reply.input_tokens, "out_tokens": reply.output_tokens})
    return pd.DataFrame(out)


def bootstrap_ci(correct: npt.NDArray[np.int64], n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    """Percentile bootstrap 95% interval of the mean of 0/1 outcomes (A6.2). correct (n,) -> (lo, hi)."""
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(correct), size=(n_boot, len(correct)))  # (n_boot, n) resampled item indices
    means = correct[idx].mean(axis=1)  # (n_boot,)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


t_dev = time.perf_counter()
results: dict[str, pd.DataFrame] = {}
for v in VERSIONS:
    res = run_prompt(v, dev)
    results[v] = res
    lo, hi = bootstrap_ci(res["correct"].to_numpy())
    print(f"{v:24s} dev accuracy {res['correct'].mean():.3f} [{lo:.3f}, {hi:.3f}]  parsed {res['parsed'].mean():.2f}  "
          f"tokens/call in {res['in_tokens'].mean():5.0f} out {res['out_tokens'].mean():4.1f}")
print(f"~ dev runs took {time.perf_counter() - t_dev:.0f} s; prefix cache served {USAGE['cached']:,} of "
      f"{USAGE['input']:,} input tokens")
if BACKEND == "local":  # the prefix cache must change the cost, never the answer
    kept, backend.cache = backend.cache, []
    sysm, msgs = render("intent_v4_system_turns", dev.iloc[0]["text"])
    fresh, cached = backend(sysm, msgs, 12, 0.0, []), backend(sysm, msgs, 12, 0.0, [])
    print(f"prefix cache check: second identical call reused {cached.cached_tokens} of {cached.input_tokens} input "
          f"tokens; same text as the uncached call: {fresh.text == cached.text}")
    backend.cache = kept
for v in ["intent_v1_bare", "intent_v2_instructions", "intent_v3_fewshot", "intent_v5_reasoning"]:
    r0 = results[v].iloc[1]
    print(f"{v} on {r0['text']!r} (gold {r0['gold']}):\n    output {r0['output']!r} -> parsed {r0['pred']}")

# %%
# Choose on dev, then measure on test once; compare two prompts on the SAME items (paired).
section("from scratch: choose on dev, compare on test")
best = max(VERSIONS, key=lambda v: (results[v]["correct"].mean(), -results[v]["in_tokens"].mean()))
print(f"chosen on dev: {best}")
test_best = run_prompt(best, test)
test_base = run_prompt("intent_v2_instructions", test) if best != "intent_v2_instructions" else run_prompt("intent_v3_fewshot", test)
base_name = "intent_v2_instructions" if best != "intent_v2_instructions" else "intent_v3_fewshot"
for name, res in [(best, test_best), (base_name, test_base)]:
    lo, hi = bootstrap_ci(res["correct"].to_numpy())
    print(f"{name:24s} test accuracy {res['correct'].mean():.3f} [{lo:.3f}, {hi:.3f}] (n = {len(res)})")
ca, cb = test_best["correct"].to_numpy(), test_base["correct"].to_numpy()
diff = ca.mean() - cb.mean()
g = np.random.default_rng(SEED)
idx = g.integers(0, len(ca), size=(N_BOOT, len(ca)))
paired = ca[idx].mean(1) - cb[idx].mean(1)  # the same resampled items for both prompts
unpaired = ca[idx].mean(1) - cb[g.integers(0, len(cb), size=(N_BOOT, len(cb)))].mean(1)
n10, n01 = int(((ca == 1) & (cb == 0)).sum()), int(((ca == 0) & (cb == 1)).sum())
print(f"difference {best} - {base_name} = {diff:+.3f}")
print(f"paired bootstrap 95% interval   [{np.quantile(paired, 0.025):+.3f}, {np.quantile(paired, 0.975):+.3f}]")
print(f"unpaired bootstrap 95% interval [{np.quantile(unpaired, 0.025):+.3f}, {np.quantile(unpaired, 0.975):+.3f}] "
      f"(wider: it ignores that both prompts saw the same items)")
print(f"discordant items: {n10} only {best} right, {n01} only {base_name} right; exact McNemar p = "
      f"{stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0:.3f}")
conf = pd.crosstab(test_best["gold"], test_best["pred"].fillna("(unparsed)"))
print(f"confusions of {best} on test (rows gold, columns predicted), off-diagonal only:")
for gold_label, row in conf.iterrows():
    wrong = {k: int(v) for k, v in row.items() if k != gold_label and v > 0}
    if wrong:
        print(f"  {gold_label:26s} -> {wrong}")

# %%
# The same interval with scipy, and the supervised baseline the LLM has to beat.
section("with scipy and scikit-learn")
sp = stats.bootstrap((ca,), np.mean, n_resamples=N_BOOT, method="percentile", rng=np.random.default_rng(SEED))
lo, hi = bootstrap_ci(ca)
print(f"{best} test interval: ours [{lo:.3f}, {hi:.3f}], scipy.stats.bootstrap [{sp.confidence_interval.low:.3f}, "
      f"{sp.confidence_interval.high:.3f}]")
assert abs(lo - sp.confidence_interval.low) <= 0.025 and abs(hi - sp.confidence_interval.high) <= 0.025
print("matches scipy within Monte Carlo error (0.025): OK")  # different random resamples, so not to 1e-6
for name, train in [("dev rows only", dev_all), ("dev + pool", pd.concat([dev_all, pool]))]:
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    clf = LogisticRegression(C=10.0, max_iter=2000, random_state=SEED)
    t_fit = time.perf_counter()
    clf.fit(vec.fit_transform(train["text"]), train["category"])
    pred = clf.predict(vec.transform(test["text"]))
    corr = (pred == test["category"].to_numpy()).astype(int)
    lo, hi = bootstrap_ci(corr)
    print(f"TF-IDF + logistic regression, trained on {name:14s} ({len(train):4d} rows): test accuracy "
          f"{corr.mean():.3f} [{lo:.3f}, {hi:.3f}]")
    print(f"~   fit + predict {1000 * (time.perf_counter() - t_fit):.0f} ms")
tok_per_item = (test_best["in_tokens"].mean(), test_best["out_tokens"].mean())
cost = (tok_per_item[0] * 1.0 + tok_per_item[1] * 5.0) / 1e6
print(f"{best}: {tok_per_item[0]:.0f} input + {tok_per_item[1]:.1f} output tokens per message -> "
      f"${cost * 1e6:,.0f} per million messages at illustrative small-model prices ($1/M in, $5/M out; VERIFY)")

# %%
# An eval in CI shape: a pytest test that fails if the chosen prompt's dev accuracy drops below a threshold.
section("a regression gate with pytest")
gate = ROOT / "labs" / "I" / "test_i1_2_prompt_gate.py"
proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(gate)],
                      capture_output=True, text=True, cwd=ROOT, env={**os.environ, "LLM_BACKEND": "replay"})
summary = [line for line in proc.stdout.splitlines() if "passed" in line or "failed" in line or "skipped" in line]
result = re.sub(r" in [\d.]+s", "", summary[-1]).strip() if summary else proc.stdout[-300:]  # drop the timing
print(f"pytest {gate.relative_to(ROOT).as_posix()} (replay, no model calls): {result}")

# %%
# Key plot: dev accuracy with 95% intervals per prompt version, and the supervised baselines.
section("key plot")
fig, ax = plt.subplots(figsize=(8, 4), dpi=120)
accs = [results[v]["correct"].mean() for v in VERSIONS]
cis = [bootstrap_ci(results[v]["correct"].to_numpy()) for v in VERSIONS]
ypos = np.arange(len(VERSIONS))[::-1]
ax.errorbar(accs, ypos, xerr=[[m - c[0] for m, c in zip(accs, cis)], [c[1] - m for m, c in zip(accs, cis)]],
            fmt="o", capsize=4, label=f"prompt version, dev (n = {len(dev)}), 95% bootstrap CI")
ax.set_yticks(ypos, [v.replace("intent_", "") for v in VERSIONS])
ax.set_xlim(0, 1)
ax.set_xlabel("accuracy")
ax.set_title(f"Examples as chat turns lift accuracy from about 0.2 to 0.6 ({LOCAL_MODEL.split('/')[-1] if BACKEND != 'api' else API_MODEL})")
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(IMG / "i1_2_prompt_versions.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print("saved lessons/I/img/i1_2_prompt_versions.png")
print(f"model calls this run: {USAGE['calls']}, input tokens {USAGE['input']:,} ({USAGE['cached']:,} from the prefix "
      f"cache), output tokens {USAGE['output']:,}")

# %%
# Try this (not graded):
# - Re-run with LLM_BACKEND=replay: every number above is reproduced in seconds, with no model calls.
# - Change one word in intent_v3_fewshot.txt and re-run: the cassette misses (new request hash) and you pay again.
# - Swap the order of the examples in EXAMPLES_TEXT and measure whether dev accuracy moves more than its interval.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
