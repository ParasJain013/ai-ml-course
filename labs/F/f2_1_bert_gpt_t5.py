# %% [markdown]
# # F2.1 Encoder, decoder and encoder–decoder models: BERT versus GPT versus T5 — lab
# Lesson: lessons/F/f2_1_bert_gpt_t5.md
# Run: uv run python labs/F/f2_1_bert_gpt_t5.py   (CPU, defaults: ~4 min; uses data/imdb/ as in E1.2, and
#      distilbert-base-uncased, distilgpt2 and t5-small from the Hugging Face cache, ~1 GB, downloaded on first use)
# GPU: no (GPU_SCALE = True uses bert-base-uncased and gpt2 at 512 tokens on 5,000 reviews: ~10 min on a T4)

# %%
from __future__ import annotations

import gzip
import json
import os
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from transformers import (  # noqa: E402
    AutoModel,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    pipeline,
)
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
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
OUT = ROOT / "outputs" / "f2_1"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "F" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). On the CPU, the distilled 6-layer
# versions of both models keep the comparison fair (same depth, same width 768) and inside the time budget.
GPU_SCALE = False
ENCODER = "bert-base-uncased" if GPU_SCALE else "distilbert-base-uncased"  # VERIFY (as of 2026-12) model names
DECODER = "gpt2" if GPU_SCALE else "distilgpt2"
N_REVIEWS = 5_000 if GPU_SCALE else 1_000  # 1,000 x 128 tokens through two 6-layer models: ~2.5 min
MAX_LEN = 512 if GPU_SCALE else 128  # tokens kept from the start of each review
FEAT_BATCH = 32
CV_FOLDS = 5
torch.set_num_threads(8)  # fixed, so CPU results do not depend on the machine's core count (8, not 4: this lab is
# inference-heavy, and 8 threads are ~20% faster on the course laptop)
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand: the three masks for a 3-token source and a 3-token target, and attention under each.
section("worked example by hand: three masks")
src = ["the", "cat", "sat"]
tgt = ["le", "chat", "assis"]
bidir = np.ones((3, 3), dtype=bool)  # encoder: every token sees every token
causal = np.tril(np.ones((3, 3), dtype=bool))  # decoder: token t sees tokens 1..t
cross = np.ones((3, 3), dtype=bool)  # decoder queries (rows) x encoder keys (columns): sees the whole source
for name, m, rows, cols in [("bidirectional (encoder self-attention)", bidir, src, src),
                            ("causal (decoder self-attention)", causal, tgt, tgt),
                            ("cross-attention (decoder queries x encoder keys)", cross, tgt, src)]:
    print(f"{name}: rows = queries {rows}, columns = keys {cols}")
    for r, row in zip(rows, m.astype(int)):
        print(f"  {r:>6} {row.tolist()}")


def attention(Q: FloatArray, K: FloatArray, V: FloatArray, mask: npt.NDArray[np.bool_]) -> FloatArray:
    """Scaled dot-product attention (F1.1) with a boolean mask, True = allowed. Q (T_q, d_k), K, V (T_k, d_k)."""
    S = Q @ K.T / np.sqrt(Q.shape[1])  # (T_q, T_k)
    S = np.where(mask, S, -np.inf)
    A = np.exp(S - S.max(axis=1, keepdims=True))
    A /= A.sum(axis=1, keepdims=True)
    return A @ V  # (T_q, d_k)


def mask_for(kind: str, t_q: int, t_k: int) -> npt.NDArray[np.bool_]:
    """The one flag that turns F1.1's attention into an encoder, a decoder or a cross-attention layer."""
    if kind == "causal":
        return np.tril(np.ones((t_q, t_k), dtype=bool))
    if kind in ("bidirectional", "cross"):
        return np.ones((t_q, t_k), dtype=bool)
    raise ValueError(kind)


X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # 3 tokens, d = 2 (used directly as Q = K = V)
for kind in ("bidirectional", "causal"):
    print(f"{kind} attention output, Q = K = V = X: {np.round(attention(X, X, X, mask_for(kind, 3, 3)), 4).tolist()}")
Y = np.array([[0.5, 0.5], [1.0, -1.0]])  # 2 decoder states attending to the 3 encoder states
print(f"cross attention, 2 decoder queries over 3 encoder keys: "
      f"{np.round(attention(Y, X, X, mask_for('cross', 2, 3)), 4).tolist()}")
for kind, (q, kv) in {"bidirectional": (X, X), "causal": (X, X), "cross": (Y, X)}.items():
    ref = F.scaled_dot_product_attention(torch.tensor(q)[None], torch.tensor(kv)[None], torch.tensor(kv)[None],
                                         attn_mask=torch.tensor(mask_for(kind, len(q), len(kv)))[None])[0]
    np.testing.assert_allclose(attention(q, kv, kv, mask_for(kind, len(q), len(kv))), ref.numpy(), atol=1e-12)
print("all three match torch scaled_dot_product_attention: OK")

# %%
# From scratch: BERT's masked-LM corruption and T5's span corruption.
section("from scratch: BERT masked-LM corruption")
enc_tok = AutoTokenizer.from_pretrained(ENCODER)
MASK_ID = enc_tok.mask_token_id
IGNORE = -100  # PyTorch's cross_entropy ignore_index: positions with this label do not count in the loss
special_ids = set(enc_tok.all_special_ids)


def mlm_corrupt(ids: list[int], rng_: np.random.Generator, p: float = 0.15) -> tuple[list[int], list[int]]:
    """BERT corruption. Select ~p of the (non-special) tokens; of those, 80% -> [MASK], 10% -> a random token,
    10% unchanged. Labels are the original id at selected positions and IGNORE elsewhere. -> (inputs, labels)."""
    inputs, labels = list(ids), [IGNORE] * len(ids)
    for i, t in enumerate(ids):
        if t in special_ids or rng_.random() >= p:
            continue
        labels[i] = t  # the model must predict the original token here, whatever the input shows
        r = rng_.random()
        if r < 0.8:
            inputs[i] = MASK_ID
        elif r < 0.9:
            inputs[i] = int(rng_.integers(len(enc_tok)))  # random token (may rarely be a special one; ignored here)
        # else: leave it unchanged, so the model cannot assume an unmasked token is always correct
    return inputs, labels


sent = "the quick brown fox jumps over the lazy dog while the cat sleeps on the warm mat"
ids = enc_tok(sent)["input_ids"]
inp, lab = mlm_corrupt(ids, np.random.default_rng(3))
print(f"original : {enc_tok.convert_ids_to_tokens(ids)}")
print(f"input    : {enc_tok.convert_ids_to_tokens(inp)}")
print(f"labels   : {[enc_tok.convert_ids_to_tokens([l_])[0] if l_ != IGNORE else '.' for l_ in lab]}")
print(f"{sum(l_ != IGNORE for l_ in lab)} of {len(ids) - 2} word-piece tokens are prediction targets; "
      f"the loss ignores the other {sum(l_ == IGNORE for l_ in lab)} positions")

# Statistics over many tokens, mine against Hugging Face's collator (both random; the rates must agree)
corpus_ids = [enc_tok(s)["input_ids"] for s in [sent] * 400]
r_mine = np.random.default_rng(SEED)
mine_stats = np.zeros(4)  # selected, -> [MASK], -> random, unchanged
for ids_ in corpus_ids:
    inp_, lab_ = mlm_corrupt(ids_, r_mine)
    for a, b, o in zip(inp_, lab_, ids_):
        if b != IGNORE:
            mine_stats += [1, a == MASK_ID, a != MASK_ID and a != o, a == o]
torch.manual_seed(SEED)
collator = DataCollatorForLanguageModeling(enc_tok, mlm=True, mlm_probability=0.15)
batch = collator([{"input_ids": ids_} for ids_ in corpus_ids])
sel = batch["labels"] != IGNORE
orig = torch.tensor(corpus_ids)
hf_stats = np.array([sel.sum().item(), (batch["input_ids"][sel] == MASK_ID).sum().item(),
                     ((batch["input_ids"][sel] != MASK_ID) & (batch["input_ids"][sel] != orig[sel])).sum().item(),
                     (batch["input_ids"][sel] == orig[sel]).sum().item()])
n_cand = sum(len(i_) - 2 for i_ in corpus_ids)
for name, st in [("mine", mine_stats), ("Hugging Face collator", hf_stats)]:
    print(f"{name:<22}: selected {st[0] / n_cand:.3f} of tokens; of those [MASK] {st[1] / st[0]:.3f}, "
          f"random {st[2] / st[0]:.3f}, unchanged {st[3] / st[0]:.3f}")

section("from scratch: T5 span corruption")


def span_corrupt(words: list[str], spans: list[tuple[int, int]]) -> tuple[str, str]:
    """Replace each (start, length) span by a sentinel <extra_id_k>; the target lists each sentinel then the
    words it hid, and ends with one more sentinel. Spans are sorted and do not overlap. -> (input, target)."""
    inp_, tgt_, last = [], [], 0
    for k, (s, n) in enumerate(spans):
        inp_ += words[last:s] + [f"<extra_id_{k}>"]
        tgt_ += [f"<extra_id_{k}>"] + words[s : s + n]
        last = s + n
    inp_ += words[last:]
    tgt_ += [f"<extra_id_{len(spans)}>"]
    return " ".join(inp_), " ".join(tgt_)


def sample_spans(n_words: int, density: float, mean_len: float, rng_: np.random.Generator) -> list[tuple[int, int]]:
    """About density * n_words corrupted words in round(n_noise / mean_len) spans, at random gaps."""
    n_noise = max(1, round(density * n_words))
    n_spans = max(1, round(n_noise / mean_len))
    lens = np.full(n_spans, n_noise // n_spans)
    lens[: n_noise % n_spans] += 1  # spread the remainder
    gaps = rng_.multinomial(n_words - n_noise - n_spans, np.ones(n_spans + 1) / (n_spans + 1)) + np.r_[0, np.ones(n_spans)]
    spans, pos = [], int(gaps[0])
    for L, gap in zip(lens, gaps[1:]):
        spans.append((pos, int(L)))
        pos += int(L) + int(gap)
    return spans


words = "Thank you for inviting me to your party last week .".split()
inp_s, tgt_s = span_corrupt(words, [(2, 2), (8, 1)])  # the example from the T5 paper (Raffel et al., 2020)
print(f"original: {' '.join(words)}")
print(f"input   : {inp_s}")
print(f"target  : {tgt_s}")
long_words = sent.split()
spans = sample_spans(len(long_words), 0.15, 3.0, np.random.default_rng(SEED))
inp_s, tgt_s = span_corrupt(long_words, spans)
print(f"random spans {spans} on a {len(long_words)}-word sentence:")
print(f"input   : {inp_s}")
print(f"target  : {tgt_s}")
t5_tok = AutoTokenizer.from_pretrained("t5-small")
n_in, n_tg = len(t5_tok(inp_s)["input_ids"]), len(t5_tok(tgt_s)["input_ids"])
n_orig = len(t5_tok(" ".join(long_words))["input_ids"])
print(f"t5-small tokens: original {n_orig}, input {n_in}, target {n_tg}: the decoder predicts {n_tg} tokens, "
      f"not {n_orig}")

# %%
# With Hugging Face: a pretrained BERT fills in a mask; t5-small does a text-to-text task, with cross-attention.
section("with Hugging Face: fill-mask and text-to-text")
fill = pipeline("fill-mask", model=ENCODER, device=-1 if DEVICE == "cpu" else 0)
for s in ["The capital of France is [MASK].", "This movie was [MASK], I want my money back."]:
    preds = fill(s, top_k=5)
    print(f"{s!r}: " + ", ".join(f"{p_['token_str']} {p_['score']:.3f}" for p_ in preds))
t5 = AutoModelForSeq2SeqLM.from_pretrained("t5-small", attn_implementation="eager").to(DEVICE).eval()  # eager: returns attention weights
for s in ["translate English to German: The house is wonderful.",
          "summarize: The transformer replaced recurrent networks in most language tasks because attention lets "
          "every token look at every other token in one step, and the computation runs in parallel on GPUs."]:
    x = t5_tok(s, return_tensors="pt").to(DEVICE)
    out = t5.generate(**x, max_new_tokens=30, num_beams=1, do_sample=False)
    print(f"t5-small: {s[:45]!r}... -> {t5_tok.decode(out[0], skip_special_tokens=True)!r}")
with torch.no_grad():
    x = t5_tok("translate English to German: The house is wonderful.", return_tensors="pt").to(DEVICE)
    y = t5_tok("Das Haus ist wunderbar.", return_tensors="pt").input_ids.to(DEVICE)
    o = t5(**x, labels=y, output_attentions=True)
print(f"teacher-forced pass: encoder states {tuple(o.encoder_last_hidden_state.shape)}, decoder self-attention "
      f"{tuple(o.decoder_attentions[0].shape)}, cross-attention {tuple(o.cross_attentions[0].shape)} "
      f"= (batch, heads, target tokens, source tokens)")
upper = o.decoder_attentions[0][0].triu(diagonal=1).abs().max().item()
print(f"decoder self-attention above the diagonal (the future): max weight {upper:.1e}; cross-attention row sums "
      f"{o.cross_attentions[0][0, 0].sum(-1)[:3].round(decimals=4).tolist()} (every source token visible)")

# %%
# Frozen features for classification: encoder [CLS] / mean pool versus decoder last token / mean pool, each with
# logistic regression, against the E1.2 TF-IDF baseline. Same reviews, same folds.
section(f"frozen features on {N_REVIEWS:,} IMDB reviews, {CV_FOLDS}-fold cross-validation")
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"  # VERIFY (as of 2026-12)


def load_imdb() -> dict[str, dict[str, list]]:
    """{'train': {'text': [...], 'label': [...]}, 'test': {...}}. Cached by E1.1/E1.2 or here."""
    # from labs/E/e1_2_bow_tfidf.py
    import tarfile

    cache = DATA / "imdb" / "imdb.json.gz"
    if cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as f:
            return json.load(f)
    tgz = DATA / "imdb" / "aclImdb_v1.tar.gz"
    tgz.parent.mkdir(parents=True, exist_ok=True)
    if not tgz.exists():
        print(f"downloading {IMDB_URL}")
        urllib.request.urlretrieve(IMDB_URL, tgz)
    rows = {"train": [], "test": []}
    with tarfile.open(tgz, "r:gz") as tar:
        for m in tar:
            parts = m.name.split("/")
            if m.isfile() and len(parts) == 4 and parts[1] in rows and parts[2] in ("pos", "neg"):
                rows[parts[1]].append((m.name, tar.extractfile(m).read().decode("utf-8"), int(parts[2] == "pos")))
    out = {}
    for split, r in rows.items():
        r.sort()
        out[split] = {"text": [t for _, t, _ in r], "label": [y for _, _, y in r]}
    with gzip.open(cache, "wt", encoding="utf-8") as f:
        json.dump(out, f)
    return out


imdb = load_imdb()
pick = rng.permutation(len(imdb["train"]["text"]))[:N_REVIEWS]
texts = [imdb["train"]["text"][i].replace("<br />", " ") for i in pick]
y = np.array([imdb["train"]["label"][i] for i in pick])
print(f"{len(texts):,} reviews, positive {y.mean():.3f}; first {MAX_LEN} tokens of each")


@torch.no_grad()
def features(name: str, texts_: list[str]) -> dict[str, FloatArray]:
    """Frozen hidden states of the last layer -> {'first': (n, d), 'last': (n, d), 'mean': (n, d)}."""
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token  # GPT-2 has no pad token; padding is masked out anyway
    tok.padding_side = "right"
    m = AutoModel.from_pretrained(name).to(DEVICE).eval()
    order = np.argsort([len(s) for s in texts_])  # similar lengths together: far less padding, much faster
    out = {k: np.zeros((len(texts_), m.config.hidden_size)) for k in ("first", "last", "mean")}
    for i in range(0, len(texts_), FEAT_BATCH):
        idx = order[i : i + FEAT_BATCH]
        b = tok([texts_[j] for j in idx], truncation=True, max_length=MAX_LEN, padding=True,
                return_tensors="pt").to(DEVICE)
        h = m(**b).last_hidden_state.float()  # (B, T, d)
        mask = b["attention_mask"].unsqueeze(-1).float()  # (B, T, 1), 0 at padding
        last_pos = b["attention_mask"].sum(1) - 1  # index of each row's last real token
        out["first"][idx] = h[:, 0].cpu().numpy()
        out["last"][idx] = h[torch.arange(len(idx)), last_pos].cpu().numpy()
        out["mean"][idx] = ((h * mask).sum(1) / mask.sum(1)).cpu().numpy()
    return out


t = time.perf_counter()
enc_feats = features(ENCODER, texts)
print(f"~ {ENCODER}: {time.perf_counter() - t:.0f} s")
t = time.perf_counter()
dec_feats = features(DECODER, texts)
print(f"~ {DECODER}: {time.perf_counter() - t:.0f} s")
folds = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)


def cv_acc(X_: FloatArray) -> tuple[float, float]:
    """Mean and std of accuracy for standardize + logistic regression over the folds."""
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2_000, random_state=SEED))
    s = cross_val_score(clf, X_, y, cv=folds, scoring="accuracy")
    return float(s.mean()), float(s.std())


results: list[tuple[str, float, float]] = []
tfidf_clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                          LogisticRegression(C=10.0, max_iter=2_000, random_state=SEED))
s = cross_val_score(tfidf_clf, texts, y, cv=folds, scoring="accuracy")  # the vectorizer is fit inside each fold
results.append(("TF-IDF 1-2 grams (E1.2), full review", float(s.mean()), float(s.std())))
results.append((f"{ENCODER} [CLS] (first token)", *cv_acc(enc_feats["first"])))
results.append((f"{ENCODER} mean of tokens", *cv_acc(enc_feats["mean"])))
results.append((f"{DECODER} last token", *cv_acc(dec_feats["last"])))
results.append((f"{DECODER} mean of tokens", *cv_acc(dec_feats["mean"])))
results.append((f"{DECODER} first token", *cv_acc(dec_feats["first"])))
for name, mu, sd in results:
    print(f"{name:<42} accuracy {mu:.3f} +/- {sd:.3f}")
print(f"(the transformers see only the first {MAX_LEN} tokens; TF-IDF sees the whole review)")
print(f"{DECODER}'s first token sees only itself, so its feature is the same for every review that starts with "
      f"the same token: distinct first-token features {len(np.unique(dec_feats['first'].round(5), axis=0))} "
      f"of {N_REVIEWS}")

# %%
# Key plot: the three masks (left) and the frozen-feature accuracies (right).
fig = plt.figure(figsize=(12, 4), dpi=90)
for j, (name, m) in enumerate([("encoder: bidirectional", bidir), ("decoder: causal", causal),
                               ("cross: decoder x encoder", cross)]):
    ax = fig.add_subplot(1, 5, j + 1)
    ax.imshow(m, cmap="Blues", vmin=0, vmax=1.3)
    rows_, cols_ = (tgt, src) if j == 2 else ((src, src) if j == 0 else (tgt, tgt))
    ax.set_xticks(range(3), cols_, fontsize=8, rotation=45)
    ax.set_yticks(range(3), rows_, fontsize=8)
    ax.set_title(name, fontsize=9)
    for (r, c), v in np.ndenumerate(m):
        ax.text(c, r, "1" if v else "0", ha="center", va="center", fontsize=9)
ax = fig.add_subplot(1, 5, (4, 5))
names_ = [n.replace(f"{ENCODER} ", "enc ").replace(f"{DECODER} ", "dec ").replace(" (E1.2), full review", "")
          for n, _, _ in results]
ax.barh(range(len(results)), [r[1] for r in results], xerr=[r[2] for r in results],
        color=["grey", "tab:blue", "tab:blue", "tab:orange", "tab:orange", "tab:orange"])
ax.set_yticks(range(len(results)), names_, fontsize=8)
ax.invert_yaxis()
ax.set_xlim(0.45, 0.95)
ax.set_xlabel("accuracy (5-fold CV)")
ax.set_title(f"Frozen features + logistic regression, {N_REVIEWS:,} reviews", fontsize=9)
fig.tight_layout()
fig.savefig(IMG / "f2_1_masks_and_features.png", dpi=90, bbox_inches="tight")
plt.show()
plt.close(fig)

# %%
# Try this (not graded):
# - MAX_LEN = 64 and 256: how do the transformer features move against TF-IDF, which always sees the whole review?
# - Fill-mask with "The doctor said that [MASK] would be late." What do the top 5 tell you about the training data?
# - Concatenate the encoder's [CLS] and mean features: does logistic regression gain anything?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
