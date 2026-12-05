# %% [markdown]
# # Answer code: E2.3 exercise 2 (and a check of exercise 1)
# Run: uv run python answers/lessons/E/e2_3_seq2seq_ex2.py   (CPU, ~4 min; no downloads)
# The data, model, greedy decoder and exact match are copied from labs/E/e2_3_seq2seq.py, unchanged.

# %%
from __future__ import annotations

import datetime as dt
import math
import sys
import time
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
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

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
OUT = ROOT / "outputs" / "e2_3_answers"
OUT.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")

GPU_SCALE = False
N_PAIRS = 50_000 if GPU_SCALE else 10_000  # training pairs per task
EPOCHS = 20 if GPU_SCALE else 3
REV_EPOCHS = 30 if GPU_SCALE else 6  # reversal is harder: more epochs (E2.4 uses the same)
HIDDEN = 256 if GPU_SCALE else 128
EMB = 32
BATCH = 64
LR = 3e-3
REV_MIN, REV_MAX = 4, 24  # reversal: digit strings of these lengths
N_TEST = 2_000
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Data: two synthetic tasks, so we know exactly what the model must learn.
section("data: digit reversal and date normalization")
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def human_date(d: dt.date, fmt: int) -> str:
    """Write a date in one of 10 human formats (day first or month first, never ambiguous)."""
    m, day, y, wd = MONTHS[d.month - 1], d.day, d.year, DAYS[d.weekday()]
    return [f"{day} {m[:3]} {y}", f"{day} {m} {y}", f"{m} {day}, {y}", f"{m} {ordinal(day)}, {y}",
            f"{m[:3]} {day} {y}", f"{day:02d}.{d.month:02d}.{y}", f"{wd.lower()}, {m.lower()} {day}, {y}",
            f"{ordinal(day)} of {m.lower()} {y}", f"{m[:3].upper()} {day}, {y}", f"{wd[:3]} {day} {m[:3]} {y}"][fmt]


def make_dates(n: int, gen: np.random.Generator) -> list[tuple[str, str]]:
    lo, hi = dt.date(1950, 1, 1).toordinal(), dt.date(2049, 12, 31).toordinal()
    out = []
    for o, f in zip(gen.integers(lo, hi + 1, size=n), gen.integers(0, 10, size=n)):
        d = dt.date.fromordinal(int(o))
        out.append((human_date(d, int(f)), d.isoformat()))
    return out


def make_reversals(n: int, gen: np.random.Generator) -> list[tuple[str, str]]:
    out = []
    for L in gen.integers(REV_MIN, REV_MAX + 1, size=n):
        s = "".join(map(str, gen.integers(0, 10, size=int(L))))
        out.append((s, s[::-1]))
    return out


data_rng = np.random.default_rng(SEED)
date_train, date_test = make_dates(N_PAIRS, data_rng), make_dates(N_TEST, data_rng)
rev_train, rev_test = make_reversals(N_PAIRS, data_rng), make_reversals(N_TEST, data_rng)
overlap = len({s for s, _ in date_test} & {s for s, _ in date_train})
print(f"dates: {len(date_train):,} train, {len(date_test):,} test; test inputs also in train: {overlap}")
for s, t in date_train[:4]:
    print(f"  {s!r:34} -> {t!r}")
print(f"reversal: lengths {REV_MIN}-{REV_MAX}, e.g. {rev_train[0]}, {rev_train[1]}")

SPECIALS = ["<pad>", "<sos>", "<eos>"]
PAD, SOS, EOS = 0, 1, 2
itos = SPECIALS + sorted({ch for s, t in date_train + rev_train for ch in s + t})
stoi = {ch: i for i, ch in enumerate(itos)}
V = len(itos)
print(f"one character vocabulary for inputs and outputs: {V} symbols")


def to_batch(pairs: list[tuple[str, str]]) -> tuple[torch.Tensor, ...]:
    """-> src (B, S), src_len (B,), tgt_in (B, T) = <sos> y_1..y_n, tgt_out (B, T) = y_1..y_n <eos>; padded with 0."""
    B, S, T = len(pairs), max(len(s) for s, _ in pairs), max(len(t) for _, t in pairs) + 1
    src = torch.zeros(B, S, dtype=torch.long)
    tgt_in = torch.zeros(B, T, dtype=torch.long)
    tgt_out = torch.zeros(B, T, dtype=torch.long)
    for i, (s, t) in enumerate(pairs):
        src[i, : len(s)] = torch.tensor([stoi[c] for c in s])
        y = [stoi[c] for c in t]
        tgt_in[i, : len(y) + 1] = torch.tensor([SOS, *y])
        tgt_out[i, : len(y) + 1] = torch.tensor([*y, EOS])
    return src, torch.tensor([len(s) for s, _ in pairs]), tgt_in, tgt_out


# %%
# From the lab: encoder, decoder, greedy decoding, exact match, training.
class Encoder(nn.Module):
    def __init__(self, vocab: int, emb: int, hidden: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.gru = nn.GRU(emb, hidden, batch_first=True)

    def forward(self, src: torch.Tensor, src_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """src (B, S), src_len (B,) -> outputs (B, S, H) (zeros at padding), context = last real state (B, H)."""
        packed = pack_padded_sequence(self.emb(src), src_len, batch_first=True, enforce_sorted=False)
        out, h_n = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=src.shape[1])
        return out, h_n[0]


class Decoder(nn.Module):
    def __init__(self, vocab: int, emb: int, hidden: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.cell = nn.GRUCell(emb + hidden, hidden)
        self.out = nn.Linear(hidden, vocab)

    def step(self, y_prev: torch.Tensor, s: torch.Tensor, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """y_prev (B,) previous token, s (B, H) decoder state, ctx (B, H) -> logits (B, V), new state (B, H)."""
        s = self.cell(torch.cat([self.emb(y_prev), ctx], dim=-1), s)
        return self.out(s), s


class Seq2Seq(nn.Module):
    def __init__(self, vocab: int, emb: int, hidden: int):
        super().__init__()
        self.enc, self.dec = Encoder(vocab, emb, hidden), Decoder(vocab, emb, hidden)

    def forward(self, src, src_len, tgt_in, tf_ratio: float = 1.0, gen: torch.Generator | None = None):
        """Teacher-forced (tf_ratio = 1) or partly free-running decoding of a whole target. -> logits (B, T, V)."""
        _, ctx = self.enc(src, src_len)
        s, y_prev, logits = ctx, tgt_in[:, 0], []
        for t in range(tgt_in.shape[1]):
            lg, s = self.dec.step(y_prev, s, ctx)
            logits.append(lg)
            if t + 1 < tgt_in.shape[1]:
                use_true = torch.rand(len(y_prev), generator=gen) < tf_ratio  # per example, per step
                y_prev = torch.where(use_true, tgt_in[:, t + 1], lg.argmax(-1).detach())
        return torch.stack(logits, dim=1)


@torch.no_grad()
def greedy(model: Seq2Seq, src, src_len, max_len: int, forced: dict[int, torch.Tensor] | None = None) -> list[str]:
    """Greedy decoding: feed back the argmax until <eos>. forced = {step: tokens (B,)} overrides chosen tokens."""
    model.eval()
    _, ctx = model.enc(src, src_len)
    s, y_prev, outs = ctx, torch.full((len(src),), SOS), []
    for t in range(max_len):
        lg, s = model.dec.step(y_prev, s, ctx)
        y_prev = lg.argmax(-1)
        if forced is not None and t in forced:
            y_prev = forced[t]
        outs.append(y_prev)
    model.train()
    res = []
    for row in torch.stack(outs, 1).tolist():
        row = row[: row.index(EOS)] if EOS in row else row
        res.append("".join(itos[i] for i in row))
    return res

def exact_match(model: Seq2Seq, pairs: list[tuple[str, str]]) -> tuple[float, list[str]]:
    preds = []
    for i in range(0, len(pairs), 500):
        src, src_len, _, _ = to_batch(pairs[i : i + 500])
        preds += greedy(model, src, src_len, max_len=max(len(t) for _, t in pairs) + 2)
    return float(np.mean([p == t for p, (_, t) in zip(preds, pairs)])), preds


def train(pairs, test_pairs, tf_ratio, label: str, epochs: int = EPOCHS) -> tuple[Seq2Seq, list[float]]:
    """Train for `epochs`; print and return test exact-match after each epoch.
    ANSWER CHANGE: tf_ratio may be a function of training progress p in [0, 1) (scheduled sampling)."""
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    model = Seq2Seq(V, EMB, HIDDEN)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    accs, t_start = [], time.perf_counter()
    for ep in range(epochs):
        order = torch.randperm(len(pairs), generator=gen).tolist()
        tot = 0.0
        for i in range(0, len(pairs), BATCH):
            src, src_len, tgt_in, tgt_out = to_batch([pairs[j] for j in order[i : i + BATCH]])
            p = (ep * len(pairs) + i) / (epochs * len(pairs))  # fraction of training done
            logits = model(src, src_len, tgt_in, tf_ratio(p) if callable(tf_ratio) else tf_ratio, gen)
            loss = F.cross_entropy(logits.reshape(-1, V), tgt_out.reshape(-1), ignore_index=PAD)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        accs.append(exact_match(model, test_pairs)[0])
        print(f"{label}, epoch {ep + 1}: train loss {tot / math.ceil(len(pairs) / BATCH):.4f}, "
              f"test exact match {accs[-1]:.4f}")
    print(f"~ {label}: {time.perf_counter() - t_start:.0f} s")
    return model, accs



# %%
section("exercise 1: check of the hand computation")
p_cat = [0.7, 0.5, 0.9, 0.6]
print(f"(a) mean loss {np.mean([-math.log(p) for p in p_cat]):.4f}, P(whole output) {np.prod(p_cat):.4f}")
TOY = {(): {"A": 0.6, "B": 0.4}, ("A",): {"x": 0.4, "y": 0.35, "<eos>": 0.25}, ("B",): {"x": 0.5, "y": 0.45, "<eos>": 0.05}}
seqs = {f"{a} {b}": pa * pb for a, pa in TOY[()].items() for b, pb in TOY[(a,)].items()}  # then <eos> with prob 1
print("(b) all two-token outputs: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(seqs.items(), key=lambda kv: -kv[1])))
_, _, ti, to = to_batch([("1", "2026"), ("2", "7")])
print("(c) tgt_in  =", [[itos[i] for i in row] for row in ti.tolist()])
print("    tgt_out =", [[itos[i] for i in row] for row in to.tolist()])

# %%
section("exercise 2(a): scheduled sampling, ratio 1.0 -> 0.5 linearly (dates)")


def exposure_test(model: Seq2Seq) -> tuple[float, float]:
    """The lab's test: force a wrong 3rd output character; share of outputs whose characters 4.. are all correct."""
    pairs = date_test[:1000]
    src, src_len, _, _ = to_batch(pairs)
    wrong3 = torch.tensor([stoi[str((int(t[2]) + 5) % 10)] for _, t in pairs])
    clean, hurt = greedy(model, src, src_len, 12), greedy(model, src, src_len, 12, forced={2: wrong3})
    return (float(np.mean([p[3:] == t[3:] for p, (_, t) in zip(clean, pairs)])),
            float(np.mean([p[3:] == t[3:] for p, (_, t) in zip(hurt, pairs)])))


results = {}
for label, ratio in [("tf 1.0", 1.0), ("tf 0.5", 0.5), ("scheduled 1.0 -> 0.5", lambda p: 1.0 - 0.5 * p)]:
    model, accs = train(date_train, date_test, ratio, f"dates, {label}")
    results[label] = (accs, exposure_test(model))
print("\nratio               exact match by epoch      rest correct: clean / after forced error")
for label, (accs, (c, h)) in results.items():
    print(f"{label:22s} {' '.join(f'{a:.4f}' for a in accs)}   {c:.3f} / {h:.3f}")

# %%
section("exercise 2(b): reversal with the source reversed before encoding")


def length_curve(model: Seq2Seq, flip_source: bool) -> list[float]:
    len_rng = np.random.default_rng(SEED + 1)  # the lab's length test set
    out = []
    for L in range(REV_MIN, REV_MAX + 1):
        strs = ["".join(map(str, len_rng.integers(0, 10, size=L))) for _ in range(200)]
        out.append(exact_match(model, [(s[::-1] if flip_source else s, s[::-1]) for s in strs])[0])
    return out


curves = {}
for flip in (False, True):
    tr = [(s[::-1] if flip else s, t) for s, t in rev_train]
    te = [(s[::-1] if flip else s, t) for s, t in rev_test]
    model, _ = train(tr, te, 1.0, "reversal, source reversed" if flip else "reversal, as in the lab", REV_EPOCHS)
    curves[flip] = length_curve(model, flip)
print("length:          " + " ".join(f"{L:5d}" for L in range(REV_MIN, REV_MAX + 1)))
print("lab (as is):     " + " ".join(f"{a:5.2f}" for a in curves[False]))
print("source reversed: " + " ".join(f"{a:5.2f}" for a in curves[True]))
fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
ax.plot(range(REV_MIN, REV_MAX + 1), curves[False], marker="o", label="source as is (output = reversed input)")
ax.plot(range(REV_MIN, REV_MAX + 1), curves[True], marker="s", ls="--", label="source reversed (output = input)")
ax.set_xlabel("input length (digits)")
ax.set_ylabel("exact match")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "ex2b_reversed_source.png")
plt.close(fig)

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
