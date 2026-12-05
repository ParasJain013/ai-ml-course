# %% [markdown]
# # E2.3 Sequence-to-sequence encoder–decoder models and teacher forcing — lab
# Lesson: lessons/E/e2_3_seq2seq.md
# Run: uv run python labs/E/e2_3_seq2seq.py   (CPU, defaults: ~2.5 min; no downloads, the data is generated)
# GPU: helpful only for GPU_SCALE (more pairs, epochs and a wider model)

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
OUT = ROOT / "outputs" / "e2_3"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "E" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (T4). Defaults fit the laptop CPU in < 5 min.
# (The syllabus's GPU_SCALE suggestion, a real English-French pair set, is left as a stretch: see "Try this".)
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


src, src_len, tgt_in, tgt_out = to_batch(date_train[:2])
print(f"batch of 2: src {tuple(src.shape)}, src_len {src_len.tolist()}, tgt_in {tuple(tgt_in.shape)}")
print(f"  tgt_in[0]  = {[itos[i] for i in tgt_in[0].tolist()]}")
print(f"  tgt_out[0] = {[itos[i] for i in tgt_out[0].tolist()]}")

# %%
# Worked example by hand: the loss of one target under teacher forcing, and greedy vs beam search on a toy model
# whose next-token probabilities are written out in a table.
section("worked example by hand")
p_true = [0.5, 0.25, 0.8]  # the model's probability of the TRUE token at steps 1-3 of "x y <eos>", teacher-forced
nll = [-math.log(p) for p in p_true]
print(f"-log p of the true tokens: {[round(v, 4) for v in nll]}; mean loss {np.mean(nll):.4f}; "
      f"P(whole target) = {np.prod(p_true):.4f} = exp(-{sum(nll):.4f})")
TOY = {(): {"A": 0.6, "B": 0.4},  # P(next token | tokens so far)
       ("A",): {"x": 0.4, "y": 0.35, "<eos>": 0.25},
       ("B",): {"x": 0.9, "y": 0.05, "<eos>": 0.05}}


def toy_next(prefix: tuple[str, ...]) -> dict[str, float]:
    return TOY.get(prefix, {"<eos>": 1.0})


prefix, logp = (), 0.0
while not prefix or prefix[-1] != "<eos>":
    tok, p = max(toy_next(prefix).items(), key=lambda kv: kv[1])
    prefix, logp = prefix + (tok,), logp + math.log(p)
print(f"greedy: {' '.join(prefix)}, probability {math.exp(logp):.4f} (log {logp:.4f})")
beams = [((), 0.0)]  # (tokens, log-probability); width 2
for step in range(3):
    cand = []
    for b, lp in beams:
        if b and b[-1] == "<eos>":
            cand.append((b, lp))  # finished: carried over unchanged
        else:
            cand += [(b + (t,), lp + math.log(p)) for t, p in toy_next(b).items()]
    beams = sorted(cand, key=lambda c: -c[1])[:2]
    print(f"beam step {step + 1}: " + ", ".join(f"{' '.join(b)} ({math.exp(lp):.4f})" for b, lp in beams))

# %%
# The model: a GRU encoder whose final state is the context c, and a GRU decoder that starts from c and also
# reads c at every step (Cho et al., 2014). Shapes: B batch, S source length, T target length, H hidden.
section("the encoder-decoder")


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


m0 = Seq2Seq(V, EMB, HIDDEN)
src, src_len, tgt_in, tgt_out = to_batch(date_train[:BATCH])
enc_out, ctx = m0.enc(src, src_len)
logits = m0(src, src_len, tgt_in)
print(f"src {tuple(src.shape)} -> encoder outputs {tuple(enc_out.shape)}, context {tuple(ctx.shape)}")
print(f"tgt_in {tuple(tgt_in.shape)} -> logits {tuple(logits.shape)}")
print(f"parameters: encoder {sum(p.numel() for p in m0.enc.parameters()):,}, "
      f"decoder {sum(p.numel() for p in m0.dec.parameters()):,}")
ln_v = math.log(V)
loss0 = F.cross_entropy(logits.reshape(-1, V), tgt_out.reshape(-1), ignore_index=PAD).item()
print(f"loss before training {loss0:.4f} (uniform guess ln {V} = {ln_v:.4f})")

# %%
# Training with teacher forcing, and exact-match accuracy with greedy decoding.
section("training: dates (3 epochs) and reversal (6 epochs), teacher forcing ratio 1.0")


def exact_match(model: Seq2Seq, pairs: list[tuple[str, str]]) -> tuple[float, list[str]]:
    preds = []
    for i in range(0, len(pairs), 500):
        src, src_len, _, _ = to_batch(pairs[i : i + 500])
        preds += greedy(model, src, src_len, max_len=max(len(t) for _, t in pairs) + 2)
    return float(np.mean([p == t for p, (_, t) in zip(preds, pairs)])), preds


def train(pairs, test_pairs, tf_ratio: float, label: str, epochs: int = EPOCHS) -> tuple[Seq2Seq, list[float]]:
    """Train for `epochs`; print and return test exact-match after each epoch."""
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
            logits = model(src, src_len, tgt_in, tf_ratio, gen)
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


date_model, date_curve = train(date_train, date_test, 1.0, "dates")
acc, preds = exact_match(date_model, date_test)
for (s, t), p in list(zip(date_test, preds))[:5]:
    print(f"  {s!r:34} -> {p!r:14} {'ok' if p == t else 'WRONG, expected ' + t}")
rev_model, _ = train(rev_train, rev_test, 1.0, "reversal", REV_EPOCHS)

# %%
# The bottleneck: accuracy against input length. Every input, however long, is squeezed into one (H,) vector.
section("accuracy against input length (reversal)")
lengths = np.arange(REV_MIN, REV_MAX + 1)
len_rng = np.random.default_rng(SEED + 1)
em_by_len, tok_by_len = [], []
for L in lengths:
    pairs = [(s, s[::-1]) for s in ("".join(map(str, len_rng.integers(0, 10, size=L))) for _ in range(200))]
    em, preds = exact_match(rev_model, pairs)
    tok = np.mean([np.mean([a == b for a, b in zip(p.ljust(L), t)]) for p, (_, t) in zip(preds, pairs)])
    em_by_len.append(em)
    tok_by_len.append(float(tok))
print("length:      " + " ".join(f"{L:5d}" for L in lengths))
print("exact match: " + " ".join(f"{a:5.2f}" for a in em_by_len))
print("char acc:    " + " ".join(f"{a:5.2f}" for a in tok_by_len))
np.save(OUT / "rev_em_by_len.npy", np.array(em_by_len))  # E2.4 recomputes its own; this copy is for your notes

# %%
# Teacher forcing ratio: 1.0 (always the true previous token), 0.5, 0.0 (always the model's own guess).
section("teacher forcing ratio: 1.0 vs 0.5 vs 0.0 (dates)")
tf_curves = {1.0: date_curve}
tf_models = {1.0: date_model}
for r in (0.5, 0.0):
    tf_models[r], tf_curves[r] = train(date_train, date_test, r, f"dates, tf {r}")

# %%
# Exposure bias: force one wrong token early and see whether the rest of the output recovers.
section("exposure bias: one forced mistake at output step 3")
pairs = date_test[:1000]
src, src_len, _, _ = to_batch(pairs)
true3 = torch.tensor([stoi[t[2]] for _, t in pairs])  # the 3rd output character: the year's tens digit
wrong3 = torch.tensor([stoi[str((int(t[2]) + 5) % 10)] for _, t in pairs])
for r, m in tf_models.items():
    clean = greedy(m, src, src_len, 12)
    hurt = greedy(m, src, src_len, 12, forced={2: wrong3})
    rest_clean = np.mean([p[3:] == t[3:] for p, (_, t) in zip(clean, pairs)])
    rest_hurt = np.mean([p[3:] == t[3:] for p, (_, t) in zip(hurt, pairs)])
    print(f"tf {r}: characters after the forced one all correct: {rest_clean:.3f} without the mistake, "
          f"{rest_hurt:.3f} with it")
m = tf_models[1.0]
for k in range(len(pairs)):
    h1 = greedy(m, src[k : k + 1], src_len[k : k + 1], 12, forced={2: wrong3[k : k + 1]})[0]
    if h1[3:] != pairs[k][1][3:]:
        print(f"example (tf 1.0): {pairs[k][0]!r}: expected {pairs[k][1]}, forced '{itos[wrong3[k]]}' at step 3 -> {h1}")
        break

# %%
# Beam search (width 3) against greedy: keep the 3 best partial outputs by total log-probability.
section("beam search, width 3, against greedy")


@torch.no_grad()
def beam_search(model: Seq2Seq, src, src_len, width: int = 3, max_len: int = 12) -> str:
    """One example (src (1, S)). Score = sum of log-probabilities (no length normalization; F2.4 adds it)."""
    model.eval()
    _, ctx = model.enc(src, src_len)
    beams = [(0.0, [SOS], ctx)]  # (score, tokens, decoder state)
    done: list[tuple[float, list[int]]] = []
    for _ in range(max_len):
        cand = []
        for score, toks, s in beams:
            lg, s_new = model.dec.step(torch.tensor([toks[-1]]), s, ctx)
            logp = F.log_softmax(lg[0], -1)
            top = logp.topk(width)
            cand += [(score + v.item(), toks + [i.item()], s_new) for v, i in zip(top.values, top.indices)]
        cand.sort(key=lambda c: -c[0])
        beams = []
        for c in cand:
            (done if c[1][-1] == EOS else beams).append(c[:2] if c[1][-1] == EOS else c)
            if len(beams) == width:
                break
        if not beams or (done and max(d[0] for d in done) > beams[0][0]):
            break
    model.train()
    best = max(done + [(b[0], b[1]) for b in beams], key=lambda c: c[0])[1]
    return "".join(itos[i] for i in best[1:] if i != EOS)


for name, m, pairs in [("dates", tf_models[1.0], date_test[:500]), ("reversal", rev_model, rev_test[:500])]:
    g_acc = exact_match(m, pairs)[0]
    b_acc = np.mean([beam_search(m, *to_batch([p])[:2], max_len=len(p[1]) + 2) == p[1] for p in pairs])
    print(f"{name}: greedy exact match {g_acc:.3f}, beam (width 3) {b_acc:.3f}  (500 test pairs)")

# %%
# Key plot: left, reversal accuracy against input length; right, test exact match per epoch for the three
# teacher forcing ratios on dates.
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=120)
axes[0].plot(lengths, tok_by_len, marker="o", label="characters correct")
axes[0].plot(lengths, em_by_len, marker="s", ls="--", label="whole output correct (exact match)")
axes[0].set_ylim(0, 1.02)
axes[0].set_xlabel("input length (digits)")
axes[0].set_ylabel("accuracy on 200 new strings per length")
axes[0].set_title("Reversal: one context vector fails on long inputs")
axes[0].legend(fontsize=8, loc="lower left")
for r, mk, ls in [(1.0, "o", "-"), (0.5, "s", "--"), (0.0, "^", "-.")]:
    axes[1].plot(range(1, EPOCHS + 1), tf_curves[r], marker=mk, ls=ls, label=f"teacher forcing ratio {r}")
axes[1].set_ylim(0, 1.02)
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("test exact match (dates)")
axes[1].set_title("Dates: lower teacher forcing ratios learn more slowly")
axes[1].set_xticks(range(1, EPOCHS + 1))
axes[1].legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(IMG / "e2_3_length_tf.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)

# %%
# Try this (not graded):
# - HIDDEN = 512: does the reversal curve move right? (A bigger bottleneck, same shape of failure.)
# - A bidirectional encoder (nn.GRU(..., bidirectional=True); project the two final states to HIDDEN for the decoder):
#   does the reversal curve move?
# - A real pair set: the PyTorch seq2seq tutorial's English-French pairs (VERIFY the source and licence).

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
