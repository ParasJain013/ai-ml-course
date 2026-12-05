# %% [markdown]
# # E2.4 Attention (Bahdanau-style): letting the decoder look back, the bridge to transformers — lab
# Lesson: lessons/E/e2_4_bahdanau_attention.md
# Run: uv run python labs/E/e2_4_bahdanau_attention.py   (CPU, defaults: ~4 min; no downloads, the data is generated)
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
OUT = ROOT / "outputs" / "e2_4"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "E" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (T4). Defaults fit the laptop CPU in < 5 min.
GPU_SCALE = False
N_PAIRS = 50_000 if GPU_SCALE else 10_000  # training pairs per task
EPOCHS = 20 if GPU_SCALE else 3
REV_EPOCHS = 30 if GPU_SCALE else 6  # reversal is harder: more epochs (E2.3 uses the same)
HIDDEN = 256 if GPU_SCALE else 128
EMB = 32
BATCH = 64
LR = 3e-3
REV_MIN, REV_MAX = 4, 24  # reversal: digit strings of these lengths
N_TEST = 2_000
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Data: the two synthetic tasks of E2.3, generated with the same seed (from labs/E/e2_3_seq2seq.py).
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
# Worked example by hand: additive attention over S = 3 encoder states with H = 2 and attention size A = 2,
# then the same with position 3 as padding, then dot-product and scaled dot-product scores.
section("worked example by hand")
h_enc = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # h_1, h_2, h_3: (S, H) = (3, 2)
s_prev = torch.tensor([1.0, 0.0])  # decoder state s_{t-1}: (H,)
W_s, W_h, v = torch.eye(2), torch.eye(2), torch.tensor([1.0, 1.0])  # (A, H), (A, H), (A,)
pre = (W_s @ s_prev)[None, :] + h_enc @ W_h.T  # (S, A)
e = torch.tanh(pre) @ v  # (S,) scores
alpha = torch.softmax(e, dim=0)
ctx = alpha @ h_enc  # (H,)
print(f"W_s s + W_h h_i = {pre.tolist()}")
print(f"scores e_i = v . tanh(...) = {[round(x, 4) for x in e.tolist()]}")
print(f"weights alpha = softmax(e) = {[round(x, 4) for x in alpha.tolist()]}")
print(f"context = sum_i alpha_i h_i = {[round(x, 4) for x in ctx.tolist()]}")
mask = torch.tensor([True, True, False])  # position 3 is padding
alpha_m = torch.softmax(e.masked_fill(~mask, float("-inf")), dim=0)
print(f"with position 3 masked: alpha = {[round(x, 4) for x in alpha_m.tolist()]}, "
      f"context = {[round(x, 4) for x in (alpha_m @ h_enc).tolist()]}")
e_dot = h_enc @ s_prev
print(f"dot-product scores s . h_i = {e_dot.tolist()}, alpha = {[round(x, 4) for x in torch.softmax(e_dot, 0).tolist()]}")
print(f"scaled by 1/sqrt(H) = 1/sqrt(2): scores {[round(x, 4) for x in (e_dot / math.sqrt(2)).tolist()]}, "
      f"alpha = {[round(x, 4) for x in torch.softmax(e_dot / math.sqrt(2), 0).tolist()]}")

# %%
# The models. Seq2Seq is E2.3's model unchanged (one context vector). AttnSeq2Seq adds attention: at every
# decoder step it scores all encoder states against s_{t-1}, and reads a fresh context c_t = sum_i alpha_ti h_i.
section("from scratch: additive attention with a padding mask")
# from labs/E/e2_3_seq2seq.py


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


class Seq2Seq(nn.Module):
    """E2.3's encoder-decoder: the decoder sees only the final encoder state ctx (B, H)."""

    def __init__(self, vocab: int, emb: int, hidden: int):
        super().__init__()
        self.enc = Encoder(vocab, emb, hidden)
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.cell = nn.GRUCell(emb + hidden, hidden)
        self.out = nn.Linear(hidden, vocab)

    def start(self, src, src_len):
        _, ctx = self.enc(src, src_len)
        return ctx, ctx  # initial decoder state, and the "memory" the decoder reads at every step

    def step(self, y_prev, s, memory):
        """y_prev (B,), s (B, H) -> logits (B, V), s (B, H), no attention weights."""
        s = self.cell(torch.cat([self.emb(y_prev), memory], dim=-1), s)
        return self.out(s), s, None


class AdditiveAttention(nn.Module):
    """Bahdanau scores e_i = v^T tanh(W_s s + W_h h_i); also 'dot' (s . h_i) and 'scaled' (s . h_i / sqrt(H))."""

    def __init__(self, hidden: int, attn: int, kind: str = "additive"):
        super().__init__()
        self.kind = kind
        if kind == "additive":
            self.W_s = nn.Linear(hidden, attn, bias=False)
            self.W_h = nn.Linear(hidden, attn, bias=False)
            self.v = nn.Linear(attn, 1, bias=False)

    def keys(self, enc: torch.Tensor) -> torch.Tensor:
        """W_h h_i for every encoder position, computed once per input, not once per output step: (B, S, A)."""
        return self.W_h(enc) if self.kind == "additive" else enc

    def forward(self, s: torch.Tensor, enc: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor):
        """s (B, H) decoder state, enc (B, S, H) encoder outputs, keys = self.keys(enc), mask (B, S) True = real
        token -> context (B, H), alpha (B, S)."""
        B, S, H = enc.shape
        assert s.shape == (B, H) and mask.shape == (B, S), (s.shape, enc.shape, mask.shape)
        if self.kind == "additive":
            e = self.v(torch.tanh(self.W_s(s)[:, None, :] + keys)).squeeze(-1)  # (B, S)
        else:
            e = torch.bmm(enc, s[:, :, None]).squeeze(-1)  # (B, S): s . h_i for every i
            if self.kind == "scaled":
                e = e / math.sqrt(H)
        assert e.shape == (B, S), e.shape
        e = e.masked_fill(~mask, float("-inf"))  # padding gets weight exactly 0 after the softmax
        alpha = torch.softmax(e, dim=-1)  # (B, S), each row sums to 1
        ctx = torch.bmm(alpha[:, None, :], enc).squeeze(1)  # (B, H) = sum_i alpha_i h_i
        assert ctx.shape == (B, H), ctx.shape
        return ctx, alpha


class AttnSeq2Seq(nn.Module):
    def __init__(self, vocab: int, emb: int, hidden: int, kind: str = "additive"):
        super().__init__()
        self.enc = Encoder(vocab, emb, hidden)
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.attn = AdditiveAttention(hidden, hidden, kind)
        self.cell = nn.GRUCell(emb + hidden, hidden)
        self.out = nn.Linear(2 * hidden, vocab)  # reads [s_t; c_t]

    def start(self, src, src_len):
        enc, h_last = self.enc(src, src_len)
        mask = torch.arange(src.shape[1])[None, :] < src_len[:, None]  # (B, S), from the lengths
        return h_last, (enc, self.attn.keys(enc), mask)

    def step(self, y_prev, s, memory):
        """y_prev (B,), s = s_{t-1} (B, H) -> logits (B, V), s_t (B, H), alpha_t (B, S)."""
        enc, keys, mask = memory
        ctx, alpha = self.attn(s, enc, keys, mask)  # look back at every encoder position
        s = self.cell(torch.cat([self.emb(y_prev), ctx], dim=-1), s)
        return self.out(torch.cat([s, ctx], dim=-1)), s, alpha


def run_decoder(model, src, src_len, tgt_in, tf_ratio: float = 1.0, gen: torch.Generator | None = None):
    """Decode a whole target with teacher forcing ratio tf_ratio. -> logits (B, T, V)."""
    s, memory = model.start(src, src_len)
    y_prev, logits = tgt_in[:, 0], []
    for t in range(tgt_in.shape[1]):
        lg, s, _ = model.step(y_prev, s, memory)
        logits.append(lg)
        if t + 1 < tgt_in.shape[1]:
            use_true = torch.rand(len(y_prev), generator=gen) < tf_ratio
            y_prev = torch.where(use_true, tgt_in[:, t + 1], lg.argmax(-1).detach())
    return torch.stack(logits, dim=1)


@torch.no_grad()
def greedy(model, src, src_len, max_len: int) -> tuple[list[str], torch.Tensor | None]:
    """Greedy decoding. -> strings, and the attention weights (B, max_len, S) if the model has attention."""
    model.eval()
    s, memory = model.start(src, src_len)
    y_prev, outs, alphas = torch.full((len(src),), SOS), [], []
    for _ in range(max_len):
        lg, s, alpha = model.step(y_prev, s, memory)
        y_prev = lg.argmax(-1)
        outs.append(y_prev)
        alphas.append(alpha)
    model.train()
    res = []
    for row in torch.stack(outs, 1).tolist():
        row = row[: row.index(EOS)] if EOS in row else row
        res.append("".join(itos[i] for i in row))
    return res, (torch.stack(alphas, 1) if alphas[0] is not None else None)


m = AttnSeq2Seq(V, EMB, HIDDEN)
src, src_len, tgt_in, tgt_out = to_batch(date_train[:BATCH])
s0, (enc, keys, mask) = m.start(src, src_len)
ctx, alpha = m.attn(s0, enc, keys, mask)
print(f"encoder outputs {tuple(enc.shape)}, mask {tuple(mask.shape)}, decoder state {tuple(s0.shape)}")
print(f"-> context {tuple(ctx.shape)}, alpha {tuple(alpha.shape)}; rows sum to 1: "
      f"{torch.allclose(alpha.sum(-1), torch.ones(BATCH))}; weight on padding: {alpha[~mask].abs().max().item():.1f}")
print(f"logits {tuple(run_decoder(m, src, src_len, tgt_in).shape)}")
n_plain = sum(p.numel() for p in Seq2Seq(V, EMB, HIDDEN).parameters())
n_attn = sum(p.numel() for p in m.parameters())
print(f"parameters: without attention {n_plain:,}, with additive attention {n_attn:,}")

# %%
# Training (as in E2.3, teacher forcing 1.0): the E2.3 model and the attention model on reversal and dates.
section("training with and without attention: reversal 6 epochs, dates 3")


def exact_match(model, pairs: list[tuple[str, str]]) -> tuple[float, list[str]]:
    preds = []
    for i in range(0, len(pairs), 500):
        src, src_len, _, _ = to_batch(pairs[i : i + 500])
        preds += greedy(model, src, src_len, max_len=max(len(t) for _, t in pairs) + 2)[0]
    return float(np.mean([p == t for p, (_, t) in zip(preds, pairs)])), preds


def train(make_model, pairs, test_pairs, label: str, epochs: int):
    """Train with teacher forcing; print test exact match after each epoch."""
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    t_start = time.perf_counter()
    for ep in range(epochs):
        order = torch.randperm(len(pairs), generator=gen).tolist()
        tot = 0.0
        for i in range(0, len(pairs), BATCH):
            src, src_len, tgt_in, tgt_out = to_batch([pairs[j] for j in order[i : i + BATCH]])
            logits = run_decoder(model, src, src_len, tgt_in, 1.0, gen)
            loss = F.cross_entropy(logits.reshape(-1, V), tgt_out.reshape(-1), ignore_index=PAD)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        print(f"{label}, epoch {ep + 1}: train loss {tot / math.ceil(len(pairs) / BATCH):.4f}, "
              f"test exact match {exact_match(model, test_pairs)[0]:.4f}")
    print(f"~ {label}: {time.perf_counter() - t_start:.0f} s")
    return model


models = {
    "no attention (E2.3)": train(lambda: Seq2Seq(V, EMB, HIDDEN), rev_train, rev_test, "reversal, no attention", REV_EPOCHS),
    "additive": train(lambda: AttnSeq2Seq(V, EMB, HIDDEN, "additive"), rev_train, rev_test, "reversal, additive", REV_EPOCHS),
}
date_attn = train(lambda: AttnSeq2Seq(V, EMB, HIDDEN, "additive"), date_train, date_test, "dates, additive", EPOCHS)

# %%
# Dot-product and scaled dot-product scores instead of the additive one: no W_s, W_h, v at all.
section("dot-product and scaled dot-product scoring")
models["dot"] = train(lambda: AttnSeq2Seq(V, EMB, HIDDEN, "dot"), rev_train, rev_test, "reversal, dot", REV_EPOCHS)
models["scaled dot"] = train(lambda: AttnSeq2Seq(V, EMB, HIDDEN, "scaled"), rev_train, rev_test, "reversal, scaled dot", REV_EPOCHS)
print(f"attention parameters: additive {sum(p.numel() for p in models['additive'].attn.parameters()):,}, "
      f"dot {sum(p.numel() for p in models['dot'].attn.parameters())}")

# %%
# Accuracy against input length, every model on the same 200 new strings per length.
section("accuracy against input length (reversal)")
lengths = np.arange(REV_MIN, REV_MAX + 1)
len_rng = np.random.default_rng(SEED + 1)  # the same strings as E2.3's length check
by_len_pairs = {int(L): [(s, s[::-1]) for s in ("".join(map(str, len_rng.integers(0, 10, size=L)))
                                                   for _ in range(200))] for L in lengths}
em_by_len = {name: [exact_match(m, by_len_pairs[int(L)])[0] for L in lengths] for name, m in models.items()}
print("length:              " + " ".join(f"{L:5d}" for L in lengths))
for name, accs in em_by_len.items():
    print(f"{name:20s} " + " ".join(f"{a:5.2f}" for a in accs))

# %%
# Reading the attention maps: which input positions does each output character look at?
section("attention maps")
_, preds12 = exact_match(models["additive"], by_len_pairs[12])
rev_ex = [next(p for p, q in zip(by_len_pairs[12], preds12) if q == p[1])]  # the first 12-digit string it gets right
src, src_len, _, _ = to_batch(rev_ex)
pred_rev, A_rev = greedy(models["additive"], src, src_len, 14)
n_in = len(rev_ex[0][0])
A_rev = A_rev[0, : n_in + 1, :n_in]  # (output steps incl. <eos>, S)
print(f"reversal {rev_ex[0][0]} -> {pred_rev[0]}")
print(f"output step j looks most at input position: {(A_rev[:-1].argmax(-1) + 1).tolist()}")
print(f"the mirrored positions would be:            {list(range(n_in, 0, -1))}")
mirror = np.mean([A_rev[j, n_in - 1 - j].item() for j in range(n_in)])
right = np.mean([A_rev[j, min(n_in - j, n_in - 1)].item() for j in range(n_in)])
print(f"mean weight on the mirrored position {mirror:.3f}; on the position just after it {right:.3f}")
date_ex = [("thursday, december 23, 1976", "1976-12-23")]
src, src_len, _, _ = to_batch(date_ex)
pred_date, A_date = greedy(date_attn, src, src_len, 12)
A_date = A_date[0, : len(pred_date[0]) + 1, : src_len[0]]
print(f"date {date_ex[0][0]!r} -> {pred_date[0]}")
for j, ch in enumerate(pred_date[0]):
    top = A_date[j].topk(3).indices.sort().values.tolist()
    print(f"  output {j + 1:2d} {ch!r}: top-3 input positions {[date_ex[0][0][i] for i in top]}, "
          f"weight {A_date[j].topk(3).values.sum().item():.2f}")
acc_all, preds = exact_match(date_attn, date_test)
print(f"dates with attention: test exact match {acc_all:.4f}")

# %%
# Key plot: accuracy against length for the four models; attention maps for a reversal and a date.
fig = plt.figure(figsize=(15, 4.5), dpi=110)
gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1.3])
ax = fig.add_subplot(gs[0])
for (name, accs), mk, ls in zip(em_by_len.items(), "os^D", ["-", "--", "-.", ":"]):
    ax.plot(lengths, accs, marker=mk, ls=ls, ms=4, label=name)
ax.set_ylim(0, 1.03)
ax.set_xlabel("input length (digits)")
ax.set_ylabel("exact match, 200 new strings per length")
ax.set_title("Reversal: attention removes the\nlength cliff of one context vector")
ax.legend(fontsize=8, loc="center left")
ax = fig.add_subplot(gs[1])
ax.imshow(A_rev.numpy(), cmap="Greys", vmin=0, vmax=1)
ax.set_xticks(range(len(rev_ex[0][0])), list(rev_ex[0][0]))
ax.set_yticks(range(A_rev.shape[0]), list(pred_rev[0]) + ["<eos>"])
ax.set_xlabel("input character")
ax.set_ylabel("output character")
ax.set_title("Reversal: the anti-diagonal")
ax = fig.add_subplot(gs[2])
ax.imshow(A_date.numpy(), cmap="Greys", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(date_ex[0][0])), list(date_ex[0][0]), fontsize=7)
ax.set_yticks(range(A_date.shape[0]), list(pred_date[0]) + ["<eos>"])
ax.set_xlabel("input character")
ax.set_ylabel("output character")
ax.set_title("Dates: the year is read from the year")
fig.tight_layout()
fig.savefig(IMG / "e2_4_attention.png", dpi=110, bbox_inches="tight")
plt.show()
plt.close(fig)

# %%
# Try this (not graded):
# - REV_MAX = 40 (train and test): how far does attention carry, and the E2.3 model?
# - Let the attention read s_t (after the GRU step) instead of s_{t-1} (Luong et al., 2015).
# - Print the entropy of each row of A_date: which output characters are "sure" where to look?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
