# %% [markdown]
# # E2.2 LSTM and GRU: what the gates do — lab
# Lesson: lessons/E/e2_2_lstm_gru.md
# Run: uv run python labs/E/e2_2_lstm_gru.py   (CPU, defaults: ~4.5 min; needs tiny Shakespeare (E2.1 downloads it,
#      this lab does too) and the IMDB reviews in data/imdb/ (E1.1 or E1.2 downloads them, this lab does too))
# GPU: helpful only for GPU_SCALE (full IMDB, GloVe initialization, 5 epochs)

# %%
from __future__ import annotations

import gzip
import json
import math
import re
import sys
import tarfile
import time
import unicodedata
import urllib.request
import warnings
from collections import Counter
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
sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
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
OUT = ROOT / "outputs" / "e2_2"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "E" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (T4). Defaults fit the laptop CPU in < 5 min.
GPU_SCALE = False
LM_STEPS = 2_000  # character-model steps per cell type (as in E2.1)
COPY_DELAY = 50  # noise steps between the symbol and the question mark
COPY_STEPS = 400
N_REVIEWS = 25_000 if GPU_SCALE else 10_000  # IMDB training reviews, split 80/20 train/val exactly as in E1.2
MAX_LEN = 512 if GPU_SCALE else 200  # tokens kept per review: the LAST MAX_LEN (reviews end with a verdict)
IMDB_EPOCHS = 5 if GPU_SCALE else 3
USE_GLOVE = GPU_SCALE  # initialize the embedding from glove-wiki-gigaword-100 (E1.4); downloads ~130 MB
EMB_DIM = 100 if USE_GLOVE else 64
IMDB_HIDDEN = 128 if GPU_SCALE else 64
IMDB_BATCH = 128
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand: one LSTM step and one GRU step with H = d_in = 1.
section("worked example by hand")


def sig(z: float) -> float:
    return 1 / (1 + math.exp(-z))


x, h_prev, c_prev = 1.0, 0.5, 1.0
a_i, a_f, a_g, a_o = 1.0 * x, 1.0 * x + 2.0 * h_prev, 0.5 * x, 0.0  # pre-activations W_x x + W_h h_prev + b
i_t, f_t, g_t, o_t = sig(a_i), sig(a_f), math.tanh(a_g), sig(a_o)
c_t = f_t * c_prev + i_t * g_t
h_t = o_t * math.tanh(c_t)
print(f"LSTM: a = (i {a_i}, f {a_f}, g {a_g}, o {a_o}) -> i = {i_t:.4f}, f = {f_t:.4f}, g = {g_t:.4f}, o = {o_t:.4f}")
print(f"      c = f*c_prev + i*g = {f_t:.4f}*{c_prev} + {i_t:.4f}*{g_t:.4f} = {c_t:.4f}; h = o*tanh(c) = {h_t:.4f}")
print(f"      dc_t/dc_prev along the cell path = f = {f_t:.4f}")
a_r, a_z = 0.0, 1.0
r_t, z_t = sig(a_r), sig(a_z)
n_t = math.tanh(0.5 * x + r_t * (1.0 * h_prev))
h_gru = (1 - z_t) * n_t + z_t * h_prev
print(f"GRU:  r = {r_t:.4f}, z = {z_t:.4f}, n = tanh(0.5 x + r * (1.0 h_prev)) = {n_t:.4f}; "
      f"h = (1 - z) n + z h_prev = {h_gru:.4f}")
for b in (0.0, 1.0, 2.0, 3.0):
    print(f"forget gate held at sigmoid({b:.0f}) = {sig(b):.3f} for {COPY_DELAY} steps: product {sig(b) ** COPY_DELAY:.1e}")

# %%
# From scratch: LSTM and GRU cells from nn.Linear and elementwise operations, in PyTorch's gate order
# (LSTM: i, f, g, o; GRU: r, z, n; VERIFY (as of 2026-12) in the nn.LSTM / nn.GRU docs).
section("from scratch: LSTM and GRU cells against nn.LSTMCell / nn.GRUCell")


class LSTMCellScratch(nn.Module):
    def __init__(self, d_in: int, hidden: int):
        super().__init__()
        self.x2h = nn.Linear(d_in, 4 * hidden)  # W_ih (4H, d_in) and b_ih, the four gates stacked
        self.h2h = nn.Linear(hidden, 4 * hidden)  # W_hh (4H, H) and b_hh

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """x (B, d_in), h and c (B, H) -> h', c' (B, H), and the gates i, f, g, o (B, H) for inspection."""
        h, c = state
        a_i, a_f, a_g, a_o = (self.x2h(x) + self.h2h(h)).chunk(4, dim=-1)  # each (B, H)
        i, f, g, o = torch.sigmoid(a_i), torch.sigmoid(a_f), torch.tanh(a_g), torch.sigmoid(a_o)
        c_new = f * c + i * g  # the additive cell-state update
        h_new = o * torch.tanh(c_new)
        return h_new, c_new, i, f, g, o


class GRUCellScratch(nn.Module):
    def __init__(self, d_in: int, hidden: int):
        super().__init__()
        self.x2h = nn.Linear(d_in, 3 * hidden)
        self.h2h = nn.Linear(hidden, 3 * hidden)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """x (B, d_in), h (B, H) -> h' (B, H)."""
        x_r, x_z, x_n = self.x2h(x).chunk(3, dim=-1)
        h_r, h_z, h_n = self.h2h(h).chunk(3, dim=-1)
        r = torch.sigmoid(x_r + h_r)  # reset gate
        z = torch.sigmoid(x_z + h_z)  # update gate: 1 = keep the old state
        n = torch.tanh(x_n + r * h_n)  # candidate; PyTorch puts r around (W_hn h + b_hn)
        return (1 - z) * n + z * h


def copy_weights(mine: nn.Module, ref: nn.Module) -> None:
    """Copy nn.LSTMCell / nn.GRUCell weights into a scratch cell (same stacked layout)."""
    with torch.no_grad():
        mine.x2h.weight.copy_(ref.weight_ih)
        mine.x2h.bias.copy_(ref.bias_ih)
        mine.h2h.weight.copy_(ref.weight_hh)
        mine.h2h.bias.copy_(ref.bias_hh)


D_IN, H_, B_, T_ = 5, 4, 3, 6
torch.manual_seed(SEED)
xs = torch.randn(T_, B_, D_IN, dtype=torch.float64)
ref_l, my_l = nn.LSTMCell(D_IN, H_, dtype=torch.float64), LSTMCellScratch(D_IN, H_).double()
ref_g, my_g = nn.GRUCell(D_IN, H_, dtype=torch.float64), GRUCellScratch(D_IN, H_).double()
copy_weights(my_l, ref_l)
copy_weights(my_g, ref_g)
print(f"nn.LSTMCell weight_ih {tuple(ref_l.weight_ih.shape)} = 4 gates x H rows; weight_hh {tuple(ref_l.weight_hh.shape)}")
print(f"nn.GRUCell  weight_ih {tuple(ref_g.weight_ih.shape)} = 3 gates x H rows")
h1 = c1 = h2 = c2 = torch.zeros(B_, H_, dtype=torch.float64)
g1 = g2 = torch.zeros(B_, H_, dtype=torch.float64)
err_l = err_g = 0.0
for t in range(T_):
    h1, c1, *_ = my_l(xs[t], (h1, c1))
    h2, c2 = ref_l(xs[t], (h2, c2))
    g1, g2 = my_g(xs[t], g1), ref_g(xs[t], g2)
    err_l = max(err_l, (h1 - h2).abs().max().item(), (c1 - c2).abs().max().item())
    err_g = max(err_g, (g1 - g2).abs().max().item())
print(f"{T_} steps, batch {B_}: LSTM max |scratch - nn.LSTMCell| (h and c) = {err_l:.1e}")
print(f"{T_} steps, batch {B_}: GRU  max |scratch - nn.GRUCell| = {err_g:.1e}")
assert err_l < 1e-12 and err_g < 1e-12
loss_a = my_l(xs[0], (torch.zeros(B_, H_, dtype=torch.float64),) * 2)[0].sum()
loss_a.backward()
ref_l(xs[0])[0].sum().backward()
print(f"gradient of W_hh after one step: max |scratch - nn.LSTMCell| = "
      f"{(my_l.h2h.weight.grad - ref_l.weight_hh.grad).abs().max().item():.1e}")
print("scratch cells match PyTorch: OK")

# %%
# Data: tiny Shakespeare, the same contiguous 90/10 split as E2.1.
section("data: tiny Shakespeare")
TS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"  # VERIFY (2026-12)
ts_path = DATA / "tiny_shakespeare" / "input.txt"
if not ts_path.exists():
    ts_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {TS_URL}")
    urllib.request.urlretrieve(TS_URL, ts_path)
text = ts_path.read_text(encoding="utf-8")
chars = sorted(set(text))
V = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
ids = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
n_train = int(0.9 * len(ids))
train_ids, val_ids = ids[:n_train], ids[n_train:]
big = torch.ones(V, V, dtype=torch.float64)
big.index_put_((train_ids[:-1], train_ids[1:]), torch.ones(n_train - 1, dtype=torch.float64), accumulate=True)
bigram_loss = -(big / big.sum(1, keepdim=True)).log()[val_ids[:-1], val_ids[1:]].mean().item()
print(f"train {len(train_ids):,}, validation {len(val_ids):,} characters, vocabulary {V}; "
      f"bigram baseline {bigram_loss:.4f} nats/char")

# %%
# RNN, LSTM and GRU in the E2.1 character model, at (almost) the same parameter count.
section("RNN vs LSTM vs GRU on the character model, same parameter count")
EMB, SEQ_LEN, BATCH, LR, CLIP = 64, 64, 32, 2e-3, 1.0


class CharLM(nn.Module):
    def __init__(self, kind: str, hidden: int):
        super().__init__()
        self.emb = nn.Embedding(V, EMB)
        self.rnn = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[kind](EMB, hidden)
        self.head = nn.Linear(hidden, V)

    def forward(self, idx: torch.Tensor, state=None):
        """idx (T, B) -> logits (T, B, V), final state."""
        out, state = self.rnn(self.emb(idx), state)
        return self.head(out), state


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def hidden_for(kind: str, target: int) -> int:
    """The hidden size whose CharLM has the parameter count closest to target."""
    return min(range(16, 257), key=lambda H: abs(n_params(CharLM(kind, H)) - target))


def get_batch(data: torch.Tensor, T: int, B: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    s = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
    x = torch.stack([data[i : i + T] for i in s.tolist()], dim=1)
    y = torch.stack([data[i + 1 : i + T + 1] for i in s.tolist()], dim=1)
    return x, y


@torch.no_grad()
def stream_loss(model: CharLM, data: torch.Tensor, n_streams: int = 16, chunk: int = 256) -> float:
    """Mean next-char loss over a whole text read as n_streams contiguous pieces, state carried (as in E2.1)."""
    model.eval()
    L = (len(data) - 1) // n_streams
    xs_ = torch.stack([data[i * L : (i + 1) * L] for i in range(n_streams)], dim=1)
    ys_ = torch.stack([data[i * L + 1 : (i + 1) * L + 1] for i in range(n_streams)], dim=1)
    state, total = None, 0.0
    for s in range(0, L, chunk):
        logits, state = model(xs_[s : s + chunk], state)
        total += F.cross_entropy(logits.reshape(-1, V), ys_[s : s + chunk].reshape(-1), reduction="sum").item()
    model.train()
    return total / (L * n_streams)


target = n_params(CharLM("RNN", 128))
curves, val_losses = {}, {}
for kind in ("RNN", "LSTM", "GRU"):
    H = 128 if kind == "RNN" else hidden_for(kind, target)
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    m = CharLM(kind, H)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    t_start, losses = time.perf_counter(), []
    for step in range(LM_STEPS):
        x, y = get_batch(train_ids, SEQ_LEN, BATCH, gen)
        logits, _ = m(x)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), CLIP)
        opt.step()
        losses.append(loss.item())
    curves[kind], val_losses[kind] = losses, stream_loss(m, val_ids)
    print(f"{kind:4s} hidden {H:3d}, {n_params(m):,} parameters: train loss (last 200) {np.mean(losses[-200:]):.4f}, "
          f"val {val_losses[kind]:.4f} nats/char")
    print(f"~ {kind}: {time.perf_counter() - t_start:.0f} s")

# %%
# The copy task: a symbol (one of 8), COPY_DELAY noise tokens (8 other symbols), a "?"; predict the first symbol.
section("copy task: remember the first token for 50 steps")


def copy_batch(B: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """x (COPY_DELAY + 2, B) token ids, y (B,) the symbol to recall."""
    s = torch.randint(0, 8, (B,), generator=gen)
    noise = torch.randint(8, 16, (COPY_DELAY, B), generator=gen)
    return torch.cat([s[None], noise, torch.full((1, B), 16)]), s


class CopyNet(nn.Module):
    def __init__(self, kind: str, gate_bias: float | None = None, hidden: int = 64):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(17, 16)
        self.rnn = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[kind](16, hidden)
        self.head = nn.Linear(hidden, 8)
        if gate_bias is not None:  # LSTM: the forget gate is the 2nd block of H rows; GRU: the update gate z is
            with torch.no_grad():
                self.rnn.bias_ih_l0[hidden : 2 * hidden].fill_(gate_bias)
                self.rnn.bias_hh_l0[hidden : 2 * hidden].zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(self.emb(x))
        return self.head(out[-1])  # read the answer at the "?" step


gen_test = torch.Generator().manual_seed(123)
x_test, y_test = copy_batch(2000, gen_test)
copy_models, copy_curves = {}, {}
for kind, gb in [("RNN", None), ("LSTM", None), ("LSTM", 1.0), ("LSTM", 2.0), ("GRU", None), ("GRU", 2.0)]:
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    m = CopyNet(kind, gb)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    accs = []
    for step in range(COPY_STEPS):
        x, y = copy_batch(64, gen)
        loss = F.cross_entropy(m(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), CLIP)
        opt.step()
        if (step + 1) % 50 == 0:
            with torch.no_grad():
                accs.append((m(x_test).argmax(1) == y_test).float().mean().item())
    name = f"{kind} " + ("default init" if gb is None else f"gate bias {gb:.0f}")
    copy_models[name], copy_curves[name] = m, accs
    print(f"{name:22s} test accuracy after 100/200/400 steps: {accs[1]:.3f} {accs[3]:.3f} {accs[7]:.3f} (chance 0.125)")

# %%
# What the trained LSTM learned: run its weights through the scratch cell step by step and record the gates.
section("inside the trained LSTM: forget gates and cell state")
lstm_m = copy_models["LSTM gate bias 2"]
cell = LSTMCellScratch(16, 64)
with torch.no_grad():
    cell.x2h.weight.copy_(lstm_m.rnn.weight_ih_l0)
    cell.x2h.bias.copy_(lstm_m.rnn.bias_ih_l0)
    cell.h2h.weight.copy_(lstm_m.rnn.weight_hh_l0)
    cell.h2h.bias.copy_(lstm_m.rnn.bias_hh_l0)
    emb = lstm_m.emb(x_test[:, :500])  # (T, 500, 16)
    h = c = torch.zeros(500, 64)
    F_gates, C_states = [], []
    for t in range(emb.shape[0]):
        h, c, _, f, _, _ = cell(emb[t], (h, c))
        F_gates.append(f)
        C_states.append(c)
    F_gates, C_states = torch.stack(F_gates), torch.stack(C_states)  # (T, 500, 64)
# Which cell units carry the symbol? Rank units by how well c_t just before the "?" separates the 8 symbols:
# the spread of the 8 per-symbol means divided by the average spread within a symbol.
sym = y_test[:500]
c_last = C_states[-2]  # (500, 64), after the last noise step
between = torch.stack([c_last[sym == k].mean(0) for k in range(8)]).std(0)
within = torch.stack([c_last[sym == k].std(0) for k in range(8)]).mean(0)
ratio = between / within
best = int(ratio.argmax())
fb = (lstm_m.rnn.bias_ih_l0[64:128] + lstm_m.rnn.bias_hh_l0[64:128]).mean().item()
print(f"forget-gate bias: initialized to 2.0, mean after training {fb:.3f}")
print(f"mean forget gate during the noise steps: {F_gates[1:-1].mean().item():.3f} "
      f"(sigmoid(2) = {sig(2.0):.3f}); product over the {COPY_DELAY} noise steps, median {F_gates[1:-1].prod(0).median().item():.1e}")
print(f"units whose cell value separates the 8 symbols best (between / within spread): "
      f"{', '.join(f'{u} ({ratio[u]:.1f})' for u in ratio.argsort(descending=True)[:5].tolist())}")
print(f"median ratio over all 64 units {ratio.median().item():.1f}")
traj = torch.stack([C_states[:, sym == k, best].mean(1) for k in range(8)])  # (8, T): mean c_t of unit `best`

# %%
# IMDB sentiment with an LSTM: the same 8,000 / 2,000 split as E1.2, padding, and pack_padded_sequence.
section("data: IMDB, the E1.2 split")
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"  # VERIFY (as of 2026-12)


def load_imdb() -> dict[str, dict[str, list]]:
    """{'train': {'text': [...], 'label': [...]}, 'test': {...}}; label 1 = positive. Cached by E1.1, E1.2 or here."""
    cache = DATA / "imdb" / "imdb.json.gz"
    if cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as f:
            return json.load(f)
    tgz = DATA / "imdb" / "aclImdb_v1.tar.gz"
    tgz.parent.mkdir(parents=True, exist_ok=True)
    if not tgz.exists():
        urllib.request.urlretrieve(IMDB_URL, tgz)
    rows = {"train": [], "test": []}
    with tarfile.open(tgz, "r:gz") as tar:
        for mem in tar:
            parts = mem.name.split("/")
            if mem.isfile() and len(parts) == 4 and parts[1] in rows and parts[2] in ("pos", "neg"):
                rows[parts[1]].append((mem.name, tar.extractfile(mem).read().decode("utf-8"), int(parts[2] == "pos")))
    out = {}
    for split, r in rows.items():
        r.sort()
        out[split] = {"text": [t for _, t, _ in r], "label": [y for _, _, y in r]}
    with gzip.open(cache, "wt", encoding="utf-8") as f:
        json.dump(out, f)
    return out


# from labs/E/e1_2_bow_tfidf.py
def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("<br />", " ")
    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)
    return re.sub(r"\s+", " ", text.lower()).strip()


WORD_RE = re.compile(r"<url>|<num>|\w+(?:['’]\w+)*|[^\w\s]")


def word_tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text)


imdb = load_imdb()
split_rng = np.random.default_rng(SEED)  # the first draw of a fresh SEED-0 generator, exactly as in E1.2
pick = split_rng.permutation(len(imdb["train"]["text"]))[:N_REVIEWS]
toks = [word_tokenize(normalize(imdb["train"]["text"][i])) for i in pick]
labels = torch.tensor([imdb["train"]["label"][i] for i in pick], dtype=torch.float32)
n_tr = int(0.8 * N_REVIEWS)
counts = Counter(t for doc in toks[:n_tr] for t in doc)  # vocabulary from the TRAINING reviews only (B1.4)
itos = ["<pad>", "<unk>"] + [t for t, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if c >= 5][:20_000]
w2i = {t: i for i, t in enumerate(itos)}
seqs = [[w2i.get(t, 1) for t in doc[-MAX_LEN:]] for doc in toks]
lengths = torch.tensor([len(s) for s in seqs])
padded = torch.zeros(len(seqs), MAX_LEN, dtype=torch.long)  # (N, MAX_LEN), right-padded with <pad> = 0
for i, s in enumerate(seqs):
    padded[i, : len(s)] = torch.tensor(s)
full_len = np.array([len(doc) for doc in toks])
print(f"train {n_tr:,}, validation {N_REVIEWS - n_tr:,}; vocabulary {len(itos):,} (min count 5, from train only)")
print(f"review length in tokens: median {int(np.median(full_len))}, 90th percentile {int(np.percentile(full_len, 90))}; "
      f"{(full_len > MAX_LEN).mean():.3f} of reviews are cut to {MAX_LEN}")
print(f"padded batch tensor {tuple(padded.shape)}; share of positions that are padding "
      f"{1 - lengths.sum().item() / padded.numel():.3f}")

# %%
section("LSTM sentiment classifier")


class LSTMClassifier(nn.Module):
    def __init__(self, vocab: int, emb: int, hidden: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor, buggy: bool = False) -> torch.Tensor:
        """ids (B, L), lengths (B,) -> logits (B,): the mean of the LSTM outputs over the REAL tokens.
        buggy=True: no packing and an unmasked mean, so padding positions are read and averaged in."""
        x = self.emb(ids)  # (B, L, E)
        if buggy:
            out, _ = self.lstm(x)  # (B, L, H), the LSTM also runs over the <pad> positions
            return self.head(out.mean(1)).squeeze(-1)
        out, _ = self.lstm(pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False))
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.shape[1])  # (B, L, H), 0 at padding
        mask = (torch.arange(ids.shape[1])[None, :] < lengths[:, None]).unsqueeze(-1)  # (B, L, 1) from lengths
        return self.head((out * mask).sum(1) / lengths[:, None]).squeeze(-1)


@torch.no_grad()
def val_accuracy(m: LSTMClassifier, buggy: bool = False, pad_to: int | None = None) -> float:
    m.eval()
    va = torch.arange(n_tr, N_REVIEWS)
    preds = []
    for s in range(0, len(va), 256):
        b = va[s : s + 256]
        L = pad_to or int(lengths[b].max())
        preds.append(m(padded[b, :L], lengths[b], buggy))
    m.train()
    return ((torch.cat(preds) > 0).float() == labels[va]).float().mean().item()


torch.manual_seed(SEED)
gen = torch.Generator().manual_seed(SEED)
clf = LSTMClassifier(len(itos), EMB_DIM, IMDB_HIDDEN)
if USE_GLOVE:
    import gensim.downloader  # only in GPU_SCALE; VERIFY (as of 2026-12) the model name

    glove = gensim.downloader.load("glove-wiki-gigaword-100")
    with torch.no_grad():
        for t, i in w2i.items():
            if t in glove.key_to_index:
                clf.emb.weight[i] = torch.tensor(glove[t])
opt = torch.optim.Adam(clf.parameters(), lr=3e-3)
print(f"parameters {n_params(clf):,} ({len(itos) * EMB_DIM:,} of them in the embedding table)")
t_start = time.perf_counter()
for ep in range(IMDB_EPOCHS):
    order = torch.randperm(n_tr, generator=gen)
    for s in range(0, n_tr, IMDB_BATCH):
        b = order[s : s + IMDB_BATCH]
        L = int(lengths[b].max())  # trim the batch to its own longest review
        loss = F.binary_cross_entropy_with_logits(clf(padded[b, :L], lengths[b]), labels[b])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(clf.parameters(), CLIP)
        opt.step()
    print(f"epoch {ep + 1}: val accuracy {val_accuracy(clf):.4f}")
print(f"~ IMDB training: {time.perf_counter() - t_start:.0f} s")
acc_ok = val_accuracy(clf)
acc_bug = val_accuracy(clf, buggy=True, pad_to=MAX_LEN)
print(f"same weights, read correctly (packed, masked mean):          val accuracy {acc_ok:.4f}")
print(f"same weights, no packing + mean over all {MAX_LEN} positions (bug): val accuracy {acc_bug:.4f}")
print("E1.2 TF-IDF uni+bigram + logistic regression on the same split: val accuracy 0.8965")

# %%
# Key plot: the character-model loss curves; copy-task accuracy during training; one memory unit's cell value.
fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=110)
for (kind, c), ls in zip(curves.items(), ["-", "--", "-."]):
    sm = np.convolve(c, np.ones(50) / 50, mode="valid")
    axes[0].plot(np.arange(len(sm)) + 50, sm, ls=ls, label=f"{kind} (val {val_losses[kind]:.3f})")
axes[0].axhline(bigram_loss, color="tab:red", ls=":", label=f"bigram baseline ({bigram_loss:.3f})")
axes[0].set_ylim(1.4, 2.8)
axes[0].set_xlabel("training step")
axes[0].set_ylabel("train cross-entropy, 50-step mean (nats/char)")
axes[0].set_title("Char model, equal parameters:\nthe plain RNN is ahead at 2,000 steps")
axes[0].legend(fontsize=8)
for (name, accs), mk in zip(copy_curves.items(), "os^Dvx"):
    axes[1].plot(np.arange(1, len(accs) + 1) * 50, accs, marker=mk, ms=4, label=name)
axes[1].set_ylim(0, 1.05)
axes[1].set_xlabel("training step")
axes[1].set_ylabel("test accuracy (chance 0.125)")
axes[1].set_title(f"Copy after {COPY_DELAY} steps: only gated cells\nwith a memory-friendly gate bias learn it")
axes[1].legend(fontsize=7, loc="center right")
for k in range(8):
    axes[2].plot(np.arange(1, traj.shape[1] + 1), traj[k].numpy(), ls=["-", "--", "-.", ":"][k % 4], label=f"symbol {k}")
axes[2].set_xlabel(f"time step (1 = symbol, 2-{COPY_DELAY + 1} = noise, {COPY_DELAY + 2} = '?')")
axes[2].set_ylabel(f"cell value c_t of unit {best} (mean per symbol)")
axes[2].set_title("Trained LSTM: the first symbol is still\nreadable from the cell state 50 steps later")
axes[2].legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(IMG / "e2_2_gates_loss.png", dpi=95, bbox_inches="tight")
plt.show()
plt.close(fig)

# %%
# Try this (not graded):
# - COPY_DELAY = 100: which gate bias does the LSTM need now? Compute sigmoid(b) ** 100 first.
# - Keep the FIRST MAX_LEN tokens of each review instead of the last. Which part of a review carries the verdict?
# - nn.LSTM(..., bidirectional=True) for IMDB: concatenate the two final states.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
