# %% [markdown]
# # Answer code: E2.2 exercises 1 (check) and 2
# Run: uv run python answers/lessons/E/e2_2_lstm_gru_ex2.py   (CPU, ~6-10 min; needs data/tiny_shakespeare/input.txt and
#      data/imdb/imdb.json.gz, which labs/E/e2_2_lstm_gru.py downloads)

# %%
from __future__ import annotations

import gzip
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

sys.stdout.reconfigure(encoding="utf-8")
SEED = 0
T0 = time.perf_counter()
torch.set_num_threads(4)


def repo_root() -> Path:
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run from inside the ai-ml-course folder.")


ROOT = repo_root()
DATA = ROOT / "data"


def section(name: str) -> None:
    print(f"\n== {name} ==")


def sig(z: float) -> float:
    return 1 / (1 + math.exp(-z))


# %%
section("exercise 1: check of the hand computation")
x, c_prev = 2.0, -0.5
i, f, g, o = sig(0.5 * x), sig(-0.5 * x), math.tanh(x - 1), sig(1.0)
c = f * c_prev + i * g
h = o * math.tanh(c)
print(f"(a) i {i:.4f}, f {f:.4f}, g {g:.4f}, o {o:.4f}; c = {f:.4f}*{c_prev} + {i:.4f}*{g:.4f} = {c:.4f}; h = {h:.4f}")
r, z = sig(2.0), sig(-2.0)
n = math.tanh(-0.5 + r * 1.0)
print(f"(b) r {r:.4f}, z {z:.4f}, n {n:.4f}, h = (1 - z) n + z h_prev = {(1 - z) * n + z * 1.0:.4f}")


def count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


print(f"(c) nn.LSTM(100, 256) {count(nn.LSTM(100, 256)):,}; nn.GRU(100, 256) {count(nn.GRU(100, 256)):,}; "
      f"nn.RNN(100, 512) {count(nn.RNN(100, 512)):,}")
H = min(range(100, 400), key=lambda H: abs(count(nn.LSTM(100, H)) - count(nn.RNN(100, 512))))
print(f"    LSTM hidden size closest to nn.RNN(100, 512): {H} ({count(nn.LSTM(100, H)):,} parameters)")
for factor in (0.97, 0.35):
    print(f"(d) factor {factor}: below 1% after {math.ceil(math.log(0.01) / math.log(factor))} steps")

# %%
section("exercise 2(a): character model, all cells at hidden 128; LSTM 59 for 6,000 steps")
text = (DATA / "tiny_shakespeare" / "input.txt").read_text(encoding="utf-8")
chars = sorted(set(text))
V = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
ids = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
n_train = int(0.9 * len(ids))
train_ids, val_ids = ids[:n_train], ids[n_train:]
EMB, SEQ_LEN, BATCH, LR, CLIP = 64, 64, 32, 2e-3, 1.0


class CharLM(nn.Module):  # from labs/E/e2_2_lstm_gru.py
    def __init__(self, kind: str, hidden: int):
        super().__init__()
        self.emb = nn.Embedding(V, EMB)
        self.rnn = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[kind](EMB, hidden)
        self.head = nn.Linear(hidden, V)

    def forward(self, idx, state=None):
        out, state = self.rnn(self.emb(idx), state)
        return self.head(out), state


@torch.no_grad()
def stream_loss(model, data, n_streams=16, chunk=256):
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


def train_char(kind: str, hidden: int, steps: int) -> None:
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    m = CharLM(kind, hidden)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    t_start = time.perf_counter()
    for step in range(1, steps + 1):
        s = torch.randint(0, len(train_ids) - SEQ_LEN - 1, (BATCH,), generator=gen).tolist()
        xb = torch.stack([train_ids[i : i + SEQ_LEN] for i in s], dim=1)
        yb = torch.stack([train_ids[i + 1 : i + SEQ_LEN + 1] for i in s], dim=1)
        loss = F.cross_entropy(m(xb)[0].reshape(-1, V), yb.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), CLIP)
        opt.step()
        if steps > 2000 and step % 2000 == 0:
            print(f"   {kind} {hidden}, step {step}: val {stream_loss(m, val_ids):.4f}")
    print(f"{kind:4s} hidden {hidden:3d}, {count(m):7,} parameters, {steps} steps: val {stream_loss(m, val_ids):.4f} "
          f"nats/char, {time.perf_counter() - t_start:.0f} s")


for kind in ("RNN", "LSTM", "GRU"):
    train_char(kind, 128, 2000)
train_char("LSTM", 59, 6000)

# %%
section("exercise 2(b): IMDB, final state h_n instead of the masked mean")
with gzip.open(DATA / "imdb" / "imdb.json.gz", "rt", encoding="utf-8") as fh:
    imdb = json.load(fh)


def normalize(t: str) -> str:  # from labs/E/e1_2_bow_tfidf.py
    t = unicodedata.normalize("NFKC", t).replace("<br />", " ")
    t = re.sub(r"https?://\S+|www\.\S+", " <url> ", t)
    return re.sub(r"\s+", " ", t.lower()).strip()


WORD_RE = re.compile(r"<url>|<num>|\w+(?:['’]\w+)*|[^\w\s]")
N_REVIEWS, MAX_LEN, EPOCHS, EMB_DIM, HID, BS = 10_000, 200, 3, 64, 64, 128
pick = np.random.default_rng(SEED).permutation(len(imdb["train"]["text"]))[:N_REVIEWS]
toks = [WORD_RE.findall(normalize(imdb["train"]["text"][i])) for i in pick]
labels = torch.tensor([imdb["train"]["label"][i] for i in pick], dtype=torch.float32)
n_tr = int(0.8 * N_REVIEWS)
counts = Counter(t for doc in toks[:n_tr] for t in doc)
itos = ["<pad>", "<unk>"] + [t for t, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if c >= 5][:20_000]
w2i = {t: i for i, t in enumerate(itos)}
seqs = [[w2i.get(t, 1) for t in doc[-MAX_LEN:]] for doc in toks]
lengths = torch.tensor([len(s) for s in seqs])
padded = torch.zeros(len(seqs), MAX_LEN, dtype=torch.long)
for i, s in enumerate(seqs):
    padded[i, : len(s)] = torch.tensor(s)


class Clf(nn.Module):
    def __init__(self, pool: str):
        super().__init__()
        self.pool = pool
        self.emb = nn.Embedding(len(itos), EMB_DIM, padding_idx=0)
        self.lstm = nn.LSTM(EMB_DIM, HID, batch_first=True)
        self.head = nn.Linear(HID, 1)

    def forward(self, ids_, lens):
        packed = pack_padded_sequence(self.emb(ids_), lens, batch_first=True, enforce_sorted=False)
        out, (h_n, _) = self.lstm(packed)
        if self.pool == "last":  # h_n: (layers, B, H), the state after each review's LAST REAL token
            return self.head(h_n[-1]).squeeze(-1)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids_.shape[1])
        mask = (torch.arange(ids_.shape[1])[None, :] < lens[:, None]).unsqueeze(-1)
        return self.head((out * mask).sum(1) / lens[:, None]).squeeze(-1)


@torch.no_grad()
def val_acc(m) -> float:
    m.eval()
    va = torch.arange(n_tr, N_REVIEWS)
    preds = [m(padded[b, : int(lengths[b].max())], lengths[b]) for b in va.split(256)]
    m.train()
    return ((torch.cat(preds) > 0).float() == labels[va]).float().mean().item()


for pool in ("mean", "last"):
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    m = Clf(pool)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    t_start, accs = time.perf_counter(), []
    for ep in range(EPOCHS):
        for b in torch.randperm(n_tr, generator=gen).split(BS):
            loss = F.binary_cross_entropy_with_logits(m(padded[b, : int(lengths[b].max())], lengths[b]), labels[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), CLIP)
            opt.step()
        accs.append(val_acc(m))
    print(f"{pool:4s} pooling: val accuracy by epoch {' '.join(f'{a:.4f}' for a in accs)} "
          f"({time.perf_counter() - t_start:.0f} s)")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
