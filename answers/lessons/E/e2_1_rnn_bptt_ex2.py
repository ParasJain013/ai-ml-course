# %% [markdown]
# # Answer code: E2.1 exercises 1 (check) and 2
# Run: uv run python answers/lessons/E/e2_1_rnn_bptt_ex2.py   (CPU, ~3 min; needs data/tiny_shakespeare/input.txt,
#      which labs/E/e2_1_rnn_bptt.py downloads)

# %%
from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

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
OUT = ROOT / "outputs" / "e2_1_answers"
OUT.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
section("exercise 1: check of the hand computation")
w_x, w_h, xs, y = 0.5, -1.0, [2.0, 0.0, 1.0], 0.5
hs = [0.0]
for x in xs:
    hs.append(math.tanh(w_x * x + w_h * hs[-1]))
L = 0.5 * (hs[3] - y) ** 2
print(f"h_1..h_3 = {[round(h, 4) for h in hs[1:]]}, L = {L:.4f}")
dh, g_wh, g_wx = hs[3] - y, 0.0, 0.0
for t in (3, 2, 1):
    delta = dh * (1 - hs[t] ** 2)
    print(f"delta_{t} = {delta:.4f}")
    g_wh += delta * hs[t - 1]
    g_wx += delta * xs[t - 1]
    dh = w_h * delta
print(f"dL/dw_h = {g_wh:.4f}, dL/dw_x = {g_wx:.4f}")
print(f"dh_3/dh_0 = {np.prod([w_h * (1 - hs[t] ** 2) for t in (1, 2, 3)]):.4f}")
for w in (0.9, 1.0, 1.1):
    print(f"linear regime, w_h = {w}: |dh_50/dh_0| = {abs(w) ** 50:.4g}")
g = np.array([3.0, -4.0, 12.0])
print(f"clip (3, -4, 12) to norm 2: norm {np.linalg.norm(g):.0f} -> {np.round(g * min(1, 2 / np.linalg.norm(g)), 4).tolist()}")

# %%
section("exercise 2(a): largest singular value of dh_T/dh_0, W_hh = gamma * Q")
rng = np.random.default_rng(SEED)
H, T_MAX = 64, 100
Q, _ = np.linalg.qr(rng.normal(size=(H, H)))
W_xh = rng.normal(size=(H, H)) / math.sqrt(H)  # so W_xh x_t has std about 1 for x_t ~ N(0, I)
X = rng.normal(size=(T_MAX, H))
res = {}
for gamma in (0.9, 1.0, 1.1):
    W = gamma * Q
    for name, inputs in [("zero input", np.zeros_like(X)), ("input std 1", X)]:
        h = rng.normal(size=H) * 0.01
        J = np.eye(H)
        sv = []
        for t in range(T_MAX):
            h = np.tanh(inputs[t] @ W_xh.T + W @ h)
            J = (np.diag(1 - h**2) @ W) @ J  # dh_t/dh_0 = diag(1 - h_t^2) W_hh dh_{t-1}/dh_0
            sv.append(np.linalg.norm(J, 2))
        res[(gamma, name)] = sv
print("T:                        " + " ".join(f"{T:>8d}" for T in (1, 10, 25, 50, 100)))
for (gamma, name), sv in res.items():
    print(f"gamma {gamma}, {name:11s}:    " + " ".join(f"{sv[T - 1]:8.2e}" for T in (1, 10, 25, 50, 100))
          + f"   gamma^100 = {gamma**100:.2e}")
fig, ax = plt.subplots(figsize=(6, 4), dpi=110)
for (gamma, name), sv in res.items():
    ax.plot(range(1, T_MAX + 1), sv, ls="-" if name == "zero input" else "--", label=f"gamma {gamma}, {name}")
for gamma in (0.9, 1.0, 1.1):
    ax.plot(range(1, T_MAX + 1), [gamma**T for T in range(1, T_MAX + 1)], ls=":", color="gray")
ax.set_yscale("log")
ax.set_xlabel("T")
ax.set_ylabel("largest singular value of dh_T/dh_0 (log scale)")
ax.set_title("Saturation shrinks the product below gamma^T")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "ex2a_jacobian.png", dpi=110)
plt.close(fig)

# %%
section("exercise 2(b): window length at equal training characters")
text = (ROOT / "data" / "tiny_shakespeare" / "input.txt").read_text(encoding="utf-8")
chars = sorted(set(text))
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
ids = torch.tensor([stoi[c] for c in text])
n_train = int(0.9 * len(ids))
train_ids, val_ids = ids[:n_train], ids[n_train:]


class CharRNN(nn.Module):  # from labs/E/e2_1_rnn_bptt.py
    def __init__(self):
        super().__init__()
        self.emb, self.rnn, self.head = nn.Embedding(V, 64), nn.RNN(64, 128), nn.Linear(128, V)

    def forward(self, idx, h0=None):
        out, hT = self.rnn(self.emb(idx), h0)
        return self.head(out), hT


@torch.no_grad()
def stream_loss(model, data, n_streams=16, chunk=256):
    model.eval()
    L = (len(data) - 1) // n_streams
    xs_ = torch.stack([data[i * L : (i + 1) * L] for i in range(n_streams)], 1)
    ys_ = torch.stack([data[i * L + 1 : (i + 1) * L + 1] for i in range(n_streams)], 1)
    h, tot = None, 0.0
    for s in range(0, L, chunk):
        lg, h = model(xs_[s : s + chunk], h)
        tot += F.cross_entropy(lg.reshape(-1, V), ys_[s : s + chunk].reshape(-1), reduction="sum").item()
    return tot / (L * n_streams)


CHARS_PER_ROW = 2000 * 64  # the lab's budget: 2,000 steps of 64 characters per batch row
for T in (8, 32, 128):
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    model = CharRNN()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    t_start = time.perf_counter()
    for _ in range(CHARS_PER_ROW // T):
        s = torch.randint(0, len(train_ids) - T - 1, (32,), generator=gen).tolist()
        x = torch.stack([train_ids[i : i + T] for i in s], 1)
        y = torch.stack([train_ids[i + 1 : i + T + 1] for i in s], 1)
        loss = F.cross_entropy(model(x)[0].reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    print(f"window {T:3d}: {CHARS_PER_ROW // T:5d} steps, val loss {stream_loss(model, val_ids):.4f}")
    print(f"~ window {T}: {time.perf_counter() - t_start:.0f} s")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
