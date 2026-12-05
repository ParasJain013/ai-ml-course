# %% [markdown]
# # E2.1 Recurrent networks and backpropagation through time; why gradients vanish — lab
# Lesson: lessons/E/e2_1_rnn_bptt.md
# Run: uv run python labs/E/e2_1_rnn_bptt.py   (CPU, defaults: ~3 min; the first run downloads tiny Shakespeare,
#      ~1.1 MB, into data/tiny_shakespeare/)
# GPU: helpful only for GPU_SCALE (hidden 512, 2 layers, 20,000 steps)

# %%
from __future__ import annotations

import math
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
from torch import nn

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
OUT = ROOT / "outputs" / "e2_1"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "E" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (T4). Defaults fit the laptop CPU in < 5 min.
GPU_SCALE = False
HIDDEN = 512 if GPU_SCALE else 128  # hidden size H
LAYERS = 2 if GPU_SCALE else 1
EMB = 64  # character embedding size (the RNN's d_in)
SEQ_LEN = 64  # characters per training window (the T of BPTT)
BATCH = 32
STEPS = 20_000 if GPU_SCALE else 2_000
LR = 2e-3
CLIP = 1.0  # gradient-norm clipping threshold
TBPTT_K = 16  # chunk length for the truncated-BPTT comparison
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand, part 1: the forward pass of an RNN with H = 2, d_in = 1, three steps.
section("worked example by hand: forward, H = 2")
W_xh = np.array([[0.5], [-1.0]])  # (H, d_in) = (2, 1)
W_hh = np.array([[0.5, 0.0], [0.5, 0.5]])  # (H, H) = (2, 2)
b_h = np.array([0.0, 0.25])  # (H,)
xs = [np.array([1.0]), np.array([0.5]), np.array([-1.0])]  # x_1, x_2, x_3, each (d_in,) = (1,)
h = np.zeros(2)  # h_0
for t, x in enumerate(xs, start=1):
    a = W_xh @ x + W_hh @ h + b_h  # (H,)
    print(f"t={t}: a = W_xh x + W_hh h_prev + b = {np.round(W_xh @ x, 4).tolist()} + "
          f"{np.round(W_hh @ h, 4).tolist()} + {b_h.tolist()} = {np.round(a, 4).tolist()} -> h = tanh(a) = "
          f"{np.round(np.tanh(a), 4).tolist()}")
    h = np.tanh(a)

# %%
# Worked example by hand, part 2: BPTT on a scalar RNN (H = d_in = 1), loss on the last state only.
section("worked example by hand: BPTT, H = 1")
w_x, w_h, x_s, y_target = 1.0, 0.5, [1.0, 0.0, 0.0], 1.0
hs = [0.0]
for x in x_s:
    hs.append(math.tanh(w_x * x + w_h * hs[-1]))
loss = 0.5 * (hs[3] - y_target) ** 2
print(f"h = {[round(v, 4) for v in hs]} (h_0 .. h_3); L = 0.5 (h_3 - y)^2 = {loss:.4f}")
dh = hs[3] - y_target  # dL/dh_3
g_wh = g_wx = 0.0
for t in (3, 2, 1):
    delta = dh * (1 - hs[t] ** 2)  # dL/da_t
    g_wh += delta * hs[t - 1]
    g_wx += delta * x_s[t - 1]
    print(f"t={t}: dL/dh_t = {dh:.4f}, delta_t = dL/dh_t * (1 - h_t^2) = {delta:.4f}, "
          f"adds {delta * hs[t - 1]:.4f} to dL/dw_h and {delta * x_s[t - 1]:.4f} to dL/dw_x")
    dh = w_h * delta  # dL/dh_{t-1}
print(f"dL/dw_h = {g_wh:.4f}, dL/dw_x = {g_wx:.4f}, dL/dh_0 = {dh:.4f}")
prod = np.prod([w_h * (1 - hs[t] ** 2) for t in (1, 2, 3)])
print(f"dh_3/dh_0 = product of w_h (1 - h_t^2) over t = 1..3 = {prod:.4f}")
# Check with autograd
wx_t = torch.tensor(w_x, dtype=torch.float64, requires_grad=True)
wh_t = torch.tensor(w_h, dtype=torch.float64, requires_grad=True)
h_t = torch.zeros((), dtype=torch.float64)
for x in x_s:
    h_t = torch.tanh(wx_t * x + wh_t * h_t)
(0.5 * (h_t - y_target) ** 2).backward()
print(f"autograd: dL/dw_h = {wh_t.grad.item():.4f}, dL/dw_x = {wx_t.grad.item():.4f}")

# %%
# From scratch in NumPy: forward over (T, B, d_in) and BPTT, with a linear read-out and softmax cross-entropy at
# every step (the loss of a character language model). Shapes in the math: W_xh (H, d_in), W_hh (H, H), as PyTorch
# stores them; in the batched code rows are examples, so x_t W_xh^T.
section("from scratch: RNN forward and BPTT in NumPy")


def rnn_forward(X: FloatArray, h0: FloatArray, W_xh: FloatArray, W_hh: FloatArray, b: FloatArray) -> FloatArray:
    """Run the recurrence. X (T, B, d_in), h0 (B, H) -> Hs (T + 1, B, H), with Hs[0] = h0."""
    T, B, _ = X.shape
    Hs = np.zeros((T + 1, B, h0.shape[1]))
    Hs[0] = h0
    for t in range(T):
        Hs[t + 1] = np.tanh(X[t] @ W_xh.T + Hs[t] @ W_hh.T + b)  # (B, H)
    return Hs


def softmax(Z: FloatArray) -> FloatArray:
    Z = Z - Z.max(axis=-1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=-1, keepdims=True)


def rnn_loss_and_grads(X, Y, h0, W_xh, W_hh, b, W_hy, c):
    """Mean cross-entropy over all T * B predictions, and BPTT gradients.
    X (T, B, d_in), Y (T, B) int class ids, W_hy (K, H), c (K,). Returns loss, dict of grads (same shapes)."""
    T, B, _ = X.shape
    Hs = rnn_forward(X, h0, W_xh, W_hh, b)  # (T + 1, B, H)
    P = softmax(Hs[1:] @ W_hy.T + c)  # (T, B, K)
    loss = -np.log(P[np.arange(T)[:, None], np.arange(B)[None, :], Y]).mean()
    dZ = P.copy()
    dZ[np.arange(T)[:, None], np.arange(B)[None, :], Y] -= 1
    dZ /= T * B  # dL/dlogits, (T, B, K)
    g = {k: np.zeros_like(v) for k, v in dict(W_xh=W_xh, W_hh=W_hh, b=b, W_hy=W_hy, c=c).items()}
    g["W_hy"] = np.einsum("tbk,tbh->kh", dZ, Hs[1:])
    g["c"] = dZ.sum(axis=(0, 1))
    dh_next = np.zeros_like(h0)  # gradient arriving at h_t from step t + 1 (none after the last step)
    for t in reversed(range(T)):
        dh = dZ[t] @ W_hy + dh_next  # (B, H): from this step's output and from the future
        da = dh * (1 - Hs[t + 1] ** 2)  # (B, H): through tanh
        g["W_xh"] += da.T @ X[t]  # (H, d_in)
        g["W_hh"] += da.T @ Hs[t]  # (H, H): uses h_{t-1}, kept from the forward pass
        g["b"] += da.sum(axis=0)
        dh_next = da @ W_hh  # (B, H): to h_{t-1}
    g["h0"] = dh_next
    return loss, g


T_, B_, D_, H_, K_ = 6, 3, 4, 5, 7
params = dict(W_xh=rng.normal(0, 0.5, (H_, D_)), W_hh=rng.normal(0, 0.5, (H_, H_)), b=rng.normal(0, 0.1, H_),
              W_hy=rng.normal(0, 0.5, (K_, H_)), c=rng.normal(0, 0.1, K_))
X_ = rng.normal(size=(T_, B_, D_))
Y_ = rng.integers(0, K_, size=(T_, B_))
h0_ = rng.normal(0, 0.5, (B_, H_))
loss_np, g_np = rnn_loss_and_grads(X_, Y_, h0_, **params)
print(f"X {X_.shape}, h0 {h0_.shape}, W_xh {params['W_xh'].shape}, W_hh {params['W_hh'].shape}, "
      f"W_hy {params['W_hy'].shape}; loss {loss_np:.6f}")

# The same computation with autograd, in float64, on the same numbers.
tp = {k: torch.tensor(v, requires_grad=True) for k, v in params.items()}
th0 = torch.tensor(h0_, requires_grad=True)
h_cur = th0
logits = []
for t in range(T_):
    h_cur = torch.tanh(torch.tensor(X_[t]) @ tp["W_xh"].T + h_cur @ tp["W_hh"].T + tp["b"])
    logits.append(h_cur @ tp["W_hy"].T + tp["c"])
loss_t = F.cross_entropy(torch.stack(logits).reshape(-1, K_), torch.tensor(Y_).reshape(-1))
loss_t.backward()
print(f"autograd loss {loss_t.item():.6f}")
for k in ["W_xh", "W_hh", "b", "W_hy", "c"]:
    print(f"d{k:5s} max |NumPy - autograd| = {np.abs(g_np[k] - tp[k].grad.numpy()).max():.1e}")
print(f"dh0    max |NumPy - autograd| = {np.abs(g_np['h0'] - th0.grad.numpy()).max():.1e}")
assert all(np.allclose(g_np[k], tp[k].grad.numpy(), rtol=1e-6, atol=1e-8) for k in tp)
print("BPTT matches autograd: OK")

# nn.RNN computes the same forward pass once its weights are copied in (it has two biases, b_ih + b_hh).
rnn64 = nn.RNN(D_, H_, dtype=torch.float64)
with torch.no_grad():
    rnn64.weight_ih_l0.copy_(torch.tensor(params["W_xh"]))
    rnn64.weight_hh_l0.copy_(torch.tensor(params["W_hh"]))
    rnn64.bias_ih_l0.copy_(torch.tensor(params["b"]))
    rnn64.bias_hh_l0.zero_()
    out64, _ = rnn64(torch.tensor(X_), torch.tensor(h0_)[None])
Hs_np = rnn_forward(X_, h0_, params["W_xh"], params["W_hh"], params["b"])
print(f"nn.RNN output {tuple(out64.shape)}, max |NumPy - nn.RNN| = {np.abs(Hs_np[1:] - out64.numpy()).max():.1e}")

# %%
# Data: tiny Shakespeare, about 1.1 MB of plays as one text file. Contiguous split: first 90% train, last 10% val.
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
print(f"{len(text):,} characters, vocabulary {V}: {''.join(chars)!r}")
print(f"train {len(train_ids):,} characters, validation {len(val_ids):,} (the last 10%, a contiguous block)")
print(repr(text[:60]))

# %%
# Baselines that need no training: unigram and bigram counts with add-one smoothing, scored on validation.
section("baselines: unigram and bigram counts")
uni = torch.bincount(train_ids, minlength=V).double() + 1
uni_loss = -(uni / uni.sum()).log()[val_ids].mean().item()
big = torch.ones(V, V, dtype=torch.float64)  # add-one smoothing
big.index_put_((train_ids[:-1], train_ids[1:]), torch.ones(n_train - 1, dtype=torch.float64), accumulate=True)
big_logp = (big / big.sum(1, keepdim=True)).log()
bigram_loss = -big_logp[val_ids[:-1], val_ids[1:]].mean().item()
print(f"uniform guess: ln {V} = {math.log(V):.4f} nats/char")
print(f"unigram (character frequencies): {uni_loss:.4f} nats/char")
print(f"bigram  (next char given this char): {bigram_loss:.4f} nats/char  <- the baseline to beat")

# %%
# The character language model in PyTorch: embedding -> nn.RNN -> linear read-out, time-major (T, B).
section("character RNN language model (nn.RNN)")


class CharRNN(nn.Module):
    def __init__(self, vocab: int, emb: int, hidden: int, layers: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.rnn = nn.RNN(emb, hidden, num_layers=layers)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, idx: torch.Tensor, h0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """idx (T, B) int -> logits (T, B, V), h_T (layers, B, H)."""
        out, hT = self.rnn(self.emb(idx), h0)  # (T, B, H)
        return self.head(out), hT


def get_batch(data: torch.Tensor, T: int, B: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """B random windows of T characters and the same windows shifted by one: x, y each (T, B)."""
    s = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
    x = torch.stack([data[i : i + T] for i in s.tolist()], dim=1)
    y = torch.stack([data[i + 1 : i + T + 1] for i in s.tolist()], dim=1)
    return x, y


@torch.no_grad()
def stream_loss(model: CharRNN, data: torch.Tensor, n_streams: int = 16, chunk: int = 256) -> float:
    """Mean next-char loss over a whole text: cut it into n_streams contiguous pieces, read each in order, carry h."""
    model.eval()
    L = (len(data) - 1) // n_streams
    xs = torch.stack([data[i * L : (i + 1) * L] for i in range(n_streams)], dim=1)  # (L, S)
    ys = torch.stack([data[i * L + 1 : (i + 1) * L + 1] for i in range(n_streams)], dim=1)
    h, total = None, 0.0
    for s in range(0, L, chunk):
        logits, h = model(xs[s : s + chunk], h)
        total += F.cross_entropy(logits.reshape(-1, V), ys[s : s + chunk].reshape(-1), reduction="sum").item()
    model.train()
    return total / (L * n_streams)


def train_lm(mode: str, steps: int, T: int, seed: int = SEED, log: bool = False) -> tuple[CharRNN, list[float]]:
    """mode 'windows': random windows, h0 = 0. mode 'tbptt': B contiguous streams, chunks of T, state carried and
    detached between chunks. Returns the model and the train loss of every step."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = CharRNN(V, EMB, HIDDEN, LAYERS)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    losses, clipped = [], 0
    if mode == "tbptt":
        L = (len(train_ids) - 1) // BATCH
        sx = torch.stack([train_ids[i * L : (i + 1) * L] for i in range(BATCH)], dim=1)  # (L, B) streams
        sy = torch.stack([train_ids[i * L + 1 : (i + 1) * L + 1] for i in range(BATCH)], dim=1)
        pos, h = 0, None
    for step in range(steps):
        if mode == "windows":
            x, y = get_batch(train_ids, T, BATCH, gen)
            h = None
        else:
            if pos + T > L:
                pos, h = 0, None  # back to the start of every stream
            x, y = sx[pos : pos + T], sy[pos : pos + T]
            pos += T
        logits, hT = model(x, h)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        clipped += int(norm > CLIP)
        opt.step()
        if mode == "tbptt":
            h = hT.detach()  # keep the state's value, cut its gradient path: BPTT stops at this chunk
        losses.append(loss.item())
        if log and (step + 1) % 500 == 0:
            print(f"step {step + 1:5d}: train loss (mean of last 500) {np.mean(losses[-500:]):.4f}, "
                  f"val loss {stream_loss(model, val_ids):.4f}")
    if log:
        print(f"gradient norm above {CLIP} (clipped) in {clipped} of {steps} steps")
    return model, losses


t_start = time.perf_counter()
model, train_curve = train_lm("windows", STEPS, SEQ_LEN, log=True)
rnn_val = stream_loss(model, val_ids)
n_params = sum(p.numel() for p in model.parameters())
print(f"parameters {n_params:,}; final val loss {rnn_val:.4f} nats/char against the bigram's {bigram_loss:.4f}")
print(f"~ training: {time.perf_counter() - t_start:.0f} s")

# %%
# Sampling with a temperature: divide the logits by tau before the softmax; tau < 1 sharpens, tau > 1 flattens.
section("sampling with temperature")


@torch.no_grad()
def sample(model: CharRNN, prompt: str, n: int, tau: float, seed: int = SEED) -> str:
    """Feed the prompt, then draw n characters one at a time from softmax(logits / tau)."""
    gen = torch.Generator().manual_seed(seed)
    model.eval()
    idx = torch.tensor([stoi[ch] for ch in prompt])[:, None]  # (T, 1)
    logits, h = model(idx)
    out = []
    for _ in range(n):
        p = F.softmax(logits[-1, 0] / tau, dim=-1)
        nxt = torch.multinomial(p, 1, generator=gen)
        out.append(chars[nxt.item()])
        logits, h = model(nxt[:, None], h)
    model.train()
    return prompt + "".join(out)


toy = torch.tensor([2.0, 1.0, 0.0])
for tau in (0.5, 1.0, 2.0):
    probs = F.softmax(toy / tau, 0).double().numpy()
    print(f"logits {toy.tolist()}, tau {tau}: softmax(logits / tau) = {[round(float(q), 3) for q in probs]}")
for tau in (0.5, 1.0, 1.5):
    print(f"--- tau = {tau} ---")
    print(sample(model, "ROMEO:\n", 160, tau))

# %%
# Vanishing and exploding: the norm of dL/dh_0 when the loss depends only on the last output, against T.
# Random inputs, W_hh drawn with std gain / sqrt(H); float64 so tiny values do not underflow to 0.
section("gradient norm against sequence length")
GAINS = [0.5, 1.0, 3.0]
T_GRID = [1, 2, 5, 10, 20, 30, 40, 60, 80, 100]


def grad_norm_vs_T(gain: float | None, seed: int = SEED) -> list[float]:
    """Median over 5 random input sequences of ||dL/dh_0|| for L = sum(h_T), for each T in T_GRID."""
    torch.manual_seed(seed)
    rnn = nn.RNN(EMB, HIDDEN, dtype=torch.float64)
    if gain is not None:
        with torch.no_grad():
            nn.init.normal_(rnn.weight_hh_l0, std=gain / math.sqrt(HIDDEN))
    res = []
    for T in T_GRID:
        norms = []
        for _ in range(5):
            x = torch.randn(T, 1, EMB, dtype=torch.float64)
            h0 = torch.zeros(1, 1, HIDDEN, dtype=torch.float64, requires_grad=True)
            out, _ = rnn(x, h0)
            (g,) = torch.autograd.grad(out[-1].sum(), h0)
            norms.append(g.norm().item())
        res.append(float(np.median(norms)))
    return res


curves = {"PyTorch default init": grad_norm_vs_T(None)}
for gain in GAINS:
    curves[f"W_hh std {gain}/sqrt(H)"] = grad_norm_vs_T(gain)
print("T:      " + " ".join(f"{T:>8d}" for T in T_GRID))
for name, c in curves.items():
    print(f"{name}:\n        " + " ".join(f"{v:8.1e}" for v in c))
# Why: dh_T/dh_0 is a product of T Jacobians diag(1 - h_t^2) W_hh. Its size is roughly (typical gain per step)^T.
rnn_d = nn.RNN(EMB, HIDDEN)
eig = torch.linalg.eigvals(rnn_d.weight_hh_l0.detach().double()).abs().max().item()
print(f"default init: largest |eigenvalue| of W_hh = {eig:.3f} (< 1, and tanh' <= 1 only shrinks it further)")

# %%
# Clipping: rescale the whole gradient to norm CLIP when it is larger. Direction kept, size capped.
section("gradient clipping")
torch.manual_seed(SEED)
big_rnn = CharRNN(V, EMB, HIDDEN, LAYERS)
with torch.no_grad():
    nn.init.normal_(big_rnn.rnn.weight_hh_l0, std=3.0 / math.sqrt(HIDDEN))
x, y = get_batch(train_ids, SEQ_LEN, BATCH, torch.Generator().manual_seed(1))
logits, _ = big_rnn(x)
F.cross_entropy(logits.reshape(-1, V), y.reshape(-1)).backward()
g_before = torch.cat([p.grad.flatten() for p in big_rnn.parameters()]).clone()
total = nn.utils.clip_grad_norm_(big_rnn.parameters(), CLIP)
g_after = torch.cat([p.grad.flatten() for p in big_rnn.parameters()])
print(f"gain-3 RNN, one batch: gradient norm {total.item():.2f} -> {g_after.norm().item():.4f} after clipping "
      f"to {CLIP}; cosine(before, after) = {F.cosine_similarity(g_before, g_after, dim=0).item():.4f}")


def sgd_run(clip: float | None, steps: int = 300, lr: float = 1.0) -> tuple[list[float], float, float]:
    """Plain SGD from the gain-3 initialization, with or without clipping. Returns the loss per step, the size of
    the first update ||theta_1 - theta_0||, and the share of saturated hidden units (|h| > 0.99) at the end."""
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    m = CharRNN(V, EMB, HIDDEN, LAYERS)
    with torch.no_grad():
        nn.init.normal_(m.rnn.weight_hh_l0, std=3.0 / math.sqrt(HIDDEN))
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    out, first_step = [], 0.0
    for step in range(steps):
        x, y = get_batch(train_ids, SEQ_LEN, BATCH, gen)
        logits, _ = m(x)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        if clip is not None:
            nn.utils.clip_grad_norm_(m.parameters(), clip)
        before = torch.cat([p.detach().flatten() for p in m.parameters()])
        opt.step()
        if step == 0:
            first_step = (torch.cat([p.detach().flatten() for p in m.parameters()]) - before).norm().item()
        out.append(loss.item())
    with torch.no_grad():
        hs, _ = m.rnn(m.emb(x))
        saturated = (hs.abs() > 0.99).float().mean().item()
    return out, first_step, saturated


for clip in (None, CLIP):
    c, first, sat = sgd_run(clip)
    print(f"SGD lr 1.0, gain-3 init, clip {clip}: first update moves the weights by {first:,.1f}; loss at steps "
          f"1/50/100/200/300 = {' '.join(f'{c[i]:.3f}' for i in (0, 49, 99, 199, 299))}; "
          f"saturated units at the end {sat:.2f}")

# %%
# Truncated BPTT: equal characters of training, three ways. Windows of 64 from h = 0 (the main model above);
# windows of 16 from h = 0; and TBPTT: 32 contiguous streams read in chunks of 16, state carried but detached.
section("truncated BPTT")
t_start = time.perf_counter()
k_steps = STEPS * SEQ_LEN // TBPTT_K
_m16, _ = train_lm("windows", k_steps, TBPTT_K)
_mtb, _ = train_lm("tbptt", k_steps, TBPTT_K)
print(f"windows of {SEQ_LEN}, h0 = 0, {STEPS} steps:            val loss {rnn_val:.4f}")
print(f"windows of {TBPTT_K}, h0 = 0, {k_steps} steps:            val loss {stream_loss(_m16, val_ids):.4f}")
print(f"TBPTT, chunks of {TBPTT_K}, state carried, {k_steps} steps: val loss {stream_loss(_mtb, val_ids):.4f}")
print(f"~ truncated-BPTT runs: {time.perf_counter() - t_start:.0f} s")

# %%
# Key plot: left, ||dL/dh_0|| against T (log scale); right, the training curve against the two count baselines.
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=120)
for (name, c), marker in zip(curves.items(), "os^D"):
    axes[0].plot(T_GRID, c, marker=marker, label=name)
axes[0].set_yscale("log")
axes[0].set_xlabel("sequence length T (steps between h_0 and the loss)")
axes[0].set_ylabel("||dL/dh_0|| (log scale)")
axes[0].set_title("Gradients vanish or explode exponentially in T")
axes[0].legend(fontsize=8, loc="best")
smooth = np.convolve(train_curve, np.ones(50) / 50, mode="valid")
axes[1].plot(np.arange(len(smooth)) + 50, smooth, label="RNN train loss (50-step mean)")
axes[1].axhline(bigram_loss, color="tab:red", ls="--", label=f"bigram baseline, val {bigram_loss:.2f}")
axes[1].axhline(uni_loss, color="tab:gray", ls=":", label=f"unigram baseline, val {uni_loss:.2f}")
axes[1].axhline(rnn_val, color="tab:green", ls="-.", label=f"RNN final, val {rnn_val:.2f}")
axes[1].set_xlabel("training step")
axes[1].set_ylabel("cross-entropy (nats per character)")
axes[1].set_title("The RNN passes the bigram baseline within a few hundred steps")
axes[1].legend(fontsize=8, loc="upper right")
axes[1].set_ylim(1.5, 4.3)
fig.tight_layout()
fig.savefig(IMG / "e2_1_gradnorm_loss.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)

# %%
# Try this (not graded):
# - SEQ_LEN = 8 or 256: how do training speed and validation loss change?
# - Remove clip_grad_norm_ from train_lm and set LR = 1e-2. Does Adam still train? (Adam rescales steps itself.)
# - Initialize W_hh as an orthogonal matrix (nn.init.orthogonal_) and redo the gradient-norm plot.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
