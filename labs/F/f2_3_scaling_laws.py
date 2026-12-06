# %% [markdown]
# # F2.3 Scaling laws: loss versus parameters, data and compute — lab
# Lesson: lessons/F/f2_3_scaling_laws.md
# Run: uv run python labs/F/f2_3_scaling_laws.py   (CPU, defaults: ~4 min; uses data/tiny_shakespeare/ as in F1.4)
# GPU: helpful. GPU_SCALE = True runs 8 sizes up to ~20M parameters and two compute budgets: VERIFY the time on
#      your session; budget 1-2 hours on a T4 (Kaggle's longer sessions suit it).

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
from scipy.optimize import curve_fit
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
OUT = ROOT / "outputs" / "f2_3"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "F" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop CPU in < 5 min.
# Character-level tokens (V = 65): with a 2,000-token BPE the embedding table would be most of the smallest models.
GPU_SCALE = False
BLOCK = 128 if GPU_SCALE else 64
BATCH = 64 if GPU_SCALE else 32
TOKENS_PER_STEP = BATCH * BLOCK
# (n_layer, d_model, training steps). Non-embedding parameters N = 12 n_layer d^2 (+ small terms). Each size is
# trained ONCE at a constant learning rate after warmup and evaluated at checkpoints (Chinchilla's Approach 1, toy
# version), so one run per size gives its loss at many token counts D.
SIZES = ([(2, 64, 6_000), (2, 96, 6_000), (3, 128, 6_000), (4, 192, 6_000), (4, 256, 6_000), (6, 320, 5_000),
          (6, 384, 4_000), (8, 448, 3_000)] if GPU_SCALE
         else [(1, 16, 3_200), (1, 24, 3_200), (1, 32, 2_400), (2, 32, 1_600), (2, 48, 1_200), (2, 64, 1_200),
               (3, 96, 800)])
CHECKPOINTS = [50, 100, 200, 300, 400, 600, 800, 1_200, 1_600, 2_400, 3_200, 4_000, 5_000, 6_000]
WARMUP = 50
LR = 3e-3 if GPU_SCALE else 1e-2  # these models are tiny and the runs short: a high LR gets them further
SWEEP_STEPS = 3_000 if GPU_SCALE else 800  # the size sweep reads every model at this many steps (same D for all)
ISO_BUDGETS = [3e12, 1e13, 3e13] if GPU_SCALE else [3e10, 1e11, 3e11]  # FLOPs (6 N D) per isoFLOP curve
EVAL_TOKENS = 32_768 if GPU_SCALE else 16_384  # validation tokens scored at each checkpoint
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Data: tiny Shakespeare at the character level, last 10% as validation.
section("data")
TS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
ts_path = DATA / "tiny_shakespeare" / "input.txt"
if not ts_path.exists():
    ts_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {TS_URL}")
    urllib.request.urlretrieve(TS_URL, ts_path)
text = ts_path.read_text(encoding="utf-8")
chars = sorted(set(text))
V = len(chars)
ci = {c: i for i, c in enumerate(chars)}
ids = torch.tensor([ci[c] for c in text])
split = int(0.9 * len(ids))
tr_ids, va_ids = ids[:split], ids[split:]
print(f"vocabulary {V} characters; train {len(tr_ids):,} tokens, validation {len(va_ids):,}")

# %%
# Worked example by hand: the Chinchilla parametric fit L(N, D) = E + A / N^alpha + B / D^beta (Hoffmann et al.,
# 2022, eq. 10: E = 1.69, A = 406.4, B = 410.7, alpha = 0.34, beta = 0.28), and its compute-optimal split.
section("worked example by hand: the Chinchilla fit")
E_c, A_c, B_c, al_c, be_c = 1.69, 406.4, 410.7, 0.34, 0.28


def chin_loss(N: float, D: float) -> float:
    """Hoffmann et al. (2022), eq. 10. N parameters, D training tokens -> predicted loss (nats per token)."""
    return E_c + A_c / N**al_c + B_c / D**be_c


for name, N, D in [("Gopher", 280e9, 300e9), ("Chinchilla", 70e9, 1.4e12)]:
    print(f"{name:<10}: N {N:.0e}, D {D:.1e}: 6 N D = {6 * N * D:.2e} FLOPs; "
          f"A/N^a = {A_c / N**al_c:.4f}, B/D^b = {B_c / D**be_c:.4f}, predicted loss {chin_loss(N, D):.4f}")
C = 6 * 70e9 * 1.4e12
G = (al_c * A_c / (be_c * B_c)) ** (1 / (al_c + be_c))
N_opt = G * (C / 6) ** (be_c / (al_c + be_c))
print(f"compute-optimal at C = {C:.2e}: N_opt = G (C/6)^(b/(a+b)) with G = (aA / bB)^(1/(a+b)) = {G:.4f}: "
      f"N_opt = {N_opt:.3e}, D_opt = C / (6 N_opt) = {C / (6 * N_opt):.3e}, "
      f"{C / (6 * N_opt) / N_opt:.1f} tokens per parameter")
print(f"exponent b/(a+b) = {be_c / (al_c + be_c):.3f} (N_opt grows as C to this power), a/(a+b) = "
      f"{al_c / (al_c + be_c):.3f} (D_opt)")
grid = np.logspace(9.5, 12, 2_000)
num = grid[np.argmin([chin_loss(n_, C / (6 * n_)) for n_ in grid])]
print(f"numerical check: the grid minimum is at N = {num:.3e}")

# %%
# The model: F1.4's GPT, copied, at character level. Non-embedding parameter count as in Kaplan et al. (2020).
section("the model family")


class Block(nn.Module):
    """Pre-LN transformer block (F1.2). x (B, T, d) -> (B, T, d)."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n_heads = n_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.n_heads, d // self.n_heads).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, d))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    """Decoder-only transformer (F1.4). idx (B, T) -> logits (B, T, V)."""

    def __init__(self, n_layer: int, d: int):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(BLOCK, d)
        self.blocks = nn.Sequential(*[Block(d, max(1, d // 32)) for _ in range(n_layer)])  # heads of size 32
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layer))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        return self.head(self.ln_f(self.blocks(x)))


def non_embedding_params(m: GPT) -> int:
    """Parameters outside the token and position tables (the tied head is the token table)."""
    return sum(p.numel() for p in m.parameters()) - m.tok.weight.numel() - m.pos.weight.numel()


for nl, d, _ in SIZES:
    m = GPT(nl, d)
    print(f"{nl} layers, d {d:3d}: non-embedding N {non_embedding_params(m):9,} (12 L d^2 = {12 * nl * d * d:9,}); "
          f"embeddings {m.tok.weight.numel() + m.pos.weight.numel():6,}")


@torch.no_grad()
def val_loss(m: GPT) -> float:
    """Mean cross-entropy (nats per character) over the first EVAL_TOKENS validation tokens, block-sized windows."""
    m.eval()
    n = EVAL_TOKENS // BLOCK
    x = va_ids[: n * BLOCK].view(n, BLOCK).to(DEVICE)
    y = va_ids[1 : n * BLOCK + 1].view(n, BLOCK).to(DEVICE)
    loss = sum(F.cross_entropy(m(x[i : i + 64]).reshape(-1, V), y[i : i + 64].reshape(-1), reduction="sum").item()
               for i in range(0, n, 64))
    m.train()
    return loss / y.numel()


def train(nl: int, d: int, steps: int) -> tuple[int, list[tuple[int, float]], float]:
    """Train one model: linear warmup, then a CONSTANT learning rate, so the checkpoints along the way are usable
    as "trained for D tokens" points. -> (N, [(tokens seen, validation loss)], seconds)."""
    torch.manual_seed(SEED)
    m = GPT(nl, d).to(DEVICE)
    decay = [p for p in m.parameters() if p.dim() >= 2]
    no_decay = [p for p in m.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=LR, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s_: min(1.0, (s_ + 1) / WARMUP))
    g = torch.Generator().manual_seed(SEED)  # every model sees the same batches in the same order
    curve: list[tuple[int, float]] = []
    t = time.perf_counter()
    for step in range(1, steps + 1):
        starts = torch.randint(0, len(tr_ids) - BLOCK - 1, (BATCH,), generator=g)
        offs = starts[:, None] + torch.arange(BLOCK)[None]  # (BATCH, BLOCK) indices
        xb, yb = tr_ids[offs].to(DEVICE), tr_ids[offs + 1].to(DEVICE)
        loss = F.cross_entropy(m(xb).reshape(-1, V), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in CHECKPOINTS:
            curve.append((step * TOKENS_PER_STEP, val_loss(m)))
    return non_embedding_params(m), curve, time.perf_counter() - t


# %%
# One run per size; print each run's loss at every checkpoint.
section(f"training {len(SIZES)} sizes once each ({TOKENS_PER_STEP:,} tokens per step, constant LR {LR} after warmup)")
runs: dict[int, list[tuple[int, float]]] = {}
for nl, d, steps in SIZES:
    N, curve, sec = train(nl, d, steps)
    runs[N] = curve
    print(f"N {N:9,} ({nl} layers, d {d}): " + ", ".join(f"{D_ // 1000}k: {L:.3f}" for D_, L in curve))
    print(f"~ {nl} layers, d {d}, {steps} steps: {sec:.0f} s")
print(f"(the training text is {len(tr_ids):,} characters: past that, a run repeats data, so 'D' is no longer "
      f"all fresh tokens)")

# %%
# The size sweep: every model at the same D. Fit L(N) = E + A / N^alpha with scipy.
D_sweep = SWEEP_STEPS * TOKENS_PER_STEP
section(f"size sweep: every model at D = {D_sweep:,} tokens; fit L(N) = E + A / N^alpha")
Ns = np.array(sorted(runs), dtype=float)
Ls = np.array([dict(runs[int(N)])[D_sweep] for N in Ns])
for N, L in zip(Ns, Ls):
    print(f"N {int(N):9,}: validation loss {L:.4f} nats/char")


def power_law(N_: FloatArray, E: float, A: float, alpha: float) -> FloatArray:
    """L(N) = E + A / N^alpha."""
    return E + A * N_ ** (-alpha)


(E_fit, A_fit, al_fit), cov = curve_fit(power_law, Ns, Ls, p0=(1.5, 10.0, 0.3), bounds=([0, 0, 0.01], [5, 1e6, 2]),
                                        maxfev=20_000)
se = np.sqrt(np.diag(cov))
print(f"fit: L(N) = {E_fit:.3f} + {A_fit:.2f} / N^{al_fit:.3f}   (standard errors: E {se[0]:.3f}, A {se[1]:.2f}, "
      f"alpha {se[2]:.3f})")
print("residuals: " + ", ".join(f"{r:+.4f}" for r in Ls - power_law(Ns, E_fit, A_fit, al_fit)))
slope = np.polyfit(np.log(Ns), np.log(Ls), 1)[0]
print(f"a straight line through log L against log N (no E) has slope {slope:.3f}: the form Kaplan et al. used, "
      f"L = (N_c / N)^alpha_N with alpha_N = 0.076")

# %%
# isoFLOP curves: for each budget C, every size's loss at D = C / (6 N), interpolated between checkpoints.
section("isoFLOP curves: fixed compute C = 6 N D, size against tokens")


def loss_at(curve: list[tuple[int, float]], D_: float) -> float | None:
    """Linear interpolation of loss in log D between checkpoints; None outside the run."""
    Ds = np.array([c[0] for c in curve], dtype=float)
    if D_ < Ds[0] or D_ > Ds[-1]:
        return None
    return float(np.interp(np.log(D_), np.log(Ds), [c[1] for c in curve]))


iso: dict[float, list[tuple[int, float, float]]] = {}
frontier: list[tuple[float, float]] = []
for C_budget in ISO_BUDGETS:
    pts = []
    for N in sorted(runs):
        D_ = C_budget / (6 * N)
        L = loss_at(runs[N], D_)
        if L is not None:
            pts.append((N, D_, L))
    iso[C_budget] = pts
    line = ", ".join(f"N {N:,} ({D_ / N:.0f} tok/param): {L:.3f}" for N, D_, L in pts)
    print(f"C {C_budget:.0e}: {line}")
    j = int(np.argmin([p[2] for p in pts]))
    if j in (0, len(pts) - 1):  # the lowest loss is at an end: the optimum is at or beyond the sizes tried
        print(f"   lowest loss at the {'smallest' if j == 0 else 'largest'} size tried (N {pts[j][0]:,}): "
              f"no minimum inside the range, so no N_opt from this budget")
        continue
    near = pts[j - 1 : j + 2]  # parabola in log N through the minimum and its neighbours (Approach 2)
    coef = np.polyfit(np.log([p[0] for p in near]), [p[2] for p in near], 2)
    n_best = math.exp(-coef[1] / (2 * coef[0]))
    frontier.append((C_budget, n_best))
    print(f"   parabola minimum: N_opt ~ {n_best:,.0f}, D_opt ~ {C_budget / (6 * n_best):,.0f} "
          f"({C_budget / (6 * n_best) / n_best:.0f} tokens per parameter)")
if len(frontier) >= 2:
    a_exp = np.polyfit(np.log([f[0] for f in frontier]), np.log([f[1] for f in frontier]), 1)[0]
    print(f"N_opt against C: N_opt ~ C^{a_exp:.2f} from {len(frontier)} budgets (Chinchilla: 0.46-0.50; Kaplan: 0.73)")

# %%
# Key plot: (left) every size's learning curve; (middle) loss against N at fixed D, log-log, with the straight-line
# power law; (right) the isoFLOP curves.
fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15, 4.2), dpi=80)
for N in sorted(runs):
    ax0.semilogx([c[0] for c in runs[N]], [c[1] for c in runs[N]], "o-", ms=3, label=f"N = {N:,}")
ax0.axvline(D_sweep, color="grey", ls=":", lw=0.8)
ax0.set_xlabel("training tokens D (log)")
ax0.set_ylabel("validation loss, nats/char")
ax0.set_ylim(1.8, 3.3)
ax0.set_title("Learning curves (dotted: the D of the size sweep)")
ax0.legend(fontsize=7)
ax1.loglog(Ns, Ls, "o", label=f"measured at D = {D_sweep / 1e3:.0f}k tokens")
logfit = np.polyfit(np.log(Ns), np.log(Ls), 1)
grid_N = np.logspace(np.log10(Ns.min()) - 0.2, np.log10(Ns.max()) + 0.2, 50)
ax1.loglog(grid_N, np.exp(np.polyval(logfit, np.log(grid_N))), "-", label=f"L proportional to N^{logfit[0]:.3f}")
ax1.set_xlabel("non-embedding parameters N (log)")
ax1.set_ylabel("validation loss, nats/char (log)")
ax1.set_ylim(Ls.min() * 0.95, Ls.max() * 1.05)
ax1.set_title("At fixed D, a straight line on log-log axes")
ax1.legend(fontsize=8)
for C_budget, pts in iso.items():
    ax2.semilogx([p[0] for p in pts], [p[2] for p in pts], "o-", label=f"C = {C_budget:.0e} FLOPs")
for C_budget, n_best in frontier:
    ax2.axvline(n_best, color="grey", ls=":", lw=0.8)
ax2.set_xlabel("non-embedding parameters N (log)")
ax2.set_ylabel("validation loss, nats/char")
ax2.set_title("Fixed compute: too small or too big both lose")
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(IMG / "f2_3_scaling.png", dpi=80, bbox_inches="tight")
plt.show()
plt.close(fig)

# %%
# Try this (not graded):
# - Fit only the 4 smallest models and extrapolate to the 2 largest: how far off is the prediction?
# - SWEEP_STEPS = 300, then 1,600 (drop the last size): does the fitted E (the floor) move? Why, at a fixed D?
# - Use LR = 1e-3 for every size: which models' losses move most, and what does that do to alpha?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
