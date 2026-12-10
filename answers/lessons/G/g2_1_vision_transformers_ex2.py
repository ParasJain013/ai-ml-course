# %% [markdown]
# # G2.1 exercise 2 — solution: ViT vs CNN as the training set grows, and a ViT without position embeddings
# Run: uv run python answers/lessons/G/g2_1_vision_transformers_ex2.py   (CPU: ~4 min)

# %%
from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 0
rng = np.random.default_rng(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()


def repo_root() -> Path:
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run from inside the ai-ml-course folder.")


ROOT = repo_root()
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "g2_1_ex2"
OUT.mkdir(parents=True, exist_ok=True)
EPOCHS, BATCH_SIZE, N_TEST = 6, 128, 2_000
SIZES = (2_000, 5_000, 20_000)
torch.set_num_threads(8)

fm_tr = torchvision.datasets.FashionMNIST(DATA / "fashion_mnist", train=True, download=True)
fm_te = torchvision.datasets.FashionMNIST(DATA / "fashion_mnist", train=False, download=True)
perm = rng.permutation(len(fm_tr))  # nested subsets: the 2,000 are inside the 5,000, inside the 20,000
idx_te = rng.permutation(len(fm_te))[:N_TEST]
X_all = fm_tr.data[perm[: max(SIZES)]].float().div(255).unsqueeze(1)
mean, std = X_all.mean().item(), X_all.std().item()
X_all = (X_all - mean) / std
y_all = fm_tr.targets[perm[: max(SIZES)]]
X_te = (fm_te.data[idx_te].float().div(255).unsqueeze(1) - mean) / std
y_te = fm_te.targets[idx_te]


class Block(nn.Module):
    """Pre-LN transformer block without a causal mask (from labs/G/g2_1_vision_transformers.py)."""

    def __init__(self, d: int, n_heads: int) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n_heads = n_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.n_heads, -1).transpose(1, 2) for t in (q, k, v))
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, d))
        return x + self.mlp(self.ln2(x))


class TinyViT(nn.Module):
    """(B, 1, 28, 28) -> (B, 10); use_pos=False freezes the position embeddings at zero."""

    def __init__(self, use_pos: bool = True, P: int = 4, d: int = 64, n_heads: int = 4, n_layers: int = 4) -> None:
        super().__init__()
        n = (28 // P) ** 2
        self.patch_embed = nn.Conv2d(1, d, kernel_size=P, stride=P)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, n + 1, d) * 0.02 if use_pos else torch.zeros(1, n + 1, d),
                                requires_grad=use_pos)
        self.blocks = nn.Sequential(*[Block(d, n_heads) for _ in range(n_layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch_embed(x).flatten(2).transpose(1, 2)
        h = torch.cat([self.cls.expand(len(x), -1, -1), h], dim=1)
        return self.head(self.ln(self.blocks(h + self.pos)[:, 0]))


def small_cnn() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 7 * 7, 64), nn.ReLU(), nn.Linear(64, 10))


def train_eval(model: nn.Module, n: int) -> float:
    """The lab's recipe: AdamW, one-cycle to 2e-3, 6 epochs; returns final test accuracy."""
    X, y = X_all[:n], y_all[:n]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.05)
    loader = DataLoader(TensorDataset(X, y), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * len(loader))
    for _ in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    with torch.no_grad():
        return (model(X_te).argmax(1) == y_te).float().mean().item()


# %%
print("== (a) test accuracy against training-set size ==")
res = {"tiny ViT": [], "small CNN": []}
for n in SIZES:
    for name, build in [("tiny ViT", TinyViT), ("small CNN", small_cnn)]:
        torch.manual_seed(SEED)
        res[name].append(train_eval(build(), n))
    print(f"n = {n:6,d}: tiny ViT {res['tiny ViT'][-1]:.4f}, small CNN {res['small CNN'][-1]:.4f}, "
          f"gap {res['small CNN'][-1] - res['tiny ViT'][-1]:+.4f}")

fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
for (name, accs), mk in zip(res.items(), ["o-", "s--"]):
    ax.plot(SIZES, accs, mk, label=name)
ax.set(xscale="log", xlabel="training images (log scale)", ylabel="test accuracy (6 epochs)",
       title="The CNN's lead shrinks as data grows")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "accuracy_vs_data.png", dpi=120, bbox_inches="tight")
plt.close(fig)

# %%
print("\n== (b) no position embeddings, 10,000 images ==")
for use_pos in (True, False):
    torch.manual_seed(SEED)
    acc = train_eval(TinyViT(use_pos=use_pos), 10_000)
    print(f"position embeddings {'on ' if use_pos else 'off'}: test accuracy {acc:.4f}")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
