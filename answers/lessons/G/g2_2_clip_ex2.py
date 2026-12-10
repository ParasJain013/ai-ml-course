# %% [markdown]
# # G2.2 exercise 2 — solution: the tiny CLIP's temperature, and masking false negatives
# Run: uv run python answers/lessons/G/g2_2_clip_ex2.py   (CPU: ~2.5 min)

# %%
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

SEED = 0
rng = np.random.default_rng(SEED)
T0 = time.perf_counter()


def repo_root() -> Path:
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run from inside the ai-ml-course folder.")


DATA = repo_root() / "data"
N_MNIST, EPOCHS, BATCH = 20_000, 4, 256
torch.set_num_threads(8)

# Data and captions exactly as in labs/G/g2_2_clip.py (same seed, same subset).
mn_tr = torchvision.datasets.MNIST(DATA / "mnist", train=True, download=True)
mn_te = torchvision.datasets.MNIST(DATA / "mnist", train=False, download=True)
idx = rng.permutation(len(mn_tr))[:N_MNIST]
X = ((mn_tr.data[idx].float() / 255 - 0.1307) / 0.3081).unsqueeze(1)
y = mn_tr.targets[idx]
X_te = ((mn_te.data[:2000].float() / 255 - 0.1307) / 0.3081).unsqueeze(1)
y_te = mn_te.targets[:2000]
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TEMPLATES = ["a handwritten {w}", "the digit {w}", "a photo of the number {w}", "the number {n}", "an image of a {w}"]
HELD_OUT = ["{w}", "a photo of a {w}", "the digit {n}"]
vocab = sorted({t for tp in TEMPLATES for c in range(10) for t in tp.format(w=WORDS[c], n=str(c)).split()})
stoi = {w: i + 1 for i, w in enumerate(vocab)}


def tokenize(caps: list[str]) -> torch.Tensor:
    out = torch.zeros(len(caps), 6, dtype=torch.long)
    for i, c in enumerate(caps):
        ids = [stoi[w] for w in c.split()]
        out[i, : len(ids)] = torch.tensor(ids)
    return out


class TinyCLIP(nn.Module):
    """The lab's tiny CLIP; returns the (B, B) logit matrix."""

    def __init__(self, tau: float | None) -> None:
        super().__init__()
        self.image_enc = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 64))
        self.tok = nn.Embedding(len(vocab) + 1, 64, padding_idx=0)
        self.text_proj = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64))
        init = np.log(1 / 0.07) if tau is None else np.log(1 / tau)
        self.logit_scale = nn.Parameter(torch.tensor(init, dtype=torch.float32), requires_grad=tau is None)

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.image_enc(x), dim=1)

    def encode_text(self, ids: torch.Tensor) -> torch.Tensor:
        m = (ids > 0).float().unsqueeze(-1)
        return F.normalize(self.text_proj((self.tok(ids) * m).sum(1) / m.sum(1)), dim=1)

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=100) * self.encode_image(x) @ self.encode_text(ids).T


def run(tau: float | None, mask_false_negatives: bool) -> tuple[float, float, float]:
    """Train; return (last-epoch loss, held-out-ensemble zero-shot accuracy, final 1/tau)."""
    torch.manual_seed(SEED)
    model = TinyCLIP(tau)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.01)
    gen = torch.Generator().manual_seed(SEED)
    for _ in range(EPOCHS):
        perm = torch.randperm(N_MNIST, generator=gen)
        tot, n_b = 0.0, 0
        for b in range(0, N_MNIST - BATCH + 1, BATCH):
            bi = perm[b : b + BATCH]
            tmpl = torch.randint(0, len(TEMPLATES), (BATCH,), generator=gen)
            caps = [TEMPLATES[t].format(w=WORDS[c], n=str(c)) for t, c in zip(tmpl.tolist(), y[bi].tolist())]
            S = model(X[bi], tokenize(caps))  # (B, B)
            if mask_false_negatives:  # same digit, different pair: not a negative, so take it out of the softmax
                same = (y[bi][:, None] == y[bi][None, :]) & ~torch.eye(BATCH, dtype=torch.bool)
                S = S.masked_fill(same, float("-inf"))
            target = torch.arange(BATCH)
            loss = (F.cross_entropy(S, target) + F.cross_entropy(S.T, target)) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, n_b = tot + loss.item(), n_b + 1
    with torch.no_grad():
        img = model.encode_image(X_te)
        cls = torch.stack([F.normalize(model.encode_text(tokenize([t.format(w=WORDS[c], n=str(c)) for t in HELD_OUT]))
                                       .mean(0), dim=0) for c in range(10)])
        acc = ((img @ cls.T).argmax(1) == y_te).float().mean().item()
    return tot / n_b, acc, model.logit_scale.exp().item()


print(f"chance loss log {BATCH} = {np.log(BATCH):.3f}; false-negative floor about log(256 / 10) = {np.log(25.6):.3f}")
print("== (a) temperature ==")
for tau in (1.0, 0.1, 0.01, None):
    loss, acc, scale = run(tau, False)
    label = f"fixed tau = {tau}" if tau else "learned tau"
    print(f"{label:16s}: last-epoch loss {loss:.3f}, zero-shot accuracy {acc:.4f}, final 1/tau {scale:.1f}")
print("== (b) false negatives masked (learned tau) ==")
loss, acc, scale = run(None, True)
print(f"masked          : last-epoch loss {loss:.3f}, zero-shot accuracy {acc:.4f}, final 1/tau {scale:.1f}")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
