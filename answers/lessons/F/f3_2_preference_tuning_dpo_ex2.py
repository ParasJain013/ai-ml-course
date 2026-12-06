# %% [markdown]
# # F3.2 exercise 2 — reference solution
# Run: uv run python answers/lessons/F/f3_2_preference_tuning_dpo_ex2.py   (CPU, ~2 min; needs data/f3_1/tiny_sft.pt
#      from labs/F/f3_1_instruction_tuning.py)

# %%
from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.stdout.reconfigure(encoding="utf-8")
SEED = 0
torch.manual_seed(SEED)
torch.set_num_threads(4)
T0 = time.perf_counter()
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
ckpt = torch.load(ROOT / "data" / "f3_1" / "tiny_sft.pt", weights_only=True)
STEPS, BATCH, LR, BETA, TAU = 200, 32, 1e-4, 0.1, 0.1


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# The lab's model, data and log-probabilities (copied from labs/F/f3_2_preference_tuning_dpo.py).
class CausalSelfAttention(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n_heads = n_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.n_heads, d // self.n_heads).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(a.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab: int, d: int, n_layer: int, n_heads: int, block: int):
        super().__init__()
        self.block = block
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(block, d)
        self.blocks = nn.ModuleList(Block(d, n_heads) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


itos: list[str] = ckpt["itos"]
stoi = {c: i for i, c in enumerate(itos)}
USER, ASSIST, END, PAD = (stoi[s] for s in ["<|user|>", "<|assistant|>", "<|end|>", "<|pad|>"])
train_words, test_words = ckpt["train_words"], ckpt["test_words"]
TASKS = {"reverse": lambda w: w[::-1], "upper": lambda w: w.upper(),
         "vowels": lambda w: str(sum(c in "aeiou" for c in w)), "length": lambda w: str(len(w))}


def load_tiny() -> GPT:
    m = GPT(*ckpt["config"])
    m.load_state_dict(ckpt["state"])
    return m


def encode(s: str) -> list[int]:
    return [stoi[c] for c in s]


def decode(ids: list[int]) -> str:
    return "".join(itos[i] for i in ids)


def prompt_ids(task: str, w: str) -> list[int]:
    return [USER] + encode(f"{task}: {w}") + [END, ASSIST]


def near_miss(task: str, w: str, r: random.Random) -> str:
    """The lab's rejected answers: two letters swapped, one letter not upper-cased, a count off by one."""
    right = TASKS[task](w)
    if task == "reverse":
        i = r.randrange(len(right) - 1)
        swapped = right[:i] + right[i + 1] + right[i] + right[i + 2:]
        return swapped if swapped != right else right[1:]
    if task == "upper":
        i = r.randrange(len(right))
        return right[:i] + right[i].lower() + right[i + 1:]
    return str(int(right) + r.choice([-1, 1]) if right != "0" else 1)


def easy_wrong(task: str, w: str, r: random.Random) -> str:
    """(b) An easy rejected answer: the correct answer for a different, random word."""
    other = r.choice(train_words)
    while TASKS[task](other) == TASKS[task](w):
        other = r.choice(train_words)
    return TASKS[task](other)


def make_pair(task: str, w: str, r: random.Random, wrong: Callable) -> tuple[list[int], list[int], list[int]]:
    return prompt_ids(task, w), encode(TASKS[task](w)) + [END], encode(wrong(task, w, r)) + [END]


def batch_logps(m: nn.Module, prompts: list[list[int]], responses: list[list[int]]) -> torch.Tensor:
    seqs = [p + r for p, r in zip(prompts, responses)]
    T = max(len(s) for s in seqs) - 1
    x = torch.full((len(seqs), T), PAD, dtype=torch.long)
    y = torch.full((len(seqs), T), -100, dtype=torch.long)
    for i, (p, r) in enumerate(zip(prompts, responses)):
        s = p + r
        x[i, : len(s) - 1] = torch.tensor(s[:-1])
        y[i, len(p) - 1: len(s) - 1] = torch.tensor(r)
    logp = F.log_softmax(m(x).float(), dim=-1)
    mask = y != -100
    return (logp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1) * mask).sum(1)


@torch.no_grad()
def respond(m: nn.Module, task: str, w: str, max_new: int = 12) -> str:
    m.eval()
    ids, out = prompt_ids(task, w), []
    for _ in range(max_new):
        nxt = m(torch.tensor([ids + out]))[0, -1].argmax().item()
        if nxt == END:
            return decode(out)
        out.append(nxt)
    return decode(out) + "..."


def exact_match(m: nn.Module) -> float:
    return float(np.mean([respond(m, t, w) == fn(w) for t, fn in TASKS.items() for w in test_words[:50]]))


ref = load_tiny()
ref.requires_grad_(False)
ref.eval()
heldout = [make_pair(t, w, random.Random(i), near_miss) for i, (t, w) in
           enumerate((t, w) for t in TASKS for w in test_words[50:100])]  # the lab's 200 held-out pairs


@torch.no_grad()
def evaluate(m: nn.Module) -> dict[str, float]:
    """Pair accuracy, change in log pi (chosen, rejected), KL per response token, exact match."""
    m.eval()
    p, c, rj = (list(t) for t in zip(*heldout))
    dw = batch_logps(m, p, c) - batch_logps(ref, p, c)
    dl = batch_logps(m, p, rj) - batch_logps(ref, p, rj)
    seqs = [pp + cc for pp, cc in zip(p, c)]
    T = max(len(s) for s in seqs)
    x = torch.full((len(seqs), T), PAD, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.bool)
    for i, (pp, cc) in enumerate(zip(p, c)):
        x[i, : len(pp) + len(cc)] = torch.tensor(pp + cc)
        mask[i, len(pp) - 1: len(pp) + len(cc) - 1] = True
    lp, lq = F.log_softmax(m(x), -1), F.log_softmax(ref(x), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)[mask].mean().item()
    return {"pair acc": (dw > dl).float().mean().item(), "d chosen": dw.mean().item(), "d rejected": dl.mean().item(),
            "KL": kl, "exact": exact_match(m)}


def dpo(h: torch.Tensor) -> torch.Tensor:
    """h = log-ratio difference in nats, (B,). DPO: -log sigmoid(beta h)."""
    return -F.logsigmoid(BETA * h).mean()


def ipo(h: torch.Tensor) -> torch.Tensor:
    """IPO (Azar et al., 2023): (h - 1/(2 tau))^2. It pulls h to a fixed target instead of pushing it to infinity."""
    return ((h - 1 / (2 * TAU)) ** 2).mean()


def train(loss_fn: Callable, wrong: Callable) -> nn.Module:
    torch.manual_seed(SEED)
    pol = load_tiny()
    opt = torch.optim.AdamW(pol.parameters(), lr=LR, weight_decay=0.0)
    r = random.Random(SEED)
    for _ in range(STEPS):
        pol.train()
        p, c, rj = (list(t) for t in zip(*[make_pair(r.choice(list(TASKS)), r.choice(train_words), r, wrong)
                                           for _ in range(BATCH)]))
        both = batch_logps(pol, p + p, c + rj)
        with torch.no_grad():
            rb = batch_logps(ref, p + p, c + rj)
        h = (both[:BATCH] - rb[:BATCH]) - (both[BATCH:] - rb[BATCH:])
        loss = loss_fn(h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
        opt.step()
    return pol


# %%
section(f"IPO vs DPO, and easy vs near-miss rejected answers ({STEPS} steps, beta {BETA}, tau {TAU})")
print("held-out metrics are on the lab's 200 near-miss pairs; exact match on 4 tasks x 50 held-out words")
print(f"{'run':34s} {'pair acc':>8s} {'d chosen':>9s} {'d rejected':>10s} {'KL':>7s} {'exact':>6s}")
print(f"{'SFT model (start)':34s} {'-':>8s} {0:9.2f} {0:10.2f} {0:7.3f} {exact_match(ref):6.3f}")
for name, fn, wrong in [("DPO, near-miss rejected (the lab)", dpo, near_miss),
                        ("IPO, near-miss rejected", ipo, near_miss),
                        ("DPO, easy rejected", dpo, easy_wrong)]:
    t = time.perf_counter()
    res = evaluate(train(fn, wrong))
    print(f"{name:34s} {res['pair acc']:8.2f} {res['d chosen']:+9.2f} {res['d rejected']:+10.2f} {res['KL']:7.3f} "
          f"{res['exact']:6.3f}   (~{time.perf_counter() - t:.0f} s)")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
