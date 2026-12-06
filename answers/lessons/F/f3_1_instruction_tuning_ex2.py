# %% [markdown]
# # F3.1 exercise 2 — reference solution
# Run: uv run python answers/lessons/F/f3_1_instruction_tuning_ex2.py   (CPU, ~3 min; needs data/tiny_shakespeare/ from
#      the lab, and SmolLM2's tokenizer from the Hugging Face cache)

# %%
from __future__ import annotations

import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
from transformers import AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
sys.stdout.reconfigure(encoding="utf-8")
SEED = 0
rng = np.random.default_rng(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)
T0 = time.perf_counter()
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
DATA = ROOT / "data"


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# (a) Labels for multi-turn ChatML: keep every assistant turn's content and its <|im_end|>, mask everything else.
section("(a) assistant-only labels for a multi-turn conversation")
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct",
                                    revision="12fd25f77366fa6b3b4b768ec3050bf629380bac")
IM_START, IM_END = tok.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>"])
ASSIST_HEADER = tok("<|im_start|>assistant\n").input_ids  # [<|im_start|>, 'assistant', '\n']


def assistant_labels(ids: list[int]) -> list[int]:
    """Labels aligned with ids (a Hugging Face model shifts them itself): the token id where the token is part of an
    assistant reply (its content and the closing <|im_end|>), -100 everywhere else, including the headers."""
    labels = [-100] * len(ids)
    i, h = 0, len(ASSIST_HEADER)
    while i < len(ids):
        if ids[i: i + h] == ASSIST_HEADER:
            j = i + h
            while j < len(ids) and ids[j] != IM_END:
                labels[j] = ids[j]
                j += 1
            if j < len(ids):
                labels[j] = ids[j]  # the <|im_end|> that closes the turn: the model must learn to emit it
            i = j + 1
        else:
            i += 1
    return labels


conv = [
    {"role": "system", "content": "You are terse."},
    {"role": "user", "content": "2+2?"},
    {"role": "assistant", "content": "4"},
    {"role": "user", "content": "And times 3?"},
    {"role": "assistant", "content": "12"},
]
ids = tok.apply_chat_template(conv, tokenize=True)
ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
labels = assistant_labels(ids)
for t, lab in zip(ids, labels):
    print(f"  {tok.decode([t])!r:18s} {'-100' if lab == -100 else 'LOSS'}")
kept = tok.decode([t for t, lab in zip(ids, labels) if lab != -100])
print(f"tokens with a loss, decoded: {kept!r}")
assert kept == "4<|im_end|>12<|im_end|>", kept
print("check: only the two replies and their <|im_end|> get a loss: OK")

# %%
# (b) Replay: mix a fraction f of Shakespeare windows into every SFT batch (the lab's part A, otherwise unchanged).
section("(b) part A with Shakespeare replay")
text = (DATA / "tiny_shakespeare" / "input.txt").read_text(encoding="utf-8")
SPECIALS = ["<|user|>", "<|assistant|>", "<|end|>", "<|pad|>"]
chars = sorted(set(text) | set("0123456789"))
itos = chars + SPECIALS
stoi = {c: i for i, c in enumerate(itos)}
V = len(itos)
USER, ASSIST, END, PAD = (stoi[s] for s in SPECIALS)
D_MODEL, N_LAYER, N_HEADS, BLOCK, BATCH = 128, 4, 4, 64, 32
PRETRAIN_STEPS, SFT_STEPS = 400, 500
REPLAY_LEN = 32  # characters per Shakespeare window in an SFT batch (SFT examples are 15-30 tokens)


def encode(s: str) -> list[int]:
    return [stoi[c] for c in s]


def decode(ids_: list[int]) -> str:
    return "".join(itos[i] for i in ids_)


data_ids = torch.tensor(encode(text), dtype=torch.long)
split = int(0.9 * len(data_ids))
tr_text_ids, va_text_ids = data_ids[:split], data_ids[split:]
words = sorted({w for w in text.lower().split() if w.isalpha() and 3 <= len(w) <= 7})
rng.shuffle(words)
n_test = len(words) // 5
test_words, train_words = words[:n_test], words[n_test:]
TASKS = {"reverse": lambda w: w[::-1], "upper": lambda w: w.upper(),
         "vowels": lambda w: str(sum(c in "aeiou" for c in w)), "length": lambda w: str(len(w))}


def chat_ids(instruction: str, response: str | None) -> tuple[list[int], int]:
    prompt = [USER] + encode(instruction) + [END, ASSIST]
    return (prompt + encode(response) + [END] if response is not None else prompt), len(prompt)


def make_example(task: str, w: str) -> tuple[list[int], int]:
    return chat_ids(f"{task}: {w}", TASKS[task](w))


# the lab's model, copied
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
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


def make_optimizer(m: nn.Module, lr: float) -> torch.optim.AdamW:
    decay = [p for p in m.parameters() if p.dim() >= 2]
    no_decay = [p for p in m.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95))


@torch.no_grad()
def text_loss(m: nn.Module) -> float:
    m.eval()
    n = (len(va_text_ids) - 1) // BLOCK
    x = va_text_ids[: n * BLOCK].view(n, BLOCK)
    y = va_text_ids[1: n * BLOCK + 1].view(n, BLOCK)
    return F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1)).item()


# pretraining, exactly as in the lab (same seeds, so the same base model)
torch.manual_seed(SEED)
base = GPT(V, D_MODEL, N_LAYER, N_HEADS, BLOCK)
opt = make_optimizer(base, 2e-3)
g = torch.Generator().manual_seed(SEED)
base.train()
for _ in range(PRETRAIN_STEPS):
    starts = torch.randint(0, len(tr_text_ids) - BLOCK - 1, (BATCH,), generator=g).tolist()
    xb = torch.stack([tr_text_ids[s: s + BLOCK] for s in starts])
    yb = torch.stack([tr_text_ids[s + 1: s + BLOCK + 1] for s in starts])
    loss = F.cross_entropy(base(xb).reshape(-1, V), yb.reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(base.parameters(), 1.0)
    opt.step()
base_state = {k: v.clone() for k, v in base.state_dict().items()}
print(f"base model: held-out Shakespeare loss {text_loss(base):.4f} (lab: 2.0923)")


def collate_mixed(examples: list[tuple[list[int], int]], windows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """SFT examples (loss masked to the response) plus raw text windows (loss on every token), right-padded."""
    rows = [(ids_, start) for ids_, start in examples] + [(w, 1) for w in windows]  # start 1: nothing masked
    T = max(len(ids_) for ids_, _ in rows) - 1
    x = torch.full((len(rows), T), PAD, dtype=torch.long)
    y = torch.full((len(rows), T), -100, dtype=torch.long)
    for i, (ids_, start) in enumerate(rows):
        x[i, : len(ids_) - 1] = torch.tensor(ids_[:-1])
        y[i, : len(ids_) - 1] = torch.tensor(ids_[1:])
        y[i, : start - 1] = -100
    return x, y


@torch.no_grad()
def respond(m: nn.Module, instruction: str, max_new: int = 12) -> str:
    m.eval()
    ids_, _ = chat_ids(instruction, None)
    out: list[int] = []
    for _ in range(max_new):
        nxt = m(torch.tensor([ids_ + out]))[0, -1].argmax().item()
        if nxt == END:
            return decode(out)
        out.append(nxt)
    return decode(out) + "..."


def exact_match(m: nn.Module) -> dict[str, float]:
    return {t: sum(respond(m, f"{t}: {w}") == fn(w) for w in test_words[:50]) / 50 for t, fn in TASKS.items()}


def run_sft(frac_text: float) -> GPT:
    torch.manual_seed(SEED)
    m = GPT(V, D_MODEL, N_LAYER, N_HEADS, BLOCK)
    m.load_state_dict(base_state)
    opt_ = make_optimizer(m, 5e-4)
    r = random.Random(SEED)
    gt = torch.Generator().manual_seed(SEED + 1)
    n_text = round(frac_text * BATCH)
    for _ in range(SFT_STEPS):
        m.train()
        ex = [make_example(r.choice(list(TASKS)), r.choice(train_words)) for _ in range(BATCH - n_text)]
        starts = torch.randint(0, len(tr_text_ids) - REPLAY_LEN - 1, (n_text,), generator=gt).tolist()
        win = [tr_text_ids[s: s + REPLAY_LEN + 1].tolist() for s in starts]
        x, y = collate_mixed(ex, win)
        loss = F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1), ignore_index=-100)
        opt_.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt_.step()
    return m


print(f"{'f':>5s}  {'Shakespeare loss':>16s}  {'mean exact':>10s}  per task")
for f in [0.0, 0.25, 0.5]:
    t = time.perf_counter()
    m = run_sft(f)
    acc = exact_match(m)
    print(f"{f:5.2f}  {text_loss(m):16.4f}  {np.mean(list(acc.values())):10.3f}  "
          + ", ".join(f"{k} {v:.2f}" for k, v in acc.items()) + f"   (~{time.perf_counter() - t:.0f} s)")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
