# %% [markdown]
# # F3.1 Instruction tuning (SFT) — lab
# Lesson: lessons/F/f3_1_instruction_tuning.md
# Run: uv run python labs/F/f3_1_instruction_tuning.py   (CPU, defaults: ~4 min; uses data/tiny_shakespeare/ as in
#      F1.4, downloads databricks-dolly-15k (13 MB) into data/dolly/, and SmolLM2-135M from the Hugging Face cache)
# Saves two fine-tuned models into data/f3_1/ (gitignored) for the F3.2 and F3.3 labs.
# GPU: helpful (only for GPU_SCALE)

# %%
from __future__ import annotations

import json
import math
import os
import random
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

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import datasets  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
datasets.disable_progress_bars()
datasets.logging.set_verbosity_error()
sys.stdout.reconfigure(encoding="utf-8")

FloatArray = npt.NDArray[np.float64]
SEED = 0
rng = np.random.default_rng(SEED)
random.seed(SEED)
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
OUT = ROOT / "outputs" / "f3_1"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "F" / "img"  # the lesson's key plot, committed
SAVE = DATA / "f3_1"  # fine-tuned models for F3.2 and F3.3, gitignored
for p_ in (OUT, IMG, SAVE):
    p_.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle T4 (load the model in fp16 there). Defaults fit the laptop CPU.
GPU_SCALE = False
# Part A: our own char-level GPT (F1.4's architecture), pretrained briefly on tiny Shakespeare, then SFT.
D_MODEL, N_LAYER, N_HEADS, BLOCK = 128, 4, 4, 64
PRETRAIN_STEPS, SFT_STEPS = 400, 500
BATCH = 32
# Part B: SmolLM2-135M (base) on dolly-15k with our own loop, checked against trl's SFTTrainer.
BASE = "HuggingFaceTB/SmolLM2-135M"
REVISIONS = {
    "HuggingFaceTB/SmolLM2-135M": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "HuggingFaceTB/SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
}
DOLLY_REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
N_SFT = 2_000 if GPU_SCALE else 200  # training examples
MAX_LEN = 512 if GPU_SCALE else 80  # tokens per example (prompt + response); longer rows are skipped on CPU
SFT_BATCH = 8
SFT_LR = 2e-4  # 5e-5 never learned to emit <|im_end|> in 25 steps (see the lesson)
EPOCHS = 1
N_NEW = 40
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")


def flat(s: str, n: int = 110) -> str:
    """Show a generation on one line: newlines as ' | ', cut to n characters."""
    s = s.replace("\n", " | ")
    return s if len(s) <= n else s[: n - 3] + "..."


# %%
# Worked example by hand: one tiny chat example, its labels, and the masked loss.
section("worked example by hand")
example = ["<|user|>", "u", "p", ":", " ", "a", "b", "<|end|>", "<|assistant|>", "A", "B", "<|end|>"]
inputs, targets = example[:-1], example[1:]
first_response = example.index("<|assistant|>")  # targets from here on are the response (shifted by one)
labels = [t if i >= first_response else "-100" for i, t in enumerate(targets)]
print("position:  " + " ".join(f"{i:>13}" for i in range(len(inputs))))
print("input:     " + " ".join(f"{t!r:>13}" for t in inputs))
print("target:    " + " ".join(f"{t!r:>13}" for t in targets))
print("label:     " + " ".join(f"{t if t == '-100' else repr(t):>13}" for t in labels))
p_resp = {"A": 0.5, "B": 0.8, "<|end|>": 0.9}  # the model's probability of each correct response token
losses = [-math.log(p) for p in p_resp.values()]
print(f"response tokens: -ln {list(p_resp.values())} = {[round(x, 4) for x in losses]}; "
      f"masked loss = mean = {sum(losses) / 3:.4f}")
p_prompt = [0.05, 0.3, 0.6, 0.9, 0.02, 0.03, 0.4, 0.95]  # made-up probabilities for the 8 prompt targets
all_losses = [-math.log(p) for p in p_prompt] + losses
print(f"unmasked loss over all {len(all_losses)} targets = {sum(all_losses) / len(all_losses):.4f}: "
      f"{len(p_prompt)} of {len(all_losses)} terms are about predicting the user")
n_params_135m = 134_515_008
print(f"full fine-tuning memory, fp32 + AdamW: weights 4 + gradients 4 + Adam m 4 + Adam v 4 = 16 bytes/param -> "
      f"135M: {16 * n_params_135m / 1e9:.2f} GB, 7B: {16 * 7e9 / 1e9:.0f} GB (before activations)")

# %%
# Part A data: tiny Shakespeare for pretraining, and a synthetic instruction set built from its words.
section("part A: a char-level GPT, a chat format, and a synthetic instruction set")
TS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
ts_path = DATA / "tiny_shakespeare" / "input.txt"
if not ts_path.exists():
    ts_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {TS_URL}")
    urllib.request.urlretrieve(TS_URL, ts_path)
text = ts_path.read_text(encoding="utf-8")
SPECIALS = ["<|user|>", "<|assistant|>", "<|end|>", "<|pad|>"]
chars = sorted(set(text) | set("0123456789"))
itos = chars + SPECIALS
stoi = {c: i for i, c in enumerate(itos)}
V = len(itos)
USER, ASSIST, END, PAD = (stoi[s] for s in SPECIALS)


def encode(s: str) -> list[int]:
    """Characters to ids (no specials inside plain text)."""
    return [stoi[c] for c in s]


def decode(ids: list[int]) -> str:
    """Ids to text, specials written out."""
    return "".join(itos[i] for i in ids)


data_ids = torch.tensor(encode(text), dtype=torch.long)
split = int(0.9 * len(data_ids))
tr_text_ids, va_text_ids = data_ids[:split], data_ids[split:]

words = sorted({w for w in text.lower().split() if w.isalpha() and 3 <= len(w) <= 7})
rng.shuffle(words)
n_test = len(words) // 5
test_words, train_words = words[:n_test], words[n_test:]
TASKS = {
    "reverse": lambda w: w[::-1],
    "upper": lambda w: w.upper(),
    "vowels": lambda w: str(sum(c in "aeiou" for c in w)),
    "length": lambda w: str(len(w)),
}


def chat_ids(instruction: str, response: str | None) -> tuple[list[int], int]:
    """Format one turn: <|user|>instruction<|end|><|assistant|>response<|end|>. -> ids, index of the response start."""
    prompt = [USER] + encode(instruction) + [END, ASSIST]
    return (prompt + encode(response) + [END] if response is not None else prompt), len(prompt)


def make_example(task: str, w: str) -> tuple[list[int], int]:
    """One synthetic instruction example as (ids, response start)."""
    return chat_ids(f"{task}: {w}", TASKS[task](w))


print(f"vocabulary: {len(chars)} characters + {len(SPECIALS)} specials = {V}")
print(f"{len(words):,} distinct words of 3-7 letters: {len(train_words):,} for training, {len(test_words):,} held out")
ids0, start0 = make_example("reverse", "stone")
print(f"example: {decode(ids0)!r} -> {len(ids0)} tokens, response starts at index {start0}")
for task in TASKS:
    print(f"  {task}: {decode(make_example(task, 'honest')[0])!r}")

# %%
# Part A model: F1.4's GPT (copied, no dropout), pretrained for a short run on tiny Shakespeare = our "base model".
section(f"part A: pretrain the base model ({PRETRAIN_STEPS} steps on tiny Shakespeare)")


# from labs/F/f1_4_small_gpt.py (dropout removed)
class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention (F1.1). x (B, T, d) -> (B, T, d)."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n_heads = n_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)  # each (B, T, d)
        q, k, v = (t.view(B, T, self.n_heads, d // self.n_heads).transpose(1, 2) for t in (q, k, v))  # (B, h, T, d_k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(a.transpose(1, 2).reshape(B, T, d))  # (B, T, d)


class Block(nn.Module):
    """Pre-LN transformer block (F1.2). x (B, T, d) -> (B, T, d)."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    """Decoder-only transformer. idx (B, T) token ids -> logits (B, T, V)."""

    def __init__(self, vocab: int, d: int, n_layer: int, n_heads: int, block: int):
        super().__init__()
        self.block = block
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(block, d)
        self.blocks = nn.ModuleList(Block(d, n_heads) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight  # weight tying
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
        T = idx.shape[1]
        assert T <= self.block, f"sequence of {T} tokens is longer than the block size {self.block}"
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))  # (B, T, d)
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))  # (B, T, V)


def make_optimizer(m: nn.Module, lr: float) -> torch.optim.AdamW:
    """AdamW with weight decay on matrices only (C3.1)."""
    decay = [p for p in m.parameters() if p.dim() >= 2]
    no_decay = [p for p in m.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95))


@torch.no_grad()
def text_loss(m: nn.Module) -> float:
    """Mean next-character NLL on held-out Shakespeare (nats/char), over non-overlapping windows."""
    m.eval()
    n = (len(va_text_ids) - 1) // BLOCK
    x = va_text_ids[: n * BLOCK].view(n, BLOCK).to(DEVICE)
    y = va_text_ids[1: n * BLOCK + 1].view(n, BLOCK).to(DEVICE)
    return F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1)).item()


torch.manual_seed(SEED)
base_gpt = GPT(V, D_MODEL, N_LAYER, N_HEADS, BLOCK).to(DEVICE)
opt = make_optimizer(base_gpt, 2e-3)
g = torch.Generator().manual_seed(SEED)
t = time.perf_counter()
base_gpt.train()
for step in range(PRETRAIN_STEPS):
    starts = torch.randint(0, len(tr_text_ids) - BLOCK - 1, (BATCH,), generator=g).tolist()
    xb = torch.stack([tr_text_ids[s: s + BLOCK] for s in starts]).to(DEVICE)
    yb = torch.stack([tr_text_ids[s + 1: s + BLOCK + 1] for s in starts]).to(DEVICE)
    loss = F.cross_entropy(base_gpt(xb).reshape(-1, V), yb.reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(base_gpt.parameters(), 1.0)
    opt.step()
print(f"{sum(p.numel() for p in base_gpt.parameters()):,} parameters; held-out Shakespeare loss "
      f"{text_loss(base_gpt):.4f} nats/char")
print(f"~ pretraining: {time.perf_counter() - t:.0f} s")
base_state = {k: v.clone() for k, v in base_gpt.state_dict().items()}

# %%
# Part A, from scratch: SFT with the loss masked to the response, and the same run without the mask.
section(f"part A: SFT on the chat format ({SFT_STEPS} steps), with and without the loss mask")


def collate(examples: list[tuple[list[int], int]], mask_prompt: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad a batch. -> inputs (B, T), labels (B, T): next token, or -100 where no loss is taken."""
    T = max(len(ids) for ids, _ in examples) - 1
    x = torch.full((len(examples), T), PAD, dtype=torch.long)
    y = torch.full((len(examples), T), -100, dtype=torch.long)
    for i, (ids, start) in enumerate(examples):
        x[i, : len(ids) - 1] = torch.tensor(ids[:-1])
        y[i, : len(ids) - 1] = torch.tensor(ids[1:])
        if mask_prompt:
            y[i, : start - 1] = -100  # target index j predicts ids[j + 1]; the response starts at ids[start]
    return x, y


def sample_batch(r: random.Random, word_list: list[str], n: int) -> list[tuple[list[int], int]]:
    """n random (task, word) examples."""
    return [make_example(r.choice(list(TASKS)), r.choice(word_list)) for _ in range(n)]


eval_set = [make_example(task, w) for task in TASKS for w in test_words[:50]]  # 200 held-out examples


@torch.no_grad()
def response_loss(m: nn.Module) -> float:
    """Mean NLL of the response tokens (incl. the closing <|end|>) on the held-out examples."""
    m.eval()
    x, y = collate(eval_set, mask_prompt=True)
    return F.cross_entropy(m(x.to(DEVICE)).reshape(-1, V), y.to(DEVICE).reshape(-1), ignore_index=-100).item()


@torch.no_grad()
def respond(m: nn.Module, instruction: str, max_new: int = 12) -> tuple[str, bool]:
    """Greedy reply to one instruction -> (text before <|end|>, stopped at <|end|>?)."""
    m.eval()
    ids, _ = chat_ids(instruction, None)
    out = []
    for _ in range(max_new):
        nxt = m(torch.tensor([ids + out], device=DEVICE))[0, -1].argmax().item()
        if nxt == END:
            return decode(out), True
        out.append(nxt)
    return decode(out), False


def run_sft(mask_prompt: bool) -> tuple[GPT, list[tuple[int, float]]]:
    """Fine-tune a copy of the base model on the synthetic tasks. -> model, (step, held-out response loss) curve."""
    torch.manual_seed(SEED)
    m = GPT(V, D_MODEL, N_LAYER, N_HEADS, BLOCK).to(DEVICE)
    m.load_state_dict(base_state)
    opt_ = make_optimizer(m, 5e-4)
    r = random.Random(SEED)  # the same batches for both runs
    curve = [(0, response_loss(m))]
    for step in range(1, SFT_STEPS + 1):
        m.train()
        x, y = collate(sample_batch(r, train_words, BATCH), mask_prompt)
        loss = F.cross_entropy(m(x.to(DEVICE)).reshape(-1, V), y.to(DEVICE).reshape(-1), ignore_index=-100)
        opt_.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt_.step()
        if step % 100 == 0:
            curve.append((step, response_loss(m)))
    return m, curve


def task_scores(m: nn.Module) -> tuple[dict[str, float], float]:
    """Exact-match accuracy per task on 50 held-out words each, and the rate of stopping at <|end|>."""
    acc, stops = {}, 0
    for task, fn in TASKS.items():
        hits = 0
        for w in test_words[:50]:
            out, stopped = respond(m, f"{task}: {w}")
            hits += out == fn(w)
            stops += stopped
        acc[task] = hits / 50
    return acc, stops / (50 * len(TASKS))


x_demo, y_demo = collate([make_example("upper", "ab")], mask_prompt=True)
print(f"collate check on 'upper: ab': labels {['-100' if v == -100 else itos[v] for v in y_demo[0].tolist()]}")
t = time.perf_counter()
sft_gpt, curve_masked = run_sft(mask_prompt=True)
nomask_gpt, curve_nomask = run_sft(mask_prompt=False)
print(f"~ two SFT runs: {time.perf_counter() - t:.0f} s")
for name, m in [("base (no SFT)", base_gpt), ("SFT, masked", sft_gpt), ("SFT, no mask", nomask_gpt)]:
    acc, stop = task_scores(m)
    print(f"{name:14s} held-out response loss {response_loss(m):.4f}  stops at <|end|> {stop:.2f}  exact match: "
          + ", ".join(f"{k} {v:.2f}" for k, v in acc.items()))
for instr in ["reverse: castle", "upper: river", "vowels: banana", "length: kingdom"]:
    print(f"  {instr!r:20s} base {respond(base_gpt, instr)[0]!r:16s} SFT {respond(sft_gpt, instr)[0]!r}")
print("instructions in a phrasing never seen in training (SFT, masked):")
for instr in ["reverse this word: castle", "make it uppercase: river", "how many vowels in banana"]:
    print(f"  {instr!r:30s} -> {respond(sft_gpt, instr)[0]!r}")


@torch.no_grad()
def continue_from(m: nn.Module, ids: list[int], n: int = 24) -> str:
    """Greedy continuation of raw ids (no stopping)."""
    m.eval()
    for _ in range(n):
        ids = ids + [m(torch.tensor([ids], device=DEVICE))[0, -1].argmax().item()]
    return decode(ids)


print("given only '<|user|>', what does each model write next?")
print(f"  masked:  {continue_from(sft_gpt, [USER])!r}")
print(f"  no mask: {continue_from(nomask_gpt, [USER])!r}")

# %%
# What changed in the model: small weight changes, and a little forgetting of Shakespeare.
section("part A: what SFT changed in the weights")
rel = {}
for (name, w0), w1 in zip(base_gpt.named_parameters(), sft_gpt.parameters()):
    if w0.dim() >= 2:
        rel[name] = ((w1 - w0).norm() / w0.norm()).item()
print(f"relative change ||W_sft - W_base|| / ||W_base||: median {np.median(list(rel.values())):.3f}, "
      f"max {max(rel.values()):.3f} ({max(rel, key=rel.get)})")
print(f"held-out Shakespeare loss: base {text_loss(base_gpt):.4f} -> SFT {text_loss(sft_gpt):.4f} nats/char")
torch.save({"state": sft_gpt.state_dict(), "itos": itos, "config": [V, D_MODEL, N_LAYER, N_HEADS, BLOCK],
            "test_words": test_words, "train_words": train_words}, SAVE / "tiny_sft.pt")
print("saved data/f3_1/tiny_sft.pt for F3.2")

# %%
# Part B data: databricks-dolly-15k, instructions without a context passage, formatted with a chat template.
section("part B: dolly-15k in the ChatML template")
dolly_path = Path(hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset",
                                  revision=DOLLY_REVISION, local_dir=DATA / "dolly"))
rows = [json.loads(line) for line in dolly_path.read_text(encoding="utf-8").splitlines()]
print(f"{len(rows):,} rows from {dolly_path.relative_to(ROOT).as_posix()} (licence CC BY-SA 3.0; VERIFY)")
tok = AutoTokenizer.from_pretrained(BASE + "-Instruct", revision=REVISIONS[BASE + "-Instruct"])  # has the template
SYSTEM = "You are a helpful assistant."


def to_prompt_completion(instruction: str, response: str) -> dict[str, str]:
    """ChatML strings: the prompt ends with the assistant header; the completion ends with <|im_end|>."""
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": instruction}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return {"prompt": prompt, "completion": response + tok.eos_token}


r = random.Random(SEED)
r.shuffle(rows)
train_rows = []
for row in rows:
    if row["context"].strip() or not row["response"].strip():
        continue  # keep closed-book instructions only
    pc = to_prompt_completion(row["instruction"].strip(), row["response"].strip())
    if len(tok(pc["prompt"] + pc["completion"]).input_ids) <= MAX_LEN:
        train_rows.append(pc)
    if len(train_rows) == N_SFT:
        break
print(f"{len(train_rows)} training examples of at most {MAX_LEN} tokens (no context passage)")
print("first example, exactly as the model sees it:")
print(train_rows[0]["prompt"] + train_rows[0]["completion"])


def tokenize_pc(pc: dict[str, str]) -> tuple[list[int], int]:
    """-> ids of prompt + completion, number of prompt tokens."""
    p_ids = tok(pc["prompt"]).input_ids
    return p_ids + tok(pc["completion"]).input_ids, len(p_ids)


def collate_hf(batch: list[tuple[list[int], int]]) -> dict[str, torch.Tensor]:
    """Right-pad; labels = input ids with -100 on the prompt and on padding (the model shifts them itself)."""
    T = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), T), tok.pad_token_id, dtype=torch.long)
    labels = torch.full((len(batch), T), -100, dtype=torch.long)
    attn = torch.zeros((len(batch), T), dtype=torch.long)
    for i, (ids, n_prompt) in enumerate(batch):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        labels[i, n_prompt: len(ids)] = torch.tensor(ids[n_prompt:])
        attn[i, : len(ids)] = 1
    return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}


def sft_loss(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Mean NLL over response tokens: shift by one, ignore -100 (prompt and padding)."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits  # (B, T, V)
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                           batch["labels"][:, 1:].reshape(-1), ignore_index=-100)


tokenized = [tokenize_pc(pc) for pc in train_rows]
n_resp = sum(len(ids) - n for ids, n in tokenized)
n_all = sum(len(ids) for ids, _ in tokenized)
print(f"{n_all:,} tokens in total, {n_resp:,} of them response tokens ({n_resp / n_all:.0%}): only those get a loss")

# %%
# Part B, check against trl: the same examples through trl's SFTTrainer must give the same token ids and the same loss.
section("part B: our SFT loss against trl's SFTTrainer on the same batch")
from trl import SFTConfig, SFTTrainer  # noqa: E402

model = AutoModelForCausalLM.from_pretrained(BASE, revision=REVISIONS[BASE], dtype=torch.float32).to(DEVICE)
cfg = SFTConfig(output_dir=str(OUT / "trl"), per_device_train_batch_size=SFT_BATCH, max_length=MAX_LEN,
                report_to="none", use_cpu=DEVICE == "cpu", seed=SEED, logging_strategy="no", save_strategy="no")
trainer = SFTTrainer(model=model, args=cfg, train_dataset=datasets.Dataset.from_list(train_rows),
                     processing_class=tok)
print(f"trl defaults (VERIFY (as of 2026-12)): completion_only_loss={cfg.completion_only_loss} (None = on for "
      f"prompt/completion data), packing={cfg.packing}, lr={cfg.learning_rate}, epochs={cfg.num_train_epochs}")
same = sum(trainer.train_dataset[i]["input_ids"] == tokenized[i][0] for i in range(len(tokenized)))
print(f"token ids identical to ours: {same}/{len(tokenized)} examples")
trl_batch = trainer.data_collator([trainer.train_dataset[i] for i in range(SFT_BATCH)])
trl_batch = {k: v.to(DEVICE) for k, v in trl_batch.items()}
our_batch = {k: v.to(DEVICE) for k, v in collate_hf(tokenized[:SFT_BATCH]).items()}
print(f"labels identical (prompt masked to -100): {torch.equal(trl_batch['labels'], our_batch['labels'])}")
model.eval()
with torch.no_grad():
    ours = sft_loss(model, our_batch).item()
    theirs = trainer.compute_loss(model, dict(trl_batch)).item()
print(f"first batch of {SFT_BATCH}: our loss {ours:.5f}, trl {theirs:.5f}")
np.testing.assert_allclose(ours, theirs, rtol=1e-5)  # float32 sums in a different order
print("matches trl SFTTrainer: OK")
del trainer

# %%
# Part B, from scratch: our own training loop (AdamW, linear decay, gradient clipping), one epoch on CPU.
section(f"part B: SFT of SmolLM2-135M, {N_SFT} examples, batch {SFT_BATCH}, {EPOCHS} epoch")


@torch.no_grad()
def answer(m: nn.Module, prompts: list[str], n_new: int = N_NEW) -> list[tuple[str, bool]]:
    """Greedy answers in the chat template (same system prompt as training) -> (text, stopped at <|im_end|>?)."""
    m.eval()
    tok.padding_side = "left"
    texts = [to_prompt_completion(p, "")["prompt"] for p in prompts]
    enc = tok(texts, return_tensors="pt", padding=True).to(DEVICE)
    out = m.generate(**enc, do_sample=False, max_new_tokens=n_new, pad_token_id=tok.pad_token_id)
    res = []
    for row in out[:, enc.input_ids.shape[1]:].tolist():
        stop = tok.eos_token_id in row
        res.append((tok.decode(row[: row.index(tok.eos_token_id)] if stop else row), stop))
    return res


HELD_OUT = [
    "Give three tips for staying focused while studying.",
    "What is the capital of Australia?",
    "Write a haiku about autumn.",
    "Explain what a hash table is in one sentence.",
    "Translate 'good morning' into French.",
]
before = answer(model, HELD_OUT)
steps = EPOCHS * math.ceil(len(tokenized) / SFT_BATCH)
opt = torch.optim.AdamW(model.parameters(), lr=SFT_LR, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - s / steps)  # linear decay to 0, like trl's default
order = list(range(len(tokenized)))
losses_b = []
t = time.perf_counter()
step = 0
for epoch in range(EPOCHS):
    random.Random(SEED + epoch).shuffle(order)
    for i in range(0, len(order), SFT_BATCH):
        model.train()
        batch = {k: v.to(DEVICE) for k, v in collate_hf([tokenized[j] for j in order[i: i + SFT_BATCH]]).items()}
        loss = sft_loss(model, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses_b.append(loss.item())
        step += 1
        if step % 5 == 0 or step == steps:
            print(f"step {step:3d}/{steps}  loss {np.mean(losses_b[-5:]):.4f} (mean of the last 5 batches)")
print(f"~ SFT: {time.perf_counter() - t:.0f} s for {steps} steps")
after = answer(model, HELD_OUT)
for p, (b, bs), (a, as_) in zip(HELD_OUT, before, after):
    print(f"PROMPT {p}")
    print(f"  base {'[stop]' if bs else '[----]'} {flat(b, 100)!r}")
    print(f"  SFT  {'[stop]' if as_ else '[----]'} {flat(a, 100)!r}")
print(f"stopped at <|im_end|> within {N_NEW} tokens: base {sum(s for _, s in before)}/5, "
      f"SFT {sum(s for _, s in after)}/5")
model.save_pretrained(SAVE / "smollm2_135m_sft")
tok.save_pretrained(SAVE / "smollm2_135m_sft")
print("saved data/f3_1/smollm2_135m_sft/ for F3.3")

# %%
# Key plot: (left) part A held-out response loss, masked vs not; (right) part B training loss per step.
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=110)
ax = axes[0]
ax.plot(*zip(*curve_masked), "o-", label="loss masked to the response")
ax.plot(*zip(*curve_nomask), "s--", label="loss on every token")
ax.set_xlabel("SFT step")
ax.set_ylabel("held-out response loss (nats/token)")
ax.set_title("Tiny GPT: the mask puts all the gradient on the answer")
ax.legend()
ax = axes[1]
ax.plot(range(1, len(losses_b) + 1), losses_b, ".-", color="tab:green")
ax.set_xlabel("step (batch of 8)")
ax.set_ylabel("training loss on response tokens (nats/token)")
ax.set_ylim(0, None)
ax.set_title(f"SmolLM2-135M SFT on {N_SFT} dolly examples")
fig.tight_layout()
fig.savefig(IMG / "f3_1_sft.png", dpi=110, bbox_inches="tight")
plt.show()
plt.close(fig)
print("~ saved lessons/F/img/f3_1_sft.png")

# %%
# Try this (not graded):
# - Train part A's SFT for 3x the steps without the mask: does it catch up with the masked run?
# - In part B, drop the system prompt from the template at training time but keep it at test time. What changes?
# - Fine-tune part B for 3 epochs and compare the answers on HELD_OUT: better, or memorized dolly style?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
