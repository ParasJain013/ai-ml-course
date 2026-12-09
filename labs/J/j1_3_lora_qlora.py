# %% [markdown]
# # J1.3 LoRA and QLoRA — lab
# Lesson: lessons/J/j1_3_lora_qlora.md
# Run: uv run python labs/J/j1_3_lora_qlora.py   (CPU, defaults: ~4 min; uses data/tiny_shakespeare/ and
#      data/banking77/ (downloaded if missing, ~1.5 MB) and the GPT-2 small and SmolLM2-135M-Instruct weights,
#      ~500 MB and ~270 MB, into the Hugging Face cache on first use)
# GPU: required only for GPU_SCALE = True (QLoRA needs CUDA: bitsandbytes 4-bit kernels). On Colab or Kaggle:
#      pip install the pinned peft, trl and bitsandbytes (uv sync --group gpu on a Linux box), set GPU_SCALE = True.

# %%
from __future__ import annotations

import copy
import gc
import json
import logging
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import httpx
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
import datasets  # noqa: E402
import mlflow  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.trainer_callback import PrinterCallback  # noqa: E402
from transformers.pytorch_utils import Conv1D  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
datasets.disable_progress_bars()
logging.getLogger("mlflow").setLevel(logging.ERROR)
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
OUT = ROOT / "outputs" / "j1_3"  # scratch figures, the MLflow store, trl output, gitignored
IMG = ROOT / "lessons" / "J" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: sized for a free Colab/Kaggle T4 (16 GB, fp16 only, no bf16). The QLoRA part needs it.
# The GPU path was written against the pinned versions but NOT run when this lab was generated (no CUDA on the
# authoring laptop): VERIFY (as of 2026-12) on your first Colab/Kaggle run, and expect to fix a version mismatch.
GPU_SCALE = False
# Part 1: our own byte-level GPT (F1.4's architecture), pretrained on Shakespeare, then adapted to Python source code.
D_MODEL, N_LAYER, N_HEADS, BLOCK = (128, 4, 4, 64) if GPU_SCALE else (64, 4, 4, 64)
BATCH = 32 if GPU_SCALE else 16
PRETRAIN_STEPS, FT_STEPS = (2000, 600) if GPU_SCALE else (400, 150)
FULL_LR, LORA_LR = 1e-3, 5e-3  # LoRA trains far fewer weights and usually wants a ~10x larger learning rate
RANKS = [1, 2, 4, 8, 16]
# Part 3: LoRA SFT with trl on a P9-style task (Banking77 intents -> one label). CPU: fp32 135M; GPU: 4-bit QLoRA.
SFT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct" if GPU_SCALE else "HuggingFaceTB/SmolLM2-135M-Instruct"  # VERIFY
REVISIONS = {"gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
             "HuggingFaceTB/SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
             "Qwen/Qwen2.5-0.5B-Instruct": "main"}  # pin a commit on your GPU run
N_TRAIN_PER_INTENT = 150 if GPU_SCALE else 40
N_EVAL_PER_INTENT = 30 if GPU_SCALE else 10
SFT_STEPS = 200 if GPU_SCALE else 32  # CPU: 32 x 8 = 256 examples, about one pass over the 240 training messages
SFT_BATCH, SFT_LR, MAX_LEN = 8, 2e-4 if GPU_SCALE else 2e-3, 256 if GPU_SCALE else 128
SFT_TOP_HALF_ONLY = not GPU_SCALE  # CPU: LoRA on the top half of the layers only, so backprop stops halfway down
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand: one LoRA layer with d_in = 4, d_out = 3, r = 1, alpha = 2.
section("worked example by hand")
W = torch.tensor([[1.0, 0, 2, 0], [0, 1, 0, 1], [1, 1, 0, 0]])  # (d_out, d_in) = (3, 4)
x = torch.tensor([1.0, 2, 0, 1])  # (d_in,)
A = torch.tensor([[1.0, 0, 1, 0]])  # (r, d_in) = (1, 4)
B = torch.tensor([[0.5], [0.0], [-1.0]])  # (d_out, r) = (3, 1), after some training (it starts at zero)
alpha, r = 2.0, 1
scale = alpha / r
print(f"W x = {W @ x}")
print(f"delta W = (alpha/r) B A = {scale:.0f} x B A =\n{scale * B @ A}")
print(f"cheap route: A x = {(A @ x).item():.0f}; (alpha/r) B (A x) = {scale * (B @ (A @ x))}")
print(f"output W x + (alpha/r) B A x = {W @ x + scale * B @ (A @ x)}")
print(f"with B = 0 (initialization) the output is W x = {W @ x + scale * torch.zeros(3, 1) @ (A @ x)}: unchanged")
print(f"trainable numbers: full delta W {W.numel()}, LoRA r(d_in + d_out) = {r} x (4 + 3) = {r * 7}; "
      f"with r = 2 it would be 14 > 12: LoRA only saves when r < d_in d_out / (d_in + d_out) = {12 / 7:.2f}")
d_in, d_out, n_layers = 768, 2304, 12
print(f"GPT-2 small, r = 8 on c_attn ({d_in} -> {d_out}) in {n_layers} layers: "
      f"8 x ({d_in} + {d_out}) x {n_layers} = {8 * (d_in + d_out) * n_layers:,} trainable parameters")
print(f"4-bit blocks of 64 with an fp32 scale each: 4 + 32/64 = {4 + 32 / 64} bits per weight; "
      f"double quantization (8-bit scales, one fp32 per 256 of them): 4 + 8/64 + 32/(64 x 256) = "
      f"{4 + 8 / 64 + 32 / (64 * 256):.3f} bits")


def memory_gb(n_params: float, method: str, trainable: float = 0.0) -> float:
    """Weights + gradients + AdamW state, in GB (1e9 bytes); activations not counted."""
    if method == "full":
        return n_params * 16 / 1e9  # fp32 weights 4 + grads 4 + Adam m and v 8 (mixed precision: also ~16)
    base = {"lora": 2.0, "qlora": 4.127 / 8}[method]  # frozen base in bf16 (2 bytes) or NF4 + double quant
    return (n_params * base + trainable * 16) / 1e9


for method in ("full", "lora", "qlora"):
    print(f"1B-parameter model, {method:5s}: {memory_gb(1e9, method, trainable=10e6):5.2f} GB "
          f"(10M trainable adapter parameters for LoRA and QLoRA; activations extra)")

# %%
# Part 1 data: bytes of Shakespeare (the "pretraining" text) and of Python's own source code (the new domain).
section("part 1 data: Shakespeare, then Python source code")
ts_path = DATA / "tiny_shakespeare" / "input.txt"
if not ts_path.exists():
    ts_path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    ts_path.write_bytes(httpx.get(url, timeout=60, follow_redirects=True).raise_for_status().content)
    print(f"downloaded {url}")
STDLIB = Path(sys.base_prefix) / "Lib" if os.name == "nt" else Path(sys.base_prefix) / "lib" / \
    f"python{sys.version_info.major}.{sys.version_info.minor}"
CODE_FILES = ["textwrap.py", "heapq.py", "bisect.py", "json/encoder.py", "json/decoder.py", "string.py",
              "fnmatch.py", "shlex.py", "csv.py", "queue.py", "graphlib.py", "colorsys.py", "difflib.py"]
shakespeare = torch.tensor(list(ts_path.read_bytes().replace(b"\r\n", b"\n")), dtype=torch.long)
code = torch.tensor(list(b"\n".join((STDLIB / f).read_bytes().replace(b"\r\n", b"\n") for f in CODE_FILES)),
                    dtype=torch.long)
V = 256  # byte-level vocabulary: no tokenizer to train, and both texts share it
cut_s, cut_c = int(0.9 * len(shakespeare)), int(0.9 * len(code))
sh_tr, sh_va, code_tr, code_va = shakespeare[:cut_s], shakespeare[cut_s:], code[:cut_c], code[cut_c:]
print(f"Shakespeare {len(shakespeare):,} bytes; Python source {len(code):,} bytes from {len(CODE_FILES)} "
      f"standard-library files (Python {sys.version_info.major}.{sys.version_info.minor})")
print(f"code sample: {bytes(code_va[:60].tolist()).decode('utf-8', 'replace')!r}")


# from labs/F/f3_1_instruction_tuning.py (dropout removed)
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
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))  # (B, T, d)
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))  # (B, T, V)


def batch_of(data: torch.Tensor, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows. -> inputs (BATCH, BLOCK), next-byte targets (BATCH, BLOCK)."""
    starts = torch.randint(0, len(data) - BLOCK - 1, (BATCH,), generator=g).tolist()
    x = torch.stack([data[s: s + BLOCK] for s in starts])
    y = torch.stack([data[s + 1: s + BLOCK + 1] for s in starts])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def eval_loss(m: nn.Module, data: torch.Tensor, max_windows: int = 200) -> float:
    """Mean next-byte NLL (nats/byte) over non-overlapping windows of held-out text."""
    m.eval()
    n = min((len(data) - 1) // BLOCK, max_windows)
    x = data[: n * BLOCK].view(n, BLOCK).to(DEVICE)
    y = data[1: n * BLOCK + 1].view(n, BLOCK).to(DEVICE)
    return F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1)).item()


def train(m: nn.Module, data: torch.Tensor, steps: int, lr: float, seed: int = SEED) -> float:
    """AdamW on the parameters with requires_grad, cosine decay. -> seconds per step."""
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    g = torch.Generator().manual_seed(seed)
    m.train()
    t = time.perf_counter()
    for _ in range(steps):
        xb, yb = batch_of(data, g)
        loss = F.cross_entropy(m(xb).reshape(-1, V), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    return (time.perf_counter() - t) / steps


torch.manual_seed(SEED)
base = GPT(V, D_MODEL, N_LAYER, N_HEADS, BLOCK).to(DEVICE)
sec = train(base, sh_tr, PRETRAIN_STEPS, 2e-3)
base_state = copy.deepcopy(base.state_dict())
n_params = sum(p.numel() for p in base.parameters())
print(f"base model: {n_params:,} parameters, {PRETRAIN_STEPS} steps on Shakespeare")
print(f"held-out loss: Shakespeare {eval_loss(base, sh_va):.4f}, Python code {eval_loss(base, code_va):.4f} "
      "nats/byte")
print(f"~ pretraining: {sec * 1000:.0f} ms per step")

# %%
# Motivation: fully fine-tune on code, then look at the spectrum of the change in one attention projection.
section("full fine-tune, and how low-rank the change is")
full = GPT(V, D_MODEL, N_LAYER, N_HEADS, BLOCK).to(DEVICE)
full.load_state_dict(base_state)
sec_full = train(full, code_tr, FT_STEPS, FULL_LR)
loss_full, forget_full = eval_loss(full, code_va), eval_loss(full, sh_va)
print(f"full fine-tune, {FT_STEPS} steps, all {n_params:,} parameters trained: code loss {loss_full:.4f}, "
      f"Shakespeare loss {forget_full:.4f}")
print(f"~ full fine-tune: {sec_full * 1000:.0f} ms per step")


def energy_top(s: FloatArray, k: int) -> float:
    """Share of the squared Frobenius norm held by the top k singular values."""
    return float((s[:k] ** 2).sum() / (s**2).sum())


key = "blocks.1.attn.qkv.weight"
dW = (full.state_dict()[key] - base_state[key]).double().cpu().numpy()  # (3 d, d) = (192, 64)
s_dw = np.linalg.svd(dW, compute_uv=False)  # (64,)
noise = np.random.default_rng(SEED).normal(size=dW.shape) * dW.std()  # same shape and scale, no structure
s_noise = np.linalg.svd(noise, compute_uv=False)
print(f"delta W for {key}: shape {dW.shape}, rank at most {min(dW.shape)}")
for k in (1, 4, 8, 16):
    print(f"  top {k:2d} singular directions hold {energy_top(s_dw, k):6.1%} of the change "
          f"(a random matrix of the same shape: {energy_top(s_noise, k):5.1%})")
stable_rank = (s_dw**2).sum() / s_dw[0] ** 2
print(f"stable rank ||dW||_F^2 / s_1^2 = {stable_rank:.1f} (random matrix: {(s_noise**2).sum() / s_noise[0] ** 2:.1f})")

# %%
# From scratch: LoRALinear, inject_lora, parameter count, training, merge.
section("from scratch: a LoRA layer")


def dims(layer: nn.Module) -> tuple[int, int]:
    """-> (d_in, d_out) of an nn.Linear (weight (d_out, d_in)) or a GPT-2 Conv1D (weight (d_in, d_out))."""
    if isinstance(layer, nn.Linear):
        return layer.in_features, layer.out_features
    if isinstance(layer, Conv1D):
        return layer.weight.shape[0], layer.weight.shape[1]
    raise TypeError(f"no LoRA for {type(layer).__name__}")


class LoRALinear(nn.Module):
    """Frozen base layer plus a trainable low-rank update. x (..., d_in) -> (..., d_out)."""

    def __init__(self, base_layer: nn.Module, r: int, alpha: float):
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad_(False)
        d_in, d_out = dims(base_layer)
        w = base_layer.weight
        self.A = nn.Parameter(torch.empty(r, d_in, device=w.device, dtype=w.dtype))  # (r, d_in)
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # small random, as nn.Linear and peft initialize
        self.B = nn.Parameter(torch.zeros(d_out, r, device=w.device, dtype=w.dtype))  # (d_out, r): starts at zero
        self.scale = alpha / r
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)  # (..., d_out)
        if self.merged:
            return out
        return out + self.scale * (x @ self.A.T) @ self.B.T  # (..., r) then (..., d_out)

    @torch.no_grad()
    def delta(self) -> torch.Tensor:
        """The update in the base layer's own weight layout."""
        d = self.scale * self.B @ self.A  # (d_out, d_in)
        return d if isinstance(self.base, nn.Linear) else d.T  # Conv1D stores (d_in, d_out)

    @torch.no_grad()
    def merge(self) -> None:
        """Fold the update into the base weight: one matmul at inference, zero extra latency."""
        if not self.merged:
            self.base.weight += self.delta()
            self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self.merged:
            self.base.weight -= self.delta()
            self.merged = False


def inject_lora(model: nn.Module, target_names: list[str], r: int, alpha: float) -> list[LoRALinear]:
    """Freeze the whole model, then wrap every submodule whose name ends with a target. -> the LoRA layers."""
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if any(full_name.endswith(t) for t in target_names) and not isinstance(child, LoRALinear):
                layer = LoRALinear(child, r, alpha)
                setattr(module, child_name, layer)
                wrapped.append(layer)
    return wrapped


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


TARGETS, R, ALPHA = ["attn.qkv", "attn.proj"], 8, 16
lora = GPT(V, D_MODEL, N_LAYER, N_HEADS, BLOCK).to(DEVICE)
lora.load_state_dict(base_state)
probe = code_va[:BLOCK].view(1, BLOCK).to(DEVICE)
with torch.no_grad():
    before = base(probe)
layers = inject_lora(lora, TARGETS, R, ALPHA)
with torch.no_grad():
    assert torch.equal(lora(probe), before), "B = 0, so the wrapped model must equal the base exactly"
print(f"wrapped {len(layers)} layers; outputs before training equal the base model's exactly: True")
formula = sum(R * sum(dims(lyr.base)) for lyr in layers)
print(f"trainable parameters: counted {count_trainable(lora):,}, formula sum of r(d_in + d_out) = {formula:,} "
      f"({count_trainable(lora) / n_params:.1%} of {n_params:,})")
assert count_trainable(lora) == formula
a0 = layers[0]
print(f"shapes in {TARGETS[0]}: A {tuple(a0.A.shape)}, B {tuple(a0.B.shape)}, scale alpha/r = {a0.scale}")
sec_lora = train(lora, code_tr, FT_STEPS, LORA_LR)
loss_lora, forget_lora = eval_loss(lora, code_va), eval_loss(lora, sh_va)
print(f"LoRA r = {R}, {FT_STEPS} steps: code loss {loss_lora:.4f}, Shakespeare loss {forget_lora:.4f}")
print(f"compare: base code loss {eval_loss(base, code_va):.4f}; full fine-tune {loss_full:.4f} "
      f"(Shakespeare {forget_full:.4f}); base Shakespeare {eval_loss(base, sh_va):.4f}")
print(f"~ LoRA: {sec_lora * 1000:.0f} ms per step vs full fine-tune {sec_full * 1000:.0f} ms "
      "(a model this small is not compute-bound; the saving is in optimizer memory)")

with torch.no_grad():
    unmerged = lora(probe)
    for lyr in layers:
        lyr.merge()
    merged = lora(probe)
err = (merged - unmerged).abs().max().item()
np.testing.assert_allclose(merged.cpu().numpy(), unmerged.cpu().numpy(), atol=1e-5)  # float32 sums reordered
print(f"merged vs unmerged logits: max abs difference {err:.1e} (< 1e-5): merge OK")
for lyr in layers:
    lyr.unmerge()

# %%
# The rank sweep, logged to MLflow (J1.1): how small can r be?
section("rank sweep, logged to MLflow")
mlflow.set_tracking_uri(f"sqlite:///{(OUT / 'mlflow.db').as_posix()}")
exp = mlflow.get_experiment_by_name("j1_3_lora_rank")
exp_id = exp.experiment_id if exp else mlflow.create_experiment(
    "j1_3_lora_rank", artifact_location=(OUT / "mlartifacts").as_uri())
mlflow.set_experiment(experiment_id=exp_id)
sweep: dict[int, float] = {}
for rank in RANKS:
    m = GPT(V, D_MODEL, N_LAYER, N_HEADS, BLOCK).to(DEVICE)
    m.load_state_dict(base_state)
    inject_lora(m, TARGETS, rank, 2 * rank)  # alpha = 2r keeps alpha/r fixed, so only the rank changes
    with mlflow.start_run(run_name=f"r={rank}"):
        s = train(m, code_tr, FT_STEPS, LORA_LR)
        sweep[rank] = eval_loss(m, code_va)
        mlflow.log_params({"r": rank, "alpha": 2 * rank, "targets": ",".join(TARGETS), "steps": FT_STEPS,
                           "lr": LORA_LR})
        mlflow.log_metrics({"code_val_loss": sweep[rank], "trainable": count_trainable(m), "sec_per_step": s})
    print(f"r = {rank:2d}: {count_trainable(m):6,} trainable, code loss {sweep[rank]:.4f}")
best = mlflow.search_runs(experiment_ids=[exp_id], order_by=["metrics.code_val_loss ASC"], max_results=1)
print(f"best in MLflow: {best['tags.mlflow.runName'].iloc[0]}; full fine-tune for reference {loss_full:.4f}")

# %%
# With peft: the same LoRA on GPT-2 small. Copy our A and B into peft's adapter; the outputs must agree.
section("with peft: LoRA on GPT-2 small")
gpt2_tok = AutoTokenizer.from_pretrained("gpt2", revision=REVISIONS["gpt2"])
gpt2_ours = AutoModelForCausalLM.from_pretrained("gpt2", revision=REVISIONS["gpt2"], dtype=torch.float32).to(DEVICE)
gpt2_peft = AutoModelForCausalLM.from_pretrained("gpt2", revision=REVISIONS["gpt2"], dtype=torch.float32).to(DEVICE)
print(f"GPT-2 c_attn is a {type(gpt2_ours.transformer.h[0].attn.c_attn).__name__} with weight shape "
      f"{tuple(gpt2_ours.transformer.h[0].attn.c_attn.weight.shape)} = (d_in, d_out): transposed vs nn.Linear")
gpt2_w = gpt2_ours.transformer.h[0].attn.c_attn.weight.detach().double().numpy().copy()  # (768, 2304), for QLoRA
ours_layers = inject_lora(gpt2_ours, ["attn.c_attn"], r=8, alpha=16)
cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["c_attn"], lora_dropout=0.0, fan_in_fan_out=True,
                 task_type="CAUSAL_LM")
gpt2_peft = get_peft_model(gpt2_peft, cfg)
n_peft = sum(p.numel() for p in gpt2_peft.parameters() if p.requires_grad)
print(f"trainable: ours {count_trainable(gpt2_ours):,}, peft {n_peft:,}, formula 8 x (768 + 2304) x 12 = "
      f"{8 * (768 + 2304) * 12:,}")
g = torch.Generator().manual_seed(SEED)
with torch.no_grad():
    for i, lyr in enumerate(ours_layers):
        lyr.B.copy_(torch.randn(lyr.B.shape, generator=g) * 0.02)  # pretend training happened (B = 0 is trivial)
        pl = gpt2_peft.base_model.model.transformer.h[i].attn.c_attn
        pl.lora_A["default"].weight.copy_(lyr.A)  # peft's lora_A.weight is (r, d_in): our A
        pl.lora_B["default"].weight.copy_(lyr.B)  # peft's lora_B.weight is (d_out, r): our B
ids = gpt2_tok("SELECT name FROM users WHERE id = 1;", return_tensors="pt").input_ids.to(DEVICE)
with torch.no_grad():
    lo, lp = gpt2_ours(ids).logits, gpt2_peft(ids).logits  # (1, T, 50257)
print(f"logits on a {ids.shape[1]}-token input: max abs difference {(lo - lp).abs().max().item():.1e}")
np.testing.assert_allclose(lo.cpu().numpy(), lp.cpu().numpy(), atol=1e-4)  # float32 over 12 layers
print("matches peft: OK")
for lyr in ours_layers:
    lyr.merge()
merged_peft = gpt2_peft.merge_and_unload()
with torch.no_grad():
    d = (gpt2_ours(ids).logits - merged_peft(ids).logits).abs().max().item()
print(f"after merging both (ours: W += (alpha/r) (B A)^T for Conv1D; peft: merge_and_unload): max difference "
      f"{d:.1e}")
del gpt2_ours, gpt2_peft, merged_peft, ours_layers
gc.collect()  # three GPT-2 copies are ~1.5 GB; free them before the next model loads

# %%
# QLoRA part one, from scratch in NumPy: block-wise absmax 4-bit, uniform levels versus NF4.
section("from scratch: 4-bit block quantization, uniform vs NF4")


def nf4_levels(offset: float = 0.9677083) -> FloatArray:
    """The 16 NF4 values (Dettmers et al., 2023): normal quantiles, 8 positive, 7 negative and an exact zero."""
    pos = norm.ppf(np.linspace(offset, 0.5, 9)[:-1])  # 8 values
    neg = -norm.ppf(np.linspace(offset, 0.5, 8)[:-1])  # 7 values
    v = np.sort(np.concatenate([pos, [0.0], neg]))
    return v / v.max()  # (16,) in [-1, 1]


# The table hard-coded in bitsandbytes (functional.py, get_4bit_type "nf4"); VERIFY against your installed copy.
NF4_BNB = np.array([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
                    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
                    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                    0.7229568362236023, 1.0])
NF4 = nf4_levels()
np.testing.assert_allclose(NF4, NF4_BNB, atol=1e-6)
print(f"NF4 levels from the normal quantiles: {np.round(NF4, 4).tolist()}")
print("matches the bitsandbytes NF4 table: OK")
UNIFORM = np.arange(-7, 8) / 7  # symmetric int4 absmax: 15 evenly spaced levels in [-1, 1]


def quantize_blockwise(w: FloatArray, levels: FloatArray, block: int = 64) -> tuple[npt.NDArray[np.uint8], FloatArray]:
    """Split w into blocks, scale each by its absmax, store the nearest level's index. -> (codes, absmax per block)."""
    flat = w.reshape(-1, block)  # (n_blocks, block)
    absmax = np.abs(flat).max(axis=1, keepdims=True)  # (n_blocks, 1)
    scaled = flat / absmax  # in [-1, 1]
    codes = np.abs(scaled[..., None] - levels).argmin(axis=-1).astype(np.uint8)  # (n_blocks, block), 0..15
    return codes, absmax


def dequantize_blockwise(codes: npt.NDArray[np.uint8], absmax: FloatArray, levels: FloatArray,
                         shape: tuple[int, ...]) -> FloatArray:
    return (levels[codes] * absmax).reshape(shape)


tiny = np.array([0.02, -0.11, 0.05, 0.0, 0.07, -0.03, 0.01, -0.06])  # one block of 8, by hand in the lesson
c_u, m_u = quantize_blockwise(tiny, UNIFORM, block=8)
c_n, m_n = quantize_blockwise(tiny, NF4, block=8)
print(f"one block {tiny.tolist()}: absmax {m_u.item():.2f}")
print(f"  uniform codes {c_u.ravel().tolist()} -> {dequantize_blockwise(c_u, m_u, UNIFORM, tiny.shape).round(4).tolist()}")
print(f"  NF4 codes     {c_n.ravel().tolist()} -> {dequantize_blockwise(c_n, m_n, NF4, tiny.shape).round(4).tolist()}")

gauss = np.random.default_rng(SEED).normal(0, 0.02, size=(768, 2304))
for name, w in (("Gaussian N(0, 0.02^2)", gauss), ("GPT-2 layer 0 c_attn", gpt2_w)):
    errs = {}
    for lname, lv in (("uniform", UNIFORM), ("NF4", NF4)):
        codes, absmax = quantize_blockwise(w, lv)
        errs[lname] = np.mean((dequantize_blockwise(codes, absmax, lv, w.shape) - w) ** 2)
    print(f"{name:22s} mean squared error: uniform {errs['uniform']:.3e}, NF4 {errs['NF4']:.3e} "
          f"(NF4 {1 - errs['NF4'] / errs['uniform']:.0%} lower)")
print(f"storage for 768 x 2304 weights: fp32 {768 * 2304 * 4 / 2**20:.2f} MiB, 4-bit + fp32 scales "
      f"{768 * 2304 * 4.5 / 8 / 2**20:.2f} MiB")

# %%
# LoRA SFT with trl on a P9-style task. CPU: fp32 SmolLM2-135M. GPU_SCALE: the same code, QLoRA on a 0.5B model.
section("with trl: LoRA SFT on a classification task (QLoRA on a GPU)")
INTENTS = ["card_arrival", "lost_or_stolen_card", "exchange_rate", "top_up_failed", "cash_withdrawal_charge",
           "card_payment_fee_charged"]  # the six Banking77 intents from I1.2
BANK = DATA / "banking77" / "train.csv"
if not BANK.exists():
    BANK.parent.mkdir(parents=True, exist_ok=True)
    url = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv"
    BANK.write_bytes(httpx.get(url, timeout=60, follow_redirects=True).raise_for_status().content)
    print(f"downloaded {url} (Banking77, Casanueva et al., 2020; CC BY 4.0, VERIFY)")
bank = pd.read_csv(BANK)
bank = bank[bank["category"].isin(INTENTS)].drop_duplicates("text").sample(frac=1.0, random_state=SEED)
train_rows = pd.concat([g.iloc[:N_TRAIN_PER_INTENT] for _, g in bank.groupby("category")]).sample(frac=1.0,
                                                                                                  random_state=SEED)
eval_rows = pd.concat([g.iloc[N_TRAIN_PER_INTENT:N_TRAIN_PER_INTENT + N_EVAL_PER_INTENT]
                       for _, g in bank.groupby("category")])
print(f"{len(train_rows)} training and {len(eval_rows)} held-out messages, {len(INTENTS)} intents")
tok = AutoTokenizer.from_pretrained(SFT_MODEL, revision=REVISIONS[SFT_MODEL])
SYSTEM = "Banking intent classifier."  # short on purpose: the label set and the format go into the weights


def to_pc(text: str, label: str) -> dict[str, str]:
    """Prompt (chat template up to the assistant turn) and completion (the label and end-of-turn)."""
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    return {"prompt": tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
            "completion": label + tok.eos_token}


if GPU_SCALE:
    from transformers import BitsAndBytesConfig  # noqa: E402
    from peft import prepare_model_for_kbit_training  # noqa: E402

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)  # T4: fp16 compute (no bf16)
    model = AutoModelForCausalLM.from_pretrained(SFT_MODEL, revision=REVISIONS[SFT_MODEL], quantization_config=bnb,
                                                 device_map={"": 0})
    model = prepare_model_for_kbit_training(model)  # casts norms to fp32, enables input grads for checkpointing
    torch.cuda.reset_peak_memory_stats()
else:
    model = AutoModelForCausalLM.from_pretrained(SFT_MODEL, revision=REVISIONS[SFT_MODEL],
                                                 dtype=torch.float32).to(DEVICE)


@torch.no_grad()
def accuracy(m: nn.Module, rows: pd.DataFrame) -> tuple[float, list[str]]:
    """Greedy-decode a label for every row (batches of 16). -> (share exactly right, outputs)."""
    m.eval()
    tok.padding_side = "left"
    outs: list[str] = []
    prompts = [to_pc(t, "")["prompt"] for t in rows["text"]]
    for i in range(0, len(prompts), 16):
        enc = tok(prompts[i: i + 16], return_tensors="pt", padding=True).to(m.device)
        gen = m.generate(**enc, do_sample=False, max_new_tokens=10, pad_token_id=tok.pad_token_id)
        outs += [s.strip() for s in tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)]
    return float(np.mean([o == lab for o, lab in zip(outs, rows["category"])])), outs


acc0, outs0 = accuracy(model, eval_rows)
print(f"before fine-tuning, same short prompt (it never names the labels): exact-match accuracy {acc0:.3f}; "
      f"first output {outs0[0]!r}")
n_sft_layers = model.config.num_hidden_layers
lora_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                      layers_to_transform=list(range(n_sft_layers // 2, n_sft_layers)) if SFT_TOP_HALF_ONLY else None)
sft_cfg = SFTConfig(output_dir=str(OUT / "trl"), max_steps=SFT_STEPS, per_device_train_batch_size=SFT_BATCH,
                    learning_rate=SFT_LR, lr_scheduler_type="linear", max_length=MAX_LEN, seed=SEED,
                    completion_only_loss=True, report_to="none", logging_steps=8, save_strategy="no",
                    use_cpu=DEVICE == "cpu", fp16=GPU_SCALE,
                    bf16=False,  # trl defaults to bf16=True: very slow on a CPU without bf16 units, and a T4 has none
                    optim="paged_adamw_8bit" if GPU_SCALE else "adamw_torch",
                    gradient_checkpointing=GPU_SCALE, disable_tqdm=True)
trainer = SFTTrainer(model=model, args=sft_cfg, processing_class=tok, peft_config=lora_cfg,
                     train_dataset=datasets.Dataset.from_list([to_pc(t, c) for t, c in
                                                               zip(train_rows["text"], train_rows["category"])]))
trainer.remove_callback(PrinterCallback)  # no raw log dicts on stdout: the losses are printed below
labels0 = trainer.data_collator([trainer.train_dataset[0]])["labels"][0]
print(f"loss is masked to the completion: {(labels0 != -100).sum().item()} of {len(labels0)} tokens of example 0 "
      f"have a label ({tok.decode(labels0[labels0 != -100])!r})")
trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
total = sum(p.numel() for p in trainer.model.parameters())
where = (f"blocks {n_sft_layers // 2}-{n_sft_layers - 1} of 0-{n_sft_layers - 1}" if SFT_TOP_HALF_ONLY
         else f"all {n_sft_layers} blocks")
print(f"LoRA r = 8 on the 7 linear layers of {where}: trainable {trainable:,} of {total:,} parameters "
      f"({trainable / total:.2%})")
t = time.perf_counter()
result = trainer.train()
losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
sft_seconds = time.perf_counter() - t
print(f"{SFT_STEPS} steps of {SFT_BATCH}: training loss every 8 steps {np.round(losses, 3).tolist()}")
print(f"~ SFT: {sft_seconds:.0f} s")
acc1, outs1 = accuracy(trainer.model, eval_rows)
print(f"after LoRA SFT: exact-match accuracy {acc1:.3f} on the same {len(eval_rows)} held-out messages; "
      f"first output {outs1[0]!r} (gold {eval_rows['category'].iloc[0]!r})")
if GPU_SCALE:
    print(f"peak GPU memory during QLoRA: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
adapter_dir = OUT / "adapter"
trainer.model.save_pretrained(adapter_dir)
(adapter_dir / "train_info.json").write_text(json.dumps(  # J1.4 reads this for the fine-tune's fixed cost
    {"model": SFT_MODEL, "system": SYSTEM, "steps": SFT_STEPS, "batch": SFT_BATCH, "seconds": sft_seconds,
     "device": DEVICE, "n_train_per_intent": N_TRAIN_PER_INTENT, "seed": SEED}), encoding="utf-8")
size = sum(f.stat().st_size for f in adapter_dir.rglob("*.safetensors"))
print(f"adapter saved to outputs/j1_3/adapter/: {size / 2**20:.1f} MiB (the base model is "
      f"{total * 4 / 2**20:.0f} MiB in fp32)")

# %%
# Key plot: (left) how concentrated the full fine-tune's change is; (right) code loss against LoRA rank.
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=110)
ax = axes[0]
k = np.arange(1, len(s_dw) + 1)
ax.plot(k, np.cumsum(s_dw**2) / (s_dw**2).sum(), "o-", ms=3, label="delta W of a full fine-tune")
ax.plot(k, np.cumsum(s_noise**2) / (s_noise**2).sum(), "s--", ms=3, label="random matrix, same shape")
ax.axvline(8, color="gray", lw=0.8, ls=":")
ax.set_xlabel("number of singular directions kept")
ax.set_ylabel("share of the change (squared Frobenius norm)")
ax.set_ylim(0, 1.02)
ax.set_title(f"Top 8 of {len(s_dw)} directions hold {energy_top(s_dw, 8):.0%} of the fine-tuning change")
ax.legend(loc="lower right")
ax = axes[1]
ax.plot(RANKS, [sweep[r_] for r_ in RANKS], "o-", label="LoRA (attention projections)")
ax.axhline(loss_full, color="tab:red", ls="--", label="full fine-tune")
ax.axhline(eval_loss(base, code_va), color="gray", ls=":", label="base model, no fine-tune")
ax.set_xscale("log", base=2)
ax.set_xticks(RANKS, [str(r_) for r_ in RANKS])
ax.set_xlabel("LoRA rank r (log scale)")
ax.set_ylabel("held-out code loss (nats/byte)")
ax.set_title(f"Code loss against LoRA rank, same {FT_STEPS} steps")
ax.legend()
fig.tight_layout()
fig.savefig(IMG / "j1_3_lowrank_and_rank_sweep.png", dpi=110, bbox_inches="tight")
plt.show()
plt.close(fig)
section("key plot")
print("saved lessons/J/img/j1_3_lowrank_and_rank_sweep.png")

# %%
# Try this (not graded):
# - Add "mlp.0" and "mlp.2" to TARGETS. How many more trainable parameters, and does the code loss move?
# - Initialize B randomly instead of at zero. What happens to the outputs before training, and to the loss curve?
# - Quantize with blocks of 16 and of 256 instead of 64: plot the NF4 error against the bits per weight.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
