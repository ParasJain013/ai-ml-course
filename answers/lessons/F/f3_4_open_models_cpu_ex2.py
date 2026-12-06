# %% [markdown]
# # F3.4 exercise 2 — reference solution
# Run: uv run python answers/lessons/F/f3_4_open_models_cpu_ex2.py   (CPU, ~1 min; SmolLM2-135M-Instruct from the cache)

# %%
from __future__ import annotations

import math
import os
import sys
import time
import warnings
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import torch
from torch import nn

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
SEED = 0
torch.manual_seed(SEED)
torch.set_num_threads(4)
T0 = time.perf_counter()
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
OUT = ROOT / "outputs" / "f3_4"
OUT.mkdir(parents=True, exist_ok=True)
NAME, REV = "HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# (a) Real 4-bit storage: two signed 4-bit codes per byte.
section("(a) packing 4-bit codes into bytes")


def quantize_codes(W: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Absmax 4-bit codes. W (out, in) -> codes int8 in [-7, 7] (out, in), scales fp16 (out, in // group)."""
    rows, cols = W.shape
    Wg = W.reshape(rows, cols // group, group)
    scale = (Wg.abs().amax(-1, keepdim=True) / 7).clamp(min=1e-12).half()  # stored in fp16
    q = torch.clamp(torch.round(Wg / scale.float()), -7, 7).to(torch.int8)
    return q.reshape(rows, cols), scale.squeeze(-1)


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Two codes in [-8, 7] per byte. q int8 (..., 2m) -> uint8 (..., m): low nibble = even index, high = odd."""
    u = (q.to(torch.int16) & 0xF).to(torch.uint8)  # two's complement in 4 bits: -1 -> 0b1111
    return u[..., 0::2] | (u[..., 1::2] << 4)


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of pack_int4. uint8 (..., m) -> int8 (..., 2m)."""
    lo = (packed & 0xF).to(torch.int16)
    hi = (packed >> 4).to(torch.int16)
    both = torch.stack([lo, hi], dim=-1).flatten(-2)  # interleave back: even, odd
    return torch.where(both > 7, both - 16, both).to(torch.int8)  # sign-extend the 4-bit value


tok = AutoTokenizer.from_pretrained(NAME, revision=REV)
model = AutoModelForCausalLM.from_pretrained(NAME, revision=REV, dtype=torch.float32).eval()
W = model.model.layers[0].self_attn.q_proj.weight.detach()
q, s = quantize_codes(W, 32)
packed = pack_int4(q)
assert torch.equal(unpack_int4(packed), q), "round trip failed"
deq = (unpack_int4(packed).float().reshape(576, -1, 32) * s.float()[..., None]).reshape(576, 576)
print(f"layer 0 q_proj {tuple(W.shape)}: codes {tuple(q.shape)} int8 -> packed {tuple(packed.shape)} uint8; "
      f"round trip exact: True")
code_bytes = packed.numel() * packed.element_size()
scale_bytes = s.numel() * s.element_size()
print(f"bytes: codes {code_bytes:,} + fp16 scales {scale_bytes:,} = {code_bytes + scale_bytes:,} "
      f"vs fp32 {W.numel() * 4:,} ({W.numel() * 4 / (code_bytes + scale_bytes):.1f}x smaller); "
      f"bits/weight {8 * (code_bytes + scale_bytes) / W.numel():.2f}")
print(f"max |dequantized - W| = {(deq - W).abs().max().item():.4f}; max scale/2 = {s.float().max().item() / 2:.4f}")

# %%
# (b) Group-size sweep on the lab's held-out text.
section("(b) 4-bit group size against perplexity")
EVAL_TEXT = (
    "A library keeps its books on shelves sorted by subject, and each book has a call number printed on its spine. "
    "When a reader asks for a title, the librarian looks up the call number in the catalogue, walks to the right "
    "shelf, and finds the book between its neighbours. If the book is out on loan, the catalogue says when it is "
    "due back, and the reader can reserve it. Libraries also lend newspapers, maps and recordings, and many now "
    "offer quiet rooms for study, free internet access and classes for children and adults. Most of this work "
    "depends on careful records: a misfiled book is, for practical purposes, a lost book."
)
ids = tok(EVAL_TEXT, return_tensors="pt").input_ids
linears = [m for m in model.model.layers.modules() if isinstance(m, nn.Linear)]
originals = [lin.weight.detach().clone() for lin in linears]


@torch.no_grad()
def perplexity() -> float:
    """Perplexity of EVAL_TEXT under the current weights."""
    logits = model(input_ids=ids).logits[0, :-1]
    return math.exp(nn.functional.cross_entropy(logits, ids[0, 1:]).item())


rows = []
for group in [8, 16, 32, 64, 192, None]:  # must divide 576 and 1,536
    n_w = n_s = 0
    with torch.no_grad():
        for lin, W0 in zip(linears, originals):
            g = group or W0.shape[1]  # None = one group per row
            q_, s_ = quantize_codes(W0, g)
            lin.weight.copy_((q_.float().reshape(W0.shape[0], -1, g) * s_.float()[..., None]).reshape(W0.shape))
            n_w += W0.numel()
            n_s += s_.numel()
    bits = (4 * n_w + 16 * n_s) / n_w
    ppl = perplexity()
    rows.append((group or "row", bits, ppl))
    print(f"group {str(group or 'row'):>4}: {bits:.3f} bits/weight, perplexity {ppl:6.2f}")
with torch.no_grad():
    for lin, W0 in zip(linears, originals):
        lin.weight.copy_(W0)
print(f"fp32 reference: perplexity {perplexity():.2f}")
fig, ax = plt.subplots(figsize=(6, 4), dpi=110)
ax.plot([r[1] for r in rows], [r[2] for r in rows], "o-")
for g_, b_, p_ in rows:
    ax.annotate(str(g_), (b_, p_), textcoords="offset points", xytext=(4, 4))
ax.set_xlabel("bits per weight (4-bit codes + fp16 scales)")
ax.set_ylabel("perplexity on held-out text")
ax.set_title("Smaller groups cost bits and buy back quality")
fig.tight_layout()
fig.savefig(OUT / "ex2_group_sweep.png", dpi=110, bbox_inches="tight")
plt.close(fig)
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
