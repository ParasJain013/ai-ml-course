# %% [markdown]
# # F3.4 Running open models with Hugging Face `transformers` on CPU — lab
# Lesson: lessons/F/f3_4_open_models_cpu.md
# Run: uv run python labs/F/f3_4_open_models_cpu.py   (CPU, defaults: ~1.5 min; downloads SmolLM2-135M and
#      SmolLM2-135M-Instruct into the Hugging Face cache on first use, ~540 MB)
# GPU: no

# %%
from __future__ import annotations

import io
import math
import os
import sys
import time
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
from torch import nn

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
sys.stdout.reconfigure(encoding="utf-8")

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
OUT = ROOT / "outputs" / "f3_4"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "F" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: this lab only runs inference, so the flag swaps in a bigger model of the same family. Sized for a T4.
GPU_SCALE = False
# Pin models by name AND revision (a commit hash), like a Docker image digest. VERIFY (as of 2026-12) on the Hub.
BASE = "HuggingFaceTB/SmolLM2-360M" if GPU_SCALE else "HuggingFaceTB/SmolLM2-135M"
INSTRUCT = BASE + "-Instruct"
REVISIONS = {
    "HuggingFaceTB/SmolLM2-135M": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "HuggingFaceTB/SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
}
N_NEW = 40  # new tokens per prompt in the comparisons
GROUP = 32  # 4-bit quantization: one scale per GROUP weights
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")


def flat(s: str, n: int = 110) -> str:
    """Show a generation on one line: newlines as ' | ', cut to n characters."""
    s = s.replace("\n", " | ")
    return s if len(s) <= n else s[: n - 3] + "..."


# %%
# Worked example by hand: parameter count from the config, memory per dtype, and quantizing 4 weights.
section("worked example by hand")
V_, d_, L_, n_h, n_kv, d_k, d_ff = 49_152, 576, 30, 9, 3, 64, 1_536  # SmolLM2-135M's config.json
emb = V_ * d_
attn = d_ * (n_h * d_k) + 2 * d_ * (n_kv * d_k) + (n_h * d_k) * d_  # q, k, v, o projections (no biases)
mlp = 3 * d_ * d_ff  # gate, up, down (SwiGLU)
norms = 2 * d_  # two RMSNorm weight vectors per layer
per_layer = attn + mlp + norms
total = emb + L_ * per_layer + d_  # + final norm; the output head is tied to the embedding
print(f"embedding {V_:,} x {d_} = {emb:,}")
print(f"per layer: attention {attn:,} + MLP {mlp:,} + norms {norms:,} = {per_layer:,}")
print(f"total {emb:,} + {L_} x {per_layer:,} + {d_} = {total:,} parameters")
for name, b in [("fp32", 4), ("bf16", 2), ("int8", 1), ("4-bit", 0.5)]:
    print(f"  {name:5s} {b:>3} bytes/param -> {total * b / 1e6:7.1f} MB")
print(f"KV cache per token in bf16: 2 x {L_} layers x {n_kv} KV heads x {d_k} x 2 bytes = "
      f"{2 * L_ * n_kv * d_k * 2:,} bytes")
w = np.array([0.12, -0.50, 0.33, 0.04])
for bits, qmax in [(8, 127), (4, 7)]:
    scale = np.abs(w).max() / qmax
    q = np.clip(np.round(w / scale), -qmax, qmax)
    deq = q * scale
    print(f"{bits}-bit absmax: scale {scale:.6f}, q {q.astype(int).tolist()}, dequantized {np.round(deq, 4).tolist()}, "
          f"max error {np.abs(deq - w).max():.4f}")
w_out = np.array([0.12, -0.50, 0.33, 5.0])  # one outlier weight
scale = np.abs(w_out).max() / 7
print(f"4-bit with an outlier 5.0: scale {scale:.4f}, q {np.round(w_out / scale).astype(int).tolist()} "
      f"-> the small weights collapse to {np.round(np.round(w_out / scale) * scale, 4).tolist()}")

# %%
# Load: tokenizer and model, pinned by revision. Note the dtype the library picks when you do not ask.
section("loading: parameters, dtype and memory")


def load(name: str, dtype: torch.dtype | None = None) -> nn.Module:
    """Load a causal LM from the Hugging Face cache, pinned to REVISIONS[name] when known, in eval mode."""
    kwargs = {"revision": REVISIONS.get(name)} | ({"dtype": dtype} if dtype is not None else {})
    return AutoModelForCausalLM.from_pretrained(name, **kwargs).to(DEVICE).eval()


tok = AutoTokenizer.from_pretrained(INSTRUCT, revision=REVISIONS.get(INSTRUCT))
base_tok = AutoTokenizer.from_pretrained(BASE, revision=REVISIONS.get(BASE))
default = load(INSTRUCT)
print(f"no dtype given -> {default.dtype} (transformers 5 keeps the checkpoint's dtype; VERIFY (as of 2026-12))")
del default
instruct = load(INSTRUCT, torch.float32)
base = load(BASE, torch.float32)
n_params = sum(p.numel() for p in instruct.parameters())
n_bytes = sum(p.numel() * p.element_size() for p in instruct.parameters())
print(f"{INSTRUCT}: {n_params:,} parameters (by hand: {total:,}), dtype {instruct.dtype}")
print(f"weights: {n_params:,} x 4 bytes = {n_bytes / 1e6:.1f} MB; get_memory_footprint() = "
      f"{instruct.get_memory_footprint() / 1e6:.1f} MB")
print(f"tied head: lm_head.weight is embed_tokens.weight -> "
      f"{instruct.lm_head.weight.data_ptr() == instruct.model.embed_tokens.weight.data_ptr()}")
print(f"vocabulary {len(tok):,}; eos {tok.eos_token!r} = id {tok.eos_token_id}; "
      f"generation_config: {instruct.generation_config.to_diff_dict()}")

# %%
# Generate with explicit settings, and check generate() against our own greedy loop with the model's KV cache (F2.4).
section("generate() with explicit settings = our F2.4 loop")


@torch.no_grad()
def greedy_loop(model: nn.Module, ids: torch.Tensor, n_new: int, eos_id: int | None) -> torch.Tensor:
    """Greedy decoding with the model's KV cache. ids (1, T) -> (1, T + up to n_new)."""
    out = model(input_ids=ids, use_cache=True)  # prefill: the whole prompt once
    past, seq = out.past_key_values, ids
    for _ in range(n_new):
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)  # (1, 1)
        seq = torch.cat([seq, nxt], dim=1)
        if eos_id is not None and nxt.item() == eos_id:
            break
        out = model(input_ids=nxt, past_key_values=past, use_cache=True)  # decode: one token, positions continue
        past = out.past_key_values
    return seq


prompt = "The three primary colours are"
ids = base_tok(prompt, return_tensors="pt").input_ids.to(DEVICE)
ours = greedy_loop(base, ids, N_NEW, None)
with torch.no_grad():
    theirs = base.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=N_NEW,
                           pad_token_id=base_tok.eos_token_id)
print(f"base, greedy: {flat(base_tok.decode(theirs[0][ids.shape[1]:]))!r}")
print(f"token ids identical to generate(do_sample=False): {torch.equal(ours, theirs)}")
torch.manual_seed(SEED)
with torch.no_grad():
    sampled = base.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=0.7, top_p=0.9,
                            top_k=0, max_new_tokens=N_NEW, pad_token_id=base_tok.eos_token_id)
print(f"base, T 0.7, top-p 0.9, seed 0: {flat(base_tok.decode(sampled[0][ids.shape[1]:]))!r}")

# %%
# The chat template: what the instruct model actually reads.
section("the chat template")
messages = [
    {"role": "system", "content": "You are a concise assistant."},
    {"role": "user", "content": "What is 2 + 2?"},
    {"role": "assistant", "content": "4."},
    {"role": "user", "content": "And times 3?"},
]
raw = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(raw, end="")
print("(end of string)")
no_system = tok.apply_chat_template(messages[1:2], tokenize=False, add_generation_prompt=True)
print(f"without a system message: {no_system.splitlines()[1]!r}  <- a default system prompt is inserted")
print(f"special tokens: {tok.convert_ids_to_tokens([1, 2])} = ids [1, 2]; "
      f"'<|im_start|>' encodes to {tok.encode('<|im_start|>')} (one token, not 12 characters)")
print(f"base tokenizer has a chat template: {base_tok.chat_template is not None}")

# %%
# Base against instruct on the same five prompts, greedy. The base model gets the plain text; the instruct model gets
# its chat template. Both are batched with LEFT padding, so every prompt ends at the same position.
section("base vs instruct on five prompts (greedy, 40 new tokens)")
PROMPTS = [
    "Give three tips for staying focused while studying.",
    "What is the capital of Australia?",
    "Write a haiku about autumn.",
    "Explain what a hash table is in one sentence.",
    "Translate 'good morning' into French.",
]


@torch.no_grad()
def generate_batch(model: nn.Module, tokenizer, texts: list[str], n_new: int) -> list[tuple[str, bool]]:
    """Greedy-generate for a batch of formatted prompts -> (new text up to the end token, stopped at it?) each."""
    tokenizer.padding_side = "left"
    enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
    out = model.generate(**enc, do_sample=False, max_new_tokens=n_new, pad_token_id=tokenizer.pad_token_id)
    results = []
    for row in out[:, enc.input_ids.shape[1]:].tolist():  # new tokens only, (n_new,) each
        stop = tokenizer.eos_token_id in row
        row = row[: row.index(tokenizer.eos_token_id)] if stop else row  # finished rows are padded with eos
        results.append((tokenizer.decode(row), stop))
    return results


chat_texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
              for p in PROMPTS]
base_tok.pad_token = base_tok.eos_token
t = time.perf_counter()
base_out = generate_batch(base, base_tok, PROMPTS, N_NEW)
inst_out = generate_batch(instruct, tok, chat_texts, N_NEW)
print(f"~ 2 x 5 prompts: {time.perf_counter() - t:.1f} s")
for p, (b, _), (i, _) in zip(PROMPTS, base_out, inst_out):
    print(f"PROMPT   {p}")
    print(f"  base     {flat(b)!r}")
    print(f"  instruct {flat(i)!r}")
print(f"stopped at their end token within {N_NEW} tokens: instruct {sum(s_ for _, s_ in inst_out)}/5 "
      f"({tok.eos_token}), base {sum(s_ for _, s_ in base_out)}/5 ({base_tok.eos_token})")

# %%
# From scratch: weight quantization. Quantize every Linear weight in the 30 blocks, dequantize, and measure quality.
section("from scratch: int8 and 4-bit weight quantization")


def quantize_absmax(W: torch.Tensor, qmax: float, group: int | None) -> torch.Tensor:
    """Symmetric absmax quantize-dequantize. W (out, in) -> same shape; one scale per row, or per `group` weights."""
    rows, cols = W.shape
    Wg = W.reshape(rows, cols // group, group) if group else W.reshape(rows, 1, cols)  # (out, n_groups, g)
    scale = Wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / qmax  # (out, n_groups, 1)
    q = torch.clamp(torch.round(Wg / scale), -qmax, qmax)  # integers in [-qmax, qmax]
    return (q * scale).reshape(rows, cols)


def block_linears(model: nn.Module) -> list[nn.Linear]:
    """Every nn.Linear inside the transformer blocks (not the tied embedding / output head)."""
    return [m for m in model.model.layers.modules() if isinstance(m, nn.Linear)]


def fake_quantized(qmax: float, group: int | None) -> nn.Module:
    """A float32 copy of the instruct model whose block weights went through quantize-dequantize."""
    m = load(INSTRUCT, torch.float32)
    with torch.no_grad():
        for lin in block_linears(m):
            lin.weight.copy_(quantize_absmax(lin.weight, qmax, group))
    return m


EVAL_TEXT = (
    "A library keeps its books on shelves sorted by subject, and each book has a call number printed on its spine. "
    "When a reader asks for a title, the librarian looks up the call number in the catalogue, walks to the right "
    "shelf, and finds the book between its neighbours. If the book is out on loan, the catalogue says when it is "
    "due back, and the reader can reserve it. Libraries also lend newspapers, maps and recordings, and many now "
    "offer quiet rooms for study, free internet access and classes for children and adults. Most of this work "
    "depends on careful records: a misfiled book is, for practical purposes, a lost book."
)
eval_ids = tok(EVAL_TEXT, return_tensors="pt").input_ids.to(DEVICE)


@torch.no_grad()
def nll_and_top1(model: nn.Module, ref_top1: torch.Tensor | None = None) -> tuple[float, torch.Tensor, float]:
    """Mean NLL (nats/token) of EVAL_TEXT, the argmax next token at each position, and top-1 agreement with ref."""
    logits = model(input_ids=eval_ids).logits[0, :-1].float()  # (T-1, V)
    nll = nn.functional.cross_entropy(logits, eval_ids[0, 1:]).item()
    top1 = logits.argmax(-1)
    agree = 1.0 if ref_top1 is None else (top1 == ref_top1).float().mean().item()
    return nll, top1, agree


n_block = sum(lin.weight.numel() for lin in block_linears(instruct))
n_rest = n_params - n_block
print(f"{len(block_linears(instruct))} Linear layers in the blocks hold {n_block:,} of {n_params:,} parameters; "
      f"embeddings and norms ({n_rest:,}) stay in bf16")
nll32, top1_32, _ = nll_and_top1(instruct)
results = {"fp32": (nll32, 1.0, n_params * 4)}
bf16 = load(INSTRUCT, torch.bfloat16)
nll, _, agree = nll_and_top1(bf16, top1_32)
results["bf16"] = (nll, agree, n_params * 2)
del bf16
variants = [("int8 per-row", 127, None, 1, 4), ("4-bit per-row", 7, None, 0.5, 4),
            (f"4-bit groups of {GROUP}", 7, GROUP, 0.5, 2)]
quant_models = {}
for name, qmax, group, wbytes, sbytes in variants:
    m = fake_quantized(qmax, group)
    nll, _, agree = nll_and_top1(m, top1_32)
    n_scales = sum(lin.weight.shape[0] * (lin.weight.shape[1] // group if group else 1) for lin in block_linears(m))
    results[name] = (nll, agree, n_block * wbytes + n_scales * sbytes + n_rest * 2)
    quant_models[name] = m
print(f"{len(eval_ids[0])} tokens of held-out text; top-1 = argmax next token agrees with fp32")
for name, (nll, agree, mem) in results.items():
    print(f"{name:20s} NLL {nll:.4f} nats/token  perplexity {math.exp(nll):6.2f}  top-1 agree {agree:.3f}  "
          f"weights {mem / 1e6:6.1f} MB")
inst_int8 = generate_batch(quant_models["int8 per-row"], tok, chat_texts, N_NEW)
inst_q4 = generate_batch(quant_models[f"4-bit groups of {GROUP}"], tok, chat_texts, N_NEW)
inst_q4row = generate_batch(quant_models["4-bit per-row"], tok, chat_texts, N_NEW)
for name, outs in [("int8 per-row", inst_int8), (f"4-bit groups of {GROUP}", inst_q4), ("4-bit per-row", inst_q4row)]:
    same = sum(a == b for a, b in zip(outs, inst_out))
    print(f"{name}: greedy answers identical to fp32 on {same}/5 prompts; prompt 4 -> {flat(outs[3][0], 90)!r}")
del quant_models


def fake_quant_input(module: nn.Module, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor]:
    """Forward pre-hook: round a Linear's input to 8 bits, per tensor, scale from its min and max (asymmetric)."""
    x = args[0]
    lo, hi = x.min(), x.max()
    s = (hi - lo).clamp(min=1e-12) / 255
    zp = torch.round(-lo / s)  # the integer that stands for 0.0
    return ((torch.clamp(torch.round(x / s) + zp, 0, 255) - zp) * s,)


acts = {}
hook = instruct.model.layers[20].mlp.down_proj.register_forward_pre_hook(
    lambda mod, a: acts.__setitem__("x", a[0].detach()))
nll_and_top1(instruct)
hook.remove()
x_abs = acts["x"].abs().flatten()
print(f"input to layer 20's down_proj: max |x| {x_abs.max().item():.1f}, 99.9th percentile "
      f"{x_abs.quantile(0.999).item():.2f}, median {x_abs.median().item():.3f} -> a per-tensor scale is set by outliers")
hooks = [lin.register_forward_pre_hook(fake_quant_input) for lin in block_linears(instruct)]
nll_a, _, agree_a = nll_and_top1(instruct, top1_32)
for h in hooks:
    h.remove()
print(f"fp32 weights, 8-bit per-tensor ACTIVATIONS: NLL {nll_a:.4f}  perplexity {math.exp(nll_a):6.2f}  "
      f"top-1 agree {agree_a:.3f}")

# %%
# With PyTorch: dynamic int8 quantization of the same Linear layers. Check its stored weights against our function,
# then measure memory, speed and quality.
section("with PyTorch: quantize_dynamic (int8)")


def torch_style_int8(W: torch.Tensor, per_row: bool) -> torch.Tensor:
    """PyTorch's symmetric int8 observer: scale = absmax / 127.5, integers clamped to [-128, 127]. W (out, in)."""
    absmax = W.abs().amax(dim=1, keepdim=True) if per_row else W.abs().max()
    s = absmax / 127.5
    # PyTorch multiplies by 1/scale instead of dividing; the two round differently on a few ties, so copy it exactly
    return torch.clamp(torch.round(W * (1.0 / s)), -128, 127) * s


q_models = {}
with warnings.catch_warnings():
    # torch.ao.quantization is deprecated in favour of torchao (VERIFY (as of 2026-12)); it still runs in 2.14.
    warnings.simplefilter("ignore")
    from torch.ao.quantization import per_channel_dynamic_qconfig

    for name, spec in [("default (per-tensor)", {nn.Linear}),
                       ("per-channel qconfig", {nn.Linear: per_channel_dynamic_qconfig})]:
        m = load(INSTRUCT, torch.float32)
        m.model.layers = torch.ao.quantization.quantize_dynamic(m.model.layers, spec, dtype=torch.qint8)
        q_models[name] = m
    W = instruct.model.layers[0].self_attn.q_proj.weight.detach()
    for (name, m), per_row in zip(q_models.items(), (False, True)):
        theirs_w = m.model.layers[0].self_attn.q_proj.weight().dequantize()
        np.testing.assert_allclose(torch_style_int8(W, per_row).numpy(), theirs_w.numpy(), rtol=0, atol=1e-7)
        print(f"{name}: layer 0 q_proj scheme {m.model.layers[0].self_attn.q_proj.weight().qscheme()}; "
              f"our int8 weights match quantize_dynamic: OK")
print(f"per-tensor scale of layer 0 q_proj = absmax / 127.5 = {W.abs().max().item() / 127.5:.6f}; "
      f"median per-row scale {(W.abs().amax(dim=1) / 127.5).median().item():.6f}")
for name, m in q_models.items():
    nll_q, _, agree_q = nll_and_top1(m, top1_32)
    q_out = generate_batch(m, tok, chat_texts, N_NEW)
    print(f"{name:20s} NLL {nll_q:.4f} (fp32 {nll32:.4f})  perplexity {math.exp(nll_q):6.2f}  top-1 agree "
          f"{agree_q:.3f}  greedy answers identical to fp32: {sum(a == b for a, b in zip(q_out, inst_out))}/5")
q_model = q_models["per-channel qconfig"]
buf = io.BytesIO()
torch.save(q_model.state_dict(), buf)
buf32 = io.BytesIO()
torch.save(instruct.state_dict(), buf32)
print(f"saved state_dict: int8 blocks + fp32 embedding {buf.tell() / 1e6:.0f} MB vs all fp32 {buf32.tell() / 1e6:.0f} MB")


@torch.no_grad()
def tokens_per_second(model: nn.Module, n_new: int = 64) -> float:
    """Single-prompt greedy decoding speed: new tokens per second (no early stop)."""
    enc = tok(chat_texts[0], return_tensors="pt", add_special_tokens=False).to(DEVICE)
    model.generate(**enc, do_sample=False, max_new_tokens=4, pad_token_id=tok.pad_token_id)  # warm-up
    t = time.perf_counter()
    model.generate(**enc, do_sample=False, min_new_tokens=n_new, max_new_tokens=n_new, pad_token_id=tok.pad_token_id)
    return n_new / (time.perf_counter() - t)


speed = {"fp32": tokens_per_second(instruct)}
bf16 = load(INSTRUCT, torch.bfloat16)
speed["bf16"] = tokens_per_second(bf16)
del bf16
speed["int8 dynamic"] = tokens_per_second(q_model)
del q_models
for name, v in speed.items():
    print(f"~ {name:13s} {v:6.1f} tokens/s (batch 1, 64 new tokens)")

# %%
# Key plot: memory and quality per variant (left), speed per dtype (right).
names = list(results)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=110, width_ratios=[1.5, 1])
ax = axes[0]
xs = np.arange(len(names))
ax.bar(xs, [results[n_][2] / 1e6 for n_ in names], color="tab:blue")
ax.set_xticks(xs, names, rotation=15, fontsize=8)
ax.set_ylabel("weights (MB)")
ax2 = ax.twinx()
ax2.plot(xs, [math.exp(results[n_][0]) for n_ in names], "o-", color="tab:red", label="perplexity (held-out text)")
ax2.set_ylabel("perplexity")
ax2.set_ylim(0, 62)
ax2.legend(loc="upper center", fontsize=8)
ax.set_title("SmolLM2-135M-Instruct: 4-bit needs groups to keep quality")
ax = axes[1]
ax.bar(list(speed), list(speed.values()), color=["tab:blue", "tab:orange", "tab:green"])
ax.set_ylabel("tokens per second (batch 1)")
ax.set_title("On this CPU, fewer bits did not mean faster")
fig.tight_layout()
fig.savefig(IMG / "f3_4_quantization.png", dpi=110, bbox_inches="tight")
plt.show()
plt.close(fig)
print("~ saved lessons/F/img/f3_4_quantization.png")

# %%
# Try this (not graded):
# - Set GROUP = 128 and GROUP = 16: how do perplexity and memory move? Where would you stop?
# - Quantize the tied embedding/head too (it is 21% of the parameters): what happens to perplexity?
# - Generate with the instruct model WITHOUT its chat template (plain prompt text): does it still answer and stop?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
