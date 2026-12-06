# %% [markdown]
# # F2.4 exercise 2 — solution: min-p sampling, and diversity against fluency on GPT-2
# Run: uv run python answers/lessons/F/f2_4_decoding_ex2.py   (CPU, ~1 min; GPT-2 small from the Hugging Face cache)

# %%
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
sys.stdout.reconfigure(encoding="utf-8")
SEED = 0
torch.set_num_threads(4)
T0 = time.perf_counter()
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "f2_4"
OUT.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


tok = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
EOS = tok.eos_token_id


@torch.no_grad()
def next_logits(ids: list[int]) -> torch.Tensor:
    return gpt2(torch.tensor([ids])).logits[0, -1].float()


# %%
# (a) min-p: keep tokens whose probability is at least p_min times the most likely token's probability.
section("(a) min-p sampling, checked against Hugging Face's min_p")


def apply_min_p(logits: torch.Tensor, p_min: float) -> torch.Tensor:
    """(V,) -> (V,). The cut is relative to the top token, so it adapts: a confident step keeps few tokens,
    a flat step keeps many."""
    probs = torch.softmax(logits, -1)
    return logits.masked_fill(probs < p_min * probs.max(), -math.inf)


lg = torch.tensor([3.0, 2.0, 2.0, 0.0])
p = torch.softmax(lg, -1)
print(f"hand check, logits [3, 2, 2, 0]: probabilities {[round(v, 4) for v in p.tolist()]}; min-p 0.3 keeps "
      f"tokens with p >= {0.3 * p.max().item():.4f}: {torch.isfinite(apply_min_p(lg, 0.3)).int().tolist()}")


@torch.no_grad()
def sample_min_p(prompt: list[int], n_new: int, temperature: float, p_min: float) -> list[int]:
    ids = list(prompt)
    for _ in range(n_new):
        logits = apply_min_p(next_logits(ids) / temperature, p_min)  # temperature first, as Hugging Face does
        ids.append(int(torch.multinomial(torch.softmax(logits, -1), 1)))
    return ids


prompt = tok("The meaning of life is")["input_ids"]
for temp, p_min in [(1.0, 0.1), (1.5, 0.05)]:
    torch.manual_seed(SEED)
    hf = gpt2.generate(torch.tensor([prompt]), do_sample=True, temperature=temp, top_k=0, top_p=1.0, min_p=p_min,
                       max_new_tokens=30, pad_token_id=EOS)[0].tolist()
    torch.manual_seed(SEED)
    mine = sample_min_p(prompt, 30, temp, p_min)
    print(f"T {temp}, min-p {p_min}: identical to Hugging Face: {'OK' if mine == hf else 'MISMATCH'}; "
          f"{tok.decode(mine[len(prompt):])!r}")

# %%
# (b) Diversity against fluency. 20 continuations of 40 tokens per setting. Diversity: distinct 2-grams / all
# 2-grams over the 20 samples. Fluency: GPT-2's own mean log-probability per generated token at T = 1.
section("(b) diversity (distinct 2-grams) against fluency (GPT-2 log-prob per token, T = 1)")
N_SAMPLES, N_NEW = 20, 40
prompt2 = tok("The best way to learn a new programming language is")["input_ids"]


@torch.no_grad()
def score(seqs: torch.Tensor, n_prompt: int) -> tuple[float, int]:
    """Mean log-prob per generated token (up to and including the first end-of-text), and tokens scored."""
    logp = torch.log_softmax(gpt2(seqs).logits[:, :-1].float(), -1)  # (n, L-1, V)
    tgt = seqs[:, 1:]
    lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[:, n_prompt - 1 :]  # (n, N_NEW)
    gen = seqs[:, n_prompt:]
    after_eos = (gen == EOS).int().cumsum(1) - (gen == EOS).int() > 0  # positions after the first end-of-text
    mask = ~after_eos
    return float(lp[mask].mean()), int(mask.sum())


def distinct2(seqs: torch.Tensor, n_prompt: int) -> float:
    grams = [tuple(s[i : i + 2]) for s in seqs[:, n_prompt:].tolist() for i in range(len(s) - 1)]
    return len(set(grams)) / len(grams)


rows = []
for top_p in [1.0, 0.9]:
    for temp in [0.5, 0.8, 1.0, 1.3]:
        torch.manual_seed(SEED)
        out = gpt2.generate(torch.tensor([prompt2]), do_sample=True, temperature=temp, top_k=0, top_p=top_p,
                            max_new_tokens=N_NEW, min_new_tokens=N_NEW, num_return_sequences=N_SAMPLES,
                            pad_token_id=EOS)
        fl, n = score(out, len(prompt2))
        d2 = distinct2(out, len(prompt2))
        rows.append((temp, top_p, d2, fl))
        print(f"T {temp:3.1f}, top-p {top_p:3.1f}: distinct-2 {d2:.3f}, log-prob/token {fl:7.3f} "
              f"(ppl {math.exp(-fl):6.1f}); first sample {tok.decode(out[0, len(prompt2):len(prompt2) + 14])!r}")

fig, ax = plt.subplots(figsize=(6, 4))
for top_p, mk in [(1.0, "o"), (0.9, "s")]:
    pts = [(d, f, t) for t, pp, d, f in rows if pp == top_p]
    ax.plot([q[0] for q in pts], [q[1] for q in pts], marker=mk, label=f"top-p {top_p}")
    for d, f, t in pts:
        ax.annotate(f"T {t}", (d, f), textcoords="offset points", xytext=(4, 4), fontsize=8)
ax.set_xlabel("distinct 2-grams (diversity)")
ax.set_ylabel("GPT-2 log-prob per token (fluency)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "ex2_diversity_fluency.png", dpi=120)
print("plot: outputs/f2_4/ex2_diversity_fluency.png")
print(f"\n~ elapsed: {time.perf_counter() - T0:.1f} s")
