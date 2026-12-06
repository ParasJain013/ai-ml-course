# %% [markdown]
# # F3.2 Preference tuning: the RLHF pipeline and DPO — lab
# Lesson: lessons/F/f3_2_preference_tuning_dpo.md
# Run: uv run python labs/F/f3_2_preference_tuning_dpo.py   (CPU, defaults: ~3 min)
# Needs: run labs/F/f3_1_instruction_tuning.py first (it saves the two SFT models this lab starts from into
#        data/f3_1/). Downloads 1,000 UltraFeedback preference pairs (2 MB) into data/ultrafeedback/.
# GPU: helpful (only for GPU_SCALE)

# %%
from __future__ import annotations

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
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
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
OUT = ROOT / "outputs" / "f3_2"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "F" / "img"  # the lesson's key plot, committed
SFT_DIR = DATA / "f3_1"
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


for needed in (SFT_DIR / "tiny_sft.pt", SFT_DIR / "smollm2_135m_sft" / "config.json"):
    if not needed.exists():
        raise FileNotFoundError(f"{needed} is missing: run `uv run python labs/F/f3_1_instruction_tuning.py` first.")

# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle T4. Defaults fit the laptop CPU.
GPU_SCALE = False
DPO_STEPS = 200
DPO_BATCH = 32  # preference pairs per step
DPO_LR = 1e-4
BETA = 0.1
BETAS = [0.1, 0.5, 2.0]  # the beta sweep
INSTRUCT = "HuggingFaceTB/SmolLM2-135M-Instruct"
INSTRUCT_REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
UF_REVISION = "47124cb5778f5d50de1c7676a412828f3ea7c555"
N_PAIRS_HF = 1_000 if GPU_SCALE else 4  # GPU_SCALE: run a real DPO epoch on 1,000 pairs instead of one checked batch
MAX_LEN_HF = 512 if GPU_SCALE else 128
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand: Bradley-Terry, the DPO loss for one pair, and its gradient weight.
section("worked example by hand")


def sigmoid(z: float) -> float:
    """Logistic function."""
    return 1 / (1 + math.exp(-z))


r_w, r_l = 1.2, 0.4
print(f"Bradley-Terry: rewards {r_w} vs {r_l}: P(chosen preferred) = sigmoid({r_w - r_l:.1f}) = "
      f"{sigmoid(r_w - r_l):.4f}; reward-model loss -ln P = {-math.log(sigmoid(r_w - r_l)):.4f}")
lp = {"policy_w": -12.0, "ref_w": -13.0, "policy_l": -15.0, "ref_l": -14.0}
beta = 0.1
rhat_w = beta * (lp["policy_w"] - lp["ref_w"])
rhat_l = beta * (lp["policy_l"] - lp["ref_l"])
print(f"log-probs {lp}, beta {beta}")
print(f"implicit rewards: chosen {beta} x ({lp['policy_w']} - ({lp['ref_w']})) = {rhat_w:+.2f}; "
      f"rejected {beta} x ({lp['policy_l']} - ({lp['ref_l']})) = {rhat_l:+.2f}; margin {rhat_w - rhat_l:.2f}")
print(f"DPO loss = -ln sigmoid({rhat_w - rhat_l:.2f}) = {-math.log(sigmoid(rhat_w - rhat_l)):.4f}; "
      f"at the start (policy = reference) it is ln 2 = {math.log(2):.4f}")
print(f"gradient weight sigmoid(rhat_l - rhat_w) = {sigmoid(rhat_l - rhat_w):.4f} (0.5 at the start; -> 0 once the "
      f"pair is ranked right by a wide margin)")
print(f"RLHF reward with KL penalty: reward 2.0, log pi/pi_ref = 3.0 nats, beta 0.1 -> 2.0 - 0.1 x 3.0 = "
      f"{2.0 - 0.1 * 3.0:.1f}")

# %%
# The tiny model from F3.1 (our char-level GPT after SFT) and a synthetic preference dataset.
section("the F3.1 tiny SFT model and a synthetic preference set")


# from labs/F/f3_1_instruction_tuning.py (itself from labs/F/f1_4_small_gpt.py)
class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention (F1.1). x (B, T, d) -> (B, T, d)."""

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
        self.head.weight = self.tok.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


ckpt = torch.load(SFT_DIR / "tiny_sft.pt", weights_only=True)
itos: list[str] = ckpt["itos"]
stoi = {c: i for i, c in enumerate(itos)}
V = len(itos)
USER, ASSIST, END, PAD = (stoi[s] for s in ["<|user|>", "<|assistant|>", "<|end|>", "<|pad|>"])
train_words, test_words = ckpt["train_words"], ckpt["test_words"]


def load_tiny() -> GPT:
    """A fresh copy of the F3.1 SFT model."""
    m = GPT(*ckpt["config"]).to(DEVICE)
    m.load_state_dict(ckpt["state"])
    return m


def encode(s: str) -> list[int]:
    """Characters to ids."""
    return [stoi[c] for c in s]


def decode(ids: list[int]) -> str:
    """Ids to text."""
    return "".join(itos[i] for i in ids)


TASKS = {
    "reverse": lambda w: w[::-1],
    "upper": lambda w: w.upper(),
    "vowels": lambda w: str(sum(c in "aeiou" for c in w)),
    "length": lambda w: str(len(w)),
}


def wrong_answer(task: str, w: str, r: random.Random) -> str:
    """A plausible mistake: two letters swapped, one letter not upper-cased, or a count off by one."""
    right = TASKS[task](w)
    if task == "reverse":
        i = r.randrange(len(right) - 1)
        swapped = right[:i] + right[i + 1] + right[i] + right[i + 2:]
        return swapped if swapped != right else right[1:]  # double letters: drop one instead
    if task == "upper":
        i = r.randrange(len(right))
        return right[:i] + right[i].lower() + right[i + 1:]
    return str(int(right) + r.choice([-1, 1]) if right != "0" else 1)


def prompt_ids(task: str, w: str) -> list[int]:
    """<|user|>task: w<|end|><|assistant|> as ids."""
    return [USER] + encode(f"{task}: {w}") + [END, ASSIST]


def make_pair(task: str, w: str, r: random.Random) -> tuple[list[int], list[int], list[int]]:
    """(prompt ids, chosen response ids, rejected response ids); responses end with <|end|>."""
    return prompt_ids(task, w), encode(TASKS[task](w)) + [END], encode(wrong_answer(task, w, r)) + [END]


r0 = random.Random(SEED)
demo = make_pair("reverse", "castle", r0)
print(f"pair: prompt {decode(demo[0])!r}  chosen {decode(demo[1])!r}  rejected {decode(demo[2])!r}")
for task in TASKS:
    p, c, rj = make_pair(task, "honest", r0)
    print(f"  {task:8s} chosen {decode(c)!r:16s} rejected {decode(rj)!r}")

# %%
# From scratch: the summed log-probability of a response, the DPO loss, and the logged metrics.
section("from scratch: response log-probabilities and the DPO loss")


def batch_logps(m: nn.Module, prompts: list[list[int]], responses: list[list[int]]) -> torch.Tensor:
    """Sum over response tokens of log pi(token | everything before). -> (B,). Prompt and padding get no score."""
    seqs = [p + r for p, r in zip(prompts, responses)]
    T = max(len(s) for s in seqs) - 1
    x = torch.full((len(seqs), T), PAD, dtype=torch.long)
    y = torch.full((len(seqs), T), -100, dtype=torch.long)
    for i, (p, r) in enumerate(zip(prompts, responses)):
        s = p + r
        x[i, : len(s) - 1] = torch.tensor(s[:-1])
        y[i, len(p) - 1: len(s) - 1] = torch.tensor(r)  # target index j predicts s[j + 1]: the response starts at len(p)
    x, y = x.to(DEVICE), y.to(DEVICE)
    logp = F.log_softmax(m(x).float(), dim=-1)  # (B, T, V)
    mask = y != -100
    tok_logp = logp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)  # (B, T)
    return (tok_logp * mask).sum(dim=1)


def dpo_loss(pol_w: torch.Tensor, pol_l: torch.Tensor, ref_w: torch.Tensor, ref_l: torch.Tensor,
             beta: float) -> tuple[torch.Tensor, dict[str, float]]:
    """DPO loss from summed log-probs, each (B,). -> mean loss, metrics (implicit rewards, margin, accuracy)."""
    rhat_w = beta * (pol_w - ref_w)  # implicit reward of the chosen response
    rhat_l = beta * (pol_l - ref_l)  # ... and of the rejected one
    loss = -F.logsigmoid(rhat_w - rhat_l).mean()
    metrics = {"loss": loss.item(), "reward_chosen": rhat_w.mean().item(), "reward_rejected": rhat_l.mean().item(),
               "margin": (rhat_w - rhat_l).mean().item(), "accuracy": (rhat_w > rhat_l).float().mean().item()}
    return loss, metrics


policy, ref = load_tiny(), load_tiny()
ref.requires_grad_(False)
p, c, rj = (list(t) for t in zip(*[make_pair("reverse", w, random.Random(SEED)) for w in ["castle", "honest"]]))
with torch.no_grad():
    lw, ll = batch_logps(policy, p, c), batch_logps(policy, p, rj)
    loss, mets = dpo_loss(lw, ll, batch_logps(ref, p, c), batch_logps(ref, p, rj), BETA)
print(f"two reverse pairs: log pi(chosen) {[round(v, 3) for v in lw.tolist()]}, "
      f"log pi(rejected) {[round(v, 3) for v in ll.tolist()]}")
print(f"policy = reference, so every implicit reward is 0 and the loss is ln 2: {mets['loss']:.4f}")
# Check the summed log-prob against a token-by-token loop for one sequence.
seq = p[0] + c[0]
with torch.no_grad():
    logits = policy(torch.tensor([seq], device=DEVICE))[0]
manual = sum(F.log_softmax(logits[j - 1], -1)[seq[j]].item() for j in range(len(p[0]), len(seq)))
np.testing.assert_allclose(lw[0].item(), manual, rtol=1e-5)
print(f"batched log-prob {lw[0].item():.4f} = token-by-token sum {manual:.4f}: OK")

# %%
# From scratch: DPO training of the tiny model with a frozen reference copy, then a beta sweep.
section(f"from scratch: DPO on the tiny model ({DPO_STEPS} steps, {DPO_BATCH} pairs per step)")


@torch.no_grad()
def respond(m: nn.Module, task: str, w: str, max_new: int = 12) -> str:
    """Greedy reply; '' + '...' marks a reply that never reached <|end|>."""
    m.eval()
    ids, out = prompt_ids(task, w), []
    for _ in range(max_new):
        nxt = m(torch.tensor([ids + out], device=DEVICE))[0, -1].argmax().item()
        if nxt == END:
            return decode(out)
        out.append(nxt)
    return decode(out) + "..."


@torch.no_grad()
def respond_batch(m: nn.Module, prompts: list[list[int]], max_new: int = 12) -> list[str]:
    """respond() for many prompts at once. Prompts of equal length are batched together (our GPT has learned
    positions, so we avoid padding altogether). Same greedy result as respond()."""
    m.eval()
    out: list[str] = [""] * len(prompts)
    by_len: dict[int, list[int]] = {}
    for i, pr in enumerate(prompts):
        by_len.setdefault(len(pr), []).append(i)
    for idx in by_len.values():
        x = torch.tensor([prompts[i] for i in idx], device=DEVICE)
        new = torch.empty((len(idx), 0), dtype=torch.long, device=DEVICE)
        for _ in range(max_new):
            nxt = m(torch.cat([x, new], 1))[:, -1].argmax(-1, keepdim=True)
            new = torch.cat([new, nxt], 1)
        for row, i in zip(new.tolist(), idx):
            out[i] = decode(row[: row.index(END)]) if END in row else decode(row) + "..."
    return out


def accuracy(m: nn.Module) -> dict[str, float]:
    """Exact-match accuracy per task on 50 held-out words (greedy, batched)."""
    words = test_words[:50]
    res = {}
    for t, fn in TASKS.items():
        replies = respond_batch(m, [prompt_ids(t, w) for w in words])
        res[t] = sum(r == fn(w) for r, w in zip(replies, words)) / len(words)
    return res


assert respond_batch(policy, [prompt_ids("reverse", w) for w in test_words[:5]]) == \
    [respond(policy, "reverse", w) for w in test_words[:5]]


heldout_pairs = [make_pair(t, w, random.Random(i)) for i, (t, w) in
                 enumerate((t, w) for t in TASKS for w in test_words[50:100])]  # 200 pairs, different words


@torch.no_grad()
def heldout_metrics(m: nn.Module, beta: float) -> dict[str, float]:
    """DPO metrics on 200 held-out pairs, plus the KL(policy || reference) per response token."""
    m.eval()
    p, c, rj = (list(t) for t in zip(*heldout_pairs))
    _, mets = dpo_loss(batch_logps(m, p, c), batch_logps(m, p, rj), batch_logps(ref, p, c), batch_logps(ref, p, rj),
                       beta)
    # KL on the positions of the chosen responses: sum_v pi(v) (log pi(v) - log pi_ref(v)), averaged over tokens
    seqs = [pp + cc for pp, cc in zip(p, c)]
    T = max(len(s) for s in seqs)
    x = torch.full((len(seqs), T), PAD, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.bool)
    for i, (pp, cc) in enumerate(zip(p, c)):
        x[i, : len(pp) + len(cc)] = torch.tensor(pp + cc)
        mask[i, len(pp) - 1: len(pp) + len(cc) - 1] = True  # positions that predict a response token
    lp_pol = F.log_softmax(m(x.to(DEVICE)), -1)
    lp_ref = F.log_softmax(ref(x.to(DEVICE)), -1)
    kl = (lp_pol.exp() * (lp_pol - lp_ref)).sum(-1)  # (B, T)
    mets["kl_per_token"] = kl[mask.to(DEVICE)].mean().item()
    return mets


def train_dpo(beta: float, log: bool, alpha: float = 0.0, dpo_weight: float = 1.0) -> tuple[GPT, list[dict[str, float]]]:
    """DPO from the SFT model with a frozen reference, plus alpha x the SFT loss (NLL per token) on the chosen
    responses. -> policy, metrics every 25 steps (training batches)."""
    torch.manual_seed(SEED)
    pol = load_tiny()
    opt = torch.optim.AdamW(pol.parameters(), lr=DPO_LR, weight_decay=0.0)
    r = random.Random(SEED)  # the same pairs for every beta
    history = []
    for step in range(1, DPO_STEPS + 1):
        pol.train()
        pairs = [make_pair(r.choice(list(TASKS)), r.choice(train_words), r) for _ in range(DPO_BATCH)]
        p, c, rj = (list(t) for t in zip(*pairs))
        both = batch_logps(pol, p + p, c + rj)  # one forward pass for chosen and rejected
        with torch.no_grad():
            ref_both = batch_logps(ref, p + p, c + rj)
        loss, mets = dpo_loss(both[:DPO_BATCH], both[DPO_BATCH:], ref_both[:DPO_BATCH], ref_both[DPO_BATCH:], beta)
        nll = -both[:DPO_BATCH].sum() / sum(len(x) for x in c)  # mean NLL per chosen-response token (F3.1's loss)
        loss = dpo_weight * loss + alpha * nll
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
        opt.step()
        if step % 25 == 0:
            history.append({"step": step, **mets})
            if log and step % 50 == 0:
                print(f"step {step:3d}  loss {mets['loss']:.4f}  reward chosen {mets['reward_chosen']:+.3f}  "
                      f"rejected {mets['reward_rejected']:+.3f}  margin {mets['margin']:.3f}  "
                      f"accuracy {mets['accuracy']:.2f}")
    return pol, history


print(f"held-out before DPO: {heldout_metrics(policy, BETA)}")
acc_before = accuracy(policy)
t = time.perf_counter()
sweep = {}
for b in BETAS:
    if b == BETA:
        print(f"beta {b}: training log (every 50 steps)")
    pol_b, hist_b = train_dpo(b, log=b == BETA)
    sweep[b] = (heldout_metrics(pol_b, b), accuracy(pol_b), hist_b)
    if b == BETA:
        dpo_policy = pol_b
print(f"~ {len(BETAS)} DPO runs: {time.perf_counter() - t:.0f} s")
m_after, acc_after, history = sweep[BETA]
print(f"held-out after DPO (beta {BETA}): " + ", ".join(f"{k} {v:.3f}" for k, v in m_after.items()))
print("exact match on 50 held-out words per task:")
print("  SFT:       " + ", ".join(f"{k} {v:.2f}" for k, v in acc_before.items()))
print("  SFT + DPO: " + ", ".join(f"{k} {v:.2f}" for k, v in acc_after.items()))
p, c, rj = (list(t) for t in zip(*heldout_pairs))
with torch.no_grad():
    d_w = (batch_logps(dpo_policy, p, c) - batch_logps(ref, p, c)).mean().item()
    d_l = (batch_logps(dpo_policy, p, rj) - batch_logps(ref, p, rj)).mean().item()
print(f"mean change in log pi on held-out pairs: chosen {d_w:+.3f}, rejected {d_l:+.3f} nats")
print("what the DPO model writes now (greedy):")
for task, w in [("reverse", "castle"), ("upper", "river"), ("vowels", "banana"), ("length", "kingdom")]:
    print(f"  {task + ': ' + w:16s} SFT {respond(policy, task, w)!r:14s} SFT + DPO {respond(dpo_policy, task, w)!r:16s} "
          f"correct {TASKS[task](w)!r}")

section("beta sweep: how far the policy moves from the reference")
for b, (mets, acc, _) in sweep.items():
    print(f"beta {b:<4}  held-out margin {mets['margin'] / b:7.3f} nats (= margin / beta)  pair accuracy "
          f"{mets['accuracy']:.2f}  KL {mets['kl_per_token']:.4f} nats/token  exact match "
          f"{np.mean(list(acc.values())):.3f}")

# %%
# The fix and the control: DPO plus the SFT loss on the chosen answers, and the SFT loss alone, same steps and data.
section(f"DPO + SFT loss on the chosen answers, and the control (beta {BETA})")
print(f"SFT model (start):        exact match {np.mean(list(acc_before.values())):.3f}  "
      + ", ".join(f"{k} {v:.2f}" for k, v in acc_before.items()))
print(f"DPO only:                 exact match {np.mean(list(acc_after.values())):.3f}  "
      + ", ".join(f"{k} {v:.2f}" for k, v in acc_after.items()))
variants = {}
for name, alpha, w in [("DPO + 1.0 x SFT loss", 1.0, 1.0), ("SFT loss only (control)", 1.0, 0.0)]:
    pol_v, _ = train_dpo(BETA, log=False, alpha=alpha, dpo_weight=w)
    mets_v, acc_v = heldout_metrics(pol_v, BETA), accuracy(pol_v)
    with torch.no_grad():
        dw = (batch_logps(pol_v, p, c) - batch_logps(ref, p, c)).mean().item()
    variants[name] = (mets_v, acc_v)
    print(f"{name + ':':25s} exact match {np.mean(list(acc_v.values())):.3f}  "
          + ", ".join(f"{k} {v:.2f}" for k, v in acc_v.items())
          + f"  | pair accuracy {mets_v['accuracy']:.2f}, KL {mets_v['kl_per_token']:.3f}, chosen log pi {dw:+.2f}")


# %%
# With trl: the DPO loss for one batch of UltraFeedback pairs on SmolLM2, against trl's DPOTrainer.
section("with trl: DPO loss on UltraFeedback pairs, ours vs DPOTrainer")
from trl import DPOConfig, DPOTrainer  # noqa: E402

uf_path = hf_hub_download("trl-lib/ultrafeedback_binarized", "data/test-00000-of-00001.parquet", repo_type="dataset",
                          revision=UF_REVISION, local_dir=DATA / "ultrafeedback")
uf = pd.read_parquet(uf_path)
tok = AutoTokenizer.from_pretrained(INSTRUCT, revision=INSTRUCT_REV)
print(f"{len(uf):,} pairs in the test split; columns {uf.columns.tolist()}")


def split_pair(row: pd.Series) -> dict[str, list[dict[str, str]]]:
    """UltraFeedback rows are full conversations; the prompt is every turn but the last."""
    return {"prompt": [dict(t) for t in row["chosen"][:-1]], "chosen": [dict(row["chosen"][-1])],
            "rejected": [dict(row["rejected"][-1])]}


def pair_ids(ex: dict[str, list[dict[str, str]]]) -> tuple[list[int], list[int], list[int]]:
    """Template the prompt once; each response is the rest of the templated full conversation."""
    prompt = tok.apply_chat_template(ex["prompt"], tokenize=False, add_generation_prompt=True)
    out = [tok(prompt).input_ids]
    for key in ("chosen", "rejected"):
        full = tok.apply_chat_template(ex["prompt"] + ex[key], tokenize=False)
        assert full.startswith(prompt)
        out.append(tok(full[len(prompt):]).input_ids)
    return out[0], out[1], out[2]


examples = []
for _, row in uf.iterrows():
    ex = split_pair(row)
    pi, ci, ri = pair_ids(ex)
    if len(pi) + max(len(ci), len(ri)) <= MAX_LEN_HF:
        examples.append(ex)
    if len(examples) == N_PAIRS_HF:
        break
print(f"{len(examples)} pairs with prompt + response <= {MAX_LEN_HF} tokens; first prompt: "
      f"{examples[0]['prompt'][0]['content'][:80]!r}")
print(f"  chosen:   {examples[0]['chosen'][0]['content'][:80]!r}")
print(f"  rejected: {examples[0]['rejected'][0]['content'][:80]!r}")

hf_policy = AutoModelForCausalLM.from_pretrained(INSTRUCT, revision=INSTRUCT_REV, dtype=torch.float32).to(DEVICE)
hf_ref = AutoModelForCausalLM.from_pretrained(SFT_DIR / "smollm2_135m_sft", dtype=torch.float32).to(DEVICE)
hf_policy.eval()
hf_ref.eval()
cfg = DPOConfig(output_dir=str(OUT / "trl"), per_device_train_batch_size=len(examples), beta=BETA,
                max_length=MAX_LEN_HF, report_to="none", use_cpu=DEVICE == "cpu", seed=SEED, logging_strategy="no",
                save_strategy="no")
trainer = DPOTrainer(model=hf_policy, ref_model=hf_ref, args=cfg, train_dataset=datasets.Dataset.from_list(examples),
                     processing_class=tok)
print(f"trl defaults (VERIFY (as of 2026-12)): beta={cfg.beta}, loss_type={cfg.loss_type}, lr={cfg.learning_rate}")
same = sum(trainer.train_dataset[i]["prompt_ids"] == pair_ids(ex)[0]
           and trainer.train_dataset[i]["chosen_ids"] == pair_ids(ex)[1]
           and trainer.train_dataset[i]["rejected_ids"] == pair_ids(ex)[2] for i, ex in enumerate(examples))
print(f"prompt/chosen/rejected token ids identical to ours: {same}/{len(examples)}")


def hf_logps(m: nn.Module, prompts: list[list[int]], responses: list[list[int]]) -> torch.Tensor:
    """Summed response log-probs for a Hugging Face model, right-padded batch. -> (B,)."""
    seqs = [p + r for p, r in zip(prompts, responses)]
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    lab = torch.full((len(seqs), T), -100, dtype=torch.long)
    for i, (p, r) in enumerate(zip(prompts, responses)):
        ids[i, : len(p) + len(r)] = torch.tensor(p + r)
        att[i, : len(p) + len(r)] = 1
        lab[i, len(p): len(p) + len(r)] = torch.tensor(r)
    logits = m(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE)).logits[:, :-1].float()
    lab = lab[:, 1:].to(DEVICE)
    lp = F.log_softmax(logits, -1).gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * (lab != -100)).sum(1)


p, c, rj = (list(t) for t in zip(*[pair_ids(ex) for ex in examples]))
with torch.no_grad():
    ours, mets = dpo_loss(hf_logps(hf_policy, p, c), hf_logps(hf_policy, p, rj), hf_logps(hf_ref, p, c),
                          hf_logps(hf_ref, p, rj), BETA)
    batch = trainer.data_collator([trainer.train_dataset[i] for i in range(len(examples))])
    theirs = trainer.compute_loss(hf_policy, {k: v.to(DEVICE) for k, v in batch.items()})
print(f"policy SmolLM2-135M-Instruct, reference our F3.1 SFT model, beta {BETA}, {len(examples)} pairs:")
print(f"our DPO loss {ours.item():.5f}, trl {theirs.item():.5f}")
np.testing.assert_allclose(ours.item(), theirs.item(), rtol=1e-4)  # float32 sums in a different order and padding
print("matches trl DPOTrainer: OK")
print("implicit rewards on this batch: " + ", ".join(f"{k} {v:+.3f}" for k, v in mets.items() if k != "loss"))
del trainer, hf_policy, hf_ref

# %%
# Key plot: (left) training curves of the implicit rewards at beta 0.1; (middle) the beta sweep; (right) exact match.
fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=110)
ax = axes[0]
steps_ = [h["step"] for h in history]
ax.plot(steps_, [h["reward_chosen"] for h in history], "o-", label="implicit reward, chosen")
ax.plot(steps_, [h["reward_rejected"] for h in history], "s-", label="implicit reward, rejected")
ax.plot(steps_, [h["margin"] for h in history], "^--", label="margin (chosen - rejected)")
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel("DPO step")
ax.set_ylabel("beta x log(pi / pi_ref), training batch")
ax.set_title(f"DPO, beta {BETA}: implicit rewards on training batches")
ax.legend(fontsize=8)
ax = axes[1]
kls = [sweep[b][0]["kl_per_token"] for b in BETAS]
ax.plot(BETAS, kls, "o-", color="tab:red")
for b, k in zip(BETAS, kls):
    ax.annotate(f"{k:.3f}", (b, k), textcoords="offset points", xytext=(4, 4), fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("beta (log scale)")
ax.set_ylabel("KL(policy || reference), nats per token")
ax.set_title("KL from the reference after DPO, by beta")
ax = axes[2]
bars = {"SFT (start)": acc_before, "DPO only": acc_after, "DPO +\nSFT loss": variants["DPO + 1.0 x SFT loss"][1],
        "SFT loss only\n(control)": variants["SFT loss only (control)"][1]}
names = list(bars)
vals = [np.mean(list(v.values())) for v in bars.values()]
ax.bar(names, vals, color=["gray", "tab:red", "tab:blue", "tab:green"])
for i, v in enumerate(vals):
    ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
ax.set_ylim(0, 1.05)
ax.set_ylabel("exact match, 4 tasks x 50 held-out words")
ax.set_title(f"What the model writes (greedy), beta {BETA}")
ax.tick_params(axis="x", labelsize=8)
fig.tight_layout()
fig.savefig(IMG / "f3_2_dpo.png", dpi=110, bbox_inches="tight")
plt.show()
plt.close(fig)
print("~ saved lessons/F/img/f3_2_dpo.png")

# %%
# Try this (not graded):
# - Make the rejected answers easier (a random word instead of a near miss): does accuracy still improve?
# - Remove the reference model (use log pi alone, "reference-free"): what happens to the KL and to exact match?
# - Train DPO_STEPS = 1,000 at beta 0.02: do the chosen log-probs keep falling? What happens to the outputs?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
