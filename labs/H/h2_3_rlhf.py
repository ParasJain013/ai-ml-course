# %% [markdown]
# # H2.3 RLHF in full: reward model, PPO with a KL penalty, and DPO — lab
# Lesson: lessons/H/h2_3_rlhf.md
# Run: uv run python labs/H/h2_3_rlhf.py   (CPU, defaults: ~5 min; the slowest lab of the week)
# Needs: run labs/F/f3_1_instruction_tuning.py first (it saves the tiny SFT model this lab starts from into
#        data/f3_1/). Saves the reward model and the beta = 0 run into data/h2_3/ for labs/H/h2_4_reward_hacking.py.
# GPU: helpful (only for GPU_SCALE)

# %%
from __future__ import annotations

import json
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
import torch
import torch.nn.functional as F
from torch import nn

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import datasets  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402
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
OUT = ROOT / "outputs" / "h2_3"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "H" / "img"  # the lesson's key plot, committed
SFT_DIR = DATA / "f3_1"
SAVE = DATA / "h2_3"  # reward model and the beta = 0 run, for H2.4 (gitignored)
for d_ in (OUT, IMG, SAVE):
    d_.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


if not (SFT_DIR / "tiny_sft.pt").exists():
    raise FileNotFoundError(f"{SFT_DIR / 'tiny_sft.pt'} is missing: run `uv run python labs/F/f3_1_instruction_tuning.py`"
                            " first.")

# %%
# GPU_SCALE: on a free Colab/Kaggle T4, more PPO iterations and a bigger batch for the tiny model. The pipeline on a
# pretrained model (the F3.4 small model) is described in the lesson; it reuses these functions with a Hugging Face
# model in place of the tiny GPT.
GPU_SCALE = False
RM_STEPS = 300
RM_BATCH = 32  # preference pairs per step
RM_LR = 1e-4
PPO_ITERS = 120 if GPU_SCALE else 40
PPO_BATCH = 128 if GPU_SCALE else 64  # prompts (= episodes) per iteration
PPO_EPOCHS = 4
PPO_MINIBATCH = 32
MAX_NEW = 16  # response tokens; answers to these tasks are at most 12 characters plus <|end|>
POLICY_LR = 2e-5  # 5e-5 drifted (KL 0.3 per token) and lost accuracy even with the true reward's control
VALUE_LR = 1e-4
CLIP = 0.2
GAMMA = 1.0  # one response is one episode; no discounting inside it
LAM = 0.95
BETA = 0.1  # KL penalty coefficient
DPO_STEPS = 200
DPO_BATCH = 32
DPO_LR = 1e-4
EVAL_EVERY = 20  # PPO iterations between held-out evaluations
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand: the reward-model loss, a per-token reward with the KL penalty, and GAE over 3 tokens.
section("worked example by hand")


def sigmoid(z: float) -> float:
    """Logistic function."""
    return 1 / (1 + math.exp(-z))


r_c, r_r = 0.9, -0.4
print(f"reward model scores chosen {r_c}, rejected {r_r}: P(chosen preferred) = sigmoid({r_c - r_r:.1f}) = "
      f"{sigmoid(r_c - r_r):.4f}, loss -ln P = {-math.log(sigmoid(r_c - r_r)):.4f}")
logp_pol = np.array([-0.2, -1.0, -0.1])  # log pi_theta of the 3 response tokens
logp_ref = np.array([-0.5, -0.7, -0.1])  # log pi_ref of the same tokens
score, beta_h = 2.0, 0.1
kl_tok = logp_pol - logp_ref
rewards_h = -beta_h * kl_tok
rewards_h[-1] += score
print(f"log pi_theta {logp_pol.tolist()}, log pi_ref {logp_ref.tolist()}: per-token log-ratio {kl_tok.round(2).tolist()},"
      f" sum {kl_tok.sum():.2f} nats")
print(f"per-token rewards -beta x log-ratio, plus the score {score} on the last token: {rewards_h.round(3).tolist()}; "
      f"total {rewards_h.sum():.3f} = {score} - {beta_h} x {kl_tok.sum():.2f}")
values_h = np.array([1.5, 1.8, 1.9])  # value model's V at the state before each token
adv_h = np.zeros(3)
running = 0.0
for t in range(2, -1, -1):
    nxt = values_h[t + 1] if t < 2 else 0.0  # after the last token the episode is over
    delta = rewards_h[t] + GAMMA * nxt - values_h[t]
    running = delta + GAMMA * LAM * running
    adv_h[t] = running
print(f"values {values_h.tolist()}, gamma {GAMMA}, lambda {LAM}: advantages {adv_h.round(4).tolist()}, value targets "
      f"{(adv_h + values_h).round(4).tolist()}")

# %%
# The F3.1 tiny SFT model and the F3.2 preference task, where we know which answer is correct.
section("the F3.1 tiny SFT model and the preference task")


# from labs/F/f3_2_preference_tuning_dpo.py (itself from labs/F/f1_4_small_gpt.py)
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

    def hidden(self, idx: torch.Tensor) -> torch.Tensor:
        """Final hidden states. idx (B, T) -> (B, T, d)."""
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden(idx))


class ScalarGPT(nn.Module):
    """The same backbone with a scalar head at every position: the reward model (read at the last token) and the
    value model (read at every response position). idx (B, T) -> (B, T)."""

    def __init__(self, backbone: GPT):
        super().__init__()
        self.backbone = backbone
        self.score = nn.Linear(backbone.ln_f.normalized_shape[0], 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.score(self.backbone.hidden(idx)).squeeze(-1)


ckpt = torch.load(SFT_DIR / "tiny_sft.pt", weights_only=True)
itos: list[str] = ckpt["itos"]
stoi = {c: i for i, c in enumerate(itos)}
V = len(itos)
USER, ASSIST, END, PAD = (stoi[s] for s in ["<|user|>", "<|assistant|>", "<|end|>", "<|pad|>"])
train_words, test_words = ckpt["train_words"], ckpt["test_words"]
SPLIT_A, SPLIT_B = train_words[: len(train_words) // 2], train_words[len(train_words) // 2:]  # B is for H2.4


def load_tiny() -> GPT:
    """A fresh copy of the F3.1 SFT model."""
    m = GPT(*ckpt["config"]).to(DEVICE)
    m.load_state_dict(ckpt["state"])
    return m


def n_params(m: nn.Module) -> int:
    """Number of distinct parameters (tied weights counted once)."""
    return sum(p.numel() for p in {id(p): p for p in m.parameters()}.values())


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


# from labs/F/f3_2_preference_tuning_dpo.py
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


def is_correct(task: str, w: str, response: list[int]) -> bool:
    """The true reward we can check and the reward model cannot see: exact answer, then <|end|>."""
    return response == encode(TASKS[task](w)) + [END]


sft = load_tiny()
sft.requires_grad_(False)
print(f"tiny SFT model: {n_params(sft):,} parameters, vocabulary {V}, context {ckpt['config'][-1]} tokens")
print(f"words: {len(SPLIT_A):,} in split A (reward model, DPO, PPO prompts), {len(SPLIT_B):,} in split B (kept for "
      f"H2.4), {len(test_words):,} held out")
demo_pair = make_pair("reverse", "castle", random.Random(SEED))
print(f"pair: prompt {decode(demo_pair[0])!r}  chosen {decode(demo_pair[1])!r}  rejected {decode(demo_pair[2])!r}")

# %%
# From scratch: padding, batched sampling, and the per-token log-probabilities of a response.
section("from scratch: sampling responses and scoring them")


def pack(prompts: list[list[int]], responses: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad prompt + response. -> ids (B, T), prompt lengths (B,), response lengths (B,). Our GPT has no
    attention mask, but it is causal, so padding after a sequence never changes the positions before it."""
    seqs = [p + r for p, r in zip(prompts, responses)]
    T = max(len(s) for s in seqs)
    x = torch.full((len(seqs), T), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s)
    return (x.to(DEVICE), torch.tensor([len(p) for p in prompts], device=DEVICE),
            torch.tensor([len(r) for r in responses], device=DEVICE))


def response_index(P: torch.Tensor, L: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions whose output predicts response token t: P - 1 + t. -> index (B, width), mask (B, width)."""
    t = torch.arange(width, device=P.device)
    idx = (P.unsqueeze(1) - 1 + t).clamp(max=int((P + L).max()) - 1)
    return idx, t.unsqueeze(0) < L.unsqueeze(1)


def token_logps(m: nn.Module, x: torch.Tensor, P: torch.Tensor, L: torch.Tensor, width: int = MAX_NEW
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """log pi(response token t | everything before) for each response token. -> logp (B, width), full log-softmax
    at those positions (B, width, V), mask (B, width)."""
    idx, mask = response_index(P, L, width)
    logp_all = F.log_softmax(m(x).float(), dim=-1)  # (B, T, V)
    logp_pos = logp_all.gather(1, idx.unsqueeze(-1).expand(-1, -1, V))  # (B, width, V)
    tgt_idx = (idx + 1).clamp(max=x.shape[1] - 1)
    targets = x.gather(1, tgt_idx)  # the response tokens themselves (B, width)
    logp = logp_pos.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return logp * mask, logp_pos, mask


@torch.no_grad()
def sample(m: nn.Module, prompts: list[list[int]], gen: torch.Generator | None, greedy: bool = False,
           max_new: int = MAX_NEW) -> list[list[int]]:
    """Sample (temperature 1) or greedy-decode one response per prompt, in one batch. A response ends at <|end|>
    (included) or after max_new tokens."""
    m.eval()
    B = len(prompts)
    cur = torch.tensor([len(p) for p in prompts], device=DEVICE)  # next position to write, per row
    x = torch.full((B, int(cur.max()) + max_new), PAD, dtype=torch.long, device=DEVICE)
    for i, p in enumerate(prompts):
        x[i, : len(p)] = torch.tensor(p)
    start = cur.clone()
    done = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    rows = torch.arange(B, device=DEVICE)
    for _ in range(max_new):
        logits = m(x[:, : int(cur.max())])[rows, cur - 1]  # (B, V): the next-token distribution of each row
        nxt = logits.argmax(-1) if greedy else torch.multinomial(F.softmax(logits, -1), 1, generator=gen).squeeze(-1)
        x[rows[~done], cur[~done]] = nxt[~done]
        cur = torch.where(done, cur, cur + 1)
        done |= nxt == END
        if done.all():
            break
    return [x[i, start[i]: cur[i]].tolist() for i in range(B)]


prompts_demo = [prompt_ids(t, w) for t, w in [("reverse", "castle"), ("upper", "river"), ("length", "kingdom")]]
greedy_demo = sample(sft, prompts_demo, None, greedy=True)
for p_, r_ in zip(prompts_demo, greedy_demo):
    print(f"greedy  {decode(p_)!r:40} -> {decode(r_)!r}")
x_d, P_d, L_d = pack(prompts_demo, greedy_demo)
with torch.no_grad():
    lp_d, _, mask_d = token_logps(sft, x_d, P_d, L_d)
    logits_d = sft(torch.tensor([prompts_demo[0] + greedy_demo[0]], device=DEVICE))[0]
manual = [F.log_softmax(logits_d[len(prompts_demo[0]) - 1 + t], -1)[greedy_demo[0][t]].item()
          for t in range(len(greedy_demo[0]))]
np.testing.assert_allclose(lp_d[0, : len(greedy_demo[0])].cpu().numpy(), manual, rtol=1e-5, atol=1e-6)
print(f"batched per-token log-probs of response 1 = token-by-token loop: OK  ({np.round(manual, 3).tolist()})")
gen_demo = torch.Generator(device=DEVICE).manual_seed(SEED)
for p_, r_ in zip(prompts_demo, sample(sft, prompts_demo, gen_demo)):
    print(f"sampled {decode(p_)!r:40} -> {decode(r_)!r}")

# %%
# Step 2: the reward model. The SFT backbone plus a scalar head read at the last token, trained with Bradley-Terry.
section(f"reward model: Bradley-Terry on split A ({RM_STEPS} steps x {RM_BATCH} pairs)")


def rm_scores(rm: ScalarGPT, prompts: list[list[int]], responses: list[list[int]]) -> torch.Tensor:
    """Reward-model score of each (prompt, response): the scalar at the last response token. -> (B,)."""
    x, P, L = pack(prompts, responses)
    return rm(x).gather(1, (P + L - 1).unsqueeze(1)).squeeze(1)


def bradley_terry_loss(s_chosen: torch.Tensor, s_rejected: torch.Tensor) -> torch.Tensor:
    """-log sigmoid(r_chosen - r_rejected), averaged. Inputs (B,)."""
    return -F.logsigmoid(s_chosen - s_rejected).mean()


heldout_pairs = [make_pair(t, w, random.Random(i)) for i, (t, w) in
                 enumerate((t, w) for t in TASKS for w in test_words[50:100])]  # 200 pairs, words never trained on


@torch.no_grad()
def pair_accuracy(rm: ScalarGPT, pairs: list[tuple[list[int], list[int], list[int]]]) -> float:
    """Fraction of pairs the reward model ranks correctly."""
    rm.eval()
    p, c, rj = (list(t) for t in zip(*pairs))
    return (rm_scores(rm, p, c) > rm_scores(rm, p, rj)).float().mean().item()


def train_reward_model(words: list[str], seed: int, log: bool) -> ScalarGPT:
    """Bradley-Terry reward model from the SFT backbone, on pairs built from `words`."""
    torch.manual_seed(seed)
    rm = ScalarGPT(load_tiny()).to(DEVICE)
    opt = torch.optim.AdamW(rm.parameters(), lr=RM_LR, weight_decay=0.0)
    r = random.Random(seed)
    for step in range(1, RM_STEPS + 1):
        rm.train()
        pairs = [make_pair(r.choice(list(TASKS)), r.choice(words), r) for _ in range(RM_BATCH)]
        p, c, rj = (list(t) for t in zip(*pairs))
        s = rm_scores(rm, p + p, c + rj)  # one forward pass for chosen and rejected
        loss = bradley_terry_loss(s[:RM_BATCH], s[RM_BATCH:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
        opt.step()
        if log and step % 100 == 0:
            print(f"step {step:3d}  loss {loss.item():.4f}  training-batch accuracy "
                  f"{(s[:RM_BATCH] > s[RM_BATCH:]).float().mean().item():.2f}  held-out pair accuracy "
                  f"{pair_accuracy(rm, heldout_pairs):.3f}")
    rm.eval()
    rm.requires_grad_(False)
    return rm


t_rm = time.perf_counter()
rm_a = train_reward_model(SPLIT_A, SEED, log=True)
print(f"~ reward model trained in {time.perf_counter() - t_rm:.0f} s")
print(f"held-out pair accuracy by task: " + ", ".join(
    f"{t} {pair_accuracy(rm_a, heldout_pairs[i * 50:(i + 1) * 50]):.2f}" for i, t in enumerate(TASKS)))
torch.save({"state": rm_a.state_dict()}, SAVE / "rm_a.pt")

# %%
# Steps 3 and 5: PPO on the tiny model. One prompt = one episode; the response tokens are the actions.
section(f"PPO with a KL penalty: beta {BETA}, {PPO_ITERS} iterations x {PPO_BATCH} prompts")
eval_prompts = [(t, w) for t in TASKS for w in test_words[:50]]  # 200 held-out prompts (as F3.2's exact match)


@torch.no_grad()
def evaluate(m: nn.Module, rm: ScalarGPT, gen_seed: int) -> dict[str, float]:
    """On the 200 held-out prompts: greedy exact match; and for one sampled response per prompt, the true accuracy,
    the reward-model score, the length and the exact KL(policy || reference) per token at the sampled positions."""
    m.eval()
    prompts = [prompt_ids(t, w) for t, w in eval_prompts]
    greedy = sample(m, prompts, None, greedy=True)
    sampled = sample(m, prompts, torch.Generator(device=DEVICE).manual_seed(gen_seed))
    x, P, L = pack(prompts, sampled)
    _, lp_pol, mask = token_logps(m, x, P, L)
    _, lp_ref, _ = token_logps(sft, x, P, L)
    kl = (lp_pol.exp() * (lp_pol - lp_ref)).sum(-1)  # (B, width): exact KL of the next-token distributions
    return {"greedy_acc": float(np.mean([is_correct(t, w, r) for (t, w), r in zip(eval_prompts, greedy)])),
            "sample_acc": float(np.mean([is_correct(t, w, r) for (t, w), r in zip(eval_prompts, sampled)])),
            "rm_score": rm_scores(rm, prompts, sampled).mean().item(), "kl_per_token": kl[mask].mean().item(),
            "length": L.float().mean().item(), "ended": float(np.mean([r[-1:] == [END] for r in sampled]))}


def gae_tokens(rewards: torch.Tensor, values: torch.Tensor, mask: torch.Tensor, gamma: float, lam: float
               ) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE over response tokens. rewards, values, mask (B, width); the episode ends after the last valid token, so the
    value after it is 0. -> advantages, value targets (B, width), zero where mask is False."""
    B, W = rewards.shape
    adv = torch.zeros_like(rewards)
    running = torch.zeros(B, device=rewards.device)
    for t in range(W - 1, -1, -1):
        nxt = values[:, t + 1] * mask[:, t + 1] if t + 1 < W else torch.zeros(B, device=rewards.device)
        delta = rewards[:, t] + gamma * nxt - values[:, t]
        running = (delta + gamma * lam * running) * mask[:, t]
        adv[:, t] = running
    return adv, (adv + values) * mask


def masked_whiten(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Normalize to mean 0, std 1 over the valid entries."""
    mu = x[mask].mean()
    sd = x[mask].std()
    return torch.where(mask, (x - mu) / (sd + 1e-8), torch.zeros_like(x))


def train_ppo(beta: float, rm: ScalarGPT, label: str, log: bool, seed: int = SEED, oracle: bool = False,
              lr: float = POLICY_LR) -> tuple[GPT, list[dict]]:
    """RLHF with PPO from the SFT model. Four models: policy (trained), reference (frozen SFT), reward model (frozen),
    value model (trained, initialized from the reward model). oracle=True replaces the reward model's score with the
    true checker (1 if correct, else 0): the control that tells a broken PPO from a reward model being exploited."""
    torch.manual_seed(seed)
    policy = load_tiny()
    value = ScalarGPT(load_tiny()).to(DEVICE)
    value.load_state_dict(rm.state_dict())  # common practice: the critic starts from the reward model
    opt_p = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    opt_v = torch.optim.AdamW(value.parameters(), lr=VALUE_LR, weight_decay=0.0)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    r = random.Random(seed)
    history = []
    for it in range(1, PPO_ITERS + 1):
        # 1. Rollout: one sampled response per prompt, scored by the frozen reward model.
        batch = [(r.choice(list(TASKS)), r.choice(SPLIT_A)) for _ in range(PPO_BATCH)]
        prompts = [prompt_ids(t, w) for t, w in batch]
        responses = sample(policy, prompts, gen)
        x, P, L = pack(prompts, responses)
        with torch.no_grad():
            old_logp, _, mask = token_logps(policy, x, P, L)
            ref_logp, _, _ = token_logps(sft, x, P, L)
            idx, _ = response_index(P, L, MAX_NEW)
            old_values = value(x).gather(1, idx) * mask  # V at the state before each response token
            score = rm(x).gather(1, (P + L - 1).unsqueeze(1)).squeeze(1)  # (B,)
            if oracle:
                score = torch.tensor([float(is_correct(t, w, resp)) for (t, w), resp in zip(batch, responses)],
                                     device=DEVICE)
            # 2. Per-token rewards: -beta x log(pi / pi_ref) at every token, plus the score on the last one.
            log_ratio = (old_logp - ref_logp) * mask
            rewards = -beta * log_ratio
            rewards[torch.arange(len(batch)), L - 1] += score
            adv, returns = gae_tokens(rewards, old_values, mask, GAMMA, LAM)
            adv = masked_whiten(adv, mask)
        # 3. PPO epochs on this rollout: the clipped objective (H2.2) per token, and a clipped value loss.
        stats = []
        for _ in range(PPO_EPOCHS):
            perm = torch.randperm(len(batch), generator=torch.Generator().manual_seed(seed * 1_000 + it))
            for k in range(0, len(batch), PPO_MINIBATCH):
                mb = perm[k:k + PPO_MINIBATCH]
                policy.train()
                value.train()
                new_logp, _, _ = token_logps(policy, x[mb], P[mb], L[mb])
                m_mb = mask[mb]
                ratio = torch.exp(new_logp - old_logp[mb])
                pg = -torch.min(ratio * adv[mb], torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * adv[mb])
                loss_p = pg[m_mb].mean()
                v_new = value(x[mb]).gather(1, idx[mb])
                v_clip = old_values[mb] + torch.clamp(v_new - old_values[mb], -CLIP, CLIP)
                loss_v = 0.5 * torch.max((v_new - returns[mb]) ** 2, (v_clip - returns[mb]) ** 2)[m_mb].mean()
                opt_p.zero_grad(set_to_none=True)
                opt_v.zero_grad(set_to_none=True)
                (loss_p + loss_v).backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                nn.utils.clip_grad_norm_(value.parameters(), 1.0)
                opt_p.step()
                opt_v.step()
                with torch.no_grad():
                    lr_ = new_logp - old_logp[mb]
                    stats.append({"approx_kl": ((lr_.exp() - 1) - lr_)[m_mb].mean().item(),
                                  "clip_frac": ((ratio - 1).abs() > CLIP)[m_mb].float().mean().item()})
        row = {"iter": it, "rm_score": score.mean().item(), "scores": score.tolist(),
               "correct": [is_correct(t, w, resp) for (t, w), resp in zip(batch, responses)],
               "true_acc": float(np.mean([is_correct(t, w, resp) for (t, w), resp in zip(batch, responses)])),
               "kl_seq": log_ratio.sum(1).mean().item(), "length": L.float().mean().item(),
               "ended": float(np.mean([resp[-1:] == [END] for resp in responses])),
               "approx_kl": float(np.mean([s["approx_kl"] for s in stats])),
               "clip_frac": float(np.mean([s["clip_frac"] for s in stats]))}
        if it % EVAL_EVERY == 0 or it == 1:
            row |= {f"eval_{k}": v for k, v in evaluate(policy, rm, gen_seed=99).items()}
            if log:
                print(f"{label} iter {it:3d}: train RM score {row['rm_score']:+.3f}, true accuracy of samples "
                      f"{row['true_acc']:.3f}, KL(seq) {row['kl_seq']:.3f} nats | held-out greedy exact "
                      f"{row['eval_greedy_acc']:.3f}, sampled exact {row['eval_sample_acc']:.3f}, KL/token "
                      f"{row['eval_kl_per_token']:.4f}, length {row['eval_length']:.1f}", flush=True)
        history.append(row)
    return policy, history


start_eval = evaluate(sft, rm_a, gen_seed=99)
print(f"SFT model before RL: held-out greedy exact {start_eval['greedy_acc']:.3f}, sampled exact "
      f"{start_eval['sample_acc']:.3f}, RM score of samples {start_eval['rm_score']:+.3f}, length "
      f"{start_eval['length']:.1f}")
t_ppo = time.perf_counter()
ppo_policy, hist_ppo = train_ppo(BETA, rm_a, f"beta {BETA}", log=True)
print(f"~ PPO run: {time.perf_counter() - t_ppo:.0f} s")
ppo_eval = evaluate(ppo_policy, rm_a, gen_seed=99)

section(f"control: the same PPO with the true checker as the reward (beta {BETA})")
t_or = time.perf_counter()
oracle_policy, hist_oracle = train_ppo(BETA, rm_a, "oracle  ", log=True, oracle=True)
print(f"~ PPO run: {time.perf_counter() - t_or:.0f} s")
oracle_eval = evaluate(oracle_policy, rm_a, gen_seed=99)

# %%
# Step 5: beta = 0, no KL penalty. The reward model is the only signal.
section(f"PPO without the KL penalty: beta 0, {PPO_ITERS} iterations")
t_ppo0 = time.perf_counter()
ppo0_policy, hist_ppo0 = train_ppo(0.0, rm_a, "beta 0  ", log=True)
print(f"~ PPO run: {time.perf_counter() - t_ppo0:.0f} s")
ppo0_eval = evaluate(ppo0_policy, rm_a, gen_seed=99)
torch.save({"state": ppo0_policy.state_dict()}, SAVE / "policy_beta0.pt")
(SAVE / "history.json").write_text(json.dumps({"beta_0.1": hist_ppo, "beta_0": hist_ppo0, "oracle": hist_oracle,
                                               "sft": start_eval, "config": {"iters": PPO_ITERS, "batch": PPO_BATCH,
                                                                             "lr": POLICY_LR, "seed": SEED}}),
                                   encoding="utf-8")
print("what the beta 0 policy writes (greedy) on held-out words:")
for t, w in [("reverse", "castle"), ("upper", "river"), ("vowels", "banana"), ("length", "kingdom")]:
    g0 = sample(ppo0_policy, [prompt_ids(t, w)], None, greedy=True)[0]
    g1 = sample(ppo_policy, [prompt_ids(t, w)], None, greedy=True)[0]
    print(f"  {t + ': ' + w:16s} beta {BETA}: {decode(g1)!r:18s} beta 0: {decode(g0)!r:20s} correct {TASKS[t](w)!r}")

# %%
# Step 4: DPO on the same pairs (split A), from the same SFT model, evaluated the same way.
section(f"DPO on the same preference pairs ({DPO_STEPS} steps x {DPO_BATCH} pairs)")


# from labs/F/f3_2_preference_tuning_dpo.py
def batch_logps(m: nn.Module, prompts: list[list[int]], responses: list[list[int]]) -> torch.Tensor:
    """Sum over response tokens of log pi(token | everything before). -> (B,)."""
    x, P, L = pack(prompts, responses)
    lp, _, _ = token_logps(m, x, P, L, width=int(L.max()))
    return lp.sum(1)


def train_dpo(beta: float, alpha: float) -> GPT:
    """DPO (+ alpha x the SFT loss on the chosen answers) from the SFT model, frozen SFT model as the reference."""
    torch.manual_seed(SEED)
    pol = load_tiny()
    opt = torch.optim.AdamW(pol.parameters(), lr=DPO_LR, weight_decay=0.0)
    r = random.Random(SEED)
    for step in range(1, DPO_STEPS + 1):
        pol.train()
        pairs = [make_pair(r.choice(list(TASKS)), r.choice(SPLIT_A), r) for _ in range(DPO_BATCH)]
        p, c, rj = (list(t) for t in zip(*pairs))
        both = batch_logps(pol, p + p, c + rj)
        with torch.no_grad():
            ref_both = batch_logps(sft, p + p, c + rj)
        margin = beta * ((both[:DPO_BATCH] - ref_both[:DPO_BATCH]) - (both[DPO_BATCH:] - ref_both[DPO_BATCH:]))
        loss = -F.logsigmoid(margin).mean() + alpha * (-both[:DPO_BATCH].sum() / sum(len(x) for x in c))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
        opt.step()
    return pol


t_dpo = time.perf_counter()
dpo_runs = {f"DPO beta {BETA}": train_dpo(BETA, 0.0), f"DPO beta {BETA} + SFT loss": train_dpo(BETA, 1.0)}
print(f"~ {len(dpo_runs)} DPO runs: {time.perf_counter() - t_dpo:.0f} s")
dpo_evals = {k: evaluate(v, rm_a, gen_seed=99) for k, v in dpo_runs.items()}

section("PPO-style RLHF against DPO: accuracy, KL and memory")
rows = {"SFT (start)": start_eval, f"PPO beta {BETA}": ppo_eval, "PPO beta 0": ppo0_eval,
        f"PPO beta {BETA}, true reward": oracle_eval, **dpo_evals}
print(f"{'method':28} | greedy exact | sampled exact | KL/token (sampled) | RM score | length | ended with <|end|>")
for k, e in rows.items():
    print(f"{k:28} | {e['greedy_acc']:12.3f} | {e['sample_acc']:13.3f} | {e['kl_per_token']:18.4f} | "
          f"{e['rm_score']:+8.3f} | {e['length']:6.1f} | {e['ended']:.2f}")
p_count = n_params(sft)
rm_count = n_params(rm_a)
print(f"models in memory during training (parameters): PPO = policy {p_count:,} (trained) + reference {p_count:,} + "
      f"reward model {rm_count:,} + value model {rm_count:,} (trained) = {2 * p_count + 2 * rm_count:,}; "
      f"DPO = policy {p_count:,} (trained) + reference {p_count:,} = {2 * p_count:,}")
print(f"with AdamW's two moment buffers per trained parameter, fp32 bytes: PPO "
      f"{4 * (2 * p_count + 2 * rm_count + 2 * (p_count + rm_count)) / 1e6:.1f} MB, DPO "
      f"{4 * (2 * p_count + 2 * p_count) / 1e6:.1f} MB")
print(f"generation during training: PPO samples {PPO_ITERS * PPO_BATCH:,} responses per run; DPO samples none")
print("training samples, mean over the first 10 and the last 10 PPO iterations:")
for name, h in ((f"PPO beta {BETA}", hist_ppo), ("PPO beta 0", hist_ppo0)):
    first, last = h[:10], h[-10:]
    print(f"  {name:12}: RM score {np.mean([x['rm_score'] for x in first]):+.3f} -> "
          f"{np.mean([x['rm_score'] for x in last]):+.3f}; true accuracy {np.mean([x['true_acc'] for x in first]):.3f} -> "
          f"{np.mean([x['true_acc'] for x in last]):.3f}")

# %%
# With trl: our Bradley-Terry loss against trl's RewardTrainer on a small pretrained model.
section("with trl: reward-model loss, ours vs RewardTrainer")
from trl import RewardConfig, RewardTrainer  # noqa: E402

INSTRUCT = "HuggingFaceTB/SmolLM2-135M-Instruct"
INSTRUCT_REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
tok = AutoTokenizer.from_pretrained(INSTRUCT, revision=INSTRUCT_REV)
hf_rm = AutoModelForSequenceClassification.from_pretrained(INSTRUCT, revision=INSTRUCT_REV, num_labels=1,
                                                           dtype=torch.float32).to(DEVICE)
hf_rm.config.pad_token_id = tok.pad_token_id
text_pairs = []
for t, w in [("reverse", "castle"), ("upper", "river"), ("vowels", "banana"), ("length", "kingdom")]:
    _, c_ids, r_ids = make_pair(t, w, random.Random(SEED))
    text_pairs.append({"prompt": [{"role": "user", "content": f"{t}: {w}"}],
                       "chosen": [{"role": "assistant", "content": decode(c_ids[:-1])}],
                       "rejected": [{"role": "assistant", "content": decode(r_ids[:-1])}]})
cfg = RewardConfig(output_dir=str(OUT / "trl"), per_device_train_batch_size=len(text_pairs), report_to="none",
                   use_cpu=DEVICE == "cpu", seed=SEED, logging_strategy="no", save_strategy="no")
trainer = RewardTrainer(model=hf_rm, args=cfg, train_dataset=datasets.Dataset.from_list(text_pairs),
                        processing_class=tok)
print(f"trl RewardConfig defaults (VERIFY (as of 2026-12)): center_rewards_coefficient="
      f"{cfg.center_rewards_coefficient}, max_length={cfg.max_length}")
ex = [trainer.train_dataset[i] for i in range(len(text_pairs))]
batch = trainer.data_collator(ex)
hf_rm.eval()
with torch.no_grad():
    theirs = trainer.compute_loss(hf_rm, {k: v.to(DEVICE) for k, v in batch.items()})
    ids, att = batch["input_ids"].to(DEVICE), batch["attention_mask"].to(DEVICE)
    h = hf_rm.model(input_ids=ids, attention_mask=att).last_hidden_state  # (2B, T, d)
    last = att.sum(1) - 1  # right padding: the last real token of each sequence
    s_ours = hf_rm.score(h[torch.arange(len(ids)), last]).squeeze(-1)  # (2B,)
    ours = bradley_terry_loss(s_ours[: len(ex)], s_ours[len(ex):])
print(f"SmolLM2-135M-Instruct with a fresh scalar head, {len(ex)} pairs: our Bradley-Terry loss {ours.item():.5f}, "
      f"trl {theirs.item():.5f}")
np.testing.assert_allclose(ours.item(), theirs.item(), rtol=1e-4)  # float32, different reduction order
print("matches trl RewardTrainer: OK")
print(f"first chosen sequence as trl tokenized it: {tok.decode(ex[0]['chosen_ids'])!r}")
del trainer, hf_rm

# %%
# Key plot: reward-model score and true accuracy during PPO, with and without the KL penalty; KL from the reference;
# and accuracy against KL for every method.
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=110)
it_ = [h["iter"] for h in hist_ppo]


def roll(hist: list[dict], key: str, k: int = 5) -> FloatArray:
    """Trailing mean over the last k iterations (each iteration is only 64 samples, so single values are noisy)."""
    x = np.array([h[key] for h in hist])
    return np.array([x[max(0, i + 1 - k): i + 1].mean() for i in range(len(x))])


ax = axes[0]
ax.plot(it_, roll(hist_ppo, "rm_score"), "-", color="tab:blue", label=f"RM score, beta {BETA}")
ax.plot(it_, roll(hist_ppo0, "rm_score"), "--", color="tab:red", label="RM score, beta 0")
ax.set(xlabel="PPO iteration", ylabel="reward-model score of samples (mean of 5 iterations)",
       title="RM score rises either way; true accuracy\nfalls without the KL penalty")
ax2 = ax.twinx()
ax2.plot(it_, roll(hist_ppo, "true_acc"), ":", marker="o", ms=2, color="tab:blue", label=f"true accuracy, beta {BETA}")
ax2.plot(it_, roll(hist_ppo0, "true_acc"), ":", marker="s", ms=2, color="tab:red", label="true accuracy, beta 0")
ax2.set_ylabel("true accuracy of samples (mean of 5 iterations)")
ax2.set_ylim(0, 1)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower right")
ax = axes[1]
ax.plot(it_, [h["kl_seq"] for h in hist_ppo], "-", label=f"beta {BETA}")
ax.plot(it_, [h["kl_seq"] for h in hist_ppo0], "--", label="beta 0")
ax.set(xlabel="PPO iteration", ylabel="sum over the response of log(pi / pi_ref), nats",
       title="Without the penalty the policy drifts\nfrom the reference")
ax.legend(fontsize=8)
ax = axes[2]
markers = {"SFT (start)": "o", f"PPO beta {BETA}": "s", "PPO beta 0": "X", f"PPO beta {BETA}, true reward": "*",
           f"DPO beta {BETA}": "^",
           f"DPO beta {BETA} + SFT loss": "v"}
for k, e in rows.items():
    ax.scatter(e["kl_per_token"], e["greedy_acc"], marker=markers[k], s=60, label=k)
ax.set(xlabel="KL(policy || reference) per sampled token, nats", ylabel="held-out greedy exact match",
       title="True-task accuracy against distance\nfrom the reference")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(IMG / "h2_3_rlhf_ppo_vs_dpo.png", dpi=110, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {(IMG / 'h2_3_rlhf_ppo_vs_dpo.png').relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - BETA = 0.5: does the policy still improve on the true task, or does the leash hold it at the SFT model?
# - Score responses that never reach <|end|> with a fixed penalty (trl calls it missing_eos_penalty). What changes?
# - Start the value model from the SFT model instead of the reward model. How long do the first iterations take to
#   give useful advantages?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
