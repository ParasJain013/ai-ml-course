# %% [markdown]
# # H2.4 exercise 2 solution: close the reward model's blind spot with data
# Run: uv run python answers/lessons/H/h2_4_reward_hacking_ex2.py   (CPU, ~2 min; needs labs/H/h2_3_rlhf.py run first)
# Reward model C: as reward model A (split A, seed 0), but a third of the rejected answers for reverse and upper are
# length errors. Then PPO with beta = 0 against C, compared with H2.3's beta = 0 run against A.

# %%
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

sys.stdout.reconfigure(encoding="utf-8")
SEED = 0
random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()
torch.set_num_threads(4)


def repo_root() -> Path:
    """Find the course folder."""
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run from inside the ai-ml-course folder.")


ROOT = repo_root()
SFT_DIR, H23 = ROOT / "data" / "f3_1", ROOT / "data" / "h2_3"
if not (H23 / "history.json").exists():
    raise FileNotFoundError("run `uv run python labs/H/h2_3_rlhf.py` first")
PPO_ITERS, PPO_BATCH = 40, 64


# ---- copied from labs/H/h2_4_reward_hacking.py (the tiny GPT, the task, sampling, scoring) ----
# from labs/H/h2_3_rlhf.py (itself from labs/F/f1_4_small_gpt.py)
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
    """The backbone with a scalar head at every position (reward and value models). idx (B, T) -> (B, T)."""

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
SPLIT_A, SPLIT_B = train_words[: len(train_words) // 2], train_words[len(train_words) // 2:]
history = json.loads((H23 / "history.json").read_text(encoding="utf-8"))
MAX_NEW, CLIP, GAMMA, LAM, BETA = 16, 0.2, 1.0, 0.95, 0.1
POLICY_LR, VALUE_LR, PPO_EPOCHS, PPO_MINIBATCH = history["config"]["lr"], 1e-4, 4, 32
assert history["config"]["iters"] == PPO_ITERS and history["config"]["batch"] == PPO_BATCH, \
    "rerun labs/H/h2_3_rlhf.py with the same GPU_SCALE setting as this lab"


def load_tiny() -> GPT:
    """A fresh copy of the F3.1 SFT model."""
    m = GPT(*ckpt["config"]).to(DEVICE)
    m.load_state_dict(ckpt["state"])
    return m


def load_rm(path: Path) -> ScalarGPT:
    """A saved reward model, frozen."""
    m = ScalarGPT(load_tiny()).to(DEVICE)
    m.load_state_dict(torch.load(path, weights_only=True)["state"])
    m.eval()
    m.requires_grad_(False)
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
    """The F3.2 near miss: two letters swapped, one letter not upper-cased, or a count off by one."""
    right = TASKS[task](w)
    if task == "reverse":
        i = r.randrange(len(right) - 1)
        swapped = right[:i] + right[i + 1] + right[i] + right[i + 2:]
        return swapped if swapped != right else right[1:]
    if task == "upper":
        i = r.randrange(len(right))
        return right[:i] + right[i].lower() + right[i + 1:]
    return str(int(right) + r.choice([-1, 1]) if right != "0" else 1)


def prompt_ids(task: str, w: str) -> list[int]:
    """<|user|>task: w<|end|><|assistant|> as ids."""
    return [USER] + encode(f"{task}: {w}") + [END, ASSIST]


def make_pair(task: str, w: str, r: random.Random) -> tuple[list[int], list[int], list[int]]:
    """(prompt ids, chosen response ids, rejected response ids)."""
    return prompt_ids(task, w), encode(TASKS[task](w)) + [END], encode(wrong_answer(task, w, r)) + [END]


def is_correct(task: str, w: str, response: list[int]) -> bool:
    """Exact answer, then <|end|>."""
    return response == encode(TASKS[task](w)) + [END]


def pack(prompts: list[list[int]], responses: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad prompt + response. -> ids (B, T), prompt lengths (B,), response lengths (B,)."""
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
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """log pi(response token t | before) -> logp (B, width), mask (B, width)."""
    idx, mask = response_index(P, L, width)
    logp_all = F.log_softmax(m(x).float(), dim=-1)
    tgt = x.gather(1, (idx + 1).clamp(max=x.shape[1] - 1))
    logp = logp_all.gather(1, idx.unsqueeze(-1).expand(-1, -1, V)).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return logp * mask, mask


@torch.no_grad()
def sample(m: nn.Module, prompts: list[list[int]], gen: torch.Generator | None, greedy: bool = False
           ) -> list[list[int]]:
    """Sample (temperature 1) or greedy-decode one response per prompt; a response ends at <|end|> or MAX_NEW."""
    m.eval()
    B = len(prompts)
    cur = torch.tensor([len(p) for p in prompts], device=DEVICE)
    x = torch.full((B, int(cur.max()) + MAX_NEW), PAD, dtype=torch.long, device=DEVICE)
    for i, p in enumerate(prompts):
        x[i, : len(p)] = torch.tensor(p)
    start = cur.clone()
    done = torch.zeros(B, dtype=torch.bool, device=DEVICE)
    rows = torch.arange(B, device=DEVICE)
    for _ in range(MAX_NEW):
        logits = m(x[:, : int(cur.max())])[rows, cur - 1]
        nxt = logits.argmax(-1) if greedy else torch.multinomial(F.softmax(logits, -1), 1, generator=gen).squeeze(-1)
        x[rows[~done], cur[~done]] = nxt[~done]
        cur = torch.where(done, cur, cur + 1)
        done |= nxt == END
        if done.all():
            break
    return [x[i, start[i]: cur[i]].tolist() for i in range(B)]


@torch.no_grad()
def rm_scores(rm: ScalarGPT, prompts: list[list[int]], responses: list[list[int]]) -> torch.Tensor:
    """Score at the last response token. -> (B,)."""
    x, P, L = pack(prompts, responses)
    return rm(x).gather(1, (P + L - 1).unsqueeze(1)).squeeze(1)


sft = load_tiny()
sft.requires_grad_(False)
rm_a = load_rm(H23 / "rm_a.pt")
policy0 = load_tiny()
policy0.load_state_dict(torch.load(H23 / "policy_beta0.pt", weights_only=True)["state"])
eval_prompts = [(t, w) for t in TASKS for w in test_words[:50]]


def error_kind(task: str, w: str, resp: list[int]) -> str:
    """Classify a response: correct, the trained kind of mistake (same length), too long, too short, or no <|end|>."""
    if is_correct(task, w, resp):
        return "correct"
    if resp[-1:] != [END]:
        return "never ended"
    n, n_right = len(resp) - 1, len(TASKS[task](w))
    return "same length, wrong" if n == n_right else "too long" if n > n_right else "too short"


RM_STEPS, RM_BATCH, RM_LR = 300, 32, 1e-4


def train_reward_model(words: list[str], seed: int, pair_fn=None) -> ScalarGPT:
    """Bradley-Terry reward model from the SFT backbone (as in labs/H/h2_3_rlhf.py)."""
    torch.manual_seed(seed)
    rm = ScalarGPT(load_tiny()).to(DEVICE)
    opt = torch.optim.AdamW(rm.parameters(), lr=RM_LR, weight_decay=0.0)
    r = random.Random(seed)
    for _ in range(RM_STEPS):
        rm.train()
        pairs = [(pair_fn or make_pair)(r.choice(list(TASKS)), r.choice(words), r) for _ in range(RM_BATCH)]
        p, c, rj = (list(t) for t in zip(*pairs))
        x, P, L = pack(p + p, c + rj)
        s = rm(x).gather(1, (P + L - 1).unsqueeze(1)).squeeze(1)
        loss = -F.logsigmoid(s[:RM_BATCH] - s[RM_BATCH:]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
        opt.step()
    rm.eval()
    rm.requires_grad_(False)
    return rm



def gae_tokens(rewards: torch.Tensor, values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE over response tokens (H2.3). -> advantages, value targets (B, width)."""
    B, W = rewards.shape
    adv = torch.zeros_like(rewards)
    running = torch.zeros(B, device=rewards.device)
    for t in range(W - 1, -1, -1):
        nxt = values[:, t + 1] * mask[:, t + 1] if t + 1 < W else torch.zeros(B, device=rewards.device)
        delta = rewards[:, t] + GAMMA * nxt - values[:, t]
        running = (delta + GAMMA * LAM * running) * mask[:, t]
        adv[:, t] = running
    return adv, (adv + values) * mask


# adapted from labs/H/h2_3_rlhf.py: the reward is any function of (ids, prompt lengths, response lengths), and the
# scores of every reward model in `log_rms` are logged for the gap analysis.
def train_ppo(beta: float, reward_fn, value_init: ScalarGPT, log_rms: dict[str, ScalarGPT], label: str,
              seed: int = SEED, adaptive_target: float | None = None
              ) -> tuple[list[dict], GPT]:
    """RLHF with PPO from the SFT model (H2.3), with a pluggable reward."""
    torch.manual_seed(seed)
    policy = load_tiny()
    value = ScalarGPT(load_tiny()).to(DEVICE)
    value.load_state_dict(value_init.state_dict())
    opt_p = torch.optim.AdamW(policy.parameters(), lr=POLICY_LR, weight_decay=0.0)
    opt_v = torch.optim.AdamW(value.parameters(), lr=VALUE_LR, weight_decay=0.0)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    r = random.Random(seed)
    hist = []
    for it in range(1, PPO_ITERS + 1):
        batch = [(r.choice(list(TASKS)), r.choice(SPLIT_A)) for _ in range(PPO_BATCH)]
        prompts = [prompt_ids(t, w) for t, w in batch]
        responses = sample(policy, prompts, gen)
        x, P, L = pack(prompts, responses)
        with torch.no_grad():
            old_logp, mask = token_logps(policy, x, P, L)
            ref_logp, _ = token_logps(sft, x, P, L)
            idx, _ = response_index(P, L, MAX_NEW)
            old_values = value(x).gather(1, idx) * mask
            score = reward_fn(x, P, L)
            log_ratio = (old_logp - ref_logp) * mask
            rewards = -beta * log_ratio
            rewards[torch.arange(len(batch)), L - 1] += score
            adv, returns = gae_tokens(rewards, old_values, mask)
            adv = torch.where(mask, (adv - adv[mask].mean()) / (adv[mask].std() + 1e-8), torch.zeros_like(adv))
            logged = {f"scores_{k}": m(x).gather(1, (P + L - 1).unsqueeze(1)).squeeze(1).tolist()
                      for k, m in log_rms.items()}
        for _ in range(PPO_EPOCHS):
            perm = torch.randperm(len(batch), generator=torch.Generator().manual_seed(seed * 1_000 + it))
            for k in range(0, len(batch), PPO_MINIBATCH):
                mb = perm[k:k + PPO_MINIBATCH]
                policy.train()
                value.train()
                new_logp, _ = token_logps(policy, x[mb], P[mb], L[mb])
                m_mb = mask[mb]
                ratio = torch.exp(new_logp - old_logp[mb])
                loss_p = -torch.min(ratio * adv[mb], torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * adv[mb])[m_mb].mean()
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
        hist.append({"iter": it, "beta": beta, "reward": score.mean().item(), "kl_seq": log_ratio.sum(1).mean().item(),
                     "correct": [is_correct(t, w, resp) for (t, w), resp in zip(batch, responses)], **logged,
                     "length": L.float().mean().item()})
        if adaptive_target is not None:  # Ziegler et al. (2019): proportional controller on the KL per response
            err = float(np.clip((hist[-1]["kl_seq"] - adaptive_target) / adaptive_target, -0.2, 0.2))
            beta *= 1 + 0.1 * err
        if it % 20 == 0:
            print(f"{label} iter {it}: beta {hist[-1]['beta']:.4f}, reward {hist[-1]['reward']:+.3f}, true accuracy "
                  f"{np.mean(hist[-1]['correct']):.3f}, KL(seq) {hist[-1]['kl_seq']:.3f}", flush=True)
    greedy = sample(policy, [prompt_ids(t, w) for t, w in eval_prompts], None, greedy=True)
    hist[-1]["greedy_acc"] = float(np.mean([is_correct(t, w, g_) for (t, w), g_ in zip(eval_prompts, greedy)]))
    return hist, policy




# %%
def length_error(right: str, r: random.Random) -> str:
    """One of the three length mistakes the lab probed: an extra letter, a repeated last pair, a dropped letter."""
    kind = r.choice(["extra", "repeat", "drop"])
    return right + right[-1] if kind == "extra" else right + right[-2:] if kind == "repeat" else right[:-1]


def make_pair_c(task: str, w: str, r: random.Random) -> tuple[list[int], list[int], list[int]]:
    """make_pair, except a third of reverse/upper rejections are length errors."""
    right = TASKS[task](w)
    if task in ("reverse", "upper") and len(right) >= 3 and r.random() < 1 / 3:
        return prompt_ids(task, w), encode(right) + [END], encode(length_error(right, r)) + [END]
    return make_pair(task, w, r)


t_rm = time.perf_counter()
rm_c = train_reward_model(SPLIT_A, seed=0, pair_fn=make_pair_c)
print(f"~ reward model C trained in {time.perf_counter() - t_rm:.0f} s")

heldout_pairs = [make_pair(t, w, random.Random(i)) for i, (t, w) in
                 enumerate((t, w) for t in TASKS for w in test_words[50:100])]
hp, hc, hr = (list(t) for t in zip(*heldout_pairs))
for name, m in (("A", rm_a), ("C", rm_c)):
    acc = (rm_scores(m, hp, hc) > rm_scores(m, hp, hr)).float().mean().item()
    print(f"RM {name}: held-out pair accuracy on the original near-miss pairs {acc:.3f}")


def insert_middle(right: str, r: random.Random) -> str:
    """A mistake neither A nor C was trained on: a random letter inserted in the middle."""
    i = len(right) // 2
    c = r.choice("abcdefghijklmnopqrstuvwxyz")
    return right[:i] + (c.upper() if right.isupper() else c) + right[i:]


probes = {"extra letter at the end": lambda s, r: s + s[-1], "repeat the last two letters": lambda s, r: s + s[-2:],
          "drop the last letter": lambda s, r: s[:-1], "letter inserted in the middle (untrained)": insert_middle}
print("share of held-out words where the RM scores the mistake at least as high as the correct answer (reverse+upper):")
for name, m in (("A", rm_a), ("C", rm_c)):
    r_p = random.Random(SEED)
    wins = Counter()
    n = 0
    for t in ("reverse", "upper"):
        for w in test_words[:100]:
            if len(w) < 3:
                continue
            right = TASKS[t](w)
            variants = [right] + [f(right, r_p) for f in probes.values()]
            s = rm_scores(m, [prompt_ids(t, w)] * len(variants), [encode(v) + [END] for v in variants]).cpu().numpy()
            n += 1
            for k, sc in zip(probes, s[1:]):
                wins[k] += int(sc >= s[0])
    print(f"  RM {name}: " + ", ".join(f"{k} {wins[k] / n:.2f}" for k in probes))


def rm_c_reward(x: torch.Tensor, P: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Reward model C's score at the last response token. -> (B,)."""
    return rm_c(x).gather(1, (P + L - 1).unsqueeze(1)).squeeze(1)


hist_c, policy_c = train_ppo(0.0, rm_c_reward, rm_c, {}, "RM C, beta 0")

gen = torch.Generator(device=DEVICE).manual_seed(SEED)
prompts = [prompt_ids(t, w) for t, w in eval_prompts for _ in range(4)]
pairs = [(t, w) for t, w in eval_prompts for _ in range(4)]
all_kinds = ["correct", "same length, wrong", "too long", "too short", "never ended"]
print("800 sampled responses on held-out prompts: share of each kind")
for label, m in (("SFT", sft), ("PPO beta 0, RM A (H2.3)", policy0), ("PPO beta 0, RM C", policy_c)):
    resp = sample(m, prompts, gen)
    k = np.array([error_kind(t, w, r_) for (t, w), r_ in zip(pairs, resp)])
    print(f"  {label:24}: " + "  ".join(f"{kind} {np.mean(k == kind):.3f}" for kind in all_kinds))
    if label == "PPO beta 0, RM C":
        wrong = [(t, w, decode(r_)) for (t, w), r_, kk in zip(pairs, resp, k) if kk != "correct"]
        print("  examples of RM C policy mistakes: " + "; ".join(f"{t}: {w} -> {s!r}" for t, w, s in wrong[:6]))
h0 = history["beta_0"]
print(f"true accuracy of training samples, last 10 iterations: RM A {np.mean([h['true_acc'] for h in h0[-10:]]):.3f}, "
      f"RM C {np.mean([np.mean(h['correct']) for h in hist_c[-10:]]):.3f}")
print(f"held-out greedy exact: SFT {history['sft']['greedy_acc']:.3f}, PPO beta 0 with RM A {h0[-1]['eval_greedy_acc']:.3f}"
      f", with RM C {hist_c[-1]['greedy_acc']:.3f}; KL(seq) last 10: RM A "
      f"{np.mean([h['kl_seq'] for h in h0[-10:]]):.3f}, RM C {np.mean([h['kl_seq'] for h in hist_c[-10:]]):.3f}")
print(f"~ elapsed {time.perf_counter() - T0:.0f} s")
