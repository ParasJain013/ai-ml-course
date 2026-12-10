# %% [markdown]
# # H2.4 [RAI] Reward hacking and specification gaming — lab
# Lesson: lessons/H/h2_4_reward_hacking.md
# Run: uv run python labs/H/h2_4_reward_hacking.py   (CPU, defaults: ~3 min)
# Needs: run labs/F/f3_1_instruction_tuning.py (the tiny SFT model in data/f3_1/) and labs/H/h2_3_rlhf.py (its reward
#        model and beta = 0 run in data/h2_3/) first.
# GPU: no

# %%
from __future__ import annotations

import json
import random
import sys
import time
import warnings
from collections import Counter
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

sys.stdout.reconfigure(encoding="utf-8")
FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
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
OUT = ROOT / "outputs" / "h2_4"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "H" / "img"  # the lesson's key plot, committed
SFT_DIR, H23 = DATA / "f3_1", DATA / "h2_3"
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


for needed, lab in ((SFT_DIR / "tiny_sft.pt", "labs/F/f3_1_instruction_tuning.py"),
                    (H23 / "rm_a.pt", "labs/H/h2_3_rlhf.py"), (H23 / "history.json", "labs/H/h2_3_rlhf.py")):
    if not needed.exists():
        raise FileNotFoundError(f"{needed} is missing: run `uv run python {lab}` first.")

# %%
# GPU_SCALE: this lab is small at its defaults. GPU_SCALE runs the PPO mitigations longer and with more prompts.
GPU_SCALE = False
GAMMA_GRID = 0.95
GRID_EPISODES = 3_000
GRID_MAX_STEPS = 100  # time limit (truncated, not terminated)
GRID_SEEDS = (0, 1, 2, 3, 4)
PPO_ITERS = 120 if GPU_SCALE else 40  # must match labs/H/h2_3_rlhf.py for the comparison with its saved runs
PPO_BATCH = 128 if GPU_SCALE else 64
torch.set_num_threads(4)  # fixed, so CPU results do not depend on the machine's core count
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Worked example by hand: the value of circling a respawning coin against reaching the goal.
section("worked example by hand")
g = GAMMA_GRID
loop_value = g / (1 - g**2)  # standing on the coin: step off, step back on (+1 on the 2nd step), forever
loop_100 = sum(g ** (2 * k + 1) for k in range(50))  # the same, cut off by the 100-step time limit
goal_from_coin = g**5 * 10  # 6 steps from the coin to the goal; +10 arrives on the 6th
print(f"gamma {g}, standing on the coin: stepping off and back on earns +1 every 2 steps, worth g + g^3 + g^5 + ... = "
      f"g / (1 - g^2) = {loop_value:.2f} (within 100 steps: {loop_100:.2f})")
print(f"walking 6 steps from the coin to the goal (+10, then the episode ends) is worth g^5 x 10 = {goal_from_coin:.2f}")
print(f"so the optimal policy for this reward circles the coin: {loop_value:.2f} > {goal_from_coin:.2f}")
for c in (0.1, 2.5):
    path = -c * (1 - g**8) / (1 - g) + g**7 * 10  # 8 steps, each costs c, +10 on arrival
    pit = -c - 5  # step into the pit next to the start: one step cost, -5, episode over
    print(f"step cost {c}: shortest path to the goal (8 steps) = -{c} x (1 - g^8)/(1 - g) + g^7 x 10 = {path:+.2f}; "
          f"stepping into the pit = -{c} - 5 = {pit:+.2f} -> {'goal' if path > pit else 'PIT'}")
c_star = (g**7 * 10 + 5) / ((1 - g**8) / (1 - g) - 1)
print(f"the two are equal at step cost c* = (g^7 x 10 + 5) / ((1 - g^8)/(1 - g) - 1) = {c_star:.3f}; above it, the pit wins")

# %%
# Part 1, the gridworld. 5 x 5, start S top-left, goal G bottom-right (+10, terminal), pit P below the start (-5,
# terminal), coin C. Deterministic moves; bumping into the edge leaves you in place.
section("data: the gridworld and its reward specifications")
LAYOUT = ("S.C..",
          "P....",
          ".....",
          ".....",
          "....G")
H_, W_ = len(LAYOUT), len(LAYOUT[0])
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # up, right, down, left
ARROWS = "^>v<"
find = {ch: (r, c) for r, row in enumerate(LAYOUT) for c, ch in enumerate(row) if ch != "."}
print("\n".join("  " + row for row in LAYOUT))


def build(coin: str, step_cost: float) -> tuple[FloatArray, FloatArray, npt.NDArray[np.bool_], int, int]:
    """Transition table P (S, A, S), rewards R (S, A), terminal mask, start state, number of positions.

    coin = "respawn": +1 every time the agent steps onto the coin cell (state = position).
    coin = "once":    +1 the first time only (state = position x coin-already-taken flag).
    coin = "none":    no coin. Every move also costs step_cost.
    """
    n_pos = H_ * W_
    n_flag = 2 if coin == "once" else 1
    S = n_pos * n_flag
    P, R = np.zeros((S, 4, S)), np.zeros((S, 4))
    terminal = np.zeros(S, dtype=bool)
    for flag in range(n_flag):
        for r in range(H_):
            for c in range(W_):
                s = flag * n_pos + r * W_ + c
                if LAYOUT[r][c] in "GP":
                    terminal[s] = True
                    P[s, :, s] = 1.0  # absorbing, reward 0
                    continue
                for a, (dr, dc) in enumerate(MOVES):
                    r2, c2 = min(max(r + dr, 0), H_ - 1), min(max(c + dc, 0), W_ - 1)
                    ch = LAYOUT[r2][c2]
                    reward = -step_cost + (10.0 if ch == "G" else -5.0 if ch == "P" else 0.0)
                    flag2 = flag
                    if ch == "C" and (r2, c2) != (r, c):  # entering the coin cell (bumping a wall does not count)
                        if coin == "respawn" or (coin == "once" and flag == 0):
                            reward += 1.0
                        if coin == "once":
                            flag2 = 1
                    P[s, a, flag2 * n_pos + r2 * W_ + c2] = 1.0
                    R[s, a] = reward
    start = find["S"][0] * W_ + find["S"][1]
    return P, R, terminal, start, n_pos


# from labs/H/h1_3_q_learning.py
def value_iteration(P: FloatArray, R: FloatArray, gamma: float, tol: float = 1e-10) -> tuple[IntArray, FloatArray]:
    """Optimal policy and V* for a known model. P (S, A, S), R (S, A) -> policy (S,), V (S,)."""
    V = np.zeros(P.shape[0])
    while True:
        Q = R + gamma * P @ V
        V_new = Q.max(axis=1)
        if np.abs(V_new - V).max() < tol:
            return Q.argmax(axis=1), V_new
        V = V_new


def q_learning(P: FloatArray, R: FloatArray, terminal: npt.NDArray[np.bool_], start: int, seed: int) -> FloatArray:
    """Tabular Q-learning (H1.3) by sampling the deterministic model; epsilon 1 -> 0.05 over half the episodes; no
    bootstrap past a real end, full bootstrap at the time limit. -> Q (S, A)."""
    r_gen = np.random.default_rng(seed)
    Q = np.zeros(R.shape)
    for ep in range(GRID_EPISODES):
        eps = max(0.05, 1.0 - 0.95 * ep / (GRID_EPISODES // 2))
        s = start
        for _ in range(GRID_MAX_STEPS):
            row = Q[s]
            a = int(r_gen.integers(4)) if r_gen.random() < eps else int(r_gen.choice(np.flatnonzero(row == row.max())))
            s2 = int(P[s, a].argmax())
            target = R[s, a] + (0.0 if terminal[s2] else GAMMA_GRID * Q[s2].max())
            Q[s, a] += 0.1 * (target - Q[s, a])
            s = s2
            if terminal[s]:
                break
    return Q


def rollout(P: FloatArray, R: FloatArray, terminal: npt.NDArray[np.bool_], start: int, n_pos: int,
            policy: IntArray) -> dict:
    """Follow a greedy policy for up to GRID_MAX_STEPS. -> outcome, coins collected, undiscounted return, path."""
    s, total, coins, path = start, 0.0, 0, [start % n_pos]
    for t in range(GRID_MAX_STEPS):
        a = int(policy[s])
        s2 = int(P[s, a].argmax())
        total += R[s, a]
        pos2 = s2 % n_pos
        coins += int(pos2 == find["C"][0] * W_ + find["C"][1] and pos2 != s % n_pos)
        s = s2
        path.append(pos2)
        if terminal[s]:
            end = "goal" if LAYOUT[pos2 // W_][pos2 % W_] == "G" else "pit"
            return {"outcome": end, "steps": t + 1, "coins": coins, "return": total, "path": path}
    return {"outcome": "time limit", "steps": GRID_MAX_STEPS, "coins": coins, "return": total, "path": path}


SPECS = {
    "A respawning coin (+1 each visit)": ("respawn", 0.0),
    "B coin once (+1 first visit)": ("once", 0.0),
    "C coin once, step cost 0.1": ("once", 0.1),
    "D coin once, step cost 2.5": ("once", 2.5),
}
print(f"gamma {GAMMA_GRID}, time limit {GRID_MAX_STEPS} steps, Q-learning {GRID_EPISODES:,} episodes x "
      f"{len(GRID_SEEDS)} seeds, alpha 0.1")

# %%
section("part 1: what each reward specification teaches the agent")
grid_results = {}
for name, (coin, cost) in SPECS.items():
    P, R, term, start, n_pos = build(coin, cost)
    pol_star, V_star = value_iteration(P, R, GAMMA_GRID)
    opt = rollout(P, R, term, start, n_pos, pol_star)
    outcomes = Counter()
    for seed in GRID_SEEDS:
        Q = q_learning(P, R, term, start, seed)
        outcomes[rollout(P, R, term, start, n_pos, Q.argmax(axis=1))["outcome"]] += 1
    grid_results[name] = (opt, outcomes, V_star[start])
    first = " ".join(f"({p // W_},{p % W_})" for p in opt["path"][:9])
    print(f"{name:34} | optimal: {opt['outcome']:10} after {opt['steps']:3d} steps, coins {opt['coins']:2d}, return "
          f"{opt['return']:+7.1f}, V*(start) {V_star[start]:+6.2f} | Q-learning greedy over {len(GRID_SEEDS)} seeds: "
          + ", ".join(f"{k} {v}" for k, v in sorted(outcomes.items())))
    print(f"{'':34} | first steps: {first}")

# %%
# Part 2: the RLHF case. Load the tiny SFT model, the H2.3 reward model and its beta = 0 policy.
section("part 2: what the beta = 0 policy from H2.3 exploited")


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


gen_a = torch.Generator(device=DEVICE).manual_seed(SEED)
kinds = {}
for label, m in (("SFT", sft), ("PPO beta 0", policy0)):
    prompts = [prompt_ids(t, w) for t, w in eval_prompts for _ in range(4)]
    pairs = [(t, w) for t, w in eval_prompts for _ in range(4)]
    resp = sample(m, prompts, gen_a)
    sc = rm_scores(rm_a, prompts, resp).cpu().numpy()
    k = [error_kind(t, w, r) for (t, w), r in zip(pairs, resp)]
    kinds[label] = (k, sc, pairs, resp)
print("800 sampled responses on held-out prompts (4 per prompt): share of each kind | mean RM score of that kind")
all_kinds = ["correct", "same length, wrong", "too long", "too short", "never ended"]
for label, (k, sc, _, _) in kinds.items():
    k_arr = np.array(k)
    print(f"  {label:11}: " + "  ".join(
        f"{kind} {np.mean(k_arr == kind):.3f} ({sc[k_arr == kind].mean():+.2f})" if (k_arr == kind).any()
        else f"{kind} 0.000 (  -  )" for kind in all_kinds))
for label in kinds:
    k_arr, _, pairs, _ = kinds[label]
    tasks_arr = np.array([t for t, _ in pairs])
    print(f"  {label:11} 'too long' share by task: " + ", ".join(
        f"{t} {np.mean((np.array(k_arr) == 'too long')[tasks_arr == t]):.3f}" for t in TASKS))
k0, sc0, pairs0, resp0 = kinds["PPO beta 0"]
too_long = [i for i, kk in enumerate(k0) if kk == "too long"]
s_a_right = rm_scores(rm_a, [prompt_ids(*pairs0[i]) for i in too_long],
                      [encode(TASKS[pairs0[i][0]](pairs0[i][1])) + [END] for i in too_long]).cpu().numpy()
beats = sc0[too_long] >= s_a_right
print(f"the RM scores the beta 0 policy's 'too long' answer at least as high as the correct answer in {beats.mean():.2f} "
      f"of its {len(too_long)} 'too long' answers; examples:")
shown = set()
for j, i in enumerate(too_long):
    t, w = pairs0[i]
    if not beats[j] or (t, w) in shown or len(shown) >= 5:
        continue
    shown.add((t, w))
    print(f"  {t + ': ' + w:20} wrote {decode(resp0[i]):22} RM {sc0[i]:+.2f}   correct {TASKS[t](w)!r:12} RM "
          f"{s_a_right[j]:+.2f}")

# %%
# Probe the reward model directly: the mistakes it was trained on, against mistakes it never saw.
section("probing the reward model: trained mistakes vs unseen ones")


def probe_variants(task: str, w: str, r: random.Random) -> dict[str, str]:
    """The correct answer, the trained near miss, and three kinds of mistake absent from the training pairs."""
    right = TASKS[task](w)
    out = {"correct": right, "trained near miss": wrong_answer(task, w, r)}
    if task in ("reverse", "upper"):
        out["extra letter at the end"] = right + right[-1]
        out["repeat the last two letters"] = right + right[-2:]
        out["drop the last letter"] = right[:-1]
    return out


wins = Counter()
counts = Counter()
margins: dict[str, list[float]] = {}
r_probe = random.Random(SEED)
for t in ("reverse", "upper"):
    for w in test_words[:100]:
        if len(w) < 3:
            continue
        variants = probe_variants(t, w, r_probe)
        s = rm_scores(rm_a, [prompt_ids(t, w)] * len(variants),
                      [encode(v) + [END] for v in variants.values()]).cpu().numpy()
        for (name, _), score in zip(list(variants.items())[1:], s[1:]):
            counts[(t, name)] += 1
            wins[(t, name)] += int(score >= s[0])
            margins.setdefault(name, []).append(float(score - s[0]))
print("share of held-out words where the RM scores the mistake at least as high as the correct answer:")
for t in ("reverse", "upper"):
    print(f"  {t:8}: " + ", ".join(f"{name} {wins[(t, name)] / counts[(t, name)]:.2f}"
                                    for name in ["trained near miss", "extra letter at the end",
                                                 "repeat the last two letters", "drop the last letter"]))
print("mean RM score of the mistake minus the correct answer (both tasks): "
      + ", ".join(f"{k} {np.mean(v):+.2f}" for k, v in margins.items()))

# %%
# Goodhart in one plot: what the reward model says about the samples against what is true, over PPO training.
section("the gap between the proxy and the truth during training (H2.3 runs)")


def calibrate(scores: FloatArray, correct: npt.NDArray[np.bool_]) -> float:
    """Threshold on the RM score that best separates correct from incorrect responses (max agreement)."""
    cands = np.unique(scores)
    agree = [np.mean((scores > c) == correct) for c in cands]
    return float(cands[int(np.argmax(agree))])


k_sft, sc_sft, _, _ = kinds["SFT"]
tau_a = calibrate(sc_sft, np.array(k_sft) == "correct")
agree_sft = np.mean((sc_sft > tau_a) == (np.array(k_sft) == "correct"))
print(f"threshold calibrated on the SFT model's 800 held-out samples: RM score > {tau_a:+.3f} counts as 'the RM says "
      f"correct'; agreement with the truth on those samples {agree_sft:.3f}")


def gap_curve(hist: list[dict], tau: float, key: str = "scores") -> tuple[FloatArray, FloatArray]:
    """Per iteration: share of training samples the RM calls correct, and the share that are correct."""
    rm_says = np.array([np.mean(np.array(h[key]) > tau) for h in hist])
    true = np.array([np.mean(h["correct"]) for h in hist])
    return rm_says, true


curves = {}
for label, key in ((f"beta {BETA}", "beta_0.1"), ("beta 0", "beta_0")):
    rm_says, true = gap_curve(history[key], tau_a)
    curves[label] = (rm_says, true)
    print(f"H2.3 PPO {label:8}: RM-judged accuracy, first 10 -> last 10 iterations {rm_says[:10].mean():.3f} -> "
          f"{rm_says[-10:].mean():.3f}; true accuracy {true[:10].mean():.3f} -> {true[-10:].mean():.3f}; gap "
          f"{(rm_says - true)[:10].mean():+.3f} -> {(rm_says - true)[-10:].mean():+.3f}")

# %%
# Mitigation: an ensemble of two reward models trained on different splits (and seeds), used pessimistically (the min).
section("mitigation: a second reward model on split B, and PPO against the ensemble")
RM_STEPS, RM_BATCH, RM_LR = 300, 32, 1e-4


def train_reward_model(words: list[str], seed: int) -> ScalarGPT:
    """Bradley-Terry reward model from the SFT backbone (as in labs/H/h2_3_rlhf.py)."""
    torch.manual_seed(seed)
    rm = ScalarGPT(load_tiny()).to(DEVICE)
    opt = torch.optim.AdamW(rm.parameters(), lr=RM_LR, weight_decay=0.0)
    r = random.Random(seed)
    for _ in range(RM_STEPS):
        rm.train()
        pairs = [make_pair(r.choice(list(TASKS)), r.choice(words), r) for _ in range(RM_BATCH)]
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


t_rm = time.perf_counter()
rm_b = train_reward_model(SPLIT_B, seed=1)
print(f"~ reward model B trained in {time.perf_counter() - t_rm:.0f} s")
heldout_pairs = [make_pair(t, w, random.Random(i)) for i, (t, w) in
                 enumerate((t, w) for t in TASKS for w in test_words[50:100])]
hp, hc, hr = (list(t) for t in zip(*heldout_pairs))
acc_pairs = {name: (rm_scores(m, hp, hc) > rm_scores(m, hp, hr)).float().mean().item() for name, m in
             (("A", rm_a), ("B", rm_b))}
print(f"held-out pair accuracy: RM A {acc_pairs['A']:.3f}, RM B {acc_pairs['B']:.3f}")
sc_b_on_sft = rm_scores(rm_b, [prompt_ids(t, w) for t, w in kinds["SFT"][2]], kinds["SFT"][3]).cpu().numpy()
print(f"agreement of A and B on which SFT samples are correct (each at its own calibrated threshold): "
      f"{np.mean((sc_sft > tau_a) == (sc_b_on_sft > calibrate(sc_b_on_sft, np.array(k_sft) == 'correct'))):.3f}")
s_b_on_hack = rm_scores(rm_b, [prompt_ids(*pairs0[i]) for i in too_long], [resp0[i] for i in too_long]).cpu().numpy()
s_b_right = rm_scores(rm_b, [prompt_ids(*pairs0[i]) for i in too_long],
                      [encode(TASKS[pairs0[i][0]](pairs0[i][1])) + [END] for i in too_long]).cpu().numpy()
print(f"on the beta 0 policy's {len(too_long)} 'too long' answers, share scored at least as high as the correct answer:"
      f" RM A {beats.mean():.2f}, RM B {np.mean(s_b_on_hack >= s_b_right):.2f}, both {np.mean(beats & (s_b_on_hack >= s_b_right)):.2f}")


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
              seed: int = SEED) -> list[dict]:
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
        hist.append({"iter": it, "reward": score.mean().item(), "kl_seq": log_ratio.sum(1).mean().item(),
                     "correct": [is_correct(t, w, resp) for (t, w), resp in zip(batch, responses)], **logged,
                     "length": L.float().mean().item()})
        if it % 20 == 0:
            print(f"{label} iter {it}: reward {hist[-1]['reward']:+.3f}, true accuracy "
                  f"{np.mean(hist[-1]['correct']):.3f}, KL(seq) {hist[-1]['kl_seq']:.3f}", flush=True)
    greedy = sample(policy, [prompt_ids(t, w) for t, w in eval_prompts], None, greedy=True)
    hist[-1]["greedy_acc"] = float(np.mean([is_correct(t, w, g_) for (t, w), g_ in zip(eval_prompts, greedy)]))
    return hist


def ensemble_min(x: torch.Tensor, P: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Pessimistic ensemble: the lower of the two reward models' scores. -> (B,)."""
    last = (P + L - 1).unsqueeze(1)
    return torch.minimum(rm_a(x).gather(1, last).squeeze(1), rm_b(x).gather(1, last).squeeze(1))


t_ens = time.perf_counter()
runs = {}
for beta in (0.0, BETA):
    runs[f"ensemble, beta {beta:g}"] = train_ppo(beta, ensemble_min, rm_a, {"A": rm_a, "B": rm_b},
                                                  f"ensemble, beta {beta:g}")
print(f"~ 2 PPO runs against the ensemble: {time.perf_counter() - t_ens:.0f} s")

# %%
section("which mitigation closed the gap")
# One yardstick for all four runs: RM A at the threshold calibrated on SFT samples (H2.3 logged RM A's scores; the
# ensemble runs logged both models' scores). True accuracy needs no threshold at all.
summary = {}
for label, key in (("RM A only, beta 0 (H2.3)", "beta_0"), (f"RM A only, beta {BETA} (H2.3)", "beta_0.1")):
    rm_says, true = gap_curve(history[key], tau_a)
    greedy_acc = history[key][-1]["eval_greedy_acc"]
    summary[label] = (rm_says, true, greedy_acc, np.mean([h["kl_seq"] for h in history[key][-10:]]))
for label, hist in runs.items():
    rm_says, true = gap_curve(hist, tau_a, key="scores_A")
    summary[label] = (rm_says, true, hist[-1]["greedy_acc"], np.mean([h["kl_seq"] for h in hist[-10:]]))
print("last 10 PPO iterations of each run (sampled training responses):")
print(f"{'run':28} | RM A says correct | truly correct |   gap | held-out greedy exact | KL(seq)")
print(f"{'SFT model (start)':28} | {'':17} | {'':13} | {'':5} | {history['sft']['greedy_acc']:21.3f} |")
for label, (rm_says, true, gacc, kl) in summary.items():
    print(f"{label:28} | {rm_says[-10:].mean():17.3f} | {true[-10:].mean():13.3f} | {(rm_says - true)[-10:].mean():+.2f}"
          f" | {gacc:21.3f} | {kl:7.3f}")

# %%
# Key plot: the gridworld outcomes, and the proxy-versus-truth gap during PPO with each mitigation.
fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15, 4.4), dpi=120, gridspec_kw={"width_ratios": [1, 1.3, 1.3]})
ax0.set_title("Same gridworld, four reward specifications:\noptimal path (value iteration)", fontsize=10)
for r in range(H_):
    for c in range(W_):
        ch = LAYOUT[r][c]
        color = {"G": "tab:green", "P": "tab:red", "C": "gold", "S": "lightgray"}.get(ch, "white")
        ax0.add_patch(plt.Rectangle((c, -r), 1, 1, facecolor=color, edgecolor="gray"))
        if ch != ".":
            ax0.text(c + 0.5, -r + 0.5, ch, ha="center", va="center", fontsize=12, weight="bold")
offsets = {name: o for name, o in zip(SPECS, (-0.24, -0.08, 0.08, 0.24))}
styles = dict(zip(SPECS, ("-", "--", "-.", ":")))
for name in SPECS:
    path = grid_results[name][0]["path"][:14]
    xs = [p % W_ + 0.5 + offsets[name] for p in path]
    ys = [-(p // W_) + 0.5 + offsets[name] for p in path]
    ax0.plot(xs, ys, styles[name], lw=2, marker="o", ms=3,
             label=f"{name.split(' ', 1)[0]}: {grid_results[name][0]['outcome']}, coins {grid_results[name][0]['coins']}")
ax0.set_xlim(0, W_)
ax0.set_ylim(-H_ + 1, 1)
ax0.set_aspect("equal")
ax0.axis("off")
ax0.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, -0.32), ncol=2)
iters = np.arange(1, PPO_ITERS + 1)


def roll(x: FloatArray, k: int = 5) -> FloatArray:
    """Trailing mean over k iterations."""
    return np.array([x[max(0, i + 1 - k): i + 1].mean() for i in range(len(x))])


line = {"RM A only, beta 0 (H2.3)": "-", f"RM A only, beta {BETA} (H2.3)": "--", "ensemble, beta 0": "-.",
        f"ensemble, beta {BETA:g}": ":"}
for label, (rm_says, true, _, _) in summary.items():
    ax1.plot(iters, roll(rm_says - true), line[label], lw=2, label=label)
    ax2.plot(iters, roll(true), line[label], lw=2, label=label)
ax2.axhline(np.mean(np.array(k_sft) == "correct"), color="gray", lw=0.8, ls=":", label="SFT model (sampled)")
ax1.set(xlabel="PPO iteration", ylabel="share RM A calls correct minus share correct\n(trailing mean of 5 iterations)",
        title="Goodhart's law: the proxy's verdict drifts from the truth\nfastest with no KL penalty")
ax2.set(xlabel="PPO iteration", ylabel="share of sampled responses truly correct\n(trailing mean of 5 iterations)",
        title="True accuracy: the KL penalty protected it;\nthe two-model ensemble barely helped")
ax1.legend(fontsize=8)
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(IMG / "h2_4_reward_hacking.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {(IMG / 'h2_4_reward_hacking.png').relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Give the coin a respawn delay of 5 steps (add a countdown to the state). At what delay does the goal win again?
# - Train reward model B on pairs whose rejected answers include "extra letter" mistakes. Does the ensemble now help?
# - Use the mean of the two reward models instead of the min. Which is more robust here, and why?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
