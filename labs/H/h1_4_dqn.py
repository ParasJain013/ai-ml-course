# %% [markdown]
# # H1.4 DQN: function approximation, replay buffer, target network — lab
# Lesson: lessons/H/h1_4_dqn.md
# Run: uv run python labs/H/h1_4_dqn.py   (CPU, defaults: ~4 min)
# GPU: no (the bottleneck is stepping CartPole in Python; GPU_SCALE is meant for a free Colab/Kaggle CPU session)

# %%
from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

# OpenBLAS's default thread count oversubscribes this hybrid laptop CPU (measured 2026-12); four threads avoid it.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import stable_baselines3
import torch
import torch.nn.functional as F
from stable_baselines3 import DQN
from torch import nn

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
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
OUT = ROOT / "outputs" / "h1_4"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "H" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings. CartPole with a small MLP is limited by Python stepping the environment, so run
# GPU_SCALE in a free Colab/Kaggle *CPU* session: on this laptop it took about 2 h for the first 30,000 of 100,000 steps
# (measured 2026-12, with another job running), so plan for several hours; a GPU gives no speedup here.
GPU_SCALE = False
SEEDS = (0, 1, 2, 3, 4) if GPU_SCALE else (0, 1, 2)
TOTAL_STEPS = 100_000 if GPU_SCALE else 25_000  # environment steps per agent
SB3_STEPS = 100_000 if GPU_SCALE else 15_000  # stable-baselines3 takes a few ms per step on this laptop
EPS_DECAY_STEPS = 10_000  # epsilon goes linearly from 1.0 to EPS_END over this many steps, then stays
EPS_END = 0.05
LR = 5e-4
BATCH = 64 if GPU_SCALE else 32
BUFFER = 10_000
LEARNING_STARTS = 1_000
TARGET_EVERY = 500  # steps between copies of the online network into the target network
GAMMA = 0.99
MAX_GRAD_NORM = 10.0
HIDDEN = 128 if GPU_SCALE else 64  # 12 networks are trained at once; width 64 keeps the CPU run in budget
EVAL_EVERY = 5_000  # steps between greedy evaluations
EVAL_EPISODES = 10
FINAL_EVAL_EPISODES = 20
torch.set_num_threads(1)  # tiny networks: one thread avoids threading overhead (measured faster on this laptop)
print(f"~ torch {torch.__version__}, gymnasium {gym.__version__}, stable-baselines3 {stable_baselines3.__version__}, "
      f"device {DEVICE} (CPU is used: the environment, not the network, is the bottleneck)")

# %%
# Worked example by hand: a DQN target, the Huber loss, overestimation from a max over noise, and Double DQN.
section("worked example by hand")
r_h, gamma_h = 1.0, 0.99
q_next_online = np.array([10.0, 12.0])  # online network's Q(s', .)
q_next_target = np.array([11.0, 9.0])  # target network's Q(s', .)
q_pred = 14.0  # online network's Q(s, a) for the action taken
y_dqn = r_h + gamma_h * q_next_target.max()
a_star = int(q_next_online.argmax())
y_double = r_h + gamma_h * q_next_target[a_star]
print(f"r = {r_h}, gamma = {gamma_h}, online Q(s',.) = {q_next_online.tolist()}, target Q(s',.) = "
      f"{q_next_target.tolist()}")
print(f"DQN target:        r + gamma max_a' Q_target(s', a') = {r_h} + {gamma_h} x {q_next_target.max():.0f} = {y_dqn:.2f}")
print(f"Double DQN target: a* = argmax online = {a_star}; r + gamma Q_target(s', a*) = {r_h} + {gamma_h} x "
      f"{q_next_target[a_star]:.0f} = {y_double:.2f}")
print(f"terminated transition: target = r = {r_h} (no bootstrap)")
for err in (0.5, 4.0):
    huber = 0.5 * err**2 if abs(err) <= 1 else abs(err) - 0.5
    print(f"TD error {err}: MSE/2 = {0.5 * err**2:.3f} (gradient {err:.1f}); Huber = {huber:.3f} "
          f"(gradient {np.clip(err, -1, 1):.1f})")
print(f"prediction {q_pred} vs DQN target {y_dqn:.2f}: TD error y - Q = {y_dqn - q_pred:+.2f}; "
      f"Huber gradient with respect to the prediction {np.clip(q_pred - y_dqn, -1, 1):+.1f}")
outcomes = [max(a, b) for a in (-1, 1) for b in (-1, 1)]  # two actions, true value 0, estimate noise +/-1 each
print(f"two actions with true value 0 and independent noise +/-1: E[max of estimates] = mean{outcomes} = "
      f"{np.mean(outcomes):.2f} > max of true values = 0")
noise_rng = np.random.default_rng(SEED)
for n_actions in (2, 4, 10):
    est = noise_rng.normal(0.0, 1.0, size=(100_000, n_actions))
    print(f"  {n_actions:2d} actions, true values 0, noise N(0, 1): E[max] = {est.max(axis=1).mean():.3f}; "
          f"double estimate (choose with one copy, score with another) = "
          f"{noise_rng.normal(0.0, 1.0, size=100_000).mean():+.3f}")

# %%
# The environment: CartPole-v1.
section("data: CartPole-v1")
probe = gym.make("CartPole-v1")
obs, _ = probe.reset(seed=SEED)
print(f"observation {probe.observation_space.shape} (cart position, cart velocity, pole angle, pole angular velocity), "
      f"actions {probe.action_space.n} (push left, push right)")
print(f"reward +1 per step; terminated when |angle| > 12 degrees or |position| > 2.4; truncated at "
      f"{probe.spec.max_episode_steps} steps; reward_threshold {probe.spec.reward_threshold}")
print(f"first observation: {[round(float(x), 4) for x in obs]}")
returns_random = []
for ep in range(100):
    obs, _ = probe.reset(seed=1_000 + ep)
    done, total = False, 0.0
    while not done:
        obs, r, terminated, truncated, _ = probe.step(int(rng.integers(2)))
        total += r
        done = terminated or truncated
    returns_random.append(total)
print(f"random policy over 100 episodes: mean return {np.mean(returns_random):.1f}, max {np.max(returns_random):.0f}")
print(f"largest possible discounted return with gamma {GAMMA}: sum of {GAMMA}^k for k < 500 = "
      f"{(1 - GAMMA**500) / (1 - GAMMA):.2f}")

# %%
# From scratch in NumPy: the replay buffer, and the target computation, checked against the PyTorch version.
section("from scratch: replay buffer and targets")


def buffer_add(buf: dict[str, np.ndarray], ptr: int, size: int, s: FloatArray, a: int, r: float, s2: FloatArray,
               terminated: bool) -> tuple[int, int]:
    """Write one transition at ptr into the ring buffer; returns (new ptr, new size). Oldest entries are overwritten."""
    capacity = len(buf["a"])
    buf["s"][ptr], buf["a"][ptr], buf["r"][ptr], buf["s2"][ptr], buf["term"][ptr] = s, a, r, s2, terminated
    return (ptr + 1) % capacity, min(size + 1, capacity)


demo = {"s": np.zeros((3, 1)), "a": np.zeros(3, dtype=np.int64), "r": np.zeros(3), "s2": np.zeros((3, 1)),
        "term": np.zeros(3, dtype=bool)}
ptr, size = 0, 0
for t in range(5):  # capacity 3, five writes: transitions 3 and 4 overwrite 0 and 1
    ptr, size = buffer_add(demo, ptr, size, np.array([t]), t % 2, float(t), np.array([t + 1]), t == 4)
print(f"ring buffer of capacity 3 after 5 writes: stored s = {demo['s'][:, 0].tolist()}, next write at {ptr}, "
      f"size {size}")


def dqn_targets(r: FloatArray, term: FloatArray, q2_online: FloatArray, q2_target: FloatArray, gamma: float,
                double: bool) -> FloatArray:
    """Bootstrapped targets. r, term (B,); q2_online, q2_target (B, |A|) -> (B,)."""
    a_star = q2_online.argmax(axis=1) if double else q2_target.argmax(axis=1)
    return r + gamma * (1.0 - term) * q2_target[np.arange(len(r)), a_star]


check_rng = np.random.default_rng(SEED)
r_c, term_c = check_rng.normal(size=8), (check_rng.random(8) < 0.25).astype(float)
q2o, q2t = check_rng.normal(size=(8, 2)), check_rng.normal(size=(8, 2))
for double in (False, True):
    mine = dqn_targets(r_c, term_c, q2o, q2t, GAMMA, double)
    t_q2o, t_q2t = torch.tensor(q2o), torch.tensor(q2t)
    a_t = (t_q2o if double else t_q2t).argmax(dim=1, keepdim=True)
    theirs = (torch.tensor(r_c) + GAMMA * (1 - torch.tensor(term_c)) * t_q2t.gather(1, a_t).squeeze(1)).numpy()
    np.testing.assert_allclose(mine, theirs, rtol=1e-12)
    print(f"{'Double DQN' if double else 'DQN':10} targets, NumPy versus torch.gather: OK  "
          f"(first three {np.round(mine[:3], 4).tolist()})")
err_c = torch.linspace(-3, 3, 7, requires_grad=True)
F.smooth_l1_loss(err_c, torch.zeros(7), reduction="sum").backward()
np.testing.assert_allclose(err_c.grad.numpy(), np.clip(err_c.detach().numpy(), -1, 1))
print(f"Huber (smooth_l1, beta 1) gradient = clip(error, -1, 1): OK  {err_c.grad.tolist()}")

# %%
# With PyTorch: DQN in four variants, trained together. Each "member" is one (variant, seed) pair with its own network,
# optimizer state, replay buffer, environment and random stream; batching them makes one update cost about the same as
# one agent's, which is what fits 12 agents into the CPU budget.
section("DQN on CartPole: naive, + replay, + target network, Double DQN")
VARIANTS = {  # replay buffer, target network (+ Huber loss and gradient clipping), double
    "naive online": dict(replay=False, target=False, double=False),
    "+ replay": dict(replay=True, target=False, double=False),
    "+ target net (DQN)": dict(replay=True, target=True, double=False),
    "Double DQN": dict(replay=True, target=True, double=True),
}
members = [(name, seed) for name in VARIANTS for seed in SEEDS]
M = len(members)
flag = {k: torch.tensor([VARIANTS[name][k] for name, _ in members]) for k in ("replay", "target", "double")}


class EnsembleMLP(nn.Module):
    """M independent MLPs (4 -> HIDDEN -> HIDDEN -> 2) evaluated together. x (M, B, 4) -> Q (M, B, 2)."""

    def __init__(self, n_members: int, sizes: tuple[int, ...], seeds: list[int]) -> None:
        super().__init__()
        self.Ws, self.bs = nn.ParameterList(), nn.ParameterList()
        for d_in, d_out in zip(sizes[:-1], sizes[1:]):
            bound = 1 / np.sqrt(d_in)  # nn.Linear's default uniform initialization range
            W, b = torch.empty(n_members, d_in, d_out), torch.empty(n_members, 1, d_out)
            for m, seed in enumerate(seeds):  # same seed -> same initial weights, so variants are compared paired
                g = torch.Generator().manual_seed(1_000 * seed + d_in * 7 + d_out)
                W[m].uniform_(-bound, bound, generator=g)
                b[m].uniform_(-bound, bound, generator=g)
            self.Ws.append(nn.Parameter(W))
            self.bs.append(nn.Parameter(b))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, (W, b) in enumerate(zip(self.Ws, self.bs)):
            x = torch.baddbmm(b, x, W)  # (M, B, d_in) @ (M, d_in, d_out) + (M, 1, d_out) -> (M, B, d_out)
            if i < len(self.Ws) - 1:
                x = torch.relu(x)
        return x


def clip_grad_norm_per_member(params: list[nn.Parameter], max_norm: float, mask: torch.Tensor) -> torch.Tensor:
    """Scale each member's gradient (leading dim M) so its global norm is <= max_norm, where mask (M,) is True."""
    norms = torch.sqrt(sum((p.grad.flatten(1) ** 2).sum(dim=1) for p in params))  # (M,)
    scale = torch.where(mask, torch.clamp(max_norm / (norms + 1e-6), max=1.0), torch.ones_like(norms))
    for p in params:
        p.grad.mul_(scale.view(-1, *([1] * (p.grad.dim() - 1))))
    return norms


def evaluate_members(q_net: EnsembleMLP, n_episodes: int, seed_offset: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Greedy episodes for every member in lockstep. Returns returns (M, n), Q(s0, a0) (M, n), discounted G_0 (M, n)."""
    envs = [gym.make("CartPole-v1") for _ in range(M)]
    rets, q0, g0 = np.zeros((M, n_episodes)), np.zeros((M, n_episodes)), np.zeros((M, n_episodes))
    for ep in range(n_episodes):
        obs = np.stack([e.reset(seed=seed_offset + ep)[0] for e in envs])  # same start states for every member
        alive, disc = np.ones(M, dtype=bool), np.ones(M)
        first = True
        while alive.any():
            with torch.no_grad():
                q = q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(1)).squeeze(1)  # (M, 2)
            acts = q.argmax(dim=1).numpy()
            if first:
                q0[:, ep] = q.max(dim=1).values.numpy()
                first = False
            for m in np.flatnonzero(alive):
                o2, r, terminated, truncated, _ = envs[m].step(int(acts[m]))
                rets[m, ep] += r
                g0[m, ep] += disc[m] * r
                disc[m] *= GAMMA
                obs[m] = o2
                if terminated or truncated:
                    alive[m] = False
    return rets, q0, g0


def train_members() -> dict[str, np.ndarray | list]:
    """Train all M members for TOTAL_STEPS environment steps each. Returns logs."""
    member_seeds = [seed for _, seed in members]
    q_net = EnsembleMLP(M, (4, HIDDEN, HIDDEN, 2), member_seeds)
    target_net = EnsembleMLP(M, (4, HIDDEN, HIDDEN, 2), member_seeds)
    target_net.load_state_dict(q_net.state_dict())
    opt = torch.optim.Adam(q_net.parameters(), lr=LR)  # elementwise, so members do not interact
    envs = [gym.make("CartPole-v1") for _ in range(M)]
    rngs = [np.random.default_rng(seed) for seed in member_seeds]
    obs = np.stack([env.reset(seed=seed)[0] for env, seed in zip(envs, member_seeds)]).astype(np.float32)
    buf = {"s": np.zeros((M, BUFFER, 4), np.float32), "a": np.zeros((M, BUFFER), np.int64),
           "r": np.zeros((M, BUFFER), np.float32), "s2": np.zeros((M, BUFFER, 4), np.float32),
           "term": np.zeros((M, BUFFER), np.float32)}
    ptr, size = 0, 0  # every member writes one transition per step, so they share the pointer
    # fixed probe states (random policy) to track the mean predicted Q, as in the DQN paper
    probe_env, probe_states = gym.make("CartPole-v1"), []
    o, _ = probe_env.reset(seed=12_345)
    while len(probe_states) < 500:
        probe_states.append(o)
        o, _, te, tr, _ = probe_env.step(int(rngs[0].integers(2)))
        if te or tr:
            o, _ = probe_env.reset()
    probe_t = torch.as_tensor(np.stack(probe_states), dtype=torch.float32).expand(M, -1, -1)
    ep_return = np.zeros(M)
    episodes: list[list[tuple[int, float]]] = [[] for _ in range(M)]  # (step at which the episode ended, return)
    q_log, eval_log, grad_log = [], [], []
    arange_m = np.arange(M)
    replay_mask = flag["replay"].numpy()
    for t in range(1, TOTAL_STEPS + 1):
        eps = max(EPS_END, 1.0 - (1.0 - EPS_END) * t / EPS_DECAY_STEPS)
        with torch.no_grad():
            greedy = q_net(torch.as_tensor(obs).unsqueeze(1)).squeeze(1).argmax(dim=1).numpy()  # (M,)
        for m in range(M):
            a = int(rngs[m].integers(2)) if rngs[m].random() < eps else int(greedy[m])
            o2, r, terminated, truncated, _ = envs[m].step(a)
            buf["s"][m, ptr], buf["a"][m, ptr], buf["r"][m, ptr] = obs[m], a, r
            buf["s2"][m, ptr], buf["term"][m, ptr] = o2, float(terminated)  # truncated is NOT terminal
            ep_return[m] += r
            if terminated or truncated:
                episodes[m].append((t, ep_return[m]))
                ep_return[m] = 0.0
                o2, _ = envs[m].reset()
            obs[m] = o2
        latest = ptr
        ptr, size = (ptr + 1) % BUFFER, min(size + 1, BUFFER)
        if t >= LEARNING_STARTS:
            idx = np.where(replay_mask[:, None], rngs[0].integers(size, size=(M, BATCH)), latest)  # (M, B)
            s = torch.as_tensor(buf["s"][arange_m[:, None], idx])  # (M, B, 4)
            a_b = torch.as_tensor(buf["a"][arange_m[:, None], idx])  # (M, B)
            r_b = torch.as_tensor(buf["r"][arange_m[:, None], idx])
            s2 = torch.as_tensor(buf["s2"][arange_m[:, None], idx])
            term = torch.as_tensor(buf["term"][arange_m[:, None], idx])
            with torch.no_grad():
                q2_online = q_net(s2)  # (M, B, 2)
                q2_target = torch.where(flag["target"].view(M, 1, 1), target_net(s2), q2_online)
                a_star = torch.where(flag["double"].view(M, 1), q2_online.argmax(-1), q2_target.argmax(-1))
                y = r_b + GAMMA * (1.0 - term) * q2_target.gather(-1, a_star.unsqueeze(-1)).squeeze(-1)  # (M, B)
            pred = q_net(s).gather(-1, a_b.unsqueeze(-1)).squeeze(-1)  # (M, B)
            loss_huber = F.smooth_l1_loss(pred, y, reduction="none").mean(dim=1)  # (M,)
            loss_mse = ((pred - y) ** 2).mean(dim=1)
            loss = torch.where(flag["target"], loss_huber, loss_mse).sum()  # members' losses are independent
            opt.zero_grad()
            loss.backward()
            norms = clip_grad_norm_per_member(list(q_net.parameters()), MAX_GRAD_NORM, flag["target"])
            opt.step()
            if t % 100 == 0:
                grad_log.append(norms.numpy().copy())
        if t % TARGET_EVERY == 0:
            target_net.load_state_dict(q_net.state_dict())
        if t % 1_000 == 0:
            with torch.no_grad():
                q_log.append(q_net(probe_t).max(dim=-1).values.mean(dim=1).numpy())  # (M,)
        if t % EVAL_EVERY == 0:
            rets, _, _ = evaluate_members(q_net, EVAL_EPISODES, seed_offset=50_000 + t)
            eval_log.append(rets.mean(axis=1))
            print(f"~ step {t:6,}: greedy eval mean return per variant "
                  + ", ".join(f"{name} {rets.mean(axis=1)[[i for i, (n, _) in enumerate(members) if n == name]].mean():.0f}"
                              for name in VARIANTS), flush=True)
    final_rets, q0, g0 = evaluate_members(q_net, FINAL_EVAL_EPISODES, seed_offset=90_000)
    return {"episodes": episodes, "q_log": np.array(q_log).T, "eval_log": np.array(eval_log).T,
            "final_rets": final_rets, "q0": q0, "g0": g0, "grad_log": np.array(grad_log).T}


t_train = time.perf_counter()
logs = train_members()
print(f"~ trained {M} agents x {TOTAL_STEPS:,} steps in {time.perf_counter() - t_train:.0f} s")


def curve_on_grid(episodes: list[tuple[int, float]], grid: IntArray, window: int = 10) -> FloatArray:
    """Mean return of the last `window` episodes finished by each step of `grid` (NaN before any episode)."""
    ends = np.array([e for e, _ in episodes])
    rets = np.array([r for _, r in episodes])
    out = np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        k = np.searchsorted(ends, g, side="right")
        if k > 0:
            out[i] = rets[max(0, k - window):k].mean()
    return out


GRID = np.arange(1_000, TOTAL_STEPS + 1, 1_000)
print(f"{'variant':20} | {'training return, mean of seeds, at steps ' + ', '.join(f'{g // 1000}k' for g in GRID[4::5]):55} |"
      f" greedy eval at the end (per seed) | Q on probe states at the end")
summary = {}
for name in VARIANTS:
    idx = [i for i, (n, _) in enumerate(members) if n == name]
    curves = np.array([curve_on_grid(logs["episodes"][i], GRID) for i in idx])
    final = logs["final_rets"][idx].mean(axis=1)
    q_end = logs["q_log"][idx, -1]
    summary[name] = (curves, final)
    print(f"{name:20} | {' '.join(f'{x:6.1f}' for x in curves.mean(axis=0)[4::5]):55} | "
          f"{' '.join(f'{x:5.1f}' for x in final):33} | {' '.join(f'{x:6.1f}' for x in q_end)}")
peak_drop = []
for name in VARIANTS:
    curves = summary[name][0]
    peak = np.nanmax(curves, axis=1)
    last = curves[:, -1]
    peak_drop.append(f"{name}: peak {' '.join(f'{p:.0f}' for p in peak)} -> end {' '.join(f'{x:.0f}' for x in last)}")
print("training-return peak and end, per seed:\n  " + "\n  ".join(peak_drop))

section("predicted Q versus what is possible and what is received")
for name in VARIANTS:
    idx = [i for i, (n, _) in enumerate(members) if n == name]
    peak_q = logs["q_log"][idx].max(axis=1)
    print(f"{name:20}: peak of mean predicted Q on probe states during training, per seed "
          f"{' '.join(f'{x:6.1f}' for x in peak_q)} (largest possible discounted return {(1 - GAMMA**500) / (1 - GAMMA):.1f})")
for name in ("+ target net (DQN)", "Double DQN"):
    idx = [i for i, (n, _) in enumerate(members) if n == name]
    pred, real = logs["q0"][idx].mean(axis=1), logs["g0"][idx].mean(axis=1)
    print(f"{name:20}: predicted max_a Q(s0, a) {' '.join(f'{x:6.2f}' for x in pred)}; received discounted G_0 "
          f"{' '.join(f'{x:6.2f}' for x in real)}; gap {' '.join(f'{x:+6.2f}' for x in pred - real)}")
idx_dqn = [i for i, (n, _) in enumerate(members) if n == "+ target net (DQN)"]
idx_ddqn = [i for i, (n, _) in enumerate(members) if n == "Double DQN"]
print(f"mean predicted Q on 500 probe states, averaged over training: DQN "
      f"{logs['q_log'][idx_dqn].mean():.2f}, Double DQN {logs['q_log'][idx_ddqn].mean():.2f}")

# %%
# With stable-baselines3: the same settings, as a reference implementation.
section("check against stable-baselines3 DQN")
sb3_curves, sb3_final = [], []
SB3_GRID = GRID[GRID <= SB3_STEPS]
t_sb3 = time.perf_counter()
for seed in SEEDS:
    env = gym.make("CartPole-v1")
    model = DQN("MlpPolicy", env, learning_rate=LR, buffer_size=BUFFER, learning_starts=LEARNING_STARTS,
                batch_size=BATCH, gamma=GAMMA, train_freq=1, gradient_steps=1, target_update_interval=TARGET_EVERY,
                exploration_fraction=EPS_DECAY_STEPS / SB3_STEPS, exploration_initial_eps=1.0,
                exploration_final_eps=EPS_END, max_grad_norm=MAX_GRAD_NORM,
                policy_kwargs=dict(net_arch=[HIDDEN, HIDDEN]), seed=seed, device="cpu", verbose=0)
    model.learn(total_timesteps=SB3_STEPS)
    monitor_returns = model.get_env().get_attr("episode_returns")[0]  # SB3 wraps the env in a Monitor
    monitor_lengths = model.get_env().get_attr("episode_lengths")[0]
    ends = np.cumsum(monitor_lengths)
    sb3_curves.append(curve_on_grid(list(zip(ends.tolist(), monitor_returns)), SB3_GRID))
    eval_env = gym.make("CartPole-v1")
    finals = []
    for ep in range(EVAL_EPISODES):  # the same start states as our agents' evaluation at this step
        o, _ = eval_env.reset(seed=50_000 + SB3_STEPS + ep)
        done, total = False, 0.0
        while not done:
            act, _ = model.predict(o, deterministic=True)
            o, r, te, tr, _ = eval_env.step(int(act))
            total += r
            done = te or tr
        finals.append(total)
    sb3_final.append(np.mean(finals))
print(f"~ stable-baselines3: {len(SEEDS)} seeds x {SB3_STEPS:,} steps in {time.perf_counter() - t_sb3:.0f} s")
sb3_curves_arr = np.array(sb3_curves)
mine_idx = [i for i, (n, _) in enumerate(members) if n == "+ target net (DQN)"]
mine_curves = summary["+ target net (DQN)"][0][:, : len(SB3_GRID)]
mine_eval = logs["eval_log"][mine_idx, SB3_STEPS // EVAL_EVERY - 1]
marks = list(range(4, len(SB3_GRID), 5))
print(f"training return (mean of 3 seeds, +/- std) at steps {', '.join(f'{SB3_GRID[k] // 1000}k' for k in marks)}:")
for label, curves in (("ours (+ target net)", mine_curves), ("stable-baselines3", sb3_curves_arr)):
    print(f"  {label:20}: " + "  ".join(f"{np.nanmean(curves[:, k]):6.1f} +/- {np.nanstd(curves[:, k]):5.1f}"
                                         for k in marks))
print(f"greedy eval at {SB3_STEPS:,} steps ({EVAL_EPISODES} episodes, same start states), per seed: ours "
      f"{' '.join(f'{x:.1f}' for x in mine_eval)}; stable-baselines3 {' '.join(f'{x:.1f}' for x in sb3_final)}")
gap = np.abs(np.nanmean(mine_curves, axis=0) - np.nanmean(sb3_curves_arr, axis=0))
band = np.nanstd(mine_curves, axis=0) + np.nanstd(sb3_curves_arr, axis=0)
print(f"mean training curves within the sum of the two seed std bands at {int((gap <= band).sum())} of "
      f"{len(SB3_GRID)} checkpoints")

# %%
# Key plot: training return and mean predicted Q for the four variants.
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=120)
styles = {"naive online": ":", "+ replay": "--", "+ target net (DQN)": "-", "Double DQN": "-."}
for name in VARIANTS:
    curves = summary[name][0]
    m, sd = np.nanmean(curves, axis=0), np.nanstd(curves, axis=0)
    ax0.plot(GRID, m, styles[name], label=name)
    ax0.fill_between(GRID, m - sd, m + sd, alpha=0.15)
    idx = [i for i, (n, _) in enumerate(members) if n == name]
    q = logs["q_log"][idx]
    ax1.plot(GRID, q.mean(axis=0), styles[name], label=name)
    ax1.fill_between(GRID, q.min(axis=0), q.max(axis=0), alpha=0.15)
ax0.axhline(475, color="black", lw=1, label="reward threshold 475")
ax0.set(xlabel="environment steps", ylabel="training return (mean of last 10 episodes)",
        title=f"CartPole, {TOTAL_STEPS // 1000}k steps: replay matters most here")
ax1.axhline((1 - GAMMA**500) / (1 - GAMMA), color="black", lw=1, label="largest possible discounted return")
ax1.set(xlabel="environment steps", ylabel="mean max_a Q on 500 fixed states", yscale="log",
        title="Predicted Q (log scale): no target net overshoots,\nwith one it rises slowly")
ax1.set_ylim(1, 400)  # the first 2,000 steps (values below 1) are cut off
handles = ax0.get_legend_handles_labels()[0] + ax1.get_legend_handles_labels()[0][-1:]
fig.legend(handles, [h.get_label() for h in handles], loc="lower center", ncol=6, fontsize=8, frameon=False)
fig.suptitle(f"{len(SEEDS)} seeds per variant; band = 1 std (left), min-max (right)", fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(IMG / "h1_4_dqn_variants.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {(IMG / 'h1_4_dqn_variants.png').relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - TARGET_EVERY = 50 and 5_000. Where is the sweet spot between a stale target and a moving one?
# - BUFFER = 1_000 (only recent experience). Does the agent forget how to recover from rare states?
# - Remove the (1 - term) factor from the target. What happens to the predicted Q near the end of episodes?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
