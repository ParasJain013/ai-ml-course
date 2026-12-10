# %% [markdown]
# # H1.4 exercise 2 (answer key): soft (Polyak) target updates versus hard copies
# Run: uv run python answers/lessons/H/h1_4_dqn_ex2.py   (CPU, ~2-3 min)
# Same DQN as the lab's "+ target net (DQN)" variant; only the target update differs. 3 variants x 3 seeds = 9 members
# trained together with the lab's batched-ensemble trick.

# %%
from __future__ import annotations

import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

T0 = time.perf_counter()
torch.set_num_threads(1)
SEEDS = (0, 1, 2)
TOTAL_STEPS = 25_000
EPS_DECAY_STEPS, EPS_END = 10_000, 0.05
LR, BATCH, BUFFER, LEARNING_STARTS, GAMMA, MAX_GRAD_NORM, HIDDEN = 5e-4, 32, 10_000, 1_000, 0.99, 10.0, 64
HARD_EVERY = 500
VARIANTS = {"hard copy every 500": 0.0, "soft tau 0.001": 0.001, "soft tau 0.01": 0.01}  # 0.0 = hard copies
members = [(name, seed) for name in VARIANTS for seed in SEEDS]
M = len(members)
tau = torch.tensor([VARIANTS[n] for n, _ in members])  # (M,)
hard = tau == 0


class EnsembleMLP(nn.Module):
    """M independent MLPs evaluated with one batched matmul. x (M, B, 4) -> (M, B, 2). Same init as the lab."""

    def __init__(self, sizes: tuple[int, ...], seeds: list[int]) -> None:
        super().__init__()
        self.Ws, self.bs = nn.ParameterList(), nn.ParameterList()
        for d_in, d_out in zip(sizes[:-1], sizes[1:]):
            bound = 1 / np.sqrt(d_in)
            W, b = torch.empty(len(seeds), d_in, d_out), torch.empty(len(seeds), 1, d_out)
            for m, seed in enumerate(seeds):
                g = torch.Generator().manual_seed(1_000 * seed + d_in * 7 + d_out)
                W[m].uniform_(-bound, bound, generator=g)
                b[m].uniform_(-bound, bound, generator=g)
            self.Ws.append(nn.Parameter(W))
            self.bs.append(nn.Parameter(b))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, (W, b) in enumerate(zip(self.Ws, self.bs)):
            x = torch.baddbmm(b, x, W)
            if i < len(self.Ws) - 1:
                x = torch.relu(x)
        return x


def greedy_eval(q_net: EnsembleMLP, n_episodes: int, seed_offset: int) -> np.ndarray:
    envs = [gym.make("CartPole-v1") for _ in range(M)]
    rets = np.zeros((M, n_episodes))
    for ep in range(n_episodes):
        obs = np.stack([e.reset(seed=seed_offset + ep)[0] for e in envs])
        alive = np.ones(M, dtype=bool)
        while alive.any():
            with torch.no_grad():
                acts = q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(1)).squeeze(1).argmax(1).numpy()
            for m in np.flatnonzero(alive):
                obs[m], r, te, tr, _ = envs[m].step(int(acts[m]))
                rets[m, ep] += r
                alive[m] = not (te or tr)
    return rets


seeds_m = [s for _, s in members]
q_net, target_net = EnsembleMLP((4, HIDDEN, HIDDEN, 2), seeds_m), EnsembleMLP((4, HIDDEN, HIDDEN, 2), seeds_m)
target_net.load_state_dict(q_net.state_dict())
opt = torch.optim.Adam(q_net.parameters(), lr=LR)
envs = [gym.make("CartPole-v1") for _ in range(M)]
rngs = [np.random.default_rng(s) for s in seeds_m]
obs = np.stack([e.reset(seed=s)[0] for e, s in zip(envs, seeds_m)]).astype(np.float32)
buf = {"s": np.zeros((M, BUFFER, 4), np.float32), "a": np.zeros((M, BUFFER), np.int64),
       "r": np.zeros((M, BUFFER), np.float32), "s2": np.zeros((M, BUFFER, 4), np.float32),
       "term": np.zeros((M, BUFFER), np.float32)}
ptr, size, ar = 0, 0, np.arange(M)[:, None]
probe_env, probe = gym.make("CartPole-v1"), []
o, _ = probe_env.reset(seed=12_345)
while len(probe) < 500:
    probe.append(o)
    o, _, te, tr, _ = probe_env.step(int(rngs[0].integers(2)))
    if te or tr:
        o, _ = probe_env.reset()
probe_t = torch.as_tensor(np.stack(probe), dtype=torch.float32).expand(M, -1, -1)
ep_ret, episodes, q_log = np.zeros(M), [[] for _ in range(M)], []
for t in range(1, TOTAL_STEPS + 1):
    eps = max(EPS_END, 1.0 - (1.0 - EPS_END) * t / EPS_DECAY_STEPS)
    with torch.no_grad():
        greedy = q_net(torch.as_tensor(obs).unsqueeze(1)).squeeze(1).argmax(1).numpy()
    for m in range(M):
        a = int(rngs[m].integers(2)) if rngs[m].random() < eps else int(greedy[m])
        o2, r, te, tr, _ = envs[m].step(a)
        buf["s"][m, ptr], buf["a"][m, ptr], buf["r"][m, ptr], buf["s2"][m, ptr], buf["term"][m, ptr] = obs[m], a, r, o2, te
        ep_ret[m] += r
        if te or tr:
            episodes[m].append((t, ep_ret[m]))
            ep_ret[m] = 0.0
            o2, _ = envs[m].reset()
        obs[m] = o2
    ptr, size = (ptr + 1) % BUFFER, min(size + 1, BUFFER)
    if t >= LEARNING_STARTS:
        idx = rngs[0].integers(size, size=(M, BATCH))
        s, a_b, r_b = (torch.as_tensor(buf[k][ar, idx]) for k in ("s", "a", "r"))
        s2, term = torch.as_tensor(buf["s2"][ar, idx]), torch.as_tensor(buf["term"][ar, idx])
        with torch.no_grad():
            y = r_b + GAMMA * (1.0 - term) * target_net(s2).max(-1).values
        pred = q_net(s).gather(-1, a_b.unsqueeze(-1)).squeeze(-1)
        loss = F.smooth_l1_loss(pred, y, reduction="none").mean(1).sum()
        opt.zero_grad()
        loss.backward()
        norms = torch.sqrt(sum((p.grad.flatten(1) ** 2).sum(1) for p in q_net.parameters()))
        scale = torch.clamp(MAX_GRAD_NORM / (norms + 1e-6), max=1.0)
        for p in q_net.parameters():
            p.grad.mul_(scale.view(-1, *([1] * (p.grad.dim() - 1))))
        opt.step()
        with torch.no_grad():  # soft update for soft members (tau 0 leaves hard members untouched)
            for p_t, p in zip(target_net.parameters(), q_net.parameters()):
                p_t.add_(tau.view(-1, *([1] * (p.dim() - 1))) * (p - p_t))
    if t % HARD_EVERY == 0:  # hard copy, for hard members only
        with torch.no_grad():
            for p_t, p in zip(target_net.parameters(), q_net.parameters()):
                p_t.copy_(torch.where(hard.view(-1, *([1] * (p.dim() - 1))), p, p_t))
    if t % 1_000 == 0:
        with torch.no_grad():
            q_log.append(q_net(probe_t).max(-1).values.mean(1).numpy())
q_log = np.array(q_log).T  # (M, 25)
final = greedy_eval(q_net, 20, seed_offset=90_000).mean(1)


def curve(eps_list: list[tuple[int, float]], grid: np.ndarray) -> np.ndarray:
    ends, rets = np.array([e for e, _ in eps_list]), np.array([r for _, r in eps_list])
    return np.array([rets[max(0, k - 10):k].mean() if (k := np.searchsorted(ends, g, side="right")) else np.nan
                     for g in grid])


GRID = np.arange(5_000, TOTAL_STEPS + 1, 5_000)
print("variant              | training return (mean of 3 seeds) at 5k..25k | greedy eval at end, per seed | "
      "probe Q at 5k, 10k, 25k (mean of seeds) | peak probe Q")
for name in VARIANTS:
    ix = [i for i, (n, _) in enumerate(members) if n == name]
    c = np.array([curve(episodes[i], GRID) for i in ix]).mean(0)
    q = q_log[ix].mean(0)
    print(f"{name:20} | {' '.join(f'{x:6.1f}' for x in c):44} | {' '.join(f'{x:6.1f}' for x in final[ix]):28} | "
          f"{q[4]:6.1f} {q[9]:6.1f} {q[24]:6.1f}{'':18} | {q_log[ix].max():6.1f}")
print(f"~ elapsed {time.perf_counter() - T0:.0f} s")
