# %% [markdown]
# # H2.1 exercise 2 — solution: REINFORCE with a value baseline, 4 episodes per update vs 1
# Run: uv run python answers/lessons/H/h2_1_policy_gradients_ex2.py   (CPU, ~2 min)

# %%
from __future__ import annotations

import time

import gymnasium as gym
import numpy as np
import numpy.typing as npt
import torch
from torch import nn

FloatArray = npt.NDArray[np.float64]
SEEDS = (0, 1, 2)
EPISODES = 500
GAMMA = 0.99
LR, LR_VALUE, HIDDEN = 5e-3, 1e-2, 64
torch.set_num_threads(1)
T0 = time.perf_counter()


def reward_to_go(r: FloatArray, gamma: float) -> FloatArray:
    """G_t computed backwards. r (T,) -> (T,)."""
    G, running = np.zeros_like(r), 0.0
    for t in range(len(r) - 1, -1, -1):
        running = r[t] + gamma * running
        G[t] = running
    return G


def run(seed: int, per_update: int, normalize: bool) -> dict[str, FloatArray]:
    """One agent; `per_update` episodes per gradient step. Returns per-episode returns and per-update entropy."""
    torch.manual_seed(seed)
    policy = nn.Sequential(nn.Linear(4, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 2))
    value = nn.Sequential(nn.Linear(4, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
    opt, opt_v = torch.optim.Adam(policy.parameters(), lr=LR), torch.optim.Adam(value.parameters(), lr=LR_VALUE)
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    returns, entropies = [], []
    for _ in range(EPISODES // per_update):
        S, A, G = [], [], []
        for _ in range(per_update):
            o, _ = env.reset()
            s_ep, a_ep, r_ep, done = [], [], [], False
            while not done:
                with torch.no_grad():
                    p1 = torch.softmax(policy(torch.as_tensor(o, dtype=torch.float32)), -1)[1].item()
                a = int(rng.random() < p1)
                s_ep.append(o)
                a_ep.append(a)
                o, r, te, tr, _ = env.step(a)
                r_ep.append(r)
                done = te or tr
            returns.append(sum(r_ep))
            S.append(np.array(s_ep, dtype=np.float32))
            A.append(np.array(a_ep))
            G.append(reward_to_go(np.array(r_ep), GAMMA))
        s_t = torch.as_tensor(np.concatenate(S))  # (sum of T, 4): all steps of the batch
        a_t = torch.as_tensor(np.concatenate(A))
        g_t = torch.as_tensor(np.concatenate(G), dtype=torch.float32)
        with torch.no_grad():
            w = g_t - value(s_t).squeeze(-1)  # the advantage estimate, a constant for the policy loss
            if normalize:
                w = (w - w.mean()) / (w.std() + 1e-8)
        logp_all = torch.log_softmax(policy(s_t), -1)
        logp = logp_all.gather(1, a_t.unsqueeze(1)).squeeze(1)
        loss = -(w * logp).mean() if per_update > 1 else -(w * logp).sum()  # batch: mean over steps; lab: sum
        opt.zero_grad()
        loss.backward()
        opt.step()
        entropies.append(-(logp_all.exp() * logp_all).sum(-1).mean().item())
        loss_v = ((value(s_t).squeeze(-1) - g_t) ** 2).mean()
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
    return {"returns": np.array(returns), "entropy": np.array(entropies)}


def smooth(x: FloatArray, window: int = 20) -> FloatArray:
    """Trailing moving average."""
    return np.array([x[max(0, i + 1 - window): i + 1].mean() for i in range(len(x))])


results = {}
for label, per_update, normalize in (("1 episode / update (lab)", 1, False), ("4 episodes / update, normalized", 4, True)):
    results[label] = [run(s, per_update, normalize) for s in SEEDS]
print(f"{'setting':32} | return (mean of 3 seeds, last 20 episodes) at episodes 100..500 | updates | entropy at "
      f"updates 25%, 50%, 100% | env steps used")
for label, runs in results.items():
    curves = np.array([smooth(r["returns"]) for r in runs])
    ent = np.array([r["entropy"] for r in runs]).mean(axis=0)
    n_up = len(ent)
    steps = int(np.mean([r["returns"].sum() for r in runs]))
    print(f"{label:32} | {' '.join(f'{curves.mean(axis=0)[k]:6.1f}' for k in (99, 199, 299, 399, 499)):38} | "
          f"{n_up:7d} | {ent[n_up // 4 - 1]:.3f} {ent[n_up // 2 - 1]:.3f} {ent[-1]:.3f}            | {steps:,}")
for label, runs in results.items():
    by_update = np.array([smooth(r["returns"]) for r in runs]).mean(axis=0)
    per = 1 if label.startswith("1") else 4
    first_400 = next((i // per + 1 for i, v in enumerate(by_update) if v >= 400), None)
    print(f"{label}: first update at which the mean smoothed return reaches 400: {first_400}")
print(f"~ elapsed {time.perf_counter() - T0:.0f} s")
