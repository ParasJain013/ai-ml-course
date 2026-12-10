# H1.3 Exercise 2 (answer key): the P11 M1 evaluation harness, and optimistic initialization.
# Run: uv run python answers/lessons/H/h1_3_q_learning_ex2.py   (CPU, about 1.5 min)
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "h1_3_ex2"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (0, 1, 2, 3, 4)
EPISODES = 5_000
EVAL_EVERY = 250
EVAL_EPISODES = 100
GAMMA = 0.99
ALPHA = 0.1


def model_from_gym(env: gym.Env) -> tuple[FloatArray, FloatArray]:
    """env.unwrapped.P -> P (S, A, S), R (S, A). (from labs/H/h1_2_dynamic_programming.py)"""
    n_s, n_a = env.observation_space.n, env.action_space.n
    P, R = np.zeros((n_s, n_a, n_s)), np.zeros((n_s, n_a))
    terminal = np.zeros(n_s, dtype=bool)
    for s in range(n_s):
        for a in range(n_a):
            for prob, s2, reward, term in env.unwrapped.P[s][a]:
                P[s, a, s2] += prob
                R[s, a] += prob * reward
                terminal[s2] |= term
    P[terminal], R[terminal] = 0.0, 0.0
    return P, R


def ceiling(P: FloatArray, R: FloatArray, horizon: int = 100) -> float:
    """Value iteration, then the exact success probability of its policy within `horizon` steps."""
    V = np.zeros(R.shape[0])
    for _ in range(10_000):
        V = (R + GAMMA * P @ V).max(axis=1)
    pol = (R + GAMMA * P @ V).argmax(axis=1)
    P_pi, R_pi = P[np.arange(len(pol)), pol], R[np.arange(len(pol)), pol]
    W = np.zeros(len(pol))
    for _ in range(horizon):
        W = R_pi + P_pi @ W
    return float(W[0])


def greedy(q_row: FloatArray, rng: np.random.Generator) -> int:
    """argmax with random tie-breaking."""
    best = np.flatnonzero(q_row == q_row.max())
    return int(best[rng.integers(len(best))])


def evaluate(env: gym.Env, Q: FloatArray, n_episodes: int, seed: int) -> float:
    """Greedy success rate over n episodes, exploration off, env seeds disjoint from training."""
    wins = 0.0
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            obs, r, terminated, truncated, _ = env.step(int(Q[obs].argmax()))
            done = terminated or truncated
        wins += r
    return wins / n_episodes


def train(env: gym.Env, seed: int, eps_fn: Callable[[int], float], q_init: float
          ) -> tuple[FloatArray, list[float]]:
    """Q-learning for EPISODES episodes; every EVAL_EVERY episodes a 100-episode greedy evaluation. Returns Q, curve."""
    rng = np.random.default_rng(seed)
    Q = np.full((env.observation_space.n, env.action_space.n), q_init)
    curve = []
    env.reset(seed=seed)  # training stream: seeds 0..4
    eval_env = gym.make("FrozenLake-v1", is_slippery=True)
    for ep in range(EPISODES):
        obs, _ = env.reset()
        eps, done = eps_fn(ep), False
        while not done:
            a = int(rng.integers(4)) if rng.random() < eps else greedy(Q[obs], rng)
            obs2, r, terminated, truncated, _ = env.step(a)
            target = r + (0.0 if terminated else GAMMA * Q[obs2].max())
            Q[obs, a] += ALPHA * (target - Q[obs, a])
            obs, done = obs2, terminated or truncated
        if (ep + 1) % EVAL_EVERY == 0:
            curve.append(evaluate(eval_env, Q, EVAL_EPISODES, seed=1_000_000 + 10_000 * seed + ep))
    return Q, curve


env = gym.make("FrozenLake-v1", is_slippery=True)
P, R = model_from_gym(env)
CEIL = ceiling(P, R)
configs = {
    "zero init, eps 0": (lambda ep: 0.0, 0.0),
    "optimistic init 1.0, eps 0": (lambda ep: 0.0, 1.0),
    "zero init, eps 1 -> 0.05": (lambda ep: max(0.05, 1.0 - 0.95 * ep / (EPISODES // 2)), 0.0),
}
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
x = EVAL_EVERY * np.arange(1, EPISODES // EVAL_EVERY + 1)
for (label, (eps_fn, q_init)), style in zip(configs.items(), (":", "-", "--")):
    curves, finals = [], []
    for seed in SEEDS:
        Q, curve = train(env, seed, eps_fn, q_init)
        curves.append(curve)
        finals.append(evaluate(gym.make("FrozenLake-v1", is_slippery=True), Q, 1_000, seed=2_000_000 + 10_000 * seed))
    c = np.array(curves)
    m, sd = c.mean(axis=0), c.std(axis=0)
    ax.plot(x, m, style, label=label)
    ax.fill_between(x, m - sd, m + sd, alpha=0.2)
    print(f"{label:28}: final greedy success over 1,000 held-out episodes per seed "
          f"{' '.join(f'{f:.3f}' for f in finals)} (mean {np.mean(finals):.3f} +/- {np.std(finals):.3f})")
ax.axhline(CEIL, color="black", lw=1, label=f"value-iteration ceiling {CEIL:.3f}")
ax.set(xlabel="training episodes", ylabel="greedy success (100 eval episodes)", ylim=(0, 0.9),
       title="Optimism explores even with epsilon = 0")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "harness_curves.png", dpi=120)
print(f"ceiling {CEIL:.3f}; plot saved to {(OUT / 'harness_curves.png').relative_to(ROOT).as_posix()}")
