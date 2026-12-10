# H1.2 Exercise 2 (answer key): in-place value iteration, and FrozenLake8x8 for three discount factors.
# Run: uv run python answers/lessons/H/h1_2_dynamic_programming_ex2.py   (CPU, about 10 s)
from __future__ import annotations

import gymnasium as gym
import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
LAYOUT = ("S...", ".#..", ".#P.", "...G")
MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0))
TOL = 1e-8


# from labs/H/h1_1_mdps.py
def build_gridworld(layout: tuple[str, ...], slip: float) -> tuple[FloatArray, FloatArray]:
    """Return P (S, A, S) and R (S, A) for the H1.1 gridworld."""
    n_rows, n_cols = len(layout), len(layout[0])
    n_s = n_rows * n_cols
    P, R = np.zeros((n_s, 4, n_s)), np.zeros((n_s, 4))
    for s in range(n_s):
        r, c = divmod(s, n_cols)
        if layout[r][c] in "GP#":
            continue
        for a in range(4):
            for direction, prob in ((a, 1 - slip), ((a - 1) % 4, slip / 2), ((a + 1) % 4, slip / 2)):
                if prob == 0:
                    continue
                nr, nc = r + MOVES[direction][0], c + MOVES[direction][1]
                if not (0 <= nr < n_rows and 0 <= nc < n_cols) or layout[nr][nc] == "#":
                    nr, nc = r, c
                cell = layout[nr][nc]
                P[s, a, nr * n_cols + nc] += prob
                R[s, a] += prob * (1.0 if cell == "G" else -1.0 if cell == "P" else 0.0)
    return P, R


# from labs/H/h1_2_dynamic_programming.py
def model_from_gym(env: gym.Env) -> tuple[FloatArray, FloatArray]:
    """env.unwrapped.P -> P (S, A, S), R (S, A), with terminal states absorbing at value 0."""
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


def value_iteration_sync(P: FloatArray, R: FloatArray, gamma: float) -> tuple[IntArray, FloatArray, int]:
    """Synchronous sweeps: every state uses the previous sweep's V. Returns policy, V, sweeps."""
    V = np.zeros(R.shape[0])
    for sweep in range(1, 1_000_000):
        V_new = (R + gamma * P @ V).max(axis=1)
        if np.abs(V_new - V).max() < TOL:
            return (R + gamma * P @ V_new).argmax(axis=1), V_new, sweep
        V = V_new
    raise RuntimeError("no convergence")


def value_iteration_in_place(P: FloatArray, R: FloatArray, gamma: float) -> tuple[IntArray, FloatArray, int]:
    """In-place (Gauss-Seidel) sweeps: V[s] is overwritten at once, so later states in the sweep see the new value."""
    V = np.zeros(R.shape[0])
    for sweep in range(1, 1_000_000):
        biggest = 0.0
        for s in range(len(V)):
            v_new = (R[s] + gamma * P[s] @ V).max()  # P[s] (A, S) @ V (S,) -> (A,)
            biggest = max(biggest, abs(v_new - V[s]))
            V[s] = v_new
        if biggest < TOL:
            return (R + gamma * P @ V).argmax(axis=1), V, sweep
    raise RuntimeError("no convergence")


def success_probability(P: FloatArray, R: FloatArray, policy: IntArray, horizon: int) -> float:
    """P(goal within `horizon` steps from state 0): backward induction with gamma 1, reward 1 at the goal."""
    P_pi, R_pi = P[np.arange(len(policy)), policy], R[np.arange(len(policy)), policy]
    V = np.zeros(len(policy))
    for _ in range(horizon):
        V = R_pi + P_pi @ V
    return float(V[0])


print("(a) synchronous versus in-place value iteration (tolerance 1e-8)")
problems = {"gridworld, slip 0.2, gamma 0.99": (*build_gridworld(LAYOUT, 0.2), 0.99),
            "FrozenLake-v1 slippery, gamma 0.99": (*model_from_gym(gym.make("FrozenLake-v1", is_slippery=True)), 0.99)}
for name, (P, R, gamma) in problems.items():
    pol_s, V_s, n_s = value_iteration_sync(P, R, gamma)
    pol_i, V_i, n_i = value_iteration_in_place(P, R, gamma)
    acting = P.sum(axis=(1, 2)) > 0
    same = bool(np.all(pol_s[acting] == pol_i[acting]))
    print(f"    {name}: synchronous {n_s} sweeps, in-place {n_i} sweeps; same policy {same}; "
          f"max |V_sync - V_inplace| {np.abs(V_s - V_i).max():.1e}")

print("(b) FrozenLake8x8-v1, slippery")
env = gym.make("FrozenLake8x8-v1", is_slippery=True)
limit = env.spec.max_episode_steps
P8, R8 = model_from_gym(env)
print(f"    time limit from env.spec: {limit} steps")
for gamma in (0.9, 0.99, 0.999):
    pol, V, sweeps = value_iteration_sync(P8, R8, gamma)
    print(f"    gamma {gamma:5}: {sweeps:5d} sweeps; success within {limit} steps "
          f"{success_probability(P8, R8, pol, limit):.4f}, with no limit {success_probability(P8, R8, pol, 100_000):.4f}")
