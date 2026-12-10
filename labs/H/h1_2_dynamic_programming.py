# %% [markdown]
# # H1.2 Dynamic programming: value iteration and policy iteration on a gridworld — lab
# Lesson: lessons/H/h1_2_dynamic_programming.md
# Run: uv run python labs/H/h1_2_dynamic_programming.py   (CPU, defaults: ~10 s)
# GPU: no

# %%
from __future__ import annotations

import os
import sys
import time
import warnings
from collections import deque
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

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
SEED = 0
rng = np.random.default_rng(SEED)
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
OUT = ROOT / "outputs" / "h1_2"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "H" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: nothing here needs a GPU; GPU_SCALE only adds Monte Carlo episodes to the FrozenLake check.
GPU_SCALE = False
GAMMA = 0.99
SLIP = 0.2
TOL = 1e-8  # stop sweeping when the largest change in V is below this
FL_EPISODES = 100_000 if GPU_SCALE else 10_000  # simulated FrozenLake episodes to confirm the exact success rate
print(f"~ gymnasium {gym.__version__}, numpy {np.__version__}")

# %%
# Worked example by hand: value iteration and policy iteration on the 3-state MDP of H1.1 (gamma 0.9).
section("worked example by hand")
# States A (0) and B (1); T is terminal (value 0, left out). Action 0 = walk, action 1 = jump (only in A).
# P3[s, a, s'] over non-terminal next states; probability mass going to T is simply missing from a row.
P3 = np.zeros((2, 2, 2))
R3 = np.zeros((2, 2))
P3[0, 0] = [0.2, 0.8]  # A, walk: stay 0.2, to B 0.8, reward -1
R3[0, 0] = -1.0
R3[0, 1] = 5.0  # A, jump: to T, reward +5
P3[1, 0] = [0.1, 0.0]  # B: back to A 0.1 (reward -1), to T 0.9 (reward +10)
R3[1, 0] = 0.9 * 10 + 0.1 * -1
P3[1, 1] = P3[1, 0]  # B has one real action; give "jump" the same effect so the max is over identical copies
R3[1, 1] = R3[1, 0]
V_star3 = np.array([5.408 / 0.7552, 8.9 + 0.09 * 5.408 / 0.7552])  # from H1.1's hand solve
V3 = np.zeros(2)
for k in range(1, 6):
    Q3 = R3 + 0.9 * P3 @ V3  # (2, 2): Q(s, a) = R(s, a) + gamma sum_s' p(s'|s,a) V(s')
    V3_new = Q3.max(axis=1)
    err_old, err_new = np.abs(V3 - V_star3).max(), np.abs(V3_new - V_star3).max()
    print(f"sweep {k}: Q(A, walk) = {Q3[0, 0]:.4f}, Q(A, jump) = {Q3[0, 1]:.4f}, V = ({V3_new[0]:.4f}, "
          f"{V3_new[1]:.4f}); max error {err_new:.4f}, ratio to previous {err_new / err_old:.3f}")
    V3 = V3_new
print(f"V* = ({V_star3[0]:.4f}, {V_star3[1]:.4f}); every ratio is at most gamma = 0.9")
policy3 = np.array([1, 0])  # start policy iteration from "jump in A"
for it in range(1, 4):
    P_pi = P3[np.arange(2), policy3]  # (2, 2)
    R_pi = R3[np.arange(2), policy3]  # (2,)
    V_pi = np.linalg.solve(np.eye(2) - 0.9 * P_pi, R_pi)
    Q3 = R3 + 0.9 * P3 @ V_pi
    new_policy = Q3.argmax(axis=1)
    names = ["walk", "jump"]
    print(f"policy iteration {it}: policy in A = {names[policy3[0]]}, V = ({V_pi[0]:.4f}, {V_pi[1]:.4f}), "
          f"Q(A, walk) = {Q3[0, 0]:.4f}, Q(A, jump) = {Q3[0, 1]:.4f} -> greedy: {names[new_policy[0]]}")
    if new_policy[0] == policy3[0]:
        print("policy stable: stop")
        break
    policy3 = new_policy

# %%
# The gridworld (copied from labs/H/h1_1_mdps.py, with configurable goal and pit rewards for the shortest-path check).
section("the gridworld and policy evaluation by iteration")
LAYOUT = ("S...",
          ".#..",
          ".#P.",
          "...G")
MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0))  # 0 left, 1 down, 2 right, 3 up (FrozenLake's order)
ARROWS = "<v>^"


# from labs/H/h1_1_mdps.py (goal_reward and pit_reward added)
def build_gridworld(layout: tuple[str, ...], slip: float, step_reward: float = 0.0, goal_reward: float = 1.0,
                    pit_reward: float = -1.0) -> tuple[FloatArray, FloatArray, npt.NDArray[np.bool_]]:
    """Return P (S, A, S), R (S, A) expected reward, terminal (S,). Slip moves sideways with prob slip/2 each."""
    n_rows, n_cols = len(layout), len(layout[0])
    n_s, n_a = n_rows * n_cols, len(MOVES)
    P = np.zeros((n_s, n_a, n_s))
    R = np.zeros((n_s, n_a))
    terminal = np.array([layout[s // n_cols][s % n_cols] in "GP" for s in range(n_s)])
    for s in range(n_s):
        r, c = divmod(s, n_cols)
        if terminal[s] or layout[r][c] == "#":
            continue
        for a in range(n_a):
            for direction, prob in ((a, 1 - slip), ((a - 1) % 4, slip / 2), ((a + 1) % 4, slip / 2)):
                if prob == 0:
                    continue
                nr, nc = r + MOVES[direction][0], c + MOVES[direction][1]
                if not (0 <= nr < n_rows and 0 <= nc < n_cols) or layout[nr][nc] == "#":
                    nr, nc = r, c
                cell = layout[nr][nc]
                reward = goal_reward if cell == "G" else pit_reward if cell == "P" else step_reward
                P[s, a, nr * n_cols + nc] += prob
                R[s, a] += prob * reward
    return P, R, terminal


P, R, TERMINAL = build_gridworld(LAYOUT, SLIP)
N_S, N_A = R.shape
WALLS = np.array([LAYOUT[s // 4][s % 4] == "#" for s in range(N_S)])
LIVE = ~TERMINAL & ~WALLS


def show_policy(policy: IntArray, layout: tuple[str, ...] = LAYOUT) -> str:
    """Render a policy (S,) as rows of arrows, with walls, pit and goal shown as their letters."""
    n_cols = len(layout[0])
    rows = []
    for r, line in enumerate(layout):
        rows.append("".join(ch if ch in "#GP" else ARROWS[policy[r * n_cols + c]] for c, ch in enumerate(line)))
    return " | ".join(rows)


def evaluate_policy_exact(P: FloatArray, R: FloatArray, pi: FloatArray, gamma: float) -> FloatArray:
    """V^pi (S,) from one linear solve (H1.1). pi (S, A) holds probabilities."""
    P_pi = np.einsum("sa,sat->st", pi, P)
    R_pi = np.sum(pi * R, axis=1)
    return np.linalg.solve(np.eye(len(R_pi)) - gamma * P_pi, R_pi)


def evaluate_policy_iterative(P: FloatArray, R: FloatArray, pi: FloatArray, gamma: float, tol: float = TOL
                              ) -> tuple[FloatArray, int]:
    """Iterate V <- R^pi + gamma P^pi V until max change < tol. Returns V (S,) and the number of sweeps."""
    P_pi = np.einsum("sa,sat->st", pi, P)  # (S, S)
    R_pi = np.sum(pi * R, axis=1)  # (S,)
    V = np.zeros(len(R_pi))
    for sweep in range(1, 100_000):
        V_new = R_pi + gamma * P_pi @ V
        if np.abs(V_new - V).max() < tol:
            return V_new, sweep
        V = V_new
    raise RuntimeError("policy evaluation did not converge")


def one_hot(policy: IntArray, n_a: int = N_A) -> FloatArray:
    """Deterministic policy (S,) of action indices -> pi (S, A) of probabilities."""
    return np.eye(n_a)[policy]


pi_random = np.full((N_S, N_A), 1 / N_A)
V_iter, n_sweeps = evaluate_policy_iterative(P, R, pi_random, GAMMA)
V_solve = evaluate_policy_exact(P, R, pi_random, GAMMA)
print(f"slip {SLIP}, gamma {GAMMA}: random policy evaluated by iteration in {n_sweeps} sweeps; "
      f"max |V_iter - V_solve| = {np.abs(V_iter - V_solve).max():.1e}")
print(f"V^random(start): iterative {V_iter[0]:.6f}, linear solve {V_solve[0]:.6f}")

# %%
# Policy iteration and value iteration from scratch.
section("policy iteration")


def greedy(P: FloatArray, R: FloatArray, V: FloatArray, gamma: float) -> tuple[IntArray, FloatArray]:
    """One-step lookahead: Q (S, A) = R + gamma P V, and its argmax (S,). Ties go to the lowest action index."""
    Q = R + gamma * P @ V  # (S, A, S) @ (S,) -> (S, A)
    return Q.argmax(axis=1), Q


def policy_iteration(P: FloatArray, R: FloatArray, gamma: float, verbose: bool = False
                     ) -> tuple[IntArray, FloatArray, int]:
    """Evaluate exactly, act greedily, repeat until the policy stops changing. Returns policy (S,), V (S,), iterations."""
    policy = np.zeros(R.shape[0], dtype=np.int64)  # start: always "left"
    for it in range(1, 1_000):
        V = evaluate_policy_exact(P, R, one_hot(policy, R.shape[1]), gamma)
        new_policy, Q = greedy(P, R, V, gamma)
        # keep the old action when it is (numerically) as good as the new one, so ties cannot make PI cycle
        keep = Q[np.arange(len(policy)), policy] >= Q.max(axis=1) - 1e-12
        new_policy = np.where(keep, policy, new_policy)
        acting = P.sum(axis=(1, 2)) > 0  # states with outgoing transitions (not walls or terminal states)
        changed = int((new_policy != policy)[acting].sum())
        if verbose:
            print(f"iteration {it}: V(start) = {round(float(V[0]), 6) + 0.0:+.6f}, actions changed {changed:2d}, policy {show_policy(policy)}")
        if changed == 0:
            return policy, V, it
        policy = new_policy
    raise RuntimeError("policy iteration did not converge")


pi_policy, V_pi, n_pi = policy_iteration(P, R, GAMMA, verbose=True)

section("value iteration")


def value_iteration(P: FloatArray, R: FloatArray, gamma: float, tol: float = TOL, keep_history: bool = False
                    ) -> tuple[IntArray, FloatArray, int, list[FloatArray]]:
    """Apply V <- max_a [R + gamma P V] until max change < tol. Returns greedy policy (S,), V (S,), sweeps, history."""
    V = np.zeros(R.shape[0])
    history = [V.copy()]
    for sweep in range(1, 100_000):
        V_new = (R + gamma * P @ V).max(axis=1)  # (S,)
        if keep_history:
            history.append(V_new.copy())
        if np.abs(V_new - V).max() < tol:
            policy, _ = greedy(P, R, V_new, gamma)
            return policy, V_new, sweep, history
        V = V_new
    raise RuntimeError("value iteration did not converge")


vi_policy, V_vi, n_vi, history = value_iteration(P, R, GAMMA, keep_history=True)
print(f"value iteration converged in {n_vi} sweeps; V*(start) = {V_vi[0]:.6f}")
errs = np.array([np.abs(h - V_vi).max() for h in history])
for k in (1, 2, 5, 10, 20, 50, 100):
    print(f"  after sweep {k:3d}: max |V_k - V*| = {errs[k]:.2e}, ratio to sweep {k - 1}: {errs[k] / errs[k - 1]:.4f}")
print(f"largest ratio over all sweeps: {max(errs[k] / errs[k - 1] for k in range(1, n_vi) if errs[k - 1] > 0):.4f} "
      f"(the contraction bound is gamma = {GAMMA})")

section("three methods agree")
print(f"policy iteration ({n_pi} iterations): {show_policy(pi_policy)}")
print(f"value iteration  ({n_vi} sweeps):    {show_policy(vi_policy)}")
same = bool(np.all(pi_policy[LIVE] == vi_policy[LIVE]))
print(f"same greedy action in all {LIVE.sum()} live states: {same}")
V_check = evaluate_policy_exact(P, R, one_hot(vi_policy), GAMMA)
np.testing.assert_allclose(V_vi, V_check, atol=1e-6)  # VI stops at tol 1e-8 per sweep; 1e-6 covers the remainder
np.testing.assert_allclose(V_vi, V_pi, atol=1e-6)
print("V from value iteration = linear-solve value of its own greedy policy = policy iteration's V: OK")
print(f"V*(start) {V_vi[0]:.4f} versus random policy {V_solve[0]:.4f}")

# %%
# What the optimal policy depends on: slip and gamma. And value iteration as a shortest-path algorithm.
section("how slip and gamma change the optimal policy")
for slip in (0.0, 0.2, 0.5):
    for gamma in (0.9, 0.99):
        Pg, Rg, _ = build_gridworld(LAYOUT, slip)
        pol, V, sweeps, _ = value_iteration(Pg, Rg, gamma)
        print(f"slip {slip:.1f}, gamma {gamma:.2f}: V*(start) {V[0]:.4f}, state 11 -> {ARROWS[pol[11]]}, "
              f"state 14 -> {ARROWS[pol[14]]}, {sweeps:4d} sweeps | {show_policy(pol)}")

section("value iteration as shortest paths")
P_sp, R_sp, _ = build_gridworld(LAYOUT, slip=0.0, step_reward=-1.0, goal_reward=-1.0, pit_reward=-100.0)
pol_sp, V_sp, sweeps_sp, _ = value_iteration(P_sp, R_sp, gamma=1.0)


def bfs_distances(layout: tuple[str, ...]) -> FloatArray:
    """Steps to the goal from every cell, by breadth-first search from G, never stepping on # or P."""
    n_rows, n_cols = len(layout), len(layout[0])
    dist = np.full(n_rows * n_cols, np.inf)
    goal = next(r * n_cols + c for r in range(n_rows) for c in range(n_cols) if layout[r][c] == "G")
    dist[goal] = 0
    queue = deque([goal])
    while queue:
        s = queue.popleft()
        r, c = divmod(s, n_cols)
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n_rows and 0 <= nc < n_cols and layout[nr][nc] not in "#P" and dist[nr * n_cols + nc] == np.inf:
                dist[nr * n_cols + nc] = dist[s] + 1
                queue.append(nr * n_cols + nc)
    return dist


dist = bfs_distances(LAYOUT)
np.testing.assert_allclose(-V_sp[LIVE], dist[LIVE])
print(f"slip 0, reward -1 per step, gamma 1: value iteration converged in {sweeps_sp} sweeps")
print("-V* = steps to the goal:", " | ".join(" ".join(f"{-V_sp[r * 4 + c]:.0f}" if LIVE[r * 4 + c] else LAYOUT[r][c]
                                                       for c in range(4)) for r in range(4)))
print("matches breadth-first search distances: OK")

# %%
# With Gymnasium: FrozenLake's own transition table, the optimal success rate, and a simulation to confirm it.
section("FrozenLake: the optimum from the environment's own model")


def model_from_gym(env: gym.Env) -> tuple[FloatArray, FloatArray, npt.NDArray[np.bool_]]:
    """Turn env.unwrapped.P[s][a] = [(prob, s2, reward, terminated), ...] into P (S, A, S), R (S, A), terminal (S,)."""
    table = env.unwrapped.P
    n_s, n_a = env.observation_space.n, env.action_space.n
    P = np.zeros((n_s, n_a, n_s))
    R = np.zeros((n_s, n_a))
    terminal = np.zeros(n_s, dtype=bool)
    for s in range(n_s):
        for a in range(n_a):
            for prob, s2, reward, term in table[s][a]:
                P[s, a, s2] += prob
                R[s, a] += prob * reward
                terminal[s2] |= term
    P[terminal] = 0.0  # Gymnasium lists self-loops for holes and the goal; an absorbing state with value 0 has none
    R[terminal] = 0.0
    return P, R, terminal


def success_probability(P: FloatArray, R: FloatArray, policy: IntArray, horizon: int) -> float:
    """P(reach the goal within `horizon` steps from state 0): backward induction with gamma 1 and reward 1 at the goal."""
    P_pi, R_pi = P[np.arange(len(policy)), policy], R[np.arange(len(policy)), policy]
    V = np.zeros(len(policy))
    for _ in range(horizon):
        V = R_pi + P_pi @ V
    return float(V[0])


FL_MAP = gym.make("FrozenLake-v1").unwrapped.desc.astype(str)
print("FrozenLake 4x4 map:", " | ".join("".join(row) for row in FL_MAP))
fl_results = {}
for slippery in (False, True):
    env = gym.make("FrozenLake-v1", is_slippery=slippery)
    Pf, Rf, term_f = model_from_gym(env)
    for gamma in (0.99, 1.0):
        pol, V, sweeps, _ = value_iteration(Pf, Rf, gamma, tol=1e-10)
        p100 = success_probability(Pf, Rf, pol, horizon=env.spec.max_episode_steps)
        p_inf = success_probability(Pf, Rf, pol, horizon=10_000)
        fl_results[(slippery, gamma)] = (pol, p100)
        arrows = " | ".join("".join("<v>^"[pol[r * 4 + c]] if FL_MAP[r][c] in "SF" else FL_MAP[r][c]
                                    for c in range(4)) for r in range(4))
        print(f"slippery={slippery!s:5}, gamma {gamma:4.2f}: {sweeps:4d} sweeps; success within 100 steps "
              f"{p100:.4f}, with no limit {p_inf:.4f} | {arrows}")

pol_best, p_best = fl_results[(True, 0.99)]
env = gym.make("FrozenLake-v1", is_slippery=True)
wins = 0
for ep in range(FL_EPISODES):
    obs, _ = env.reset(seed=SEED + ep)
    done = False
    while not done:
        obs, r, terminated, truncated, _ = env.step(int(pol_best[obs]))
        done = terminated or truncated
    wins += r > 0
rate = wins / FL_EPISODES
half = 1.96 * np.sqrt(rate * (1 - rate) / FL_EPISODES)
print(f"simulated {FL_EPISODES:,} episodes of slippery FrozenLake-v1 with the gamma-0.99 policy: success "
      f"{rate:.4f} +/- {half:.4f} (95% CI); exact {p_best:.4f}")
print(f"the ceiling for H1.3 on slippery FrozenLake (100-step limit): {p_best:.4f}")

# %%
# Key plot: value iteration's values and greedy policy after a few sweeps, then converged.
show = [1, 3, 6, n_vi]
fig, axes = plt.subplots(1, len(show), figsize=(3.1 * len(show), 3.4), dpi=120)
for ax, k in zip(axes, show):
    V = history[k]
    pol, _ = greedy(P, R, V, GAMMA)
    grid = np.where(WALLS, np.nan, V).reshape(4, 4)
    ax.imshow(grid, cmap="RdBu", vmin=-1, vmax=1)
    for s in range(N_S):
        r, c = divmod(s, 4)
        cell = LAYOUT[r][c]
        if cell in "#GP":
            ax.text(c, r, {"#": "wall", "G": "G\n+1", "P": "P\n-1"}[cell], ha="center", va="center", fontsize=8)
        else:
            ax.text(c, r - 0.22, f"{V[s]:.2f}", ha="center", va="center", fontsize=7)
            if V[s] != 0 or k == n_vi:
                ax.text(c, r + 0.18, ARROWS[pol[s]], ha="center", va="center", fontsize=12, fontweight="bold")
    ax.set(title=f"after sweep {k}" + (" (converged)" if k == n_vi else ""), xticks=[], yticks=[])
fig.suptitle(f"Value iteration: value spreads out from the goal one sweep at a time (slip {SLIP}, gamma {GAMMA})",
             fontsize=10)
fig.tight_layout()
fig.savefig(IMG / "h1_2_value_iteration_sweeps.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {(IMG / 'h1_2_value_iteration_sweeps.png').relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Asynchronous ("in place") value iteration: update V[s] one state at a time inside the sweep, using the newest values.
#   Does it need fewer sweeps?
# - Use FrozenLake8x8-v1. How does the optimal success rate within the time limit compare with the 4x4 lake?
# - Give every step a reward of -0.04 on the gridworld with slip 0.5. When does walking into the wall stop paying?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
