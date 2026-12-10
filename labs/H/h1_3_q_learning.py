# %% [markdown]
# # H1.3 Q-learning: tabular, epsilon-greedy exploration — lab
# Lesson: lessons/H/h1_3_q_learning.md
# Run: uv run python labs/H/h1_3_q_learning.py   (CPU, defaults: ~2.5 min)
# GPU: no

# %%
from __future__ import annotations

import os
import sys
import time
import warnings
from collections.abc import Callable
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
OUT = ROOT / "outputs" / "h1_3"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "H" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: no GPU needed. GPU_SCALE runs more episodes and seeds; use a free Colab/Kaggle CPU session for its time.
GPU_SCALE = False
SEEDS = tuple(range(10)) if GPU_SCALE else tuple(range(5))
FL_EPISODES = 20_000 if GPU_SCALE else 5_000  # slippery FrozenLake, per run
EVAL_EVERY = 250  # episodes between exact evaluations of the greedy policy
TAXI_EPISODES = 5_000 if GPU_SCALE else 2_000
CLIFF_EPISODES = 500
GAMMA = 0.99
GRID_EPISODES = 10_000
print(f"~ gymnasium {gym.__version__}, numpy {np.__version__}")

# %%
# Worked example by hand: three Q-learning updates and one SARSA update, alpha 0.5, gamma 0.9; epsilon-greedy odds.
section("worked example by hand")
alpha_h, gamma_h = 0.5, 0.9
Qh = np.zeros((3, 2))  # states 0, 1 and a terminal state 2; actions 0 = "left", 1 = "right"
updates = [(0, 1, 0.0, 1, False), (1, 1, 1.0, 2, True), (0, 1, 0.0, 1, False)]  # (s, a, r, s', terminated)
for k, (s, a, r, s2, term) in enumerate(updates, start=1):
    target = r + (0.0 if term else gamma_h * Qh[s2].max())
    td_error = target - Qh[s, a]
    Qh[s, a] += alpha_h * td_error
    print(f"update {k}: (s={s}, a={a}, r={r:+.0f}, s'={s2}, terminated={term}): target {target:.4f}, "
          f"TD error {td_error:+.4f}, Q({s},{a}) -> {Qh[s, a]:.4f}")
# SARSA on the same third transition, if the next action actually taken in s'=1 were the exploratory "left" (Q = 0):
q_before = 0.0  # Q(0, 1) before update 3
sarsa_target = 0.0 + gamma_h * Qh[1, 0]
print(f"SARSA instead of update 3, next action a'=0 (Q(1,0) = {Qh[1, 0]:.1f}): target {sarsa_target:.4f}, "
      f"Q(0,1) -> {q_before + alpha_h * (sarsa_target - q_before):.4f}")
eps_h, n_a_h = 0.1, 4
print(f"epsilon-greedy, epsilon {eps_h}, {n_a_h} actions: P(greedy action) = 1 - eps + eps/|A| = "
      f"{1 - eps_h + eps_h / n_a_h:.3f}, P(each other action) = eps/|A| = {eps_h / n_a_h:.3f}")

# %%
# Shared tools: epsilon-greedy with random tie-breaking, an epsilon schedule, and the model of a toy-text env.


def greedy_action(q_row: FloatArray, rng: np.random.Generator) -> int:
    """argmax of one row of Q (|A|,), ties broken uniformly at random."""
    best = np.flatnonzero(q_row == q_row.max())
    return int(best[0]) if len(best) == 1 else int(best[rng.integers(len(best))])


def epsilon_greedy(q_row: FloatArray, eps: float, rng: np.random.Generator) -> int:
    """With probability eps a uniformly random action, otherwise the greedy one."""
    if rng.random() < eps:
        return int(rng.integers(len(q_row)))
    return greedy_action(q_row, rng)


def linear_decay(start: float, end: float, n_decay: int) -> Callable[[int], float]:
    """Epsilon schedule: from `start` at episode 0 down to `end` at episode n_decay, then flat."""
    return lambda ep: max(end, start - (start - end) * ep / n_decay)


def model_from_gym(env: gym.Env) -> tuple[FloatArray, FloatArray, npt.NDArray[np.bool_]]:
    """env.unwrapped.P -> P (S, A, S), R (S, A), terminal (S,). (from labs/H/h1_2_dynamic_programming.py)"""
    table = env.unwrapped.P
    n_s, n_a = env.observation_space.n, env.action_space.n
    P, R = np.zeros((n_s, n_a, n_s)), np.zeros((n_s, n_a))
    terminal = np.zeros(n_s, dtype=bool)
    for s in range(n_s):
        for a in range(n_a):
            for prob, s2, reward, term in table[s][a]:
                P[s, a, s2] += prob
                R[s, a] += prob * reward
                terminal[s2] |= term
    P[terminal], R[terminal] = 0.0, 0.0
    return P, R, terminal


def value_iteration(P: FloatArray, R: FloatArray, gamma: float, tol: float = 1e-10) -> tuple[IntArray, FloatArray]:
    """Optimal greedy policy (S,) and V* (S,) from the model. (from labs/H/h1_2_dynamic_programming.py)"""
    V = np.zeros(R.shape[0])
    while True:
        V_new = (R + gamma * P @ V).max(axis=1)
        if np.abs(V_new - V).max() < tol:
            return (R + gamma * P @ V_new).argmax(axis=1), V_new
        V = V_new


def policy_value(P: FloatArray, R: FloatArray, policy: IntArray, horizon: int) -> FloatArray:
    """Expected undiscounted return within `horizon` steps, per start state (S,). Success rate when reward = 1 at goal."""
    P_pi, R_pi = P[np.arange(len(policy)), policy], R[np.arange(len(policy)), policy]
    V = np.zeros(len(policy))
    for _ in range(horizon):
        V = R_pi + P_pi @ V
    return V


# %%
# From scratch: the Q-learning agent, run on the H1.1 gridworld, checked against value iteration's Q*.
section("Q-learning from scratch on the H1.1 gridworld")
LAYOUT = ("S...", ".#..", ".#P.", "...G")
MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0))
ARROWS = "<v>^"


# from labs/H/h1_1_mdps.py
def build_gridworld(layout: tuple[str, ...], slip: float, step_reward: float = 0.0
                    ) -> tuple[FloatArray, FloatArray, npt.NDArray[np.bool_]]:
    """Return P (S, A, S), R (S, A) expected reward, terminal (S,). Slip moves sideways with prob slip/2 each."""
    n_rows, n_cols = len(layout), len(layout[0])
    n_s, n_a = n_rows * n_cols, len(MOVES)
    P, R = np.zeros((n_s, n_a, n_s)), np.zeros((n_s, n_a))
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
                reward = 1.0 if cell == "G" else -1.0 if cell == "P" else step_reward
                P[s, a, nr * n_cols + nc] += prob
                R[s, a] += prob * reward
    return P, R, terminal


P_g, R_g, TERM_G = build_gridworld(LAYOUT, slip=0.2)
CDF_G = np.cumsum(P_g, axis=2)
LIVE_G = (P_g.sum(axis=(1, 2)) > 0)


def grid_step(s: int, a: int, rng: np.random.Generator) -> tuple[int, float, bool]:
    """One sampled transition of the gridworld: (next_state, reward, terminated). The agent never sees P."""
    s2 = int(np.searchsorted(CDF_G[s, a], rng.random(), side="right"))
    reward = 1.0 if s2 == 15 else -1.0 if s2 == 10 else 0.0
    return s2, reward, bool(TERM_G[s2])


def q_learning_grid(n_episodes: int, alpha: float, gamma: float, eps_fn: Callable[[int], float],
                    rng: np.random.Generator, max_steps: int = 200) -> FloatArray:
    """Tabular Q-learning on the gridworld. Returns Q (16, 4)."""
    Q = np.zeros((16, 4))
    for ep in range(n_episodes):
        s, eps = 0, eps_fn(ep)
        for _ in range(max_steps):
            a = epsilon_greedy(Q[s], eps, rng)
            s2, r, terminated = grid_step(s, a, rng)
            target = r + (0.0 if terminated else gamma * Q[s2].max())  # no bootstrap past a real end
            Q[s, a] += alpha * (target - Q[s, a])
            s = s2
            if terminated:
                break
    return Q


pol_star_g, V_star_g = value_iteration(P_g, R_g, GAMMA)
Q_star_g = R_g + GAMMA * P_g @ V_star_g
t_g = time.perf_counter()
Q_g = q_learning_grid(GRID_EPISODES, alpha=0.1, gamma=GAMMA, eps_fn=linear_decay(1.0, 0.05, GRID_EPISODES // 2),
                      rng=np.random.default_rng(SEED))
pol_g = Q_g.argmax(axis=1)
V_pol_g = np.linalg.solve(np.eye(16) - GAMMA * P_g[np.arange(16), pol_g], R_g[np.arange(16), pol_g])


def show(policy: IntArray) -> str:
    """Policy (16,) as arrow rows of the gridworld."""
    return " | ".join("".join(ch if ch in "#GP" else ARROWS[policy[r * 4 + c]] for c, ch in enumerate(row))
                      for r, row in enumerate(LAYOUT))


print(f"{GRID_EPISODES:,} episodes, alpha 0.1, gamma {GAMMA}, epsilon 1.0 -> 0.05 over {GRID_EPISODES // 2:,} "
      f"episodes (~ {time.perf_counter() - t_g:.1f} s)")
print(f"Q-learning greedy policy: {show(pol_g)}")
print(f"value iteration policy:   {show(pol_star_g)}")
print(f"same action in {int((pol_g == pol_star_g)[LIVE_G].sum())} of {LIVE_G.sum()} live states; "
      f"max |Q - Q*| over live states {np.abs(Q_g - Q_star_g)[LIVE_G].max():.4f}")
q_sorted = np.sort(Q_star_g, axis=1)
gap = q_sorted[:, -1] - q_sorted[:, -2]  # how much better the best action is than the runner-up, under Q*
for s in np.flatnonzero(LIVE_G & (pol_g != pol_star_g)):
    print(f"  state {s:2d}: learned {ARROWS[pol_g[s]]}, optimal {ARROWS[pol_star_g[s]]}; "
          f"Q*(s, learned) = {Q_star_g[s, pol_g[s]]:.4f}, Q*(s, optimal) = {Q_star_g[s, pol_star_g[s]]:.4f}")
print(f"gap between the best and second-best Q* action: median over live states {np.median(gap[LIVE_G]):.4f}, "
      f"smallest {gap[LIVE_G].min():.4f}")
print(f"exact value of the learned greedy policy at the start: {V_pol_g[0]:.4f}; optimal V*(start) = {V_star_g[0]:.4f}")

# %%
# With Gymnasium: FrozenLake (non-slippery, then slippery) and Taxi. Training and evaluation are separate.


def q_learning(env: gym.Env, n_episodes: int, alpha: float, gamma: float, eps_fn: Callable[[int], float], seed: int,
               eval_fn: Callable[[FloatArray], float] | None = None, eval_every: int = EVAL_EVERY
               ) -> tuple[FloatArray, FloatArray, list[float]]:
    """Q-learning on a Gymnasium env with discrete states. Returns Q (S, A), training returns (n_episodes,), evals."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    train_returns = np.zeros(n_episodes)
    evals = []
    obs, _ = env.reset(seed=seed)  # seed the environment once; later resets continue its random stream
    for ep in range(n_episodes):
        if ep > 0:
            obs, _ = env.reset()
        eps, done, total = eps_fn(ep), False, 0.0
        while not done:
            a = epsilon_greedy(Q[obs], eps, rng)
            obs2, r, terminated, truncated, _ = env.step(a)
            target = r + (0.0 if terminated else gamma * Q[obs2].max())  # truncated still bootstraps
            Q[obs, a] += alpha * (target - Q[obs, a])
            obs, total, done = obs2, total + r, terminated or truncated
        train_returns[ep] = total
        if eval_fn is not None and (ep + 1) % eval_every == 0:
            evals.append(eval_fn(Q))
    return Q, train_returns, evals


def evaluate_greedy(env: gym.Env, Q: FloatArray, n_episodes: int, seed: int) -> FloatArray:
    """Run the greedy policy (no exploration, no learning) for n episodes -> returns (n_episodes,)."""
    out = np.zeros(n_episodes)
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total = False, 0.0
        while not done:
            obs, r, terminated, truncated, _ = env.step(int(Q[obs].argmax()))
            total += r
            done = terminated or truncated
        out[ep] = total
    return out


section("FrozenLake: Q-learning against the value-iteration ceiling")
for slippery, n_ep, n_decay in ((False, 500, 250), (True, FL_EPISODES, FL_EPISODES // 2)):
    env = gym.make("FrozenLake-v1", is_slippery=slippery)
    P_f, R_f, _ = model_from_gym(env)
    pol_star, _ = value_iteration(P_f, R_f, GAMMA)
    ceiling = policy_value(P_f, R_f, pol_star, env.spec.max_episode_steps)[0]
    rates, held_out = [], []
    t_fl = time.perf_counter()
    for seed in SEEDS:
        Q, _, _ = q_learning(env, n_ep, alpha=0.1, gamma=GAMMA, eps_fn=linear_decay(1.0, 0.05, n_decay), seed=seed)
        rates.append(policy_value(P_f, R_f, Q.argmax(axis=1), env.spec.max_episode_steps)[0])
        held_out.append(evaluate_greedy(env, Q, 100, seed=10_000 + 100 * seed).mean())
    rates_arr, held_arr = np.array(rates), np.array(held_out)
    print(f"slippery={slippery!s:5}: {n_ep} episodes x {len(SEEDS)} seeds (~ {time.perf_counter() - t_fl:.1f} s); "
          f"greedy success, exact: {' '.join(f'{x:.3f}' for x in rates_arr)} (mean {rates_arr.mean():.3f}); "
          f"100-episode eval: {' '.join(f'{x:.2f}' for x in held_arr)}; ceiling {ceiling:.3f}")

section("Taxi: Q-learning against the value-iteration optimum")
env = gym.make("Taxi-v4")
P_t, R_t, _ = model_from_gym(env)
pol_star_t, _ = value_iteration(P_t, R_t, 1.0, tol=1e-9)
isd = env.unwrapped.initial_state_distrib  # (500,) probability of each start state
horizon_t = env.spec.max_episode_steps
opt_return = float(isd @ policy_value(P_t, R_t, pol_star_t, horizon_t))
taxi_exact, taxi_eval = [], []
t_tx = time.perf_counter()
for seed in SEEDS:
    Q, train_ret, _ = q_learning(env, TAXI_EPISODES, alpha=0.5, gamma=GAMMA,
                                 eps_fn=linear_decay(1.0, 0.05, TAXI_EPISODES // 2), seed=seed)
    taxi_exact.append(float(isd @ policy_value(P_t, R_t, Q.argmax(axis=1), horizon_t)))
    taxi_eval.append(evaluate_greedy(env, Q, 100, seed=10_000 + 100 * seed).mean())
print(f"Taxi-v4: {TAXI_EPISODES} episodes x {len(SEEDS)} seeds (~ {time.perf_counter() - t_tx:.1f} s), "
      f"{env.observation_space.n} states, {env.action_space.n} actions, limit {horizon_t} steps")
print(f"greedy mean return, exact: {' '.join(f'{x:.2f}' for x in taxi_exact)}; "
      f"100-episode eval: {' '.join(f'{x:.2f}' for x in taxi_eval)}; optimum {opt_return:.2f}")

# %%
# SARSA versus Q-learning on CliffWalking: on-policy versus off-policy targets (Sutton and Barto, Example 6.6).
section("CliffWalking: SARSA versus Q-learning")


def sarsa(env: gym.Env, n_episodes: int, alpha: float, gamma: float, eps: float, seed: int
          ) -> tuple[FloatArray, FloatArray]:
    """SARSA: the target uses the next action the agent will actually take. Returns Q (S, A), training returns."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    train_returns = np.zeros(n_episodes)
    obs, _ = env.reset(seed=seed)
    for ep in range(n_episodes):
        if ep > 0:
            obs, _ = env.reset()
        a = epsilon_greedy(Q[obs], eps, rng)
        done, total = False, 0.0
        while not done:
            obs2, r, terminated, truncated, _ = env.step(a)
            a2 = epsilon_greedy(Q[obs2], eps, rng)  # choose the next action first ...
            target = r + (0.0 if terminated else gamma * Q[obs2, a2])  # ... and use it in the target
            Q[obs, a] += alpha * (target - Q[obs, a])
            obs, a, total, done = obs2, a2, total + r, terminated or truncated
        train_returns[ep] = total
    return Q, train_returns


def greedy_path(env: gym.Env, Q: FloatArray, max_steps: int = 100) -> tuple[list[int], float]:
    """Follow the greedy policy from the start: visited states and the return."""
    obs, _ = env.reset(seed=SEED)
    path, total = [obs], 0.0
    for _ in range(max_steps):
        obs, r, terminated, truncated, _ = env.step(int(Q[obs].argmax()))
        path.append(obs)
        total += r
        if terminated or truncated:
            break
    return path, total


def draw_path(path: list[int]) -> str:
    """CliffWalking's 4x12 grid with the path marked: o path, C cliff, S start, G goal."""
    rows = []
    for r in range(4):
        line = ""
        for c in range(12):
            s = r * 12 + c
            line += "S" if s == 36 else "G" if s == 47 else "C" if r == 3 else "o" if s in path else "."
        rows.append(line)
    return "\n".join("    " + row for row in rows)


cliff = gym.make("CliffWalking-v1", max_episode_steps=1_000)  # the raw env has no time limit (VERIFY version)
cliff_curves: dict[str, FloatArray] = {}
cliff_q: dict[str, FloatArray] = {}
t_cl = time.perf_counter()
for name in ("Q-learning", "SARSA"):
    curves = []
    for seed in SEEDS:
        if name == "Q-learning":
            Q, ret, _ = q_learning(cliff, CLIFF_EPISODES, alpha=0.5, gamma=1.0, eps_fn=lambda ep: 0.1, seed=seed)
        else:
            Q, ret = sarsa(cliff, CLIFF_EPISODES, alpha=0.5, gamma=1.0, eps=0.1, seed=seed)
        curves.append(ret)
        if seed == SEEDS[0]:
            cliff_q[name] = Q
    cliff_curves[name] = np.array(curves)  # (seeds, episodes)
print(f"alpha 0.5, gamma 1, epsilon 0.1 fixed, {CLIFF_EPISODES} episodes x {len(SEEDS)} seeds "
      f"(~ {time.perf_counter() - t_cl:.1f} s)")
for name in ("Q-learning", "SARSA"):
    last = cliff_curves[name][:, -100:].mean(axis=1)
    path, total = greedy_path(cliff, cliff_q[name])
    print(f"{name:10}: mean training return over the last 100 episodes, per seed: "
          f"{' '.join(f'{x:.1f}' for x in last)} (mean {last.mean():.1f})")
    print(f"{'':10}  greedy path (seed {SEEDS[0]}): {len(path) - 1} steps, return {total:.0f}")
    print(draw_path(path))

# %%
# Exploration and step size: slippery FrozenLake over 5 seeds, greedy policy evaluated exactly every 250 episodes.
section("exploration and step size on slippery FrozenLake")
env = gym.make("FrozenLake-v1", is_slippery=True)
P_f, R_f, _ = model_from_gym(env)
pol_star_f, _ = value_iteration(P_f, R_f, GAMMA)
CEILING = policy_value(P_f, R_f, pol_star_f, 100)[0]


def exact_success(Q: FloatArray) -> float:
    """Success probability within 100 steps of the greedy policy of Q, from the model (no sampling noise)."""
    return float(policy_value(P_f, R_f, Q.argmax(axis=1), 100)[0])


decay = linear_decay(1.0, 0.05, FL_EPISODES // 2)
configs = {
    "eps 0 (no exploration)": (0.1, lambda ep: 0.0),
    "eps 0.1 fixed": (0.1, lambda ep: 0.1),
    "eps 0.5 fixed": (0.1, lambda ep: 0.5),
    "eps 1 -> 0.05 (decay)": (0.1, decay),
    "alpha 0.01, decay": (0.01, decay),
    "alpha 0.5, decay": (0.5, decay),
}
results: dict[str, tuple[FloatArray, FloatArray]] = {}
t_ex = time.perf_counter()
for label, (alpha, eps_fn) in configs.items():
    evals, train_success = [], []
    for seed in SEEDS:
        _, train_ret, ev = q_learning(env, FL_EPISODES, alpha, GAMMA, eps_fn, seed, eval_fn=exact_success)
        evals.append(ev)
        train_success.append(train_ret[-1_000:].mean())
    results[label] = (np.array(evals), np.array(train_success))
    final = results[label][0][:, -1]
    print(f"{label:24}: greedy success at the end {final.mean():.3f} (seeds {' '.join(f'{x:.2f}' for x in final)}); "
          f"success while training, last 1,000 episodes {np.mean(train_success):.3f}")
print(f"ceiling (value iteration) {CEILING:.3f}; {len(configs) * len(SEEDS)} runs of {FL_EPISODES} episodes "
      f"(~ {time.perf_counter() - t_ex:.1f} s)")

# %%
# Key plot: exploration on slippery FrozenLake (left) and SARSA versus Q-learning on CliffWalking (right).
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=120)
x = EVAL_EVERY * np.arange(1, FL_EPISODES // EVAL_EVERY + 1)
for (label, style) in (("eps 0 (no exploration)", ":"), ("eps 0.1 fixed", "-."), ("eps 0.5 fixed", "--"),
                       ("eps 1 -> 0.05 (decay)", "-")):
    ev = results[label][0]
    m, sd = ev.mean(axis=0), ev.std(axis=0)
    ax0.plot(x, m, style, label=label)
    ax0.fill_between(x, m - sd, m + sd, alpha=0.2)
ax0.axhline(CEILING, color="black", lw=1, label=f"optimum (value iteration) {CEILING:.2f}")
ax0.set(xlabel="training episodes", ylabel="greedy policy success rate (exact)", ylim=(0, 0.85),
        title="Slippery FrozenLake: no exploration gets stuck")
ax0.legend(loc="lower right", fontsize=7)
window = 10
for (name, style) in (("Q-learning", "-"), ("SARSA", "--")):
    c = cliff_curves[name]
    smooth = np.array([np.convolve(row, np.ones(window) / window, mode="valid") for row in c])
    m, sd = smooth.mean(axis=0), smooth.std(axis=0)
    xs = np.arange(window, CLIFF_EPISODES + 1)
    ax1.plot(xs, m, style, label=name)
    ax1.fill_between(xs, m - sd, m + sd, alpha=0.2)
ax1.set(xlabel="training episode", ylabel=f"return per episode ({window}-episode mean)", ylim=(-150, 0),
        title="CliffWalking (eps 0.1): SARSA earns more while learning")
ax1.legend(loc="lower right")
fig.suptitle(f"Mean over {len(SEEDS)} seeds, band = 1 standard deviation across seeds", fontsize=9)
fig.tight_layout()
fig.savefig(IMG / "h1_3_exploration_cliff.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {(IMG / 'h1_3_exploration_cliff.png').relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Initialize Q to 1.0 everywhere instead of 0 ("optimism in the face of uncertainty") and rerun eps 0. What changes?
# - Decay epsilon to 0 on CliffWalking for both SARSA and Q-learning. Do their greedy paths become the same?
# - Expected SARSA: replace Q[obs2, a2] with the epsilon-greedy average of Q[obs2]. Compare the CliffWalking curves.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
