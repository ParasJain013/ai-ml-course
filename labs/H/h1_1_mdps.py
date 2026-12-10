# %% [markdown]
# # H1.1 MDPs: states, actions, rewards, returns, value functions, the Bellman equations — lab
# Lesson: lessons/H/h1_1_mdps.md
# Run: uv run python labs/H/h1_1_mdps.py   (CPU, defaults: ~15 s)
# GPU: no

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
from gymnasium.utils.env_checker import check_env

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
OUT = ROOT / "outputs" / "h1_1"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "H" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: nothing here needs a GPU. GPU_SCALE only raises the Monte Carlo budget (any free CPU session will do).
GPU_SCALE = False
MC_EPISODES = 30_000 if GPU_SCALE else 3_000  # Monte Carlo episodes per start state
CHECKPOINTS = (10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000) if GPU_SCALE else (10, 30, 100, 300, 1_000, 3_000)
GAMMA = 0.9
SLIP = 0.2
TRUNC_EPISODES = 20_000 if GPU_SCALE else 4_000
print(f"~ gymnasium {gym.__version__}, numpy {np.__version__}")

# %%
# Worked example by hand: returns for one short episode, and the 3-state MDP from the lesson.
section("worked example by hand")
rewards = [-1.0, -1.0, -1.0, 10.0]  # r_1 .. r_4 of the episode A -> B -> A -> B -> T


def discounted_return(rs: list[float], gamma: float) -> float:
    """G_0 = r_1 + gamma r_2 + gamma^2 r_3 + ..., computed backwards: G_t = r_{t+1} + gamma G_{t+1}."""
    g = 0.0
    for r in reversed(rs):
        g = r + gamma * g
    return g


for gamma in (0.5, 0.9, 1.0):
    print(f"rewards {rewards}, gamma {gamma}: G_0 = {discounted_return(rewards, gamma):.4f}")
g_t = [discounted_return(rewards[t:], 0.9) for t in range(len(rewards))]
print("gamma 0.9, backwards G_3, G_2, G_1, G_0 =", ", ".join(f"{g:.4f}" for g in reversed(g_t)))

# The 3-state MDP: non-terminal states A (index 0), B (index 1); T is terminal with V(T) = 0, so it is left out.
# Policy "walk" in A: 0.2 stay in A, 0.8 move to B, reward -1 either way.
# In B (one action): 0.9 reach T with reward +10, 0.1 fall back to A with reward -1.
P_pi = np.array([[0.2, 0.8], [0.1, 0.0]])  # (|S|, |S|) over non-terminal states; rows sum to < 1 where T is reachable
R_pi = np.array([-1.0, 0.9 * 10 + 0.1 * -1])  # (|S|,) expected one-step reward under the policy
for gamma in (0.9, 0.5):
    A_sys = np.eye(2) - gamma * P_pi
    V = np.linalg.solve(A_sys, R_pi)
    rhs = R_pi + gamma * P_pi @ V
    q_jump = 5.0  # the second action in A: go straight to T with reward +5
    print(f"gamma {gamma}: I - gamma P^pi = {np.round(A_sys, 4).tolist()}, R^pi = {R_pi.tolist()}")
    print(f"  V^walk = solve(...) = (V(A), V(B)) = ({V[0]:.4f}, {V[1]:.4f}); "
          f"Bellman check R + gamma P V = ({rhs[0]:.4f}, {rhs[1]:.4f})")
    print(f"  Q(A, walk) = {V[0]:.4f}, Q(A, jump) = {q_jump:.4f} -> best action in A: "
          f"{'walk' if V[0] > q_jump else 'jump'}")

# %%
# The gridworld from scratch: the MDP as two arrays, P (|S|, |A|, |S|) and R (|S|, |A|), then an environment on top.
section("the gridworld as an MDP")
LAYOUT = ("S...",
          ".#..",
          ".#P.",
          "...G")  # S start, # wall, P pit (-1, ends the episode), G goal (+1, ends the episode)
ACTIONS = ("left", "down", "right", "up")  # FrozenLake's order: 0 left, 1 down, 2 right, 3 up
MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0))  # (row change, column change) per action
ARROWS = "<v>^"


def build_gridworld(layout: tuple[str, ...], slip: float, step_reward: float = 0.0
                    ) -> tuple[FloatArray, FloatArray, npt.NDArray[np.bool_]]:
    """Return P (S, A, S), R (S, A) expected reward, terminal (S,). Slip moves sideways with prob slip/2 each."""
    n_rows, n_cols = len(layout), len(layout[0])
    n_s, n_a = n_rows * n_cols, len(MOVES)
    P = np.zeros((n_s, n_a, n_s))
    R = np.zeros((n_s, n_a))
    terminal = np.array([layout[s // n_cols][s % n_cols] in "GP" for s in range(n_s)])
    for s in range(n_s):
        r, c = divmod(s, n_cols)
        if terminal[s] or layout[r][c] == "#":
            continue  # terminal and wall states have no outgoing transitions (all-zero rows)
        for a in range(n_a):
            for direction, prob in ((a, 1 - slip), ((a - 1) % 4, slip / 2), ((a + 1) % 4, slip / 2)):
                if prob == 0:
                    continue
                nr, nc = r + MOVES[direction][0], c + MOVES[direction][1]
                if not (0 <= nr < n_rows and 0 <= nc < n_cols) or layout[nr][nc] == "#":
                    nr, nc = r, c  # bump into the edge or a wall: stay put
                cell = layout[nr][nc]
                reward = 1.0 if cell == "G" else -1.0 if cell == "P" else step_reward
                P[s, a, nr * n_cols + nc] += prob
                R[s, a] += prob * reward
    return P, R, terminal


P, R, TERMINAL = build_gridworld(LAYOUT, SLIP)
N_S, N_A = R.shape
WALLS = np.array([LAYOUT[s // 4][s % 4] == "#" for s in range(N_S)])
LIVE = ~TERMINAL & ~WALLS  # states the agent can stand in and act from
START = 0
assert P.shape == (N_S, N_A, N_S), P.shape
np.testing.assert_allclose(P[LIVE].sum(axis=2), 1.0)  # every live (state, action) row is a distribution
print(f"|S| = {N_S} (live {LIVE.sum()}, walls {WALLS.sum()}, terminal {TERMINAL.sum()}), |A| = {N_A}, "
      f"P {P.shape}, R {R.shape}, slip {SLIP}, gamma {GAMMA}")
s_demo = 14  # the cell left of the goal, below the pit
for a in range(N_A):
    nxt = {int(s2): round(float(p), 2) for s2, p in enumerate(P[s_demo, a]) if p > 0}
    print(f"  from state {s_demo}, action {a} ({ACTIONS[a]:>5}): next-state probs {nxt}, "
          f"expected reward R = {R[s_demo, a]:+.2f}")


class GridWorld:
    """The minimal environment interface: reset() -> state, step(action) -> (next_state, reward, done)."""

    def __init__(self, P: FloatArray, layout: tuple[str, ...], rng: np.random.Generator) -> None:
        self.cdf = np.cumsum(P, axis=2)  # (S, A, S): sample the next state with one uniform number
        self.layout, self.n_cols, self.rng = layout, len(layout[0]), rng
        self.state = START

    def reset(self, start: int = START) -> int:
        self.state = start
        return self.state

    def step(self, action: int) -> tuple[int, float, bool]:
        u = self.rng.random()
        s2 = int(np.searchsorted(self.cdf[self.state, action], u, side="right"))
        cell = self.layout[s2 // self.n_cols][s2 % self.n_cols]
        reward = 1.0 if cell == "G" else -1.0 if cell == "P" else 0.0
        self.state = s2
        return s2, reward, cell in "GP"


env = GridWorld(P, LAYOUT, np.random.default_rng(SEED))
s = env.reset()
trace = [s]
done, ep_rewards = False, []
while not done:
    s, r, done = env.step(int(rng.integers(N_A)))
    trace.append(s)
    ep_rewards.append(r)
print(f"one random-policy episode: {len(ep_rewards)} steps, states {trace[:12]}{' ...' if len(trace) > 12 else ''}, "
      f"final reward {ep_rewards[-1]:+.0f}, G_0 = {discounted_return(ep_rewards, GAMMA):.4f}")

# %%
# The exact value of the uniform random policy: solve the Bellman expectation equation as a linear system.
section("V of the random policy, exactly: solve (I - gamma P^pi) V = R^pi")
pi_random = np.full((N_S, N_A), 1 / N_A)  # (S, A): pi(a | s)


def policy_matrices(P: FloatArray, R: FloatArray, pi: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Average over the policy's actions. P (S, A, S), R (S, A), pi (S, A) -> P^pi (S, S), R^pi (S,)."""
    P_pi = np.einsum("sa,sat->st", pi, P)  # P^pi[s, s'] = sum_a pi(a|s) P(s'|s, a)
    R_pi = np.sum(pi * R, axis=1)  # R^pi[s] = sum_a pi(a|s) R(s, a)
    return P_pi, R_pi


def evaluate_policy_exact(P: FloatArray, R: FloatArray, pi: FloatArray, gamma: float) -> FloatArray:
    """V^pi (S,) from one linear solve; terminal and wall rows of P are zero, so their value is 0."""
    P_pi, R_pi = policy_matrices(P, R, pi)
    return np.linalg.solve(np.eye(len(R_pi)) - gamma * P_pi, R_pi)  # never inv() (A3.4)


V_exact = evaluate_policy_exact(P, R, pi_random, GAMMA)
P_pi_rand, R_pi_rand = policy_matrices(P, R, pi_random)
residual = np.abs(V_exact - (R_pi_rand + GAMMA * P_pi_rand @ V_exact)).max()
print(f"P^pi {P_pi_rand.shape}, R^pi {R_pi_rand.shape}; Bellman residual max |V - (R + gamma P V)| = {residual:.1e}")
print("V^random on the grid (walls and terminal states shown as 0):")
for r in range(4):
    print("  " + " ".join(f"{V_exact[r * 4 + c]:+.4f}" for c in range(4)))
print(f"V^random(start) = {V_exact[START]:.4f}")

# %%
# Monte Carlo: estimate the same V by averaging sampled returns, and watch it converge to the exact solve (A5.4).
section("V of the random policy by Monte Carlo")


def mc_returns(env: GridWorld, start: int, n_episodes: int, gamma: float, rng: np.random.Generator) -> FloatArray:
    """Discounted returns G_0 of n random-policy episodes from one start state -> (n_episodes,)."""
    out = np.empty(n_episodes)
    for i in range(n_episodes):
        s, done, g, disc = env.reset(start), False, 0.0, 1.0
        while not done:
            s, r, done = env.step(int(rng.integers(N_A)))
            g += disc * r
            disc *= gamma
        out[i] = g
    return out


t_mc = time.perf_counter()
mc_rng = np.random.default_rng(SEED + 1)
env_mc = GridWorld(P, LAYOUT, np.random.default_rng(SEED + 2))
live_states = np.flatnonzero(LIVE)
returns = np.stack([mc_returns(env_mc, int(s0), MC_EPISODES, GAMMA, mc_rng) for s0 in live_states])  # (12, N)
running = np.cumsum(returns, axis=1) / np.arange(1, MC_EPISODES + 1)  # running mean after each episode
mc_err = [float(np.abs(running[:, n - 1] - V_exact[live_states]).max()) for n in CHECKPOINTS]
for n, e in zip(CHECKPOINTS, mc_err):
    print(f"{n:>6} episodes per state: max |V_MC - V_exact| over {len(live_states)} states = {e:.4f}")
se_start = returns[0].std(ddof=1) / np.sqrt(MC_EPISODES)
print(f"start state: V_MC = {running[0, -1]:.4f} +/- {1.96 * se_start:.4f} (95% CI), exact {V_exact[START]:.4f}")
print(f"~ {returns.size:,} episodes in {time.perf_counter() - t_mc:.1f} s")

# %%
# The same gridworld behind the Gymnasium API, and why terminated and truncated are different.
section("the gridworld behind the Gymnasium API")


class GridWorldEnv(gym.Env):
    """The H1.1 gridworld with Gymnasium's interface: reset -> (obs, info), step -> 5-tuple."""

    metadata = {"render_modes": []}

    def __init__(self, slip: float = SLIP) -> None:
        self.P, _, self.terminal = build_gridworld(LAYOUT, slip)
        self.cdf = np.cumsum(self.P, axis=2)
        self.observation_space = gym.spaces.Discrete(N_S)
        self.action_space = gym.spaces.Discrete(N_A)
        self.state = START

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[int, dict]:
        super().reset(seed=seed)  # seeds self.np_random
        self.state = START if options is None else int(options.get("start", START))
        return self.state, {}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        u = self.np_random.random()
        s2 = int(np.searchsorted(self.cdf[self.state, action], u, side="right"))
        cell = LAYOUT[s2 // 4][s2 % 4]
        reward = 1.0 if cell == "G" else -1.0 if cell == "P" else 0.0
        self.state = s2
        return s2, reward, bool(self.terminal[s2]), False, {}  # truncated is the TimeLimit wrapper's job


check_env(GridWorldEnv(), skip_render_check=True)
print("gymnasium.utils.env_checker.check_env: OK")
genv = gym.wrappers.TimeLimit(GridWorldEnv(), max_episode_steps=100)
obs, info = genv.reset(seed=SEED)
genv.action_space.seed(SEED)
n_term = n_trunc = 0
gym_returns = []
for _ in range(2_000):
    obs, _ = genv.reset()
    g, disc, done = 0.0, 1.0, False
    while not done:
        obs, r, terminated, truncated, _ = genv.step(genv.action_space.sample())
        g += disc * r
        disc *= GAMMA
        done = terminated or truncated
    n_term += terminated
    n_trunc += truncated and not terminated  # TimeLimit also sets truncated when the 100th step ends the episode
    gym_returns.append(g)
gym_returns_arr = np.array(gym_returns)
print(f"2,000 random episodes through gym.Env + TimeLimit(100): terminated {n_term}, cut off by the limit {n_trunc}; "
      f"mean G_0 = {gym_returns_arr.mean():.4f} +/- {1.96 * gym_returns_arr.std(ddof=1) / np.sqrt(2000):.4f}, "
      f"exact V(start) = {V_exact[START]:.4f}")
fl = gym.make("FrozenLake-v1")
print(f"FrozenLake-v1 exposes the same kind of table: env.unwrapped.P[0][1] (state 0, action down) = "
      f"{[(round(p, 4), s2, r, t) for p, s2, r, t in fl.unwrapped.P[0][1]]}")
print(f"FrozenLake-v1 spec: max_episode_steps {fl.spec.max_episode_steps}, reward_threshold {fl.spec.reward_threshold}")

# %%
# A time limit is not an end state: treating a cut-off episode as terminated biases every value estimate.
section("terminated versus truncated")
LIMIT = 5
trunc_rng = np.random.default_rng(SEED + 3)
env_t = GridWorld(P, LAYOUT, np.random.default_rng(SEED + 4))
cut, boot = np.empty(TRUNC_EPISODES), np.empty(TRUNC_EPISODES)
n_cut = 0
for i in range(TRUNC_EPISODES):
    s, done, g, disc, k = env_t.reset(START), False, 0.0, 1.0, 0
    while not done and k < LIMIT:
        s, r, done = env_t.step(int(trunc_rng.integers(N_A)))
        g += disc * r
        disc *= GAMMA
        k += 1
    truncated = not done
    n_cut += truncated
    cut[i] = g  # treats the time limit as if the world ended (value 0 after it)
    boot[i] = g + (disc * V_exact[s] if truncated else 0.0)  # bootstraps: the world goes on from s
print(f"time limit {LIMIT} steps: {n_cut} of {TRUNC_EPISODES} episodes truncated")
print(f"  cut-off returns (truncated treated as terminal): mean {cut.mean():.4f} "
      f"+/- {1.96 * cut.std(ddof=1) / np.sqrt(TRUNC_EPISODES):.4f}")
print(f"  bootstrapped at truncation, + gamma^k V(s_k):     mean {boot.mean():.4f} "
      f"+/- {1.96 * boot.std(ddof=1) / np.sqrt(TRUNC_EPISODES):.4f}")
print(f"  exact V(start) = {V_exact[START]:.4f}")

# %%
# Key plot: the exact value of the random policy, and the Monte Carlo error shrinking like 1/sqrt(N).
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4), dpi=120)
grid = V_exact.reshape(4, 4).copy()
im = ax0.imshow(np.where(WALLS.reshape(4, 4), np.nan, grid), cmap="RdBu", vmin=-1, vmax=1)
for s in range(N_S):
    r, c = divmod(s, 4)
    cell = LAYOUT[r][c]
    label = {"#": "wall", "G": "goal\n+1", "P": "pit\n-1"}.get(cell, f"{grid[r, c]:+.3f}")
    ax0.text(c, r, ("S " if cell == "S" else "") + label, ha="center", va="center", fontsize=8)
ax0.set(title=f"Random policy: the cell above the pit is worth least\n(slip {SLIP}, gamma {GAMMA})", xticks=[], yticks=[])
fig.colorbar(im, ax=ax0, fraction=0.046, label="value (expected discounted return)")
ns = np.array(CHECKPOINTS)
ax1.loglog(ns, mc_err, "o-", label="Monte Carlo: max error over 12 states")
ax1.loglog(ns, mc_err[0] * np.sqrt(ns[0] / ns), "--", color="gray", label=r"$\propto 1/\sqrt{N}$")
ax1.set(xlabel="episodes per start state, N (log scale)", ylabel="max |V_MC - V_exact| (log scale)",
        title="Monte Carlo converges to the linear solve")
ax1.legend(loc="best")
fig.tight_layout()
fig.savefig(IMG / "h1_1_value_mc_convergence.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {(IMG / 'h1_1_value_mc_convergence.png').relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Set SLIP = 0. Which values change most, and why does the state next to the pit change sign?
# - Set GAMMA = 0.99 and rerun. Why do the Monte Carlo estimates need more episodes for the same error?
# - Give every step a reward of -0.04 (build_gridworld's step_reward). What happens to V of the random policy?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
