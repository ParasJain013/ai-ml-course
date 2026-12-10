# H1.1 Exercise 2 (answer key): Q from V, a fixed "right, else down" policy, exact versus Monte Carlo.
# Run: uv run python answers/lessons/H/h1_1_mdps_ex2.py   (CPU, about 5 s)
from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
SEED = 0
GAMMA = 0.9
LAYOUT = ("S...", ".#..", ".#P.", "...G")
MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0))  # 0 left, 1 down, 2 right, 3 up


# from labs/H/h1_1_mdps.py
def build_gridworld(layout: tuple[str, ...], slip: float, step_reward: float = 0.0
                    ) -> tuple[FloatArray, FloatArray, npt.NDArray[np.bool_]]:
    """Return P (S, A, S), R (S, A) expected reward, terminal (S,)."""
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


# from labs/H/h1_1_mdps.py
def policy_matrices(P: FloatArray, R: FloatArray, pi: FloatArray) -> tuple[FloatArray, FloatArray]:
    """P (S, A, S), R (S, A), pi (S, A) -> P^pi (S, S), R^pi (S,)."""
    return np.einsum("sa,sat->st", pi, P), np.sum(pi * R, axis=1)


def evaluate_policy_exact(P: FloatArray, R: FloatArray, pi: FloatArray, gamma: float) -> FloatArray:
    """V^pi (S,) by one linear solve."""
    P_pi, R_pi = policy_matrices(P, R, pi)
    return np.linalg.solve(np.eye(len(R_pi)) - gamma * P_pi, R_pi)


def q_from_v(P: FloatArray, R: FloatArray, V: FloatArray, gamma: float) -> FloatArray:
    """Q^pi (S, A) = R + gamma * sum_s' p(s'|s,a) V(s'). P (S, A, S), V (S,)."""
    return R + gamma * P @ V


# (a) Q from V, checked by averaging back over the policy
P, R, terminal = build_gridworld(LAYOUT, 0.2)
pi_random = np.full((16, 4), 0.25)
V = evaluate_policy_exact(P, R, pi_random, GAMMA)
Q = q_from_v(P, R, V, GAMMA)
live = P.sum(axis=(1, 2)) > 0
np.testing.assert_allclose((pi_random * Q).sum(axis=1)[live], V[live], atol=1e-12)
print(f"(a) Q shape {Q.shape}; sum_a pi(a|s) Q(s, a) = V(s) on all {live.sum()} live states: OK")
print(f"    Q(start, .) = {np.round(Q[0], 4).tolist()}, V(start) = {V[0]:.4f}")


# (b) "right if possible, otherwise down"
def right_else_down(layout: tuple[str, ...]) -> FloatArray:
    """Deterministic policy as pi (S, A): right unless the cell to the right is a wall or the edge, then down."""
    pi = np.zeros((16, 4))
    for s in range(16):
        r, c = divmod(s, 4)
        blocked = c == 3 or layout[r][c + 1] == "#"
        pi[s, 1 if blocked else 2] = 1.0
    return pi


pi_rd = right_else_down(LAYOUT)
print("(b) policy:", " | ".join("".join(ch if ch in "#GP" else ("v" if pi_rd[r * 4 + c, 1] else ">")
                                      for c, ch in enumerate(row)) for r, row in enumerate(LAYOUT)))
exact = {}
for slip in (0.0, 0.2, 0.5):
    P_s, R_s, term_s = build_gridworld(LAYOUT, slip)
    exact[slip] = evaluate_policy_exact(P_s, R_s, pi_rd, GAMMA)[0]
    print(f"    slip {slip}: V(start) exact = {exact[slip]:.4f}")

# (c) Monte Carlo with 2,000 episodes per slip value, 95% confidence interval
rng = np.random.default_rng(SEED)
for slip in (0.0, 0.2, 0.5):
    P_s, R_s, term_s = build_gridworld(LAYOUT, slip)
    cdf = np.cumsum(P_s, axis=2)
    policy = pi_rd.argmax(axis=1)
    returns = np.empty(2_000)
    for i in range(2_000):
        s, g, disc = 0, 0.0, 1.0
        for _ in range(1_000):  # a safety cap; every episode here ends long before it
            s2 = int(np.searchsorted(cdf[s, policy[s]], rng.random(), side="right"))
            g += disc * (1.0 if s2 == 15 else -1.0 if s2 == 10 else 0.0)
            disc *= GAMMA
            s = s2
            if term_s[s]:
                break
        returns[i] = g
    half = 1.96 * returns.std(ddof=1) / np.sqrt(len(returns))
    inside = abs(returns.mean() - exact[slip]) <= half + 1e-9  # + 1e-9: slip 0 has zero width, up to rounding
    print(f"(c) slip {slip}: MC {returns.mean():.4f} +/- {half:.4f}; exact {exact[slip]:.4f}; inside: {inside}")
