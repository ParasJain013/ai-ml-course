# P11 RL agent in Gymnasium

Part H · starts week 32 · due course week 33 · GPU: helpful (only for running more seeds in a free session; the CPU
default works) · ~4 h of project time

## The goal

Build two reinforcement-learning agents and an evaluation harness that judges them honestly. First a tabular Q-learning
agent on a small toy-text environment, measured against the exact optimum you can compute with value iteration. Then a
deep agent, DQN (H1.4) or PPO (H2.2), written by you, on CartPole or LunarLander, with learning curves over at least 5
seeds, a greedy evaluation over 100 episodes per seed against a "solved" threshold you state in advance, one ablation of
the design choice that matters for your method, and a comparison with `stable-baselines3` under matched settings. The
question the project answers: *does my agent work, how reliably across seeds, and which part of it is responsible?*

## Why it matters for the job

RL results are notoriously easy to overclaim: one lucky seed, an evaluation with exploration still on, a training curve
read as a test score, a reference implementation with different settings. An interviewer who reads this project learns
whether you can separate training from evaluation, report variance, design an ablation, and debug a training run that
silently fails (C4.3). The same habits carry over to RLHF (H2.3) and to evaluating any system whose outputs change its own
data. It is also a compact portfolio piece: an interviewer can run your harness in a minute and see the seed bands.

## Data

There is no dataset: the data are the agent's own experience. Environments (Gymnasium, pinned version in
`pyproject.toml`; ids and version suffixes change between releases, VERIFY (as of 2026-12)):

- **M1, tabular:** `FrozenLake-v1` with `is_slippery=True` (default choice; optimum within 100 steps 0.740, from H1.2) or
  `Taxi-v4` (optimum mean return 7.93, from H1.3). Both expose their model as `env.unwrapped.P`, so you can compute the
  exact optimum and, if you like, the exact value of your greedy policy.
- **M2, deep:** `CartPole-v1` (500-step limit; Gymnasium's `spec.reward_threshold` is 475) or `LunarLander-v3`
  (needs `uv sync --group box2d`; Box2D has needed SWIG and build tools on Windows, so prefer Colab or Kaggle for it;
  threshold 200 in `spec`). Read the threshold from `env.spec.reward_threshold` and write it in your README *before* you
  train.

Save only results (CSV of per-episode returns per seed, evaluation tables, plots) under `my-work/P11/results/`. Never
commit model weights or checkpoints; keep them under `data/p11/` if you keep them at all.

## Milestones

| Milestone | Week | Deliverable | Hours |
|---|---|---|---|
| M1 Tabular agent and evaluation harness | 32 | `harness.py` (train for a seed, greedy evaluation over 100 episodes with exploration off, curves over ≥ 5 seeds); `tabular.py`; the tabular result next to the value-iteration optimum; the deep-RL target and its "solved" threshold written in `README.md` | 1.5 |
| M2 Deep agent, ablation and comparison (due) | 33 | `dqn.py` or `ppo.py` using the same harness; curves over ≥ 5 seeds; the 100-episode evaluation per seed; one ablation; the `stable-baselines3` comparison; `README.md` report and `AGENT_CARD.md` | 2.5 |

Commit after each milestone.

## Requirements

1. **One harness for everything.** `train(agent_config, seed) -> (agent, per-episode training returns)` and
   `evaluate(agent, n_episodes, seed) -> returns`, used by both agents. Evaluation is greedy (epsilon 0 for DQN and
   Q-learning; the most probable action, or a stated sampling rule, for PPO), never updates the agent, and uses
   environment seeds disjoint from training.
2. **Seeds.** At least 5 seeds for every curve and every number in a table. Seed NumPy, PyTorch, the environment
   (`env.reset(seed=...)` once per run) and the action space if you sample from it. Report mean, standard deviation and the
   per-seed values.
3. **Curves.** Training return against environment steps (deep) or episodes (tabular), mean with a shaded band over seeds,
   and the greedy evaluation every fixed number of steps, on the same plot or beside it. Axis labels with units, a title
   that states the takeaway (STYLE_GUIDE §4).
4. **M1 result against the optimum.** The tabular agent's greedy success rate (or mean return) per seed next to the exact
   optimum from value iteration. If your agent is below it, say how far and why (exploration schedule, step size,
   episodes).
5. **Terminated versus truncated.** Bootstrapping stops only on `terminated`. State in the README where your code
   handles each.
6. **The deep agent is your code**: your H1.4 DQN or H2.2 PPO, adapted, not `stable-baselines3`.
7. **A stated threshold.** Before training, write the "solved" criterion: the threshold (from `env.spec`) and the rule
   (for example, mean greedy return over 100 episodes ≥ threshold, for at least 4 of 5 seeds). Report how many seeds meet
   it. Not meeting it at your compute budget is an acceptable result if it is reported honestly.
8. **One ablation that matters for your method:** for DQN, remove the replay buffer *or* the target network; for PPO,
   remove the clipping *or* set GAE $\lambda$ to 0 and to 1. Same seeds, same budget, curves and the evaluation table.
   Explain the result with the mechanism from the lesson, including what the predicted values or the approximate KL did.
9. **Reference comparison.** `stable-baselines3` (DQN or PPO) with settings matched to yours (network size, learning rate,
   batch size, buffer or rollout size, target update interval or clip range, exploration schedule), same number of seeds
   and steps. Show both on one plot and say whether your mean curve lies within the seed band of the reference. List
   any setting you could not match.
10. **A debugging log.** A short section in the README: what failed first, how you noticed (which curve or number), what you
    checked (C4.3), and what fixed it.
11. **Compute.** Hardware, wall-clock time per seed, and environment steps per second.
12. **Agent card** (`[RAI]`, adapted from STYLE_GUIDE 6.10): what the agent is for (a benchmark, not a controller for
    real hardware), the environment and its version, the reward and what it does *not* capture, evaluation protocol and
    results, known limitations (seed sensitivity, the gap between the simulator and any real system, what happens
    outside the training distribution of start states), and one way the reward could be gamed if this setup were used for
    a real task (preview of H2.4).

## Deliverables

In `my-work/P11/`:

- `harness.py`, `tabular.py`, and `dqn.py` or `ppo.py`; a `run_all.py` (or a documented command list) that reproduces every
  number and plot
- `results/`: per-seed CSVs of training returns and evaluation returns; `curves_tabular.png`, `curves_deep.png`,
  `ablation.png`, `vs_sb3.png`
- `README.md`: the setup, the stated threshold, the M1 table against the optimum, the M2 curves and evaluation table, the
  ablation, the reference comparison, the debugging log, compute, and an honest "limits of this result" paragraph
- `AGENT_CARD.md`
- No weights, checkpoints or downloaded data in git.

## How it is graded

The rubric and scoring guide are in `answers/projects/P11/REFERENCE.md`. Criteria and weights:

| Criterion | Weight |
|---|---|
| Harness: training and greedy evaluation separate, seeds, disjoint evaluation seeds | 15 |
| Tabular agent against the exact optimum, with explanation | 10 |
| Deep agent: correct implementation (targets, terminated/truncated, the method's key parts) | 20 |
| Curves over ≥ 5 seeds and a 100-episode evaluation against a threshold stated in advance | 15 |
| Ablation with a mechanism-level explanation | 15 |
| `stable-baselines3` comparison under matched settings | 10 |
| README honesty (debugging log, compute, limits) and agent card | 15 |

Pass ≥ 70%.

## Stretch goals

- Do both deep agents (DQN and PPO) on the same environment with the same harness, and compare sample efficiency (return
  against environment steps) and wall-clock time.
- LunarLander with your agent on a free Colab or Kaggle CPU session, 5 seeds of at least 500,000 steps.
- Double DQN or a dueling head (DQN path), or advantage normalization and learning-rate annealing switched off one at a
  time (PPO path), each as a second ablation.
- Robustness: evaluate your CartPole agent with a changed pole length or a heavier cart (edit `env.unwrapped` parameters)
  and report how quickly performance falls off.

## Topics used

H1.1, H1.2, H1.3, H1.4, H2.1, H2.2, A6.2, B1.1, C2.3, C4.3, B4.6
