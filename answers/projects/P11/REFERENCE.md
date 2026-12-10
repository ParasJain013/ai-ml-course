# P11 reference notes and rubric

Brief: [`projects/P11/BRIEF.md`](../../../projects/P11/BRIEF.md). These notes are for the reviewer. The learner chooses
the environments, the deep method (DQN or PPO) and the compute, so there is no single right number; the review checks
that evaluation is separate from training, that variance is reported, that the ablation and the reference comparison are
fair, and that the conclusions follow from the evidence. There is no separate reference script: the reference numbers
below come from real runs of course code that already does most of the project at small scale, and are for
plausibility, not equality:

- **M1 harness:** [`answers/lessons/H/h1_3_q_learning_ex2.py`](../../lessons/H/h1_3_q_learning_ex2.py) (5 seeds, greedy
  evaluation on disjoint seeds, curves against the ceiling).
- **M2, DQN path:** [`labs/H/h1_4_dqn.py`](../../../labs/H/h1_4_dqn.py) (4 variants including both ablations, 3 seeds,
  25,000 steps, SB3 comparison) and [`answers/lessons/H/h1_4_dqn_ex2.py`](../../lessons/H/h1_4_dqn_ex2.py) (target-update
  rules). The PPO path's numbers come from H2.2's lab (week 33).

## What a strong submission looks like

- **One harness, two agents.** `train(config, seed)` and `evaluate(agent, n, seed)` shared by the tabular and the deep
  agent; evaluation greedy, no updates, its own environment instance, seeds from a range disjoint from training (e.g.
  training seeds 0–4, evaluation seeds 10,000+).
- **M1 against the optimum.** FrozenLake slippery: the exact optimum within 100 steps is **0.740** (H1.2). A tuned
  Q-learning agent gets the greedy policy to 0.72–0.74 on most seeds; in the H1.3 exercise, decaying ε (1 → 0.05) gave
  0.725 ± 0.039 over 5 seeds (1,000 held-out episodes each), optimistic initialization with ε = 0 gave 0.744 ± 0.015, and
  zero init with ε = 0 gave 0.130 ± 0.111. Taxi-v4: optimum mean return **7.93**; H1.3's agent's exact values were
  7.20–7.88 per seed. Strong submissions also evaluate the learned greedy policy *exactly* with the model (H1.1 linear
  solve) and explain that 100 episodes give about ±0.09 at p = 0.7, so "0.78 > 0.74" over 100 episodes is noise, not a
  better-than-optimal agent.
- **A threshold and rule written before training**, read from `env.spec.reward_threshold` (CartPole-v1: 475;
  LunarLander-v3: 200), e.g. "mean greedy return over 100 episodes ≥ 475 for at least 4 of 5 seeds".
- **A correct deep agent.** DQN: target `r + gamma * (1 - terminated) * max_a' Q_target(s', a')` under `no_grad`;
  `truncated` bootstraps; `gather` with shape `(B, 1)`; target network updated on a schedule; Huber loss; ε schedule;
  learning starts after a warm-up. PPO: see H2.2's key.
- **Curves over ≥ 5 seeds** with bands, training return and periodic greedy evaluation, plus the 100-episode evaluation
  table per seed. Honest outcome at CPU budgets: DQN on CartPole often does **not** meet 475 for most seeds within
  25,000–100,000 steps, and rises and falls. At 25,000 steps the lab's DQN reached training returns of about 175–225
  (mean of 3 seeds) and final greedy evaluations of 105–272 per seed; none solved it. A submission that reports "not
  solved at this budget, 1 of 5 seeds above threshold" with curves gets full marks for honesty; one that reports the best
  checkpoint of the best seed does not.
- **An ablation explained by mechanism**, with the predicted values plotted, not just the return. Reference results
  (lab, 3 seeds, 25k steps): removing **replay** halves the return (naive online ≈ 150 against ≈ 280 with replay at 25k);
  removing the **target network** does not lower the return at this budget but makes the mean predicted Q on fixed probe
  states overshoot the largest possible discounted return (99.3 for γ = 0.99) to 220–250 before falling back, while
  with a target network it rises slowly to about 39, below the 65–95 actually received. A strong submission reports this
  kind of value-level evidence and does not claim a return difference that the seed bands cover.
- **SB3 matched.** Same network (`net_arch`), learning rate, buffer, batch, `learning_starts`, `train_freq=1`,
  `gradient_steps=1`, `target_update_interval`, the ε schedule converted to `exploration_fraction` of *SB3's* total steps,
  `max_grad_norm`, same seeds and steps. Reference: the lab's mean curves were within the sum of the two seed std bands at
  14 of 15 checkpoints over 15,000 steps (ours 75.0, 190.0, 224.1 against SB3 65.1, 190.4, 190.9 at 5k/10k/15k). A strong
  submission lists every mismatch it could not remove (e.g., SB3's Huber default, its own ε rounding).
- **A debugging log** that names a real failure and the signal that found it (e.g., "predicted Q reached 1,000, far above the bound of 100: the
  target copy sat inside the update loop and ran every step, so there was in effect no target network").
- **Compute**: hardware, wall-clock per seed, environment steps per second. Reference: on the course laptop the lab
  trains 12 small agents together at about 180 environment steps per second each (12 × 25,000 steps in 138 s), and SB3 takes about 2.2 ms
  per step (3 × 15,000 steps in 97 s).
- **Agent card** with the reward's blind spots (CartPole's reward says nothing about cart position drift or effort;
  LunarLander's shaped reward can be farmed by hovering), the start-state distribution, and seed sensitivity.

## Rubric

| Criterion | Weight | Full marks | Partial | Zero |
|---|---|---|---|---|
| Harness | 15 | Shared train/evaluate; greedy, no updates, separate env instance, disjoint seeds; all RNGs seeded | Evaluation correct but seeds overlap training, or ε left at its floor | Training returns reported as performance |
| Tabular agent against the optimum | 10 | Per-seed greedy result next to the exact VI optimum; interval or exact evaluation; gap explained | Optimum shown but no interval, or gap unexplained | No optimum |
| Deep agent correctness | 20 | Targets, terminated/truncated, target net or clipping, shapes, ε schedule all correct and visible in code | One bug that does not invalidate results (e.g. truncation treated as terminal, said in limits) | Key part missing or wrong (no target, wrong sign, eval with exploration) |
| Curves and threshold | 15 | ≥ 5 seeds with bands; periodic greedy eval; 100-episode table per seed; threshold and rule stated before; seeds meeting it counted | < 5 seeds or threshold chosen after seeing results | One seed, or the best checkpoint presented as the result |
| Ablation | 15 | Same seeds and budget; curves and table; mechanism-level explanation with predicted values or approximate KL | Ablation run but explained only by the return, or a ranking claimed inside the seed bands | No ablation |
| SB3 comparison | 10 | All settings matched or mismatches listed; same seeds and steps; one plot; within-band statement | Defaults left unmatched (`train_freq` 4, `target_update_interval` 10,000) without comment | Missing |
| README honesty and agent card | 15 | Debugging log with a real failure, compute, limits; agent card with reward blind spots and a gaming example | Thin log or generic card | Missing |

Pass ≥ 70%.

## Common mistakes and how to spot them in a review

- **Evaluation with exploration on** (ε at 0.05 during "evaluation"), or reusing training episodes as evaluation. Look for
  the ε used in `evaluate` and whether it calls the update.
- **Overlapping seeds** between training and evaluation (`env.reset(seed=seed)` with the same `seed` in both).
- **`done = terminated or truncated` in the target.** Search for it. On CartPole it makes the 500-step cut-off look like a
  failure.
- **Shape broadcasting:** `pred` of shape `(B, 1)` minus `y` of shape `(B,)` gives `(B, B)`; the loss still decreases.
  Ask for the asserted shapes.
- **Target network never updated, or updated every step** (`load_state_dict` inside the update loop): check the
  condition.
- **SB3 with defaults** (`train_freq=4`, `target_update_interval=10_000`, `exploration_fraction=0.1` of total steps):
  then the comparison says nothing about the learner's code.
- **Claiming a win from 1–3 seeds**, or from a difference the bands cover. Ask for the per-seed values.
- **Calling a run "solved" from the training curve** or from a 10-episode evaluation.
- **Weights committed** (`*.pt`, `*.zip` from SB3's `model.save`): check `git ls-files`.

## Production questions to ask in the review

- Your agent's greedy return varies from 100 to 270 across seeds. If this were a controller you had to ship, how would
  you choose and validate the one you ship, and what would you monitor?
- The simulator is not the real system. What would you randomize in training, and how would you test the gap before
  deployment?
- How would you evaluate a new policy using only logs from the old one, and what do you need to have logged?
- Where could this reward be gamed if it were used for a real task, and how would you notice?
- Your SB3 comparison matched within bands. What would you do if it had not, and how would you find the difference?
