# Answer key: J1.1 Experiment tracking

Lesson: [`lessons/J/j1_1_experiment_tracking.md`](../../../lessons/J/j1_1_experiment_tracking.md)

## Exercise 1 (by hand)

**Solution:**

(a) **Run P:** mean $\bar{s} = (0.861 + 0.874 + 0.869 + 0.880)/4 = 3.484/4 = 0.871$. Deviations: $-0.010$, $+0.003$,
$-0.002$, $+0.009$. Squares: $0.000100$, $0.000009$, $0.000004$, $0.000081$; sum $0.000194$. Divide by
$k - 1 = 3$: $0.0000647$. $\hat{\sigma} = \sqrt{0.0000647} = 0.0080$. $\mathrm{SE} = 0.0080/\sqrt{4} = 0.0040$.

**Run Q:** mean $3.500/4 = 0.875$. Deviations: $-0.009$, $-0.004$, $+0.003$, $+0.010$. Squares sum to
$0.000081 + 0.000016 + 0.000009 + 0.000100 = 0.000206$; $/3 = 0.0000687$; $\hat{\sigma} = 0.0083$;
$\mathrm{SE} = 0.0041$.

(b) $\delta = Q - P = (+0.005, -0.003, +0.009, +0.005)$. Mean $0.016/4 = 0.004$. Deviations $+0.001, -0.007, +0.005,
+0.001$; squares sum to $0.000076$; $/3 = 0.0000253$; standard deviation $0.0050$.

The raw means differ by $0.004$, about half of either run's own $\hat{\sigma}$ (0.008), so from the unpaired view
they look indistinguishable. The paired view is more informative: Q wins 3 of 4 folds, and the mean difference
(0.004) is about 0.8 standard deviations of the differences, or $0.004/(0.0050/\sqrt{4}) = 1.6$ standard errors.
That is suggestive, not convincing (a paired t-test with 3 degrees of freedom would give a p-value around 0.2;
A6.3a). Verdict: "Q is probably no worse and may be slightly better; with four folds I cannot claim it is better."
Either more folds or repeated CV with different splitter seeds would settle it.

(c) Need $1 - 0.98^m \ge 0.9$, so $0.98^m \le 0.1$. Take logs (both are negative, so the inequality flips when
dividing): $m \ln 0.98 \le \ln 0.1 \Rightarrow m \ge \ln 0.1 / \ln 0.98 = -2.3026 / -0.0202 = 113.97$. So **114
runs** ($1 - 0.98^{114} = 0.9001$; 113 runs give 0.8980).

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) both means correct | 1 |
| (a) both standard deviations with $k - 1$ (0.0080, 0.0083) | 2 |
| (a) both standard errors | 1 |
| (b) differences, their mean and standard deviation | 2 |
| (b) a verdict that uses the paired view and does not overclaim | 2 |
| (c) the log step with the inequality flipped, and 114 (rounded up) | 2 |

**Likely mistakes:**
- Dividing by $k$ instead of $k - 1$: gives 0.0070 and 0.0072. Small difference, wrong habit.
- Comparing the means against each run's standard deviation only, and missing that the folds are shared (paired).
- In (c), forgetting that $\ln 0.98 < 0$, so dividing by it flips the inequality, and getting "$m \le 114$".
- Rounding 113.97 down to 113, which does not reach 90%.

## Exercise 2 (code)

**Solution:** [`j1_1_experiment_tracking_ex2.py`](j1_1_experiment_tracking_ex2.py). It copies the lab's data, pipeline
and 20 configurations, logs them with the extended tracker, applies the rule to both stores and checks they agree.
Real output:

```text
(a) 20 runs; run-00 tags {'data_rows': '6400'}, metrics {'cv_auc_mean': 0.91, 'cv_auc_std': 0.0033, 'n_iter': 89.0}
(b) best run run-10 (0.9161 +/- 0.0032, 21 leaves)
    one-std rule picks run-01: 0.9139, params {'learning_rate': 0.2519, 'max_leaf_nodes': 19, 'min_samples_leaf': 34, 'l2_regularization': 0.0494}
(c) MLflow picks run-01 (0.9139, 19 leaves) from 3 eligible runs
both pick the same run: OK
~ elapsed: 39.2 s
```

The rule keeps the three runs whose mean is at least the best mean minus the best std, about 0.9129 (run-10, run-18
and run-01; run-06's 0.9130 is rounded, and its unrounded mean falls just below the unrounded floor). It picks the
one with 19 leaves over 21 and 33. Here the "simplest" run is barely simpler; the point is
the procedure: when the top of a leaderboard is a tie within noise, choose by a secondary property you care about
(model size, latency, fewer features) instead of by noise.

Key pieces of a full-marks solution:

- `log_metrics(dict, step)` writes one JSON line per metric; `set_tag` stores strings (MLflow tags are strings) and
  rewrites `meta.json` so a crash keeps the tags.
- `best_by_rule` filters FINISHED runs, computes the floor from the *best* run's mean and std, and breaks ties in leaf
  count by the higher mean.
- The MLflow half converts `params.max_leaf_nodes` from string to int before sorting. Sorting strings puts `"9"` after
  `"33"`.
- An `assert` that both picks match.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) `log_metrics` and `set_tag` work and survive a failed run | 2 |
| (a) `n_iter` and `data_rows` logged on every run | 1 |
| (b) rule implemented correctly (floor from the best run, FINISHED only, simplest by leaves) | 3 |
| (c) MLflow query with params converted to numbers | 2 |
| Assertion that both agree; seeds fixed; readable code with type hints | 2 |

**Likely mistakes:**
- Sorting `params.max_leaf_nodes` as strings in pandas.
- Using each candidate's own std for the floor instead of the best run's.
- Including the failed run (its metrics are missing) and crashing on a `KeyError`.
- Re-drawing the configs with a different generator, so run names no longer match the lab's store.

## Exercise 3 (think)

**Strong answer:** A checklist every run must log: parameters (all of them, including data filters), seed, git
commit and dirty flag (and the diff if dirty), library versions (or the lockfile hash), data snapshot id (J1.2), the
CV mean and std on the agreed folds, per-step curves, the model artifact, and the person. One shared MLflow server
backed by Postgres with artifacts in object storage, one experiment per question, runs never deleted by individuals
(an admin archives them), so the history includes failures. A run links to a pull request through a tag holding the
PR number, and the PR description links the run, so code review sees the evidence. Rule against test-score selection:
the test set lives in a separate location that only the final evaluation job reads, and `test_*` metrics may be
logged only on runs tagged `final=true`, one per decision, checked by a script in CI. Not tracked: scratch notebook
explorations under a time limit (say, a 2-minute run on a sample) because they clutter the store, raw datasets inside
the tracker (they go in the data store, referenced by id), and anything containing personal data or secrets (API
keys, user rows) in parameters or artifacts.

**Weak answer:** "Everyone should use MLflow and log their metrics, and we pick the model with the best test
accuracy."

**Why it is weak:** it names a tool instead of a policy, says nothing about context (commit, data, seed) so runs
cannot be rebuilt, chooses by test score (which turns the test set into a validation set), and has no rule about
deletion or failed runs.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Checklist includes context (commit, dirty flag, versions, seed, data id), not only params and metrics | 3 |
| Store, ownership and deletion policy | 2 |
| Run ↔ pull request link | 1 |
| A concrete, enforceable rule against choosing by test score | 2 |
| What not to track, with reasons (including privacy and secrets) | 2 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: standard deviation and standard error →
A6.1, A6.2; paired comparison → A6.3a; random search → B4.3; test-set discipline → B4.2, B4.3; run context and seeds →
A1.1, C2.3; data snapshot ids → J1.2.
