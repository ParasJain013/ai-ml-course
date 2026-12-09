# J1.1 Experiment tracking

**Core** · Part J, week J1 (course week 28) · ~1.5 h · Lab:
[`labs/J/j1_1_experiment_tracking.py`](../../labs/J/j1_1_experiment_tracking.py)

## Why it matters

Three weeks into a project you have a model with a test AUC of 0.922 and no idea which learning rate, which data
filter or which commit produced it. The notebook cell that trained it has been re-run since. This happens on most
teams that do not track runs, and it costs more than lost time: you cannot reproduce the model, cannot explain why it
beat the last one, and cannot rebuild it after a library upgrade. **Experiment tracking** records every training run
(its inputs, its numbers and its outputs) so that any result can be found, compared and rebuilt. Every later part of
the course assumes it: P9 compares fine-tunes as tracked runs, J1.2 registers tracked runs as model versions, and the
J2.3 CI gate compares a candidate run against the registry's current model.

## Prerequisite check

- Can you explain why the mean of k fold scores comes with a spread, and what a standard error is? If not, revisit
  [B4.3](../B/b4_3_cross_validation_tuning.md) and [A6.2](../A/a6_2_confidence_intervals_bootstrap.md).
- Do you know what random search over hyperparameters is, and why it samples learning rates on a log scale? If not,
  revisit [B4.3](../B/b4_3_cross_validation_tuning.md).
- Can you name every source of randomness in a training run (data split, fold assignment, model initialization,
  sampling)? If not, revisit [A1.1](../A/a1_1_lab_workflow.md) and
  [C2.3](../C/c2_3_saving_reproducibility_devices.md).
- Can you build a scikit-learn `Pipeline` that takes a raw dataframe? If not, revisit
  [B1.3](../B/b1_3_feature_engineering.md).
- Do you know what histogram gradient boosting's `learning_rate`, `max_leaf_nodes` and early stopping do? If not,
  revisit [B3.3](../B/b3_3_gradient_boosting.md).

## Intuition

A **run** is one execution of your training code with one configuration. Tracking a run means writing down four
things while it happens:

1. **Parameters:** every input you chose (learning rate, tree size, data filter, seed). Written once, at the start.
2. **Metrics:** the numbers it produced. Some are a single final value (cross-validated AUC); some are a series over
   training steps (validation loss per boosting iteration), so you can see *how* it got there.
3. **Artifacts:** files it produced: the fitted model, plots, the predictions on the validation set.
4. **Context:** what you did not choose but which still changes the result: the git commit of the code, whether the
   working tree had uncommitted changes, the Python and library versions, the machine.

With those four things, two questions become answerable from data instead of memory: *which run is best?* (sort by a
metric) and *how do I get it back?* (same commit, same parameters, same seed, same library versions).

> **Bridge:** a run record is a CI build record: inputs, commit, logs and the produced artifact, kept by the system
> rather than in someone's head. **Where it breaks:** a CI system cares whether the build passed and keeps the latest
> one. Experiment tracking keeps *every* run, including the failed and the bad ones, and the question is comparative:
> "which inputs caused the better number?" A failed run is useful too: it tells you which region of the search space
> not to try again.

**Comparing runs is a statistics problem, not a sort.** Sorting 20 runs by mean CV AUC always produces a rank 1. If
rank 1 and rank 2 differ by less than the fold-to-fold spread, the ordering is mostly noise from which rows landed in
which fold. So a tracker records the spread with the mean, and you read the leaderboard with error bars.

**Reproducibility is a property you test, not one you assume.** Re-run the best configuration and check the metric
comes back identical (same machine) or within a stated tolerance (different hardware, where floating-point sums can
come out in a different order). If it does not, something is not recorded: an unseeded split, a data file that
changed, a library that was upgraded.

**MLflow** is the open-source tracker this course uses. It has the same four ideas: `log_params`, `log_metric` (with a
`step`), `log_artifact` and tags for context, stored in a database (here a SQLite file) with files next to it, plus
a web UI to browse and compare runs and a search API to query them from code.

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $k$ | number of cross-validation folds | int |
| $s_j$ | the score (here ROC AUC) of a run on fold $j$ | scalar in $[0, 1]$ |
| $\bar{s}$ | the run's mean CV score, $\frac{1}{k}\sum_{j=1}^{k} s_j$ | scalar |
| $\hat{\sigma}$ | the sample standard deviation of the fold scores | scalar |
| $\mathrm{SE}$ | the standard error of $\bar{s}$, $\hat{\sigma}/\sqrt{k}$ | scalar |
| $\delta_j$ | the difference between two runs on the same fold, $s^{B}_j - s^{A}_j$ | scalar |
| $q$ | the share of the search space that counts as "good" (the top $q$) | in $(0, 1)$ |
| $m$ | the number of random-search runs | int |

**Mean and spread of one run.** The sample standard deviation uses $k - 1$ in the denominator because the mean was
estimated from the same $k$ numbers (A6.1):

$$\hat{\sigma} = \sqrt{\frac{1}{k-1}\sum_{j=1}^{k}(s_j - \bar{s})^2}, \qquad \mathrm{SE} = \frac{\hat{\sigma}}{\sqrt{k}}.$$

The standard error is how much $\bar{s}$ would move if you re-drew the folds. It is only a rough guide here: the $k$
fold scores are not independent (every training set shares most of its rows with the others), so the true
uncertainty is larger than the formula says. Treat a gap smaller than one $\hat{\sigma}$ as "not distinguishable".

**Comparing two runs fairly.** If both runs used the *same* folds (same `random_state` on the splitter), compare them
fold by fold. The per-fold difference $\delta_j$ removes the part of the noise that comes from a fold being easy or
hard for both. That is a paired comparison (A6.3a): look at the mean and the spread of the $\delta_j$, not of the raw
scores. This is a reason to fix the splitter's seed across a whole sweep.

**How many random runs?** Suppose the top $q$ of the search space is "good enough" and each random-search draw lands
there with probability $q$, independently. A draw misses with probability $1 - q$; all $m$ miss with probability
$(1 - q)^m$; so

$$P(\text{at least one of } m \text{ draws is in the top } q) = 1 - (1 - q)^m.$$

This is why random search with a few dozen runs works (Bergstra and Bengio, 2012): it does not depend on how many
hyperparameters there are, only on how large the good region is.

## Worked example by hand

Three runs, three folds each, the same folds for all three:

| Run | Fold 1 | Fold 2 | Fold 3 |
|---|---|---|---|
| A | 0.912 | 0.905 | 0.918 |
| B | 0.915 | 0.903 | 0.922 |
| C | 0.890 | 0.887 | 0.896 |

**Run A.** Mean $\bar{s} = (0.912 + 0.905 + 0.918)/3 = 2.735/3 = 0.9117$. Deviations from the unrounded mean $0.91167$:
$+0.00033$, $-0.00667$, $+0.00633$. Squares: $0.00000011$, $0.0000445$, $0.0000401$; sum $0.0000847$. Divide by $k - 1 = 2$:
$0.0000424$. Square root: $\hat{\sigma} = 0.0065$. Standard error $0.0065/\sqrt{3} = 0.0065/1.732 = 0.0038$.

**Run B** the same way: mean $2.740/3 = 0.9133$, $\hat{\sigma} = 0.0096$. **Run C:** mean $0.8910$,
$\hat{\sigma} = 0.0046$.

**Is B better than A?** B's mean is higher by $0.0017$. Fold by fold: $\delta = (0.915 - 0.912,\ 0.903 - 0.905,\
0.922 - 0.918) = (+0.003, -0.002, +0.004)$. Mean $0.0017$, standard deviation $0.0032$. B loses one fold of three, and
the average gap is about half its own spread. You cannot call B the winner. **Is A better than C?** Every fold is
higher by 0.022 or more, against spreads under 0.01. Yes, clearly.

**How many runs?** If the top 5% of configurations is good enough ($q = 0.05$): with $m = 20$ runs,
$1 - 0.95^{20} = 1 - 0.3585 = 0.6415$; with $m = 60$, $1 - 0.95^{60} = 0.9539$. Twenty runs give about a two-in-three
chance of finding one; sixty give about 95%.

```text
== worked example by hand ==
run A: folds [0.912, 0.905, 0.918] -> mean 0.9117, std 0.0065, standard error 0.0038
run B: folds [0.915, 0.903, 0.922] -> mean 0.9133, std 0.0096, standard error 0.0055
run C: folds [0.89, 0.887, 0.896] -> mean 0.8910, std 0.0046, standard error 0.0026
B - A per fold: [0.003, -0.002, 0.004] -> mean 0.0017, std 0.0032: B wins 2 folds of 3, by a mean margin smaller than the margins' spread
P(at least one of 20 random configs lands in the top 5% of the space) = 1 - 0.95^20 = 0.6415
P(at least one of 60 random configs lands in the top 5% of the space) = 1 - 0.95^60 = 0.9539
```

## Key plot

![Twenty runs sorted by mean 3-fold CV AUC with one-standard-deviation error bars; the best run's band from 0.913 to 0.919 contains the means of ranks 1 to 3, and the error bars of almost every run overlap the band; the title says 3 of 20 runs sit within one std of the best, so rank 1 is not a clear winner](img/j1_1_runs_ranked.png)

The means fall smoothly from 0.916 to 0.908, and the error bars overlap heavily. Ranks 2 and 3 are inside the best
run's band. A leaderboard without error bars would hide this.

## From scratch in Python

**The data and the training function.** UCI Adult again (B4.1, B4.6; P2's default dataset), a stratified sample of
8,000 rows. 20% is held out as a test set and touched once, at the very end; the sweep uses 3-fold cross-validation on
the other 6,400 rows. Every run calls one function, `train_eval(cfg)`: a pipeline (ordinal-encode the seven
categorical columns, then `HistGradientBoostingClassifier` with early stopping), cross-validated for AUC, then fitted
on all training rows to get the per-iteration validation loss and a model to save. `sample_config` draws a random
configuration (B4.3): learning rate log-uniform in $[0.01, 0.3]$, `max_leaf_nodes` in 4–64, `min_samples_leaf` in
5–100, the L2 penalty log-uniform in $[10^{-3}, 10]$.

```text
== data ==
UCI Adult: 8,000 rows used, 12 features (5 numeric, 7 categorical), positive rate 0.239
train (6400, 12) for the sweep (cross-validated), test (1600, 12) held out until the end
```

```text
== the training function every run calls ==
20 configs drawn; first: {'learning_rate': 0.057, 'max_leaf_nodes': 50, 'min_samples_leaf': 96, 'l2_regularization': 0.0038}
config 0: CV AUC 0.9100 +/- 0.0033 over 3 folds, 89 boosting iterations before early stopping
~ one train_eval: 1.3 s
```

**A tracker in about 50 lines.** A run is a folder, `runs/<run_id>/`, with four files:

- `meta.json`: run id, name, seed, git commit, a dirty-tree flag (`git status --porcelain` printed anything), Python
  and library versions, status (`RUNNING`, then `FINISHED` or `FAILED`), start and end times, and the error if any.
- `params.json`: the configuration.
- `metrics.jsonl`: one JSON line per `log_metric(name, value, step)`, appended. Appending is cheap and survives a
  crash halfway through training: every line written before the crash is still there.
- `artifacts/`: copies of files such as the validation-curve plot.

`Run` is a context manager (a Python `with` block, like a `try/finally`). `__enter__` creates the folder and writes
the context; `__exit__` always runs, sets the status from whether an exception happened, and returns `True` to
swallow the exception so the sweep continues. That last choice is deliberate for a sweep, where one bad configuration
should not stop the other nineteen. In a single training script you would let it raise. `compare(runs, metric)` reads
every folder back, keeps the finished runs, and prints them sorted by the last logged value of the metric.

The lab runs the 20 configurations, plus one deliberately broken one (`max_leaf_nodes = 1`, which scikit-learn
rejects):

```text
== from scratch: a run tracker ==
~ 21 runs in 36 s
21 run folders: {'FINISHED': 20, 'FAILED': 1}
the failed run kept its params and its error: ValueError: All the 3 fits failed.
each run records: ['end', 'error', 'git_commit', 'git_dirty', 'libs', 'name', 'python', 'run_id', 'seed', 'start', 'status']
~ commit cc1babb211, dirty tree: True, python 3.12.15, scikit-learn 1.9.1
rank    name  cv_auc_mean     std  params
   1  run-10       0.9161  0.0032  {'learning_rate': 0.0578, 'max_leaf_nodes': 21, 'min_samples_leaf': 16, 'l2_regularization': 0.3119}
   2  run-18       0.9140  0.0019  {'learning_rate': 0.0192, 'max_leaf_nodes': 33, 'min_samples_leaf': 12, 'l2_regularization': 2.6358}
   3  run-01       0.9139  0.0045  {'learning_rate': 0.2519, 'max_leaf_nodes': 19, 'min_samples_leaf': 34, 'l2_regularization': 0.0494}
   4  run-06       0.9130  0.0025  {'learning_rate': 0.02, 'max_leaf_nodes': 34, 'min_samples_leaf': 30, 'l2_regularization': 1.0034}
   5  run-08       0.9129  0.0016  {'learning_rate': 0.2633, 'max_leaf_nodes': 9, 'min_samples_leaf': 74, 'l2_regularization': 0.1462}
```

Read the table the way the worked example taught. The top five span 0.0032 of AUC, about one standard deviation of
the best run. Their configurations are very different: learning rates from 0.02 to 0.26, trees from 9 to 34 leaves.
That is a common result for gradient boosting on tabular data: many configurations are about equally good, and a slow
learning rate with more iterations (early stopping picks the count) roughly trades off against a fast one with fewer.

The dirty-tree flag is `True` on the author's machine because files were uncommitted while the lab ran. On a real
project, a run from a dirty tree cannot be rebuilt from its commit alone; either commit before an important run or
also save the diff (`git diff > artifacts/patch.diff`).

## With MLflow

The same 20 configurations, logged to MLflow. The store is a SQLite file, `outputs/j1_1/mlflow.db`, with artifacts in
`outputs/j1_1/mlartifacts/` (both gitignored). The calls map one to one onto the tracker above:

| From scratch | MLflow |
|---|---|
| `with Run(...)` | `with mlflow.start_run(run_name=...)` |
| `run.log_params(cfg)` | `mlflow.log_params(cfg)` |
| `meta.json` context | `mlflow.set_tags(...)`; MLflow adds the source file, user and start time itself |
| `run.log_metric(name, v, step)` | `mlflow.log_metric(name, v, step=step)`; a whole curve at once with `MlflowClient().log_batch` |
| `run.log_artifact(path)` | `mlflow.log_artifact(path)` |
| a pickled model | `mlflow.sklearn.log_model(pipe, name="model", ...)` |
| `compare(runs, metric)` | `mlflow.search_runs(order_by=["metrics.cv_auc_mean DESC"])` |

Two details from the run. First, `log_model` without `pip_requirements` spends several seconds per run working out the
environment (it runs `uv export` on this project); passing the requirements explicitly makes it fast. Second, MLflow
3 saves scikit-learn models with **skops** instead of plain pickle. Loading a pickle can execute arbitrary code, so
a model file from an untrusted source is a security hole. skops refuses to save or load object types it has not been
told to trust, and the lab passes `skops_trusted_types` naming exactly the three types this pipeline needs, because
we wrote these files ourselves (VERIFY (as of 2026-12): MLflow's default serialization format and this parameter's
name).

```text
== with MLflow: the same sweep ==
~ 20 MLflow runs in 50 s
every config gave bit-identical fold scores in both sweeps: 20/20
mlflow.search_runs -> 20 rows; top 5:
tags.mlflow.runName  metrics.cv_auc_mean  metrics.cv_auc_std params.learning_rate params.max_leaf_nodes
             run-10               0.9161              0.0032               0.0578                    21
             run-18               0.9140              0.0019               0.0192                    33
             run-01               0.9139              0.0045               0.2519                    19
             run-06               0.9130              0.0025                 0.02                    34
             run-08               0.9129              0.0016               0.2633                     9
matches MLflow: OK (same top 5, same scores)
runs that stopped before 50 iterations (filter 'metrics.n_iter < 50'): 4
```

The second sweep is itself a reproducibility check: 20 configurations trained twice gave bit-identical fold scores.
`search_runs` returns a pandas dataframe with one column per parameter (`params.*`, stored as strings), metric
(`metrics.*`, the last value logged) and tag (`tags.*`). It also accepts a SQL-like `filter_string`, as in the last
line. Note that parameters are strings: filter with `params.max_leaf_nodes = '21'`, and convert back to numbers before
you reuse them.

**Reload the best model and look at the test set once.** MLflow 3 gives each logged model its own id (a "logged
model"); `search_logged_models` finds the one a run produced, and `mlflow.sklearn.load_model` rebuilds the pipeline:

```text
== reload the best model and score the test set once ==
best run run-10: CV AUC 0.9161; reloaded model's test AUC 0.9221 on 1,600 rows
reloaded predictions identical to the in-memory pipeline: True
its val_loss history has 92 steps: first 0.5500, last 0.2835
```

The test AUC (0.922) is a little higher than the CV mean (0.916). That is expected: the final model trains on all
6,400 rows rather than two-thirds of them, and 1,600 test rows have their own sampling noise (B4.3). The test number
is reported, never used to choose: choosing by test score turns the test set into a validation set (B4.2).

**The reproducibility test.** Train the best configuration twice with every seed fixed, then twice with the seeds left
out (`random_state=None` on the fold splitter and on the early-stopping split):

```text
== reproducibility test ==
seeded: 0.916124 and 0.916124 -> identical
~ unseeded: 0.914047 and 0.914387 (differ by 0.0003)
without seeds the folds and the early-stopping split change every run, so two 'identical' runs disagree
```

The unseeded difference is small here, but it is the same size as the gaps between ranks 3 and 5 in the leaderboard.
Without seeds you cannot tell a better configuration from a luckier split.

To browse the runs, run `uv run mlflow ui --backend-store-uri sqlite:///outputs/j1_1/mlflow.db` and open
http://127.0.0.1:5000. Tick several runs and press Compare to see a parallel-coordinates plot of parameters against
the metric, and each run's `val_loss` curve.

## In practice

- **When to use it:** for every training run you might want to compare or rebuild, which in practice means every run
  outside a scratch notebook. Start tracking on day one of a project; reconstructing history later does not work.
- **Failure modes:**
  - *Tracking only the winners.* You lose the evidence of what did not work, and the search looks better than it was.
    Notice it when the run count is suspiciously small.
  - *A dirty tree.* The commit hash points to code that did not produce the run. Notice it from the `git_dirty` tag;
    commit first, or log the diff.
  - *Choosing by the test metric.* If `metrics.test_auc` exists on every run, someone will sort by it. Log test
    metrics only for the run you finally report.
  - *Unseeded randomness.* Re-running the "best" configuration gives a different number. The reproducibility test
    catches it.
  - *Untracked data.* Same commit, same parameters, different number: the data file changed. J1.2 fixes this by
    logging a data snapshot id with every run.
  - *Reading a ranking without spreads.* Rank 1 beats rank 2 by less than one standard deviation. Plot error bars.
  - *Loading model files from someone else.* Pickle executes code on load; prefer skops or safetensors and trust
    only named types.
- **Defaults that work:**
  - One experiment per question ("tune HGB on Adult"), one run per configuration, a run name you can read.
  - Log: all parameters, the seed, the commit and dirty flag, library versions, the data snapshot id (J1.2), the CV
    mean and standard deviation, per-step curves, the fitted model and one diagnostic plot.
  - Fix the splitter's seed across a sweep, so every run sees the same folds and paired comparisons are possible.
  - A local SQLite store for solo work; a shared tracking server (MLflow server backed by Postgres and object storage)
    for a team (VERIFY (as of 2026-12): MLflow's recommended backend stores).

## Exercises

Save your work to `my-work/J/j1_1_experiment_tracking.md` (and `.py`) and ask for a review.

1. **By hand:** Two runs, the same four folds. Run P scores 0.861, 0.874, 0.869, 0.880; run Q scores 0.866, 0.871,
   0.878, 0.885. (a) Compute each run's mean, sample standard deviation and standard error. (b) Compute the per-fold
   differences Q − P, their mean and their standard deviation. Would you call Q better? Why? (c) If the top 2% of the
   search space is good enough, how many random runs do you need for a 90% chance of hitting it at least once? Show
   the logarithm step.
2. **Code:** Copy the lab. (a) Extend the from-scratch `Run` with `log_metrics(dict, step)` and a `set_tag(key,
   value)`, and add `n_iter` and a tag `data_rows` to every run. (b) Write `best_by_rule(runs, metric)` that returns
   not the top run but the *simplest* run (fewest `max_leaf_nodes`) whose mean is within one standard deviation of the
   best run's mean, the "one-standard-error rule" applied to a leaderboard. Run it on the lab's sweep and print which
   run it picks and its parameters. (c) Query MLflow for the same run with `search_runs` and pandas, and assert both
   pick the same run.
3. **Think:** Your team has five people training models for the same product, each with their own notebooks. Write a
   one-page proposal for tracking: what every run must log (as a checklist), where the store lives and who can
   delete runs, how a run links to a pull request, and one rule that stops people from choosing models by test score.
   Say what you would *not* track and why.

## Takeaways

1. A run is parameters + metrics (final and per step) + artifacts + context (commit, dirty flag, versions, seed);
   tracking writes all four down while the run happens.
2. Keep every run, including failed ones; the question is comparative, "which inputs caused the better number?".
3. Read a leaderboard with spreads: here the top five runs were within 0.0032 AUC of each other, about one standard
   deviation, so rank 1 was not a clear winner.
4. Reproducibility is tested, not assumed: the same configuration trained twice with fixed seeds gave identical
   scores; without seeds the scores moved by as much as the gap between ranks.
5. MLflow maps one to one onto a 50-line tracker (`log_params`, `log_metric`, `log_artifact`, tags, `search_runs`);
   pass `pip_requirements` to keep `log_model` fast, and trust only the model types you have reviewed.

**What builds on this:** [J1.2](j1_2_data_model_versioning.md) (data snapshot ids on every run, a registry of tracked
models); [J1.3](j1_3_lora_qlora.md) (the LoRA rank sweep logged to MLflow); P9 (every fine-tune and baseline is a
run); [J2.3](j2_3_ci_for_ml.md) (a CI gate that compares a candidate run against the registered champion).
