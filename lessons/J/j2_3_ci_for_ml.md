# J2.3 CI for ML

**Core** · Part J, week J2 (course week 29) · ~2 h · Lab:
[`labs/J/j2_3_ci_for_ml.py`](../../labs/J/j2_3_ci_for_ml.py)

## Why it matters

In an ordinary codebase CI answers "did this change break anything?" before it merges. In an ML codebase a change can
break things that no unit test sees: a hand-edited training file that leaks evaluation rows, a new feature that makes
the model use a protected attribute, a retrained model that is two AUC points worse, a prompt tweak that halves an
LLM's pass rate. **CI for ML** adds three kinds of check to the usual ones: **data tests** (is the data what we think
it is?), **model behaviour tests** (does the model do the things it must, and not the things it must not?), and
**evals as gates** (is the candidate at least as good as what we serve now?). This lesson writes all three with
`pytest`, wires them into a GitHub Actions workflow, and deals with the two things that make ML tests different:
they are statistical, and LLM evals cost money every time they run.

## Prerequisite check

- Can you write a parametrized `pytest` test and a fixture? If not, revisit the I1.2 lab's
  `labs/I/test_i1_2_prompt_gate.py` and [I1.2](../I/i1_2_prompting.md).
- Do you know what a data snapshot id is, and why train and test rows must never overlap? If not, revisit
  [J1.2](j1_2_data_model_versioning.md) and [B1.4](../B/b1_4_data_leakage.md).
- Can you compute a bootstrap confidence interval for a difference between two systems scored on the same items? If
  not, revisit [A6.2](../A/a6_2_confidence_intervals_bootstrap.md) and [I2.4](../I/i2_4_rag_evals.md).
- Do you remember how the P7/P8 eval suites scored a run (golden set, pass^k)? If not, revisit
  [I2.4](../I/i2_4_rag_evals.md) and [I3.3](../I/i3_3_agent_evals.md).
- Do you know what a model registry's `champion` alias is? If not, revisit [J1.2](j1_2_data_model_versioning.md).

## Intuition

Think of the model as a build artifact produced from two inputs, code and data, and think of CI as the gate in front
of `main`. Three groups of tests guard three different things:

1. **Data tests** guard the inputs. The schema and types are as expected, values are in range, null rates are low,
   ids are unique, no evaluation row is also a training row, and the files are the snapshot the manifest names. These
   are cheap, deterministic and catch the most common real bugs: someone appended rows by hand, an export changed a
   type, a join duplicated customers.
2. **Behaviour tests** guard what the model does, case by case. The CheckList approach to testing NLP models
   (Ribeiro et al., 2020) names three kinds, and they work for any model:
   - **Minimum functionality tests (MFT):** a handful of cases any acceptable model must get right, like unit tests
     with known answers.
   - **Invariance tests (INV):** a change that should not matter must not change the prediction (renaming a person,
     here changing a protected attribute the model must not use).
   - **Directional tests (DIR):** a change that should push the score one way must not push it the other way (more
     capital gains must not lower the predicted chance of high income).
3. **The regression gate** guards overall quality: the candidate, scored on the frozen eval set, must not be worse
   than the registry champion by more than a stated margin. "Worse" is judged with a confidence interval, because
   two models scored on a few thousand items differ by noise all the time.

Each group catches a different failure. In the lab, a candidate that uses `sex` and `race` has the *same* AUC as the
champion and passes the regression gate; only the invariance test catches it. A weaker candidate passes every
behaviour test; only the regression gate catches it.

> **Bridge:** this is the GitHub Actions workflow and the required status checks you already set up for a NestJS
> service: tests on every pull request, a branch rule that blocks merging until they pass, secrets in the repository
> settings. **Where it breaks:** a unit test is deterministic and free. An ML gate compares noisy numbers, so it needs
> a margin and a confidence interval, or it will fail at random (a "flaky" gate that people learn to re-run until it
> passes). And an LLM eval calls a paid API, so it needs a small subset on pull requests, a cache, and a cost cap.

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $m$ | number of eval items | int |
| $c_i^{A}, c_i^{B}$ | 1 if the champion (A) or candidate (B) gets item $i$ right, else 0 | in $\{0, 1\}$ |
| $\delta_i$ | per-item difference $c_i^{B} - c_i^{A}$ | in $\{-1, 0, 1\}$ |
| $\bar{\delta}$, $s_\delta$ | mean and sample standard deviation of the $\delta_i$ | scalars |
| $\mathrm{SE}$ | standard error of $\bar{\delta}$ | scalar |
| $\Delta$ | the margin: how much worse the candidate may be | e.g. 0.005 AUC |
| $[\ell, u]$ | 95% interval for the candidate-minus-champion difference | scalars |

**A paired comparison.** Both models are scored on the *same* items, so compare them item by item. The difference in
accuracy is the mean of the per-item differences, $\bar{\delta} = \frac{1}{m}\sum_i \delta_i$. Its standard error is

$$\mathrm{SE} = \frac{s_\delta}{\sqrt{m}}, \qquad s_\delta = \sqrt{\frac{1}{m-1}\sum_{i=1}^{m}(\delta_i - \bar{\delta})^2},$$

and a 95% interval is about $\bar{\delta} \pm 1.96\,\mathrm{SE}$. Pairing helps because items both models get right (or
both wrong) contribute $\delta_i = 0$: only the items where they disagree add noise. For AUC, which is not a mean over
items, the lab uses the paired bootstrap instead: resample the eval items with replacement, compute *both* models' AUC
on the same resample, take the difference, repeat 500 times, and read off the 2.5th and 97.5th percentiles.

**The gate rule.**

$$\text{pass} \iff \ell > -\Delta.$$

In words: pass unless the data are consistent with the candidate being worse by more than the margin. A candidate
that is truly as good as the champion has $\ell$ slightly below 0, so with $\Delta = 0$ it would fail about half the
time. The margin is the amount of degradation you accept so that noise does not block merges, and the interval width
tells you whether your eval set is big enough to check that margin at all.

**Eval budget.** Cost per run is cases × repeats × cost per call. A cache keyed by
$h(\text{prompt}, \text{model}, \text{parameters})$ makes a re-run with nothing changed free; any change to the prompt
template, the model or a parameter changes the key and forces fresh calls, which is exactly when you want them.

## Worked example by hand

**Ten eval items.** The champion gets $c^A = (1,1,1,0,1,1,0,1,1,1)$ right, the candidate
$c^B = (1,1,1,1,1,0,0,1,1,1)$. Both have accuracy 0.8. The differences are $\delta = (0,0,0,1,0,-1,0,0,0,0)$, so
$\bar{\delta} = 0$.

- $s_\delta$: the squared deviations are $1$ and $1$ for items 4 and 6, and 0 elsewhere; $s_\delta =
  \sqrt{2/9} = 0.471$.
- $\mathrm{SE} = 0.471 / \sqrt{10} = 0.149$.
- 95% interval: $0 \pm 1.96 \times 0.149 = [-0.29, +0.29]$.
- Gate with $\Delta = 0.005$: $\ell = -0.29 < -0.005$, so it **fails**. With 10 items you cannot show that two
  models are within half a point of each other; you need thousands.

**Budget.** A pull-request subset of 30 cases, each run twice (to see flakiness), at \$0.004 per call:
$30 \times 2 \times 0.004 = \$0.24$ per push. A nightly suite of 300 cases run 3 times: $300 \times 3 \times 0.004 =
\$3.60$. Re-running with an unchanged prompt: \$0.

```text
== worked example by hand ==
champion correct [1, 1, 1, 0, 1, 1, 0, 1, 1, 1] -> accuracy 0.8
candidate correct [1, 1, 1, 1, 1, 0, 0, 1, 1, 1] -> accuracy 0.8
per-item difference [0, 0, 0, 1, 0, -1, 0, 0, 0, 0]: mean +0.0; the items that disagree are 4 (+1) and 6 (-1)
standard error of the mean difference: sd 0.471 / sqrt(10) = 0.149; 95% interval about +0.0 +/- 1.96 x 0.149 = [-0.29, +0.29]
gate with margin 0.005: lower end -0.29 < -0.005 -> FAIL; 10 items cannot show two models are within half a point
PR subset 30 cases x 2 runs x $0.004 = $0.24 per push; nightly 300 cases x 3 runs x $0.004 = $3.60; a re-run with an unchanged prompt costs $0 (every call is a cache hit)
```

## Key plot

![A grid of five scenarios by three test groups. The good candidate passes data, behaviour and regression tests. The data bug fails only the data tests; the candidate using sex and race fails only the behaviour tests (2 failed); the unconstrained candidate fails only the behaviour tests (1 failed); the weaker candidate fails only the regression gate](img/j2_3_gates_matrix.png)

Every test group runs in every scenario, and each bad change fails exactly one group. Drop any one group from CI and
one of these changes merges silently.

## From scratch in Python

**The project.** The lab writes a small model repository into `outputs/j2_3/repo/`, the way your P2 or P9 repository
would look:

- `data/train.csv`, `data/eval.csv` (a frozen 70/30 split of 10,000 Adult rows, with a stable `id` column) and
  `data/MANIFEST.json` with the snapshot id (J1.2);
- `artifacts/champion.skops` (30 trees, standing in for the registry champion) and `artifacts/candidate.skops` (what
  the training job just produced), each with a JSON file listing the features it reads;
- `src/project.py` (loading and the paired bootstrap), `tests/` (four test files), `prompts/answer.txt` and
  `.github/workflows/ci.yml`.

The model uses 10 features. `race` and `sex` stay in the data for fairness audits (B4.6) but are not model inputs.
`capital_gain` and `education_num` carry **monotonic constraints** (`monotonic_cst` in `HistGradientBoostingClassifier`):
the model is only allowed to raise the score as they increase. That is a design decision the directional test checks.

```text
== data ==
UCI Adult sample: 10,000 rows; train 7,000, frozen eval set 3,000
model inputs: 10 features; ['race', 'sex'] kept for audits only
```

```text
== the project: data snapshot, champion, candidate ==
data snapshot 898588975044; champion (30 trees) eval AUC 0.9191; candidate (60 trees) eval AUC 0.9202
```

**The tests.** `tests/test_data.py` (run once per split with a parametrized fixture): snapshot id equals the manifest,
exact column list and integer types, value ranges, null rate at most 1%, no duplicate ids, no id in both train and
eval. `tests/test_model.py`: four MFT cases (a 45-year-old executive with a degree and \$15,024 in capital gains must
be predicted above 0.5; a 19-year-old part-time handler must be below), invariance (changing `sex` to Female or `race`
to Black on 300 eval rows must change no score by more than $10^{-9}$), and direction (raising `capital_gain` from 0 to
20,000, or `education_num` from 9 to 13, must lower no score). `tests/test_gate.py`: the paired bootstrap of the AUC
difference with the rule $\ell > -0.005$.

The workflow is ordinary GitHub Actions. It runs on pull requests, on pushes to `main` and nightly at 03:00 UTC. Job
`tests` installs with `uv sync --frozen`, pulls the data snapshot with DVC, trains, and runs the three ML test files.
Job `llm-evals` runs only after `tests` passes (`needs: tests`). It reads the API key from a repository secret and
restores the response cache with `actions/cache`. It also sets the suite (`pr` or `nightly`) and the cost cap from the
event that triggered it.

```text
== the tests CI runs ==
wrote 9 files into outputs/j2_3/repo/: ['.github/workflows/ci.yml', 'prompts/answer.txt', 'pytest.ini', 'src/llm_eval.py', 'src/project.py', 'tests/test_data.py', 'tests/test_gate.py', 'tests/test_llm_evals.py', 'tests/test_model.py']
workflow parses: triggers ['pull_request', 'push', 'schedule'], jobs ['tests', 'llm-evals'], llm-evals needs 'tests'
```

**Running CI locally.** `run_ci` runs `python -m pytest` in a fresh process inside the project, exactly as the CI job
does, writes a JUnit XML report (the format CI systems read) and prints each failure's message. Five scenarios, each
running all 19 ML tests:

```text
== scenario 1: a good candidate ==
[good candidate] 19 tests, 0 failed, exit code 0
    printed: AUC gap +0.0011, 95% CI [-0.0014, +0.0037], margin 0.005
    tests run: ['test_data', 'test_gate', 'test_model']

== scenario 2: a data bug (duplicated rows and leaked eval rows) ==
[data bug] 19 tests, 3 failed, exit code 1
    printed: AUC gap +0.0011, 95% CI [-0.0014, +0.0037], margin 0.005
    test_data::test_snapshot_id_matches_manifest: FAILED: AssertionError: data changed without a new snapshot id
    test_data::test_no_duplicate_ids[train]: FAILED: AssertionError: train: 20 duplicate ids
    test_data::test_no_train_eval_overlap: FAILED: AssertionError: 50 eval rows are also training rows (leakage, B1.4)

== scenario 3: a candidate that uses sex and race ==
[uses sex and race] 19 tests, 2 failed, exit code 1
    printed: AUC gap +0.0007, 95% CI [-0.0021, +0.0035], margin 0.005
    test_model::test_invariance_to_protected_attributes[sex-Female]: FAILED: AssertionError: changing sex moved a score by 0.197
    test_model::test_invariance_to_protected_attributes[race-Black]: FAILED: AssertionError: changing race moved a score by 0.093

== scenario 4: a candidate without the monotonic constraints ==
[no monotonic constraints] 19 tests, 1 failed, exit code 1
    printed: AUC gap +0.0026, 95% CI [-0.0007, +0.0059], margin 0.005
    test_model::test_direction[education_num-9-13]: FAILED: AssertionError: raising education_num from 9 to 13 lowered 11 of 300 scores

== scenario 5: a weaker candidate (10 trees) ==
[weaker candidate] 19 tests, 1 failed, exit code 1
    printed: AUC gap -0.0088, 95% CI [-0.0124, -0.0058], margin 0.005
    test_gate::test_candidate_not_worse_than_champion: FAILED: AssertionError: candidate may be worse: AUC gap -0.0088, 95% CI [-0.0124, -0.0058]
    eval AUC: weak 0.9103, champion 0.9191
```

What to notice:

- **Scenario 1:** the candidate is 0.0011 AUC better, but its interval $[-0.0014, +0.0037]$ includes 0. The gate
  passes not because the candidate is proven better, but because the data rule out it being more than 0.005 worse.
- **Scenario 2:** 50 eval rows and 20 duplicate training rows were appended to `train.csv`. Three data tests fail with
  messages that say exactly what is wrong. The model tests still pass (they test the already-trained candidate), which
  is why data tests must exist on their own.
- **Scenario 3:** adding `sex` and `race` as inputs left AUC where it was (+0.0007) and would have sailed through a
  quality-only gate. The invariance test shows that switching `sex` alone moves a score by 0.197.
- **Scenario 4:** without the constraint, the model is slightly *better* by AUC (+0.0026), and for 11 of 300 people
  four more years of education lower the predicted income. Whether that is acceptable is a product decision; the test
  makes it a visible one.
- **Scenario 5:** a 10-tree model is 0.0088 worse, and the whole interval is below $-0.005$: blocked.

## With an LLM eval gate

The same pattern applies to your P7 golden set and P8 task suite, with two extra problems: cost and time. The lab's
`src/llm_eval.py` stands in for the real client with a fake model (it answers sums, and gets them wrong when the prompt
asks for words and the sum is above 60, a planted regression), priced at \$0.004 a call. Three mechanisms:

- **A fixed subset on pull requests**, chosen by hashing each case id (so the subset is stable and not cherry-picked),
  and the full suite nightly.
- **A response cache** keyed by the SHA-256 of `[prompt, model, temperature]`, stored in `.eval_cache.json` and kept
  between CI runs with `actions/cache`, whose key includes the hash of the prompt files.
- **A cost cap** read from the environment: before each uncached call, if it would push spending over the cap, the
  run fails with a clear error rather than finishing quietly over budget.

```text
== scenario 6: the LLM eval gate (cache and cost cap) ==
[PR subset, cold cache] 1 tests, 0 failed, exit code 0
    printed: {'suite': 'pr', 'cases': 10, 'pass_rate': 1.0, 'api_calls': 10, 'cache_hits': 0, 'cost_usd': 0.04}
    then the same suite again: {'suite': 'pr', 'cases': 10, 'pass_rate': 1.0, 'api_calls': 0, 'cache_hits': 10, 'cost_usd': 0.0}
[nightly full suite] 1 tests, 0 failed, exit code 0
    printed: {'suite': 'nightly', 'cases': 40, 'pass_rate': 1.0, 'api_calls': 30, 'cache_hits': 10, 'cost_usd': 0.12}
[PR with a changed prompt] 1 tests, 1 failed, exit code 1
    printed: {'suite': 'pr', 'cases': 10, 'pass_rate': 0.8, 'api_calls': 10, 'cache_hits': 0, 'cost_usd': 0.04}
    test_llm_evals::test_golden_set_pass_rate: FAILED: AssertionError: pass rate 0.80 < 0.85
[nightly, cap $0.05] 1 tests, 1 failed, exit code 1
    test_llm_evals::test_golden_set_pass_rate: FAILED: RuntimeError: cost cap $0.05 reached after $0.048
```

The second PR run cost nothing. The nightly run reused the 10 cached PR answers and paid for 30. Changing one line of
the prompt changed every cache key, forced 10 fresh calls and caught the regression (0.80 < 0.85). With the cache
cleared and a \$0.05 cap, the nightly suite stopped after 12 calls (\$0.048) instead of spending more than allowed.

Two cautions. The cache is only correct at temperature 0 or when you *want* a frozen sample. If you measure
consistency (pass^k, I3.3), you need $k$ different samples per case, so the cache key must include the sample index.
And a cache hides provider-side changes: if the provider updates the model behind the same name, cached answers keep
passing. Pin dated model versions where the provider offers them, and clear the cache in the nightly job if you want
to catch such changes (VERIFY (as of 2026-12) your provider's versioning).

**Making it a merge gate.** In the GitHub repository: Settings → Branches (or Rulesets) → add a rule for `main` →
require status checks to pass, and select `tests` and `llm-evals` (the job names). After that a red check blocks the
merge button. The exact menu names change: VERIFY (as of 2026-12). The J2.3 project work for CP5 asks you to do this
for P7 and P8 and open one pull request that fails each gate on purpose.

## In practice

- **When to use it:** every repository that trains or serves a model. Start with data tests (cheapest, catch the most),
  then a few behaviour tests for the failures you care most about, then the regression gate against the champion.
- **Failure modes:**
  - *Flaky gates:* a zero margin or a tiny eval set makes equal models fail at random; people re-run until green.
    Notice it when the same commit passes and fails. Use a margin, a paired interval and an eval set big enough for
    that margin (the worked example: 10 items cannot check 0.005).
  - *Gating on the test set you tune on:* the eval set used in CI becomes a training signal if people iterate against
    it. Keep a separate final test set that CI never reports.
  - *Behaviour tests that test nothing:* an invariance test on a feature the model never reads passes trivially. That
    is fine as a guard against someone adding it, but also test invariances the model *could* violate (formatting,
    whitespace, name changes in text).
  - *Expensive CI:* LLM evals on every push of every branch. Notice it on the bill. Subset on pull requests, cache,
    cap, and run the full suite nightly.
  - *Secrets in logs:* an eval prints the request headers. Use repository secrets, never echo them, and give the CI
    key its own low spending limit (I4.2).
  - *A green CI with a broken pipeline:* tests run on a checked-in sample while production data come from elsewhere.
    The snapshot-id test ties the test data to the manifest; monitoring (J2.2) covers the rest.
- **Defaults that work:**
  - Data tests on every PR: schema, ranges, nulls, unique ids, no split overlap, snapshot id.
  - 5–20 MFT cases, invariance and directional tests for the properties your model card promises (J2.5).
  - Regression gate: paired bootstrap on a frozen eval set of thousands of rows, margin chosen with the product owner,
    $\ell > -\Delta$.
  - LLM evals: 20–50 case subset per PR, full suite nightly, cache keyed by prompt+model+parameters, a cost cap per
    run, pinned model versions.
  - Make the checks required on `main`; a failing gate is fixed or explicitly overridden with a written reason, never
    re-run until green.

## Exercises

Save your work to `my-work/J/j2_3_ci_for_ml.md` (and `.py`) and ask for a review.

1. **By hand:** On 400 eval items the champion and candidate disagree on 24: the candidate wins 10 and loses 14.
   (a) Compute $\bar{\delta}$, $s_\delta$, the SE and the 95% interval for the accuracy difference. (b) With a margin
   of 0.01, does the gate pass? With 0.02? (c) Roughly how many eval items would you need for the interval's half-width
   to be 0.005, if the disagreement rate (6%) stays the same? (d) The LLM suite has 200 cases at \$0.006 per call, run
   3 times nightly and as a 25-case subset twice per PR, with about 40 PR pushes a week. What is the weekly cost
   with no cache, and with a cache that serves 70% of PR calls?
2. **Code:** Copy the lab's project. (a) Add a fairness gate: the candidate's AUC for women and for men, on the eval
   set, must differ by less than 0.05, with a bootstrap interval for the gap; report the numbers for the good candidate.
   (b) Add a "flakiness" check to `run_ci`: run the regression gate with 20 different bootstrap seeds against a
   candidate that is a *copy* of the champion retrained with a different `random_state`, with margins 0, 0.002 and
   0.005, and report how often each margin fails. (c) Make the LLM cache key include a `sample` index so a pass^3 run
   makes three distinct calls per case, and show the cost and hits for two consecutive runs.
3. **Think:** Your team ships a RAG support bot (like P7). A product manager wants "no merge if quality drops at all".
   A senior engineer wants to remove the LLM eval from CI because it is slow and costs \$40 a week. Propose a policy:
   which tests run on which events, what the thresholds and margins are and who sets them, what happens when a gate
   fails but the change is urgent, and how you would know the gates are catching real problems rather than noise.

## Takeaways

1. CI for ML adds data tests, behaviour tests and an eval gate to ordinary tests, and each catches failures the others
   miss: the sex-and-race candidate passed the quality gate; the weaker candidate passed every behaviour test.
2. Data tests are cheap and catch the most common bugs: schema, ranges, nulls, duplicate ids, train/eval overlap, and a
   snapshot id that must match the manifest.
3. Behaviour tests in the CheckList style (minimum functionality, invariance, direction) turn promises about the model
   into checks that fail with a readable message.
4. A regression gate compares candidate and champion item by item on a frozen eval set and passes when the interval's
   lower end is above $-\Delta$; without a margin and enough items, the gate is flaky.
5. LLM evals as gates need a stable subset per pull request, the full suite nightly, a cache keyed by prompt, model and
   parameters, a cost cap, and the key in repository secrets.

**What builds on this:** [J2.4](j2_4_deployment.md) (the deploy job added to this workflow, after the gates);
[J2.5](j2_5_documentation_governance.md) (the model card's promises become behaviour tests); CP5 (P7 and P8 suites as
required checks); P12 (the capstone's CI).
