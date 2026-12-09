# Answer key: J2.3 CI for ML

Lesson: [`lessons/J/j2_3_ci_for_ml.md`](../../../lessons/J/j2_3_ci_for_ml.md)

## Exercise 1 (by hand)

**Solution:**

(a) 10 items have $\delta_i = +1$, 14 have $\delta_i = -1$ and 376 have $\delta_i = 0$, so
$\bar{\delta} = (10 - 14)/400 = -0.01$.
$\sum_i (\delta_i - \bar{\delta})^2 = \sum_i \delta_i^2 - m\bar{\delta}^2 = 24 - 400 \times 0.0001 = 23.96$, so
$s_\delta = \sqrt{23.96/399} = \sqrt{0.06005} = 0.2451$.
$\mathrm{SE} = 0.2451/\sqrt{400} = 0.2451/20 = 0.01225$.
95% interval: $-0.01 \pm 1.96 \times 0.01225 = -0.01 \pm 0.0240 = [-0.0340, +0.0140]$.

(b) Margin 0.01: $\ell = -0.034 < -0.01$, fail. Margin 0.02: $-0.034 < -0.02$, fail. The data cannot rule out the
candidate being 3.4 points worse.

(c) Half-width $1.96\, s_\delta / \sqrt{m} = 0.005$ with $s_\delta \approx 0.245$ gives
$\sqrt{m} = 1.96 \times 0.245 / 0.005 = 96.0$, so $m \approx 9{,}220$ items.

(d) Nightly: $200 \times 3 \times \$0.006 = \$3.60$ a night, $\$25.20$ a week. PRs: $25 \times 2 \times \$0.006 =
\$0.30$ a push, $\times 40 = \$12.00$ a week. Total $\$37.20$ a week with no cache. With 70% of PR calls cached, PRs
cost $\$12.00 \times 0.3 = \$3.60$, total $\$28.80$ a week. (Most of the remaining cost is the nightly suite, which is
uncached on purpose if you want to catch provider-side changes.)

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) $\bar{\delta} = -0.01$ and $s_\delta \approx 0.245$ | 2 |
| (a) SE 0.0123 and interval about $[-0.034, +0.014]$ | 2 |
| (b) both margins fail, with the reason | 1 |
| (c) about 9,200 items, with the formula rearranged | 2 |
| (d) $37.20 and $28.80, nightly and PR separated | 3 |

**Likely mistakes:**
- Computing $s_\delta$ from the 24 disagreements only, ignoring the 376 zeros: the sd then comes out near 1 and the
  interval far too wide.
- Treating the two accuracies as independent samples (adding their variances), which ignores the pairing and
  overstates the noise.
- In (b), reading "the mean difference $-0.01$ is within the margin 0.01, so pass": the rule is about the interval's
  lower end, not the point estimate.
- In (d), applying the cache saving to the nightly runs too.

## Exercise 2 (code)

**Solution:** [`j2_3_ci_for_ml_ex2.py`](j2_3_ci_for_ml_ex2.py). It uses the project the lab writes. Real output:

```text
(a) AUC women 0.9372 (n = 1009), men 0.9037 (n = 1991); gap +0.0335, 95% CI [+0.0083, +0.0565]
    gate |gap| < 0.05 on the whole interval: FAIL
    base rates: women 0.125, men 0.297
(b) 20 equally good candidates: lower ends of the interval from -0.0023 to -0.0006
    margin 0.0: failed 20 of 20
    margin 0.002: failed 5 of 20
    margin 0.005: failed 0 of 20
(c) run 1: pass^3 0.72, new API calls 75, cache size 75
(c) run 2: pass^3 0.72, new API calls 0, cache size 75
~ elapsed: 60.2 s
```

What a full-marks solution has:

- **(a)** A bootstrap that resamples eval rows and recomputes both groups' AUC on each resample, and a gate on the
  whole interval. The point gap (0.034) is under 0.05, but the interval reaches 0.057, so a strict gate fails. A strong
  answer then questions the gate itself: AUC is higher for women partly because the base rates differ (12.5% against
  29.7%), and AUC compares ranking within each group, not outcomes across groups. Which fairness metric belongs in the
  gate (selection rate, TPR/FPR at the threshold, calibration per group) is a decision for the model card (B4.6,
  J2.5), not something to copy from this exercise.
- **(b)** Candidates that are as good as the champion *by construction* (same recipe, a different 95% subsample),
  not the same model with another seed. Retraining with only a new `random_state` gives an *identical* model here
  (no subsampling or early stopping is active at this size), so the gap is exactly 0 and the test is meaningless. With
  margin 0 every one of the 20 failed; with 0.002, 5 of 20; with 0.005, none. That is the flaky-gate problem in
  numbers, and the reason the margin exists.
- **(c)** The sample index in the key, so three samples per case are three cache entries (75 calls for 25 cases), and
  a second run is free. A strong answer avoids `all()` over a generator, which stops at the first failure and
  silently makes fewer calls for failing cases.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) per-group AUC with a bootstrap interval for the gap; gate on the interval | 2 |
| (a) discusses base rates and which fairness metric to gate on | 1 |
| (b) equally good candidates built correctly (not seed-only copies) | 2 |
| (b) failure rates for the three margins, with the conclusion | 2 |
| (c) sample index in the key; costs for two runs | 2 |
| Readable code that reuses the project's functions | 1 |

**Likely mistakes:**
- Bootstrapping each group separately with different resamples, then subtracting: fine for independent groups, but
  say so; resampling rows jointly is simpler and keeps group sizes random as they are in real data.
- Using a seed-only retrain in (b) and concluding "margin 0 is fine" because the gap is 0.
- Putting `temperature` in the key but not the sample index, so pass^3 runs one call three times.

## Exercise 3 (think)

**Strong answer:** "No drop at all" is not testable: two equal systems differ by noise, so the gate needs a margin and
an interval, and the margin is a product decision I would agree with the PM in numbers ("we accept up to 1 point on
the golden set, judged on the lower end of a paired 95% interval"). The eval should not leave CI; it should get
cheaper and faster. *On every PR:* data and retrieval tests, unit tests, and a 30-case stable subset of the golden set,
cached, with a \$1 cap; it should take under five minutes. *Nightly:* the full suite with 3 samples per case for
pass^k, uncached so provider changes show up, cost capped, results posted to the team channel. *Before a release:*
the full suite plus a human review of 20 disagreements. *Urgent fixes:* a documented override, the PR's author and a
second person sign it with a reason, and the nightly run after the merge must pass, or the change is reverted. *Are the
gates real?* Track every gate failure: was it a real regression (confirmed by a human or by the nightly run) or noise
(passed on re-run with no change)? If more than a few percent are noise, widen the margin or grow the eval set;
seed known regressions now and then (a deliberately broken prompt) to check the gates still catch them. With the
cache and a subset, \$40 a week should fall to roughly \$10–15 (estimate it with exercise 1(d)).

**Weak answer:** "Agree with the PM: any drop blocks the merge. Run the full eval on every PR so we catch everything,
and accept the cost."

**Why the weak one fails:** a zero-tolerance gate fails at random on equal systems (exercise 2(b): 20 of 20); running
the full suite on every push is slow and expensive and pushes people to bypass it; there is no override process and no
way to check whether the gates catch real problems.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Explains why "no drop at all" needs a margin and interval, and who sets the margin | 2 |
| Event-based policy: PR subset, nightly full, release checks | 2 |
| Cost and time controls: cache, cap, subset sizes | 2 |
| An override process for urgent changes with a follow-up check | 2 |
| Measures gate quality (noise rate, seeded regressions) | 2 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: paired intervals → A6.2, J2.3; eval
design and pass^k → I2.4, I3.3; fairness metrics → B4.6; cost per run → I4.3; CI workflow and secrets → J2.3, I4.2.
