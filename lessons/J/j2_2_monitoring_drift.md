# J2.2 Monitoring and drift

**Core** · Part J, week J2 (course week 29) · ~2 h · Lab:
[`labs/J/j2_2_monitoring_drift.py`](../../labs/J/j2_2_monitoring_drift.py)

## Why it matters

A deployed model degrades without any code changing. The people who use it change, an upstream team renames a job
code, a recession changes who earns what. Your service keeps returning `200 OK` in 12 ms while its predictions get
worse, and the error-rate and latency dashboards stay green. **Monitoring** a model means watching three more things:
the inputs (have they moved away from the training data?), the predictions (has the score distribution moved?), and,
when the true outcomes arrive, the model's actual quality. This lesson computes the two standard drift scores, the
**PSI** and the **KS test**, by hand and in code; shows why testing 30 features at once raises false alarms and how to
fix it; and shows the change that input monitoring can never see.

## Prerequisite check

- Can you read an empirical CDF and say what a p-value is? If not, revisit [A6.3a](../A/a6_3a_hypothesis_tests.md).
- Do you know why testing many hypotheses at $\alpha = 0.05$ produces false positives, and what Bonferroni does? If
  not, revisit [A6.3b](../A/a6_3b_multiple_comparisons_ab_tests.md).
- Can you compute a bootstrap confidence interval for a metric? If not, revisit
  [A6.2](../A/a6_2_confidence_intervals_bootstrap.md).
- Do you know what ROC AUC measures? If not, revisit [B4.1](../B/b4_1_classification_metrics.md).
- Do you remember the J2.1 service and what it logs per prediction? If not, skim [J2.1](j2_1_model_serving.md).

## Intuition

A model learned $p(y \mid \mathbf{x})$ from data drawn from some distribution of inputs $p(\mathbf{x})$. Two different
things can change after deployment:

- **Data drift** (also called covariate shift): $p(\mathbf{x})$ changes. Applicants get older, a new product brings in
  a new kind of customer, an upstream system starts sending a category the model never saw. You can detect it
  **immediately**, because you have the inputs: compare this week's inputs with a reference sample from training time.
- **Concept drift**: $p(y \mid \mathbf{x})$ changes. The same inputs now lead to different outcomes: a policy change,
  a new fraud tactic, a relabelled target. The inputs look exactly as before, so **no input test can see it**. Only
  the labels reveal it, and labels usually arrive late: a loan defaults months later, a support ticket is resolved
  next week.

Data drift may or may not hurt the model. If the model extrapolates well, or the feature that moved barely matters,
accuracy holds. So input drift is a *warning to investigate*, and measured performance on delayed labels is the
*evidence*. Watching the prediction distribution sits in between: it is available immediately and it moves only when
the drift touches what the model uses.

> **Bridge:** this is application monitoring: dashboards, thresholds, alerts, an on-call runbook. **Where it breaks:**
> in application monitoring a problem shows up as errors or latency. Here nothing in the service fails. Every request
> succeeds; the answers are just worse. So you need statistical comparisons against a reference distribution, not
> health checks, and the most important signal (quality) arrives days or months after the request.

**Two drift scores.** The **KS statistic** asks: if I draw the two empirical CDFs (the share of values at or below
each $x$), what is the biggest vertical gap between them? It needs no binning and comes with a p-value. The
**population stability index (PSI)** bins the feature using the reference's quantiles and adds up, over the bins,
how much each bin's share changed, weighted by the log of the ratio. It works for numeric and categorical features,
and its size, unlike a p-value, does not shrink just because you have more rows.

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $\mathbf{a}$, $\mathbf{b}$ | a feature's values in the reference and in the production window | `(n,)`, `(m,)` |
| $F_a(x)$, $F_b(x)$ | empirical CDFs: the share of values $\le x$ | in $[0, 1]$ |
| $D$ | the KS statistic | in $[0, 1]$ |
| $k$ | number of bins | int |
| $p_j$, $q_j$ | share of reference and production values in bin $j$ | in $[0, 1]$, each sums to 1 |
| $\varepsilon$ | a small share used for an empty bin | $10^{-4}$ here |
| $d$ | number of features tested | int |
| $\alpha$ | significance level per test | e.g. 0.05 |

**KS statistic.** With $F_a(x) = \frac{1}{n}\#\{i : a_i \le x\}$ and the same for $\mathbf{b}$:

$$D = \max_x \lvert F_a(x) - F_b(x) \rvert.$$

The maximum is reached at one of the observed values, so it is enough to evaluate both CDFs at every value in
$\mathbf{a}$ and $\mathbf{b}$. The test's p-value says how surprising a gap of $D$ would be if both samples came from
one distribution; for large $n$ and $m$, even a tiny gap is "significant".

**PSI.** Choose $k$ bins from the reference's quantiles (so each holds about $1/k$ of the reference), count shares
$p_j$ and $q_j$, replace any zero by $\varepsilon$, and compute

$$\mathrm{PSI} = \sum_{j=1}^{k} (q_j - p_j)\,\ln\frac{q_j}{p_j}.$$

Each term is $\ge 0$: when $q_j > p_j$ both factors are positive, when $q_j < p_j$ both are negative. PSI is the
symmetric KL divergence $D_{\mathrm{KL}}(q \,\|\, p) + D_{\mathrm{KL}}(p \,\|\, q)$ (A6.4) between the binned
distributions. The common reading is below 0.1 stable, 0.1–0.25 moderate, above 0.25 a large shift. That rule comes
from credit-scoring practice and is a convention, not a theorem: PSI depends on $k$ and on how the bins were made.

**Many features.** With $d$ independent features and no drift at all, each test raises a false alarm with probability
$\alpha$, so the chance that a week has at least one alarm is

$$P(\text{at least one false alarm}) = 1 - (1 - \alpha)^d.$$

For $d = 30$ and $\alpha = 0.05$: $1 - 0.95^{30} = 0.785$. Your on-call would be paged in most weeks for nothing.
**Bonferroni** tests each feature at $\alpha / d$, which keeps the chance of any false alarm at or below $\alpha$. A
size threshold (PSI ≥ 0.25) also cuts false alarms, and it adds the question that matters: is the change big enough
to act on?

## Worked example by hand

**KS on 10 values.** Reference $\mathbf{a} = (1, 2, 3, 4, 5)$, production $\mathbf{b} = (3, 4, 5, 6, 7)$. At each
value, count the share at or below it:

| $x$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| $F_a(x)$ | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | 1.0 | 1.0 |
| $F_b(x)$ | 0.0 | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
| gap | 0.2 | 0.4 | 0.4 | 0.4 | 0.4 | 0.2 | 0.0 |

$D = 0.4$.

**PSI on 4 bins.** The reference has $p = (0.25, 0.25, 0.25, 0.25)$ and production $q = (0.10, 0.20, 0.30, 0.40)$:

- bin 1: $(0.10 - 0.25)\ln(0.10/0.25) = (-0.15)(-0.9163) = 0.1374$
- bin 2: $(0.20 - 0.25)\ln(0.8) = (-0.05)(-0.2231) = 0.0112$
- bin 3: $(0.30 - 0.25)\ln(1.2) = (0.05)(0.1823) = 0.0091$
- bin 4: $(0.40 - 0.25)\ln(1.6) = (0.15)(0.4700) = 0.0705$

PSI $= 0.2282$: a moderate shift by the rule of thumb.

```text
== worked example by hand ==
reference [1, 2, 3, 4, 5], production [3, 4, 5, 6, 7]
  x = 1: F_ref 0.2  F_prod 0.0  gap 0.2
  x = 2: F_ref 0.4  F_prod 0.0  gap 0.4
  x = 3: F_ref 0.6  F_prod 0.2  gap 0.4
  x = 4: F_ref 0.8  F_prod 0.4  gap 0.4
  x = 5: F_ref 1.0  F_prod 0.6  gap 0.4
  x = 6: F_ref 1.0  F_prod 0.8  gap 0.2
  x = 7: F_ref 1.0  F_prod 1.0  gap 0.0
KS statistic = largest gap = 0.4
PSI terms (q - p) ln(q / p): 0.1374, 0.0112, 0.0091, 0.0705; PSI = 0.2282
```

## Key plot

![Two panels over 12 production weeks with the injected changes shaded. Top: the largest feature PSI is near 0.05 in normal weeks, about 0.15 in the mean-shift weeks 4 and 5, about 3.5 in the new-category weeks 7 and 8, and back near 0.05 in the concept-drift weeks 10 to 12; prediction PSI stays near zero throughout. Bottom: weekly AUC stays inside the reference interval of about 0.91 to 0.93 until weeks 10 to 12, where it falls to about 0.83 to 0.85](img/j2_2_drift_vs_performance.png)

The top panel is what you can see on the day: the new category is impossible to miss, the mean shift is a warning,
and the concept drift is invisible. The bottom panel is what you learn when labels arrive: the only change that hurt
the model is the one the inputs could not show. (The plot shows every week's AUC; on a given day the monitor knows
the AUC only up to two weeks earlier.)

## From scratch in NumPy

**The data.** UCI Adult, shuffled once: 6,000 rows train the model, 3,000 form the **reference** sample the monitor
compares against, and the rest are cut into 12 "production weeks" of 1,500 rows. Adult has no time column, so the lab
injects three changes, each in its own weeks so their effects can be told apart (real drift overlaps):

```text
== data ==
UCI Adult: train 6,000 rows, reference 3,000, 12 production weeks of 1,500 rows; positive rate in the reference 0.237
injected: weeks [4, 5] hours_per_week +8; weeks [7, 8] new occupation 'Gig-platform' (40%); weeks [10, 11, 12] half the married positives relabelled 0
```

**PSI and KS.** `psi_numeric(ref, cur, n_bins=10)` takes bin edges from the reference's deciles, drops duplicate edges
(a lumpy feature such as `hours_per_week`, where 40 hours is a huge share, has tied deciles), opens the outer edges to
$\pm\infty$ so production values outside the reference range still land in a bin, and clips empty shares to
$\varepsilon$. `psi_categorical` does the same over categories, giving a category that is missing on one side share
$\varepsilon$. `ks_statistic(a, b)` evaluates both empirical CDFs at every observed value with `np.searchsorted` and
takes the largest gap. For categorical features the lab uses the chi-square test of A6.3a on the
(reference vs window) × category table.

```text
== from scratch: PSI and KS ==
hand example: mine KS 0.4000, scipy 0.4000
hours_per_week, week 1: KS mine 0.0133 = scipy 0.0133 (p = 0.99); PSI 0.0026
hours_per_week, week 4: KS mine 0.5560 = scipy 0.5560 (p = 1.7e-285); PSI 0.1470
KS from scratch matches scipy.stats.ks_2samp: OK
occupation, week 1: chi-square 17.5 on 13 df (p = 0.18); PSI 0.0176
occupation, week 7: chi-square 1405.3 on 15 df (p = 1.2e-290); PSI 3.5557
```

Look at week 4: KS 0.556 with an absurdly small p-value, but PSI only 0.147. Adding 8 hours to everyone moves most
people from the big "40 hours" bin to a higher one. KS sees the whole CDF shift. PSI is computed over only the few
distinct bins this lumpy feature has, so it reports less. The two scores answer different questions, and the
threshold you pick decides what pages someone. For `occupation` in week 7, 40% of rows carry a category the reference
never had; its reference share is $\varepsilon = 10^{-4}$, so one term is about $0.4 \ln(0.4 / 10^{-4}) \approx 3.3$
and PSI explodes to 3.56.

**False alarms.** 500 simulated weeks of 30 features drawn from the *same* normal distribution as the reference:

```text
== false alarms: 30 features, no drift ==
500 simulated weeks, 30 undrifted features, KS at alpha = 0.05:
  weeks with at least one alarm: 0.768 (theory 1 - 0.95^30 = 0.785)
  with Bonferroni (alpha / 30 = 0.0017): 0.046
  with the rule PSI >= 0.25: 0.000
a 0.05-standard-deviation shift with 50,000 rows a side: KS p = 1e-10, PSI = 0.0031 (significant, but too small to act on)
```

Raw tests alarm in 77% of weeks with no drift at all, close to the 78.5% the formula predicts. Bonferroni brings it
to 4.6%. The PSI rule never fires on noise at this sample size. The last line is the opposite failure: with enough
rows, a shift of 0.05 standard deviations is "significant" at $p = 10^{-10}$ and completely unimportant. P-values
measure how sure you are that *something* changed, not *how much*. So the lab's monitor alerts only when both hold:
PSI is large *and* the test survives Bonferroni.

**The monitor.** `monitor(reference, window)` returns, for one week: PSI and a p-value per feature, the share of
categories never seen in the reference, the PSI of the model's predicted probabilities against the reference's, and a
list of alerts and warnings. The rules:

- **ALERT** when a feature has PSI ≥ 0.25 and $p < 0.05/d$; when more than 1% of a categorical feature is an unseen
  category; when prediction PSI ≥ 0.25; when the AUC interval of a labelled week lies entirely below the reference
  interval.
- **warn** when PSI is 0.10–0.25 and $p < 0.05/d$.

Labels arrive two weeks late, so at week $k$ the job scores week $k - 2$: AUC with a 95% bootstrap interval, compared
with the reference AUC's interval.

```text
== the monitor: inputs, predictions, delayed labels ==
model trained on 6,000 rows; reference AUC 0.922 [0.912, 0.933]
week  largest feature PSI   pred. PSI   AUC, labels 2 weeks late (95% CI)  alerts and warnings
   1  0.045 native_country  0.008                                    -
   2  0.030 native_country  0.007                                    -
   3  0.048 native_country  0.005   week  1: 0.915 [0.900, 0.931]    -
   4  0.147 hours_per_week  0.018   week  2: 0.900 [0.883, 0.918]    warn hours_per_week: PSI 0.15
   5  0.155 hours_per_week  0.022   week  3: 0.917 [0.903, 0.932]    warn hours_per_week: PSI 0.16
   6  0.049 native_country  0.017   week  4: 0.924 [0.910, 0.937]    -
   7  3.556 occupation      0.006   week  5: 0.908 [0.894, 0.925]    ALERT occupation: PSI 3.56; ALERT occupation: 40% unseen categories
   8  3.524 occupation      0.011   week  6: 0.918 [0.902, 0.931]    ALERT occupation: PSI 3.52; ALERT occupation: 40% unseen categories
   9  0.063 native_country  0.005   week  7: 0.924 [0.910, 0.937]    -
  10  0.043 native_country  0.006   week  8: 0.924 [0.911, 0.937]    -
  11  0.044 native_country  0.009   week  9: 0.927 [0.914, 0.940]    -
  12  0.046 native_country  0.009   week 10: 0.833 [0.803, 0.864] <  ALERT AUC of week 10 below the reference interval
concept-drift weeks [10, 11, 12]: input and prediction alerts raised in 0 of 3; AUC on their labels 0.833, 0.848, 0.848
```

Read it week by week:

- **Weeks 1–3, 6, 9:** the largest PSI is about 0.03–0.06 on `native_country` (many rare countries, so small samples
  move their shares) and nothing fires. That is your noise floor; learn it before you set thresholds.
- **Weeks 4–5, mean shift:** warnings only. The model's AUC on those weeks (0.924 and 0.908, seen at weeks 6 and 7)
  stays in the reference interval: gradient-boosted trees treat 48 hours much like 40, and the shift did not hurt.
  Drift is not damage.
- **Weeks 7–8, new category:** loud alerts. The model encodes an unseen category as "unknown" (`unknown_value=-1`),
  and AUC held (0.924) because occupation is one feature among twelve. The alert is still right: an upstream change
  that sends a code the model never trained on is a bug report waiting to happen, and someone should find out why.
- **Weeks 10–12, concept drift:** every input and prediction score looks normal. The model's predictions are the same
  as ever; the *world* changed (half the married high earners are now labelled 0). The first sign appears at week 12,
  when week 10's labels arrive: AUC 0.833, whose whole interval is below the reference. Two weeks of a worse model
  passed before anyone could know, and only because labels were collected at all.

## With scipy

The lab already checked `ks_statistic` against `scipy.stats.ks_2samp` (identical to 12 significant digits) and used
`scipy.stats.chi2_contingency` for categoricals. Libraries such as Evidently, NannyML or whylogs wrap these tests in
reports and dashboards, and some estimate performance before labels arrive from the model's own confidence (VERIFY
(as of 2026-12): names, APIs and methods change). They do not change what is possible: without labels, concept drift
that leaves inputs and predictions unchanged cannot be detected by any tool.

## A runbook

A monitor that fires with no plan behind it gets muted within a month. Write down, per alert, what it means and who
does what:

| Signal | What it can mean | First check | Action |
|---|---|---|---|
| Unseen category, schema or null-rate change | an upstream change or bug | the source system's recent deploys; the raw rows | fix the pipeline or map the new code; retrain only if the category is real and lasting |
| Feature PSI warn (0.1–0.25) | gradual population change | the feature's histogram over 8 weeks; the prediction PSI | watch; note it in the weekly review |
| Feature PSI alert (≥ 0.25) on an important feature | a new population or a broken feature | feature importance; slice performance on the latest labelled weeks | investigate the same day; retrain on recent data if labels confirm a drop |
| Prediction PSI alert | the model's outputs moved | which features moved with it; the share above the decision threshold | check downstream volume (more declines? more reviews?); hold a new rollout |
| Labelled AUC (or the business metric) below the reference interval | the model is worse, often concept drift | per-slice metrics; the label definition; recent policy changes | retrain on recent labelled data; consider a rollback (J2.4); tell the model's users |
| **LLM column (I4.5):** prompt-length PSI, refusal rate, eval score on sampled traffic, cost per request | new kinds of users or tasks, a prompt change, a provider model update | sample 50 traces; diff the prompt and the model version | re-run the eval suite (J2.3) on sampled live traffic; fix the prompt or pin the model version |

Retraining is not automatic. Retrain when labelled performance drops and the recent labelled data reflects the world
you will serve; do not retrain on every PSI alert, and never retrain on data whose labels you have not checked (week
10's relabelling might itself be the bug).

## In practice

- **When to use it:** every model in production. Start with logging inputs, predictions, model version and request
  id (J2.1), then a daily or weekly job that runs `monitor()` against a fixed reference sample, plus a join of
  predictions with labels when they arrive.
- **Failure modes:**
  - *Alert fatigue:* raw p-values on many features fire every week; people mute the channel. Notice it when nobody
    acts on alerts. Use Bonferroni (or a false discovery rate method) together with a size threshold.
  - *Significant but irrelevant:* with large windows everything is "significant". Gate alerts on effect size (PSI,
    the KS statistic itself), not on p-values alone.
  - *Missing concept drift:* only inputs are monitored. Notice it when users report bad outcomes while dashboards are
    green. Collect labels, even a small sample, and monitor quality per slice.
  - *A wrong reference:* the reference was the training set *after* filtering, or a week with an incident. Pick a
    clean, representative sample and keep it versioned (J1.2).
  - *Thresholds copied from a blog:* 0.1/0.25 depend on bin count and feature type. Look at weeks with no known
    change to learn the noise floor of each feature, as weeks 1–3 showed here.
  - *Monitoring only the average:* a drop confined to one slice (a region, a new product) disappears in the overall
    metric. Track metrics per slice that matters (B4.6).
- **Defaults that work:**
  - Reference: a frozen sample of a few thousand rows from the validation period, stored with the model's lineage.
  - Daily or weekly windows of at least a few hundred rows; PSI with 10 quantile bins and $\varepsilon = 10^{-4}$;
    KS for numeric and chi-square for categorical features; Bonferroni over features.
  - Alerts: PSI ≥ 0.25 and corrected $p < 0.05$, unseen categories above 1%, prediction PSI ≥ 0.25, labelled quality
    below the reference interval. Warnings at PSI 0.1.
  - A runbook per alert, an owner, and a weekly review of warnings.

## Exercises

Save your work to `my-work/J/j2_2_monitoring_drift.md` (and `.py`) and ask for a review.

1. **By hand:** (a) Reference $(2, 4, 6, 8)$, production $(5, 6, 7, 8, 9, 10)$. Compute both empirical CDFs at every
   observed value and the KS statistic. (b) A feature's reference shares over 5 bins are
   $(0.2, 0.2, 0.2, 0.2, 0.2)$ and this week's are $(0.05, 0.15, 0.2, 0.25, 0.35)$. Compute the PSI and classify it by
   the rule of thumb. (c) You monitor 50 features at $\alpha = 0.01$ each with no correction. What is the chance of at
   least one false alarm in a week with no drift, and what per-test level does Bonferroni give for a 5% weekly rate?
2. **Code:** Copy the lab. (a) Add a calibration check: if the model is calibrated, a week's mean predicted
   probability should match that week's share of positives. When a week's labels arrive, compare the two and alert
   when the realized positive rate falls outside a 95% bootstrap interval around the mean predicted probability. Does
   it catch the concept drift in weeks 10–12, in which week of the report, and is that any earlier than the AUC
   alert? Why or why not? (b) Replace
   Bonferroni with the Benjamini–Hochberg procedure (A6.3b) at a 5% false discovery rate and rerun the 30-feature
   simulation: report the weekly false-alarm rate and the power to detect one feature shifted by 0.2 standard
   deviations, for both corrections.
3. **Think:** Your churn model's labels arrive 90 days after each prediction. The business wants to know within a
   week if the model breaks. Design the monitoring: which signals you compute daily, weekly and when labels arrive,
   what proxies for quality you could use before day 90, what you alert on and who receives it, and what you would
   do on day 1 of an alert. Name one change that none of your signals would catch before day 90.

## Takeaways

1. Data drift is a change in the inputs and can be seen immediately; concept drift is a change in how inputs relate to
   the label and can be seen only with labels, which usually arrive late.
2. KS is the largest gap between two empirical CDFs; PSI sums $(q_j - p_j)\ln(q_j/p_j)$ over bins fixed by the
   reference. They answer different questions: the lab's lumpy `hours_per_week` shift had KS 0.56 and PSI only 0.15.
3. Thirty untouched features at $\alpha = 0.05$ alarm in about 78% of weeks; Bonferroni cut it to 4.6%. With large
   samples, also gate on effect size, because tiny shifts become "significant".
4. Drift is not damage: the mean shift and the new category left AUC unchanged, while concept drift with perfectly
   normal inputs dropped AUC from 0.92 to 0.83.
5. A monitor needs a runbook: what each alert means, who checks what first, and when to retrain or roll back.

**What builds on this:** [J2.3](j2_3_ci_for_ml.md) (the same statistical care, applied to tests before merge);
[J2.4](j2_4_deployment.md) (prediction PSI as a canary rollback rule); [J2.5](j2_5_documentation_governance.md) (what
you may log to monitor, and for how long); P12 (the capstone's monitoring and runbook).
