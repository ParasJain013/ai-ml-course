# Answer key: J2.2 Monitoring and drift

Lesson: [`lessons/J/j2_2_monitoring_drift.md`](../../../lessons/J/j2_2_monitoring_drift.md)

## Exercise 1 (by hand)

**Solution:**

(a) Reference $\mathbf{a} = (2, 4, 6, 8)$, $n = 4$; production $\mathbf{b} = (5, 6, 7, 8, 9, 10)$, $m = 6$. Evaluate both
CDFs at every observed value:

| $x$ | 2 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|
| $F_a(x)$ | 0.25 | 0.50 | 0.50 | 0.75 | 0.75 | 1.00 | 1.00 | 1.00 |
| $F_b(x)$ | 0 | 0 | 1/6 = 0.167 | 2/6 = 0.333 | 0.500 | 0.667 | 0.833 | 1.000 |
| gap | 0.25 | **0.50** | 0.333 | 0.417 | 0.25 | 0.333 | 0.167 | 0 |

$D = 0.5$, at $x = 4$.

(b) Terms $(q_j - p_j)\ln(q_j/p_j)$:
- $(0.05 - 0.2)\ln(0.25) = (-0.15)(-1.3863) = 0.2079$
- $(0.15 - 0.2)\ln(0.75) = (-0.05)(-0.2877) = 0.0144$
- $(0.2 - 0.2)\ln(1) = 0$
- $(0.25 - 0.2)\ln(1.25) = (0.05)(0.2231) = 0.0112$
- $(0.35 - 0.2)\ln(1.75) = (0.15)(0.5596) = 0.0839$

PSI $= 0.3174$: above 0.25, a large shift by the rule of thumb.

(c) $1 - (1 - 0.01)^{50} = 1 - 0.99^{50} = 1 - 0.605 = 0.395$: about a 40% chance of a false alarm every week.
Bonferroni for a 5% weekly rate: test each feature at $0.05 / 50 = 0.001$.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) CDFs evaluated at all 8 values, including values only one sample has | 2 |
| (a) $D = 0.5$ at $x = 4$ | 1 |
| (b) all five terms right, signs handled | 2 |
| (b) 0.3174 and "large shift" | 1 |
| (c) 0.395 from $1 - 0.99^{50}$ | 2 |
| (c) $0.05/50 = 0.001$ | 2 |

**Likely mistakes:**
- Evaluating the CDFs only at the reference's values; the maximum gap can sit at a value only the other sample has.
- Dividing by the combined sample size instead of each sample's own size.
- Thinking a negative $(q - p)$ makes a term negative: the log is negative too, so every term is $\ge 0$.
- In (c), computing $50 \times 0.01 = 0.5$. That is the *expected number* of false alarms, not the probability of at
  least one (it overcounts weeks with two or more).

## Exercise 2 (code)

**Solution:** [`j2_2_monitoring_drift_ex2.py`](j2_2_monitoring_drift_ex2.py). Real output:

```text
(a) calibration check on delayed labels
    week  1 (known in report week  3): mean predicted 0.236 [0.221, 0.251], realized 0.233  -
    week  2 (known in report week  4): mean predicted 0.241 [0.226, 0.255], realized 0.233  -
    week  3 (known in report week  5): mean predicted 0.241 [0.227, 0.256], realized 0.237  -
    week  4 (known in report week  6): mean predicted 0.254 [0.239, 0.269], realized 0.243  -
    week  5 (known in report week  7): mean predicted 0.250 [0.235, 0.265], realized 0.233  ALERT
    week  6 (known in report week  8): mean predicted 0.221 [0.208, 0.235], realized 0.232  -
    week  7 (known in report week  9): mean predicted 0.225 [0.211, 0.240], realized 0.237  -
    week  8 (known in report week 10): mean predicted 0.231 [0.217, 0.245], realized 0.241  -
    week  9 (known in report week 11): mean predicted 0.244 [0.229, 0.258], realized 0.254  -
    week 10 (known in report week 12): mean predicted 0.231 [0.217, 0.246], realized 0.137  ALERT
    week 11 (known in report week 13): mean predicted 0.238 [0.224, 0.253], realized 0.131  ALERT
    week 12 (known in report week 14): mean predicted 0.249 [0.233, 0.264], realized 0.143  ALERT
(b) 30 features, KS tests, 500 simulated weeks each
    no drift: weeks with a false alarm, Bonferroni 0.046, BH 0.046
    feature 0 shifted by 0.2 sd: power Bonferroni 0.996, BH 0.996; weeks with a false alarm on the other 29: Bonferroni 0.064, BH 0.096
~ elapsed: 91.9 s
```

What a full-marks solution has:

- **(a)** An interval built *under the hypothesis of calibration*: simulate the positive rate as a sum of Bernoulli
  draws with each row's predicted probability (a parametric bootstrap), then check where the realized rate falls. The
  concept drift is caught in report week 12, the **same week** as the AUC alert, because the check needs the same
  labels. No label-based check can be earlier than the labels. Its advantages over AUC: it is cheap, it works on tiny
  windows, and it shows the *direction* (the model over-predicts positives by about 10 points). Its weakness: the
  week 5 alert is a false alarm (realized 0.233 just below 0.235). Twelve weeks at a 95% interval give about 0.6 false
  alarms on average, so a strong answer notices this and either corrects for it or requires two weeks in a row.
- **(b)** A correct BH step-up (sort the p-values, find the largest rank $i$ with $p_{(i)} \le \alpha i / d$, reject
  ranks 1 to $i$). With no drift both procedures give the same weekly false-alarm rate (when every null is true, BH
  controls the same family-wise rate). With one real shift, BH rejects more of the *other* features (9.6% of weeks
  against 6.4%): once one discovery is made, BH relaxes the threshold for the rest. That is the trade: BH finds more
  real effects when there are several, at the cost of some extra false alarms. Here a 0.2 sd shift at 1,500 rows is
  so easy that both have power 0.996; a strong answer tries a smaller shift (0.1 sd) to see the procedures differ.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) interval under calibration (not a bootstrap of the realized labels alone) | 2 |
| (a) reports the alert week and explains why it cannot be earlier than the AUC alert | 2 |
| (a) notices and handles the week-5 false alarm | 1 |
| (b) correct BH step-up, checked on a small example | 2 |
| (b) false-alarm rate and power for both, with the trade-off explained | 2 |
| Readable code, seeds, type hints | 1 |

**Likely mistakes:**
- Building the interval by bootstrapping the realized labels and checking whether the mean predicted probability is
  inside it: that works, but then the interval's width is about the labels, not the model, and the answer must say so.
- Claiming the calibration check detects concept drift "without labels": it uses the labels.
- Implementing BH as "reject $p_{(i)} \le \alpha i/d$ independently for each $i$" (step-down by mistake), which can
  skip a rank that should be rejected.

## Exercise 3 (think)

**Strong answer:** *Daily:* schema, null rates, unseen categories and volume per input (catches pipeline bugs within a
day); feature PSI against a frozen reference with a Bonferroni-corrected test and a size threshold; prediction PSI and
the share of customers above the action threshold (how many retention offers we are about to send). *Weekly:* a
review of warnings and slices (region, plan, tenure), and **early proxies** for churn that arrive before day 90:
cancellation-page visits, support complaints, downgrades, usage drop in the first 30 days. Each proxy is correlated
with churn on historical data, so a change in the relation between score and proxy is a leading signal of concept
drift. *At day 90:* AUC, calibration and lift per monthly cohort, with bootstrap intervals, compared with the
reference. *Alerts:* pipeline breaks and large input or prediction shifts go to the on-call data engineer and the
model owner the same day; proxy and quality changes go to the model owner and the retention team weekly. *Day 1 of an
alert:* check upstream deploys and raw rows; if the inputs are broken, fix the pipeline and, if predictions are
affected, pause the automated offers or fall back to the previous model or a rule. *Not caught before day 90:* a
change in why customers leave that leaves inputs, predictions and the proxies unchanged, for example a competitor's
price cut that makes loyal-looking users leave.

**Weak answer:** "Run PSI on all the features every day and retrain the model whenever PSI is above 0.25. Check the
accuracy after 90 days."

**Why the weak one fails:** it retrains on drift without evidence that the model got worse (and on data whose labels
do not exist yet), has no proxies for the 90-day gap, no owner or runbook, no multiple-testing control, and does not
admit what it cannot detect.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Daily input and prediction monitoring with multiple-testing control | 2 |
| Early quality proxies tied to churn, with how they would be validated | 3 |
| Label-time quality per cohort with intervals | 1 |
| Alert routing (who, how fast) and a day-1 action, including a fallback | 2 |
| Names a change the signals would miss | 2 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: KS and empirical CDFs → A6.3a, J2.2;
PSI and KL → A6.4, J2.2; multiple comparisons and BH → A6.3b; bootstrap intervals → A6.2; calibration → B4.1;
monitoring design → J2.2, I4.5.
