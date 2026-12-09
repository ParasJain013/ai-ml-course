# Answer key: J2.4 Deployment

Lesson: [`lessons/J/j2_4_deployment.md`](../../../lessons/J/j2_4_deployment.md)

## Exercise 1 (by hand)

**Solution:**

(a) $n = wN = 0.05 \times 40{,}000 = 2{,}000$ requests per hour.

(b) With paired comparisons $\delta_i = \mathbb{1}[v_2 \text{ positive}] - \mathbb{1}[v_1 \text{ positive}]$ is $+1$ or
$-1$ on the 6% of requests where the versions disagree and 0 elsewhere. With equal $+1$ and $-1$ counts the mean is
about 0 and $s_\delta^2 \approx 0.06$, so $s_\delta \approx 0.245$. The half-width of a 95% interval is
$1.96\, s_\delta/\sqrt{n} = 0.015$, so $\sqrt{n} = 1.96 \times 0.245 / 0.015 = 32.0$ and $n \approx 1{,}024$ canary
requests. At 2,000 canary requests per hour that is about **31 minutes**. (Unpaired, each rate would have a standard
error of $\sqrt{0.2 \times 0.8/n}$ on its own sample and the difference of two independent samples about
$\sqrt{2 \times 0.16/n}$, which needs $n \approx 5{,}500$ per side for the same half-width: pairing is over 5× cheaper.)

(c) Dependencies before code: 20 code changes push $20 \times 0.1 = 2$ MB; 2 dependency changes push the dependency
layer and the code layer above it, $2 \times 350.1 = 700.2$ MB; total about **702 MB** a month (the base is cached).
Code before dependencies: every one of the 22 changes invalidates both layers: $22 \times 350.1 = 7{,}702$ MB, about
**11× more**, and every build reinstalls everything.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) 2,000 per hour | 1 |
| (b) uses the disagreement rate for $s_\delta$ ($\approx 0.245$) | 2 |
| (b) about 1,000 requests and about 30 minutes | 2 |
| (b) notes why pairing needs fewer requests than two independent samples | 1 |
| (c) about 702 MB with the right order | 2 |
| (c) about 7,700 MB with the wrong order, with the cache-invalidation reason | 2 |

**Likely mistakes:**
- Using $\sqrt{0.2 \times 0.8}$ (the spread of one rate) in the paired formula: that is the unpaired noise.
- Forgetting that a changed layer invalidates every layer after it, so a dependency change also re-pushes the code
  layer.
- Counting the base image in every push: it is cached in the registry after the first push.

## Exercise 2 (code)

**Solution:** [`j2_4_deployment_ex2.py`](j2_4_deployment_ex2.py). It loads the service and the model store the lab
writes. Real output (the latency ratio varies from run to run):

```text
(a) v2 + 30 ms: 199 paired requests, error gap +0.000, positive-rate shift 0.015, p95 ratio ~5x -> ROLL BACK: p95 latency
(b) 1,000 requests at 10%: HOLD: 95 < 150 paired requests, extend the stage
(c) good v2, stages of 1000 requests at 10%, 50 salts:
    tau_r = 0.03: 4 of 50 good canaries rolled back (canary sizes 83-121)
    tau_r = 0.05: 0 of 50 good canaries rolled back (canary sizes 83-121)
    tau_r = 0.08: 0 of 50 good canaries rolled back (canary sizes 83-121)
~ elapsed: 14.3 s
```

What a full-marks solution has:

- **(a)** Latency measured per request for both versions on the same requests, p95 compared as a ratio, and a v2 that
  is slow but otherwise correct, so only the latency rule trips (positive-rate shift 0.015, well under 0.05). A strong
  answer notes that in-process timings are optimistic and the threshold should be checked against real network
  latency.
- **(b)** A third outcome. A rule that must decide on 95 requests will either be too lax (miss real problems) or too
  strict (roll back good versions); holding and extending the stage is the honest choice.
- **(c)** A simulation that is fast because it does not need HTTP: the rule depends only on which requests land in
  the canary, so precompute both versions' predictions and vary the bucket salt. At $\tau_r = 0.03$, 4 of 50 good
  canaries (8%) would be rolled back by chance with about 100 requests; at 0.05, none. The threshold and the stage
  size must be chosen together: the lesson's 0.05 works for about 100 paired requests and a model pair that disagrees
  on a few percent of decisions.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) paired latency, p95 ratio rule, demonstrated with a slow-but-correct v2 | 3 |
| (b) a hold outcome with a minimum sample, demonstrated | 2 |
| (c) false-rollback rate for three thresholds from many random assignments | 3 |
| (c) conclusion that threshold and stage size go together | 1 |
| Readable code, no copy of the lab's internals beyond what is needed | 1 |

**Likely mistakes:**
- Comparing v2's p95 with v1's p95 measured on *other* requests or at another time.
- Simulating (c) by rerunning the same assignment 50 times (same salt), which gives 0 or 50 and no rate.
- Testing the false-rollback rate on the bad v2 and calling it a "false" rollback.

## Exercise 3 (think)

**Strong answer:** *(i) Recommendations, nightly:* yes to almost full automation, because errors are cheap and
reversible and nightly retraining makes manual approval a bottleneck that people will rubber-stamp. Automate the
gates (J2.3), shadow for an hour, canary at 5% → 50% → 100% with rules on errors, latency, the score distribution and
an online metric (click-through on the canary users versus control), and automatic rollback. Pull the model by alias,
so promotion and rollback are alias moves and the image changes only when code does. A human reviews a weekly report
and is paged only when a rollback fires twice in a row. *(ii) Loan approval, quarterly:* automate the build, tests,
shadow and the canary mechanics, but put a human approval before the canary and before 100%: a model risk or
compliance owner signs off on the model card (J2.5), the fairness slices, and the shadow comparison (how many
decisions change, for whom). The rollback rule watches the approval rate overall and per group, the score
distribution, and error rates; labels (defaults) arrive months later, so the shadow and canary comparisons are the
main evidence. Bake the model into the image (image digest = the exact artefact that was approved) or at least pin
the version rather than an alias, because "what exactly made this decision?" must be answerable for each
application; keep the previous image for rollback. *Against full automation for (ii):* regulators and customers may
require human accountability for the release decision (VERIFY (as of 2026-12) the rules where you work).

**Weak answer:** "Fully automatic is best practice for both because it is faster and avoids human error; use canary
deployments with error-rate monitoring."

**Why the weak one fails:** it ignores the difference in cost of mistakes and reversibility, watches only error rates
(which miss bad models), has no approval or accountability for the regulated case, and does not decide baking versus
pulling.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Different answers for the two models, justified by cost and reversibility of mistakes | 2 |
| Recommendations: what is automated, the rollback signals, including an online metric | 2 |
| Loans: where humans approve and what they review (model card, slices, shadow diff) | 3 |
| Loans: rollback signals given delayed labels | 1 |
| Bake versus pull decided for each, with the reason | 2 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: canary sizing and paired differences →
J2.4, J2.3, A6.2; Docker layers and reproducible builds → J2.4; rollback rules → J2.4, J2.2; governance and approvals
→ J2.5, B4.6.
