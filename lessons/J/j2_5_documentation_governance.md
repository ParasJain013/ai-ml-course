# J2.5 Documentation and governance

**Core** · `[RAI]` · Part J, week J2 (course week 29) · ~1.5 h · Lab:
[`labs/J/j2_5_documentation_governance.py`](../../labs/J/j2_5_documentation_governance.py)

## Why it matters

A deployed model is a decision-making system that other people will maintain, audit and be affected by. Three
questions come up in every review, every interview and every incident: *what is this model for and how good is it,
for whom?* (the model card), *what data made it?* (the datasheet), and *what does it do with people's data?* (privacy,
logging and retention). This lesson generates a model card and a datasheet from measured facts instead of typing
them, builds the core idea of **differential privacy** from scratch with two small mechanisms, shows what DP training
costs in accuracy, and writes a logging and retention policy for the J2.1 service.

## Prerequisite check

- Can you compute a selection rate, TPR and FPR per group, and say why a group of 100 people gives a wide interval?
  If not, revisit [B4.6](../B/b4_6_fairness_model_cards.md) and [A6.2](../A/a6_2_confidence_intervals_bootstrap.md).
- Do you know the Laplace distribution's density and that its variance is $2b^2$? If not, revisit
  [A5.2](../A/a5_2_common_distributions.md).
- Can you describe how the I4 guardrails redact PII before a prompt is logged? If not, revisit
  [I4.1](../I/i4_1_guardrails.md).
- Do you know what a gradient step in logistic regression computes? If not, revisit
  [B2.1](../B/b2_1_logistic_regression.md).

## Intuition

**Documentation as an artefact of the pipeline.** A model card (Mitchell et al., 2019) and a datasheet (Gebru et al.,
2021) are short documents that answer fixed questions. Written by hand at the end of a project, they drift from the
truth: the AUC in the card is from an older run, a group was never measured. Generate the numbers from the same code
that produced the model (the eval table, the bootstrap intervals, the per-group rates), and write only the judgement
parts by hand: intended use, out-of-scope uses, limitations, ethics. Then the card is rebuilt with each model version,
like an OpenAPI spec generated from code.

**Differential privacy (DP).** Imagine asking 2,000 people "have you ever cheated on your taxes?" Nobody answers
honestly if the answer can be traced back. **Randomized response** fixes this: each person flips a biased coin in
private; with probability $p$ they tell the truth, otherwise they say the opposite. Any single "yes" is deniable (it
may be a lie forced by the coin), but because you know $p$, you can still estimate the share of true yeses across
everyone. The more often people lie, the more private each answer and the noisier the estimate.

DP makes this precise. A mechanism is **ε-differentially private** if adding or removing any one person changes the
probability of any output by at most a factor $e^{\varepsilon}$. Small ε (0.1) means one person's data barely moves
anything: strong privacy, noisy answers. Large ε (8) means weak privacy. The **privacy budget** ε is spent each time
you answer a query: two answers about the same people at ε each cost $2\varepsilon$ in total.

**The Laplace mechanism** answers a numeric query (a count, a sum) by adding noise drawn from a Laplace distribution
whose width is set by how much one person can change the answer (the **sensitivity**) divided by ε. For a count, one
person changes it by at most 1.

**DP-SGD** applies the same idea to training: in each step, clip every example's gradient to a maximum norm (so no
single example can push the weights far) and add Gaussian noise to the sum (so the step does not reveal whether any
one example was present). It costs accuracy and needs per-example gradients, which is why it is rarer than people
expect. An accountant (a library such as Opacus) adds up how much ε the whole run spent.

**Retention and logging.** Every log line of a prediction service is personal data if it contains inputs about a
person. A policy says which fields are logged, how PII is redacted *before* writing (never "we'll clean it later"),
how long each kind of log is kept, who may read it, and how a deletion request is handled.

> **Bridge:** this is the GDPR and SOC 2 work you have done on backends: data minimisation, retention jobs, access
> control, the right to erasure. **Where it breaks:** a database row can be deleted, but a model trained on that row
> keeps what it learned from it. Deleting the training row does not remove it from the weights; only retraining
> without it (or a training method designed for removal) does. Say this honestly in the policy instead of promising
> erasure you cannot deliver.

**Regulation.** Know that it exists and where it applies; do not try to be a lawyer. The EU AI Act classifies some
uses of AI (for example credit scoring, hiring, education) as high-risk, with duties on documentation, data
governance, human oversight and logging, phased in over several years. GDPR already applies to personal data in
training and logs. VERIFY (as of 2026-12): which obligations are in force, and what your employer's legal team says
applies to your product.

## The math

**Symbols**

| Symbol | Meaning | Unit |
|---|---|---|
| $\varepsilon$ | privacy budget; smaller is more private | ≥ 0, unitless |
| $p$ | probability a respondent tells the truth in randomized response | in $(0.5, 1)$ |
| $\pi$ | true share of "yes" in the population | in $[0, 1]$ |
| $\lambda$ | share of "yes" among the randomized answers | in $[0, 1]$ |
| $n$ | number of respondents | int |
| $\Delta$ | sensitivity: the most one person can change the query's answer | units of the query |
| $b$ | scale of the Laplace noise | units of the query |
| $C$ | per-example gradient clipping norm in DP-SGD | gradient norm |
| $\sigma$ | noise multiplier in DP-SGD (noise std is $\sigma C$) | unitless |

**Randomized response.** Choose $p = e^{\varepsilon}/(1 + e^{\varepsilon})$. Then for one respondent

$$\frac{P(\text{says yes} \mid \text{true yes})}{P(\text{says yes} \mid \text{true no})} = \frac{p}{1-p} = e^{\varepsilon},$$

which is exactly the DP bound: whatever the answer, it is at most $e^\varepsilon$ times more likely under one truth
than the other. The expected share of "yes" answers is $\lambda = p\pi + (1-p)(1-\pi)$; solving for $\pi$ gives the
unbiased estimate

$$\hat\pi = \frac{\hat\lambda - (1-p)}{2p - 1}.$$

With fixed true answers, each answer is flipped independently with probability $1-p$, so
$\mathrm{SD}(\hat\lambda) = \sqrt{p(1-p)/n}$ and

$$\mathrm{SD}(\hat\pi) = \frac{\sqrt{p(1-p)/n}}{2p - 1}.$$

As $\varepsilon \to 0$, $p \to 0.5$ and the denominator $2p - 1 \to 0$: the error explodes.

**Laplace mechanism.** Release $f(D) + \text{Laplace}(0, b)$ with $b = \Delta/\varepsilon$. The Laplace density is
$\frac{1}{2b}e^{-|x - \mu|/b}$. For neighbouring datasets $D, D'$ (one person different), $|f(D) - f(D')| \le \Delta$,
so the ratio of output densities at any $x$ is
$e^{(|x - f(D')| - |x - f(D)|)/b} \le e^{\Delta/b} = e^{\varepsilon}$. The noise has standard deviation
$\sqrt{2}\, b = \sqrt{2}\Delta/\varepsilon$, and 95% of the noise lies within $\pm b \ln 20$ (since
$P(|X| > t) = e^{-t/b}$; set it to 0.05).

**DP-SGD step.** For a batch $B$ of examples with gradients $g_i$:

$$\tilde g_i = g_i \cdot \min\!\left(1, \frac{C}{\lVert g_i \rVert}\right), \qquad w \leftarrow w - \frac{\eta}{|B|}\left(\sum_{i \in B} \tilde g_i + \mathcal N(0, \sigma^2 C^2 I)\right).$$

Clipping bounds each example's influence to $C$ (its sensitivity); the noise hides it. The noise per step is $\sigma
C / |B|$ in the averaged gradient, so larger batches dilute it, which is why DP training uses large batches.

## Worked example by hand

- ε = ln 3 ≈ 1.10: $p = 3/(1+3) = 0.75$. Each person tells the truth 3 times in 4.
- Observed yes share 0.40: $\hat\pi = (0.40 - 0.25)/(2 \times 0.75 - 1) = 0.15/0.50 = 0.30$.
- Privacy check: $0.75/0.25 = 3 = e^{\varepsilon}$.
- Laplace for a count ($\Delta = 1$) at ε = 0.5: $b = 1/0.5 = 2$, noise SD $\sqrt 2 \times 2 = 2.83$; 95% of releases
  of a true count of 120 fall within $120 \pm 2 \ln 20 = 120 \pm 6.0$.

```text
== worked example by hand ==
randomized response, epsilon = ln 3 = 1.0986: answer truthfully with p = e^eps / (1 + e^eps) = 0.75, lie with 0.25
observed yes share 0.40 = p*pi + (1-p)*(1-pi) -> pi_hat = (lam - (1-p)) / (2p - 1) = (0.40 - 0.25) / 0.50 = 0.30
P(says yes | yes) / P(says yes | no) = 0.75 / 0.25 = 3.0 = e^eps
Laplace mechanism for a count (sensitivity 1), epsilon 0.5: scale b = 1 / 0.5 = 2; noise std = sqrt(2) x b = 2.83
a true count of 120 is released as 120 + Laplace(0, 2); 95% of releases fall within +/- b ln 20 = +/- 6.0
```

## Key plot

![Two log-log panels against epsilon from 0.1 to 4. Left: randomized-response error falls from about 0.22 at epsilon 0.1 to 0.003 at epsilon 4, simulated points on the theory line. Right: the standard deviation of a Laplace-noised count falls from about 14 to 0.35, on the line sqrt(2)/epsilon](img/j2_5_privacy_vs_error.png)

Both mechanisms follow their formulas: a tenfold smaller ε costs roughly tenfold more error. Privacy is a dial, and
the plot is the price list.

## From scratch in Python

**The model card, generated.** The lab trains a gradient-boosted model on UCI Adult with race and sex excluded from
the inputs (kept for the audit), then `render_model_card(facts)` fills the STYLE_GUIDE §6.10 template. The numbers
come from code: the test AUC with a bootstrap interval (A6.2), a baseline, the library versions from
`importlib.metadata`, and a per-group table (B4.6) with a bootstrap interval on each TPR. Groups under 100 test rows
would be listed as "not reported" rather than given a meaningless rate.

```text
== data ==
UCI Adult: 48,842 rows; train 36,631, test 12,211
```

```text
== model card: measured, not typed ==
wrote outputs/j2_5/MODEL_CARD.md: 38 lines, sections ['Model details', 'Intended use', 'Out-of-scope uses', 'Data', 'Metrics', 'Decision threshold', 'Metrics by group', 'Known limitations', 'Ethical considerations']
test AUC 0.929 [0.925, 0.934], baseline 0.831
  sex  Female             n 4,009  base 0.102  selected 0.077  TPR 0.578 [0.536, 0.633]  FPR 0.021
  sex  Male               n 8,202  base 0.307  selected 0.266  TPR 0.679 [0.663, 0.698]  FPR 0.084
  race Amer-Indian-Eskimo n   108  base 0.111  selected 0.120  TPR 0.417 [0.112, 0.750]  FPR 0.083
  race Asian-Pac-Islander n   407  base 0.305  selected 0.258  TPR 0.661 [0.578, 0.735]  FPR 0.081
  race Black              n 1,168  base 0.111  selected 0.098  TPR 0.654 [0.571, 0.729]  FPR 0.029
  race Other              n   109  base 0.092  selected 0.083  TPR 0.600 [0.286, 0.886]  FPR 0.030
  race White              n 10,419  base 0.254  selected 0.216  TPR 0.667 [0.651, 0.685]  FPR 0.062
  not reported (< 100 test rows): []
```

Read the table the way a reviewer would:

- The model finds 57.8% of high-income women and 67.9% of high-income men (TPR), and the intervals do not overlap:
  that gap is real, not noise. Removing `sex` from the inputs did not remove it (`relationship` = Husband/Wife is a
  proxy, B4.6).
- Selection rates (7.7% versus 26.6%) mostly follow the base rates (10.2% versus 30.7%): the data record 1994
  inequality, and the card says the model would reproduce it.
- The Amer-Indian-Eskimo TPR of 0.417 has an interval from 0.112 to 0.750: with 108 people (12 positives) it is
  impossible to say whether the model is worse for this group. The honest card says "not known", and the fix is more
  data, not a smaller interval.

**The datasheet.** The measurable parts of the datasheet (rows, positive rate, group shares, missing values,
duplicates) are computed; the rest (motivation, collection, labelling, PII, licence, maintenance) are written once by
a person and stored as JSON next to the data snapshot.

```text
== datasheet: what the data are ==
rows 48,842, positive rate 0.2393, sex shares {'Male': 0.668, 'Female': 0.332}
missing values ('?'): {'workclass': 2799, 'occupation': 2809, 'native_country': 857}; exact duplicate rows: 52
```

Missing values arrive as the string `'?'`, not as NaN: a datasheet that only counted NaN would report zero.

**Randomized response.** `randomized_response(truth, eps, gen)` keeps each true answer with probability
$p = e^\varepsilon/(1+e^\varepsilon)$ and flips it otherwise; `estimate_rate(answers, eps)` applies $\hat\pi$. The lab
runs 500 surveys of 2,000 people (true yes share 0.302) at each ε:

```text
== randomized response: error grows as epsilon shrinks ==
epsilon 0.10: truthful with p = 0.525; mean estimate 0.302 (truth 0.302); error (RMSE) 0.2213, theory 0.2235
epsilon 0.25: truthful with p = 0.562; mean estimate 0.302 (truth 0.302); error (RMSE) 0.0858, theory 0.0892
epsilon 0.50: truthful with p = 0.622; mean estimate 0.305 (truth 0.302); error (RMSE) 0.0458, theory 0.0443
epsilon 1.00: truthful with p = 0.731; mean estimate 0.302 (truth 0.302); error (RMSE) 0.0221, theory 0.0215
epsilon 2.00: truthful with p = 0.881; mean estimate 0.303 (truth 0.302); error (RMSE) 0.0100, theory 0.0095
epsilon 4.00: truthful with p = 0.982; mean estimate 0.302 (truth 0.302); error (RMSE) 0.0029, theory 0.0031
```

The estimate is unbiased at every ε (mean ≈ 0.302), but at ε = 0.1 a single survey can be off by ±0.44 (two standard
errors) on a quantity that is 0.30: useless. At ε = 1 the error is 0.02, which is fine for most decisions.

**The Laplace mechanism.** The query is "how many people aged 60+ earn over $50K?" Removing one of them changes the
answer by 1, so $\Delta = 1$.

```text
== Laplace mechanism: a noisy count ==
query: how many people aged 60+ earn >50K? true answer 985; without one of them 984 (sensitivity 1)
epsilon 0.10: scale  10.0; one release    989.7; std over 500 releases 14.23 (theory sqrt(2)/eps = 14.14)
epsilon 0.25: scale   4.0; one release    985.7; std over 500 releases  5.57 (theory sqrt(2)/eps =  5.66)
epsilon 0.50: scale   2.0; one release    985.2; std over 500 releases  2.67 (theory sqrt(2)/eps =  2.83)
epsilon 1.00: scale   1.0; one release    985.2; std over 500 releases  1.46 (theory sqrt(2)/eps =  1.41)
epsilon 2.00: scale   0.5; one release    984.7; std over 500 releases  0.65 (theory sqrt(2)/eps =  0.71)
epsilon 4.00: scale   0.2; one release    985.3; std over 500 releases  0.35 (theory sqrt(2)/eps =  0.35)
epsilon 0.5: density ratio of the two neighbouring datasets' outputs ranges 0.607 to 1.649; e^0.5 = 1.649: bounded by e^eps: OK
```

The last line is the guarantee, checked numerically: on a grid of possible outputs, the density with the person
present divided by the density without them never exceeds $e^{0.5} = 1.649$ (nor falls below $e^{-0.5} = 0.607$). An
attacker who sees the released number cannot tell much about whether that one person is in the data. On a count of
985, noise of a few units costs almost nothing; on a count of 5 the same noise would swamp it. DP protects
individuals and keeps large aggregates, which is what you want.

Notice the 500 releases in the simulation. If you really published 500 noisy answers to the same query, their
average would reveal the true count to within 0.1, and the total budget would be $500 \times 0.5 = 250$: no privacy.
Every query spends budget; a real system tracks the total and refuses queries when it runs out.

**DP-SGD, at concept level.** `dp_sgd(sigma, gen)` trains logistic regression on the five standardized numeric
features with batches of 32: it computes one gradient per example, clips each to norm $C = 1$, sums them, adds
$\mathcal N(0, (\sigma C)^2)$ noise and takes the step.

```text
== DP-SGD idea: per-example clipping and noise ==
noise multiplier 0.0: test accuracy 0.8146
noise multiplier 0.5: test accuracy 0.8138
noise multiplier 1.0: test accuracy 0.8124
noise multiplier 2.0: test accuracy 0.8062
noise multiplier 4.0: test accuracy 0.7944
majority-class accuracy 0.7607; no privacy accounting here (the epsilon of a DP-SGD run needs an accountant, e.g. Opacus: VERIFY (as of 2026-12))
```

More noise costs accuracy: 2 points at $\sigma = 4$, a third of the way from the model to predicting "low income" for
everyone. This model has 6 weights and 36,000 examples; DP is much more expensive for deep networks with millions of
weights and small datasets, where the noise is added in every dimension. The lab does not compute the ε this run
spent: that needs an accountant that tracks the sampling rate, σ and the number of steps, and it is the part not to
write yourself.

**Logging policy for the J2.1 service.** Each record holds the date, a pseudonymous user id, the model version, the
output and a free-text note. `redact()` replaces emails and phone numbers *before* the record is written (the I4.1
regexes; a production system adds a named-entity detector). `pseudonym()` is a salted SHA-256, so logs can be joined
per user without storing who the user is; the salt lives in a secret store (whoever has the salt and a list of user
ids can reverse it, so it is pseudonymous, not anonymous).

```text
== logging policy: redaction, retention, deletion ==
one log record: {'date': '2026-11-01', 'user': '2e82de4203fc7720', 'model_version': '1', 'probability': 0.42, 'note': 'user [EMAIL] called from [PHONE] about a decision'}
retention 30 days on 2026-12-10: 80 records -> 62 (oldest kept 2026-11-10)
deletion request from alice: 62 -> 31 records; her pseudonym 2e82de4203fc7720 no longer appears: True
the model trained on data that included her row is unchanged: deleting a log row does not remove it from the weights (retrain, or document why not)
```

The policy, written as a table you would put in the service's README:

| Data | Logged? | Redaction | Kept for | Who can read it |
|---|---|---|---|---|
| Model inputs (features) | Only what monitoring needs (J2.2) | Direct identifiers never; pseudonymous user id | 30 days, then aggregated drift statistics only | ML on-call team |
| Prediction, model version, latency, request id | Yes | none needed | 90 days | ML and service teams |
| LLM prompts and completions (I4) | Sampled, for evals | PII redacted before writing | 30 days; opt-in eval sets kept until deleted | Eval owners, through an audited tool |
| Labels joined to predictions | Yes, for quality monitoring | pseudonymous id | Until the next retrain plus one cycle | ML team |

A deletion request: delete the user's rows from every log and dataset by their pseudonym, confirm it in an audit
log (which records that a deletion happened, not what was deleted), and either retrain on the next cycle without
them or document why the current weights are kept until then.

## In practice

- **When to use it:** a model card and datasheet for every model that leaves your laptop, generated in CI next to the
  J2.3 gates. DP when you publish statistics or models trained on sensitive data and the people in it need a formal
  guarantee (census, health, telemetry); not for every internal dashboard. A logging and retention policy for every
  service, written before launch.
- **Failure modes:**
  - *Hand-typed cards:* the numbers go stale. Notice it by diffing the card's numbers against the registered run;
    fix it by generating them.
  - *Aggregate-only metrics:* a model can be fine overall and bad for a small group. Always slice, and say when a
    slice is too small to judge.
  - *"We removed the sensitive column":* proxies remain (relationship → sex). Audit outcomes per group anyway.
  - *Misreading ε:* "we use DP" without the ε, the unit (per user or per record) and the number of queries means
    nothing; ε = 50 is a label, not a guarantee.
  - *Spending the budget silently:* many queries at small ε add up. Track the total.
  - *Logging raw inputs "for debugging":* PII ends up in log storage with wide access and no expiry. Redact before
    writing; set retention in the storage itself (lifecycle rules), not in a cron job someone forgets.
  - *Promising erasure from the model:* deleting the row does not remove its influence on the weights.
- **Defaults that work:**
  - A `render_model_card()` step in CI that fails if any required section is empty.
  - Per-group TPR, FPR and selection rate with bootstrap intervals; groups under about 100 marked "not reported".
  - Randomized response or Laplace for one-off statistics; a library (OpenDP, Opacus: VERIFY (as of 2026-12)) for
    anything real, never a hand-rolled accountant.
  - Pseudonymous ids with a secret salt, redaction before logging, 30–90 day retention by class, access through
    audited tools, a written deletion procedure.

## Exercises

Save your work to `my-work/J/j2_5_documentation_governance.md` (and `.py`) and ask for a review.

1. **By hand:** (a) For randomized response at ε = 0.5 with $n = 2{,}000$, compute $p$, then $\mathrm{SD}(\hat\pi)$.
   How many respondents would you need at ε = 0.5 to get the same SD as at ε = 1 with 2,000 people
   ($\mathrm{SD} = 0.0215$)? (b) A dashboard publishes the number of users in each of 12 regions every day, each with
   the Laplace mechanism at ε = 0.1. Each user is counted in exactly one region. What is the total ε spent per day,
   and per 30 days? (Hint: because a user is in only one region, the 12 counts together have sensitivity 1.) (c) A
   group in a model card has 60 positives and the TPR is 0.70. Estimate the 95% interval width with the normal
   approximation $\pm 1.96\sqrt{\hat p(1-\hat p)/n}$ and say whether you would report the number.
2. **Code:** (a) Turn the lab's model card into the P9 model card: fill `render_model_card()` from your P9 MLflow run
   and eval table, add the sections the P9 brief asks for (training data snapshot id, safety findings in the F3.3
   style, base-model licence), and make it fail loudly if any number is missing. (b) Implement a privacy-budget
   tracker: a class that answers Laplace count queries on a dataframe, adds up ε, and refuses a query that would go
   over a total budget; show that asking the same query 20 times at ε = 0.1 is refused after a total of 1.0. (c) Run
   the lab's DP-SGD with batch sizes 32, 128 and 512 at $\sigma = 4$ and explain the accuracy change with the formula
   for the noise in the averaged gradient.
3. **Think:** A product manager wants to keep every LLM prompt and completion forever "to fine-tune on later" (J1.3).
   Write the half-page you would send them: what the risk is (PII, consent, deletion requests, the weights point),
   what you propose instead (retention, sampling, opt-in, redaction, a curated eval and training set), and what
   regulation you would ask the legal team about. Be specific about the numbers (how long, how much).

## Takeaways

1. Generate model cards and datasheets from the code that trains and evaluates the model; write only the judgement
   parts by hand. Report per-group rates with intervals, and say "not known" for groups too small to judge.
2. ε-differential privacy bounds how much any one person can change any output, by a factor $e^\varepsilon$; smaller ε
   is more private and noisier, and every query spends budget.
3. Randomized response ($p = e^\varepsilon/(1+e^\varepsilon)$) and the Laplace mechanism ($b = \Delta/\varepsilon$,
   SD $\sqrt 2\, b$) matched their formulas: ten times smaller ε, about ten times more error.
4. DP-SGD clips each example's gradient and adds Gaussian noise; here σ = 4 cost 2 points of accuracy on a 6-weight
   model, and the cost grows for large networks. Use a library accountant for ε.
5. Redact before logging, pseudonymize with a secret salt, set retention per data class, and handle deletion
   honestly: deleting a row does not remove it from trained weights.

**What builds on this:** P9 and the CP5 checkpoint (the finished model card and datasheet); P12 (the capstone's
model card and policy); L2.2 system design cases (privacy and logging questions).
