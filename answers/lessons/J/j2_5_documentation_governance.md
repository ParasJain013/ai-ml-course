# Answer key: J2.5 Documentation and governance

Lesson: [`lessons/J/j2_5_documentation_governance.md`](../../../lessons/J/j2_5_documentation_governance.md)

## Exercise 1 (by hand)

**Solution:**

(a) $p = e^{0.5}/(1 + e^{0.5}) = 1.6487/2.6487 = 0.6225$. $p(1-p) = 0.2350$, $\sqrt{0.2350/2000} = 0.01084$,
$2p - 1 = 0.2449$, so $\mathrm{SD}(\hat\pi) = 0.01084/0.2449 = 0.0443$ (the lab's simulation: 0.0458).
SD scales as $1/\sqrt n$, so to reach 0.0215 you need $n = 2000 \times (0.0443/0.0215)^2 \approx 2000 \times 4.25
\approx$ **8,500 respondents**: halving ε costs about 4× the sample here.

(b) Each user is in exactly one region, so adding or removing one user changes exactly one of the 12 counts by 1: the
vector of counts has sensitivity 1, and releasing all 12 at ε = 0.1 each spends **0.1 per day** in total (parallel
composition). Over 30 days the releases are about the same users, so the budgets add: **3.0 per 30 days** (sequential
composition). A strong answer notes that 3.0 is weak privacy and suggests releasing weekly, or at a smaller ε.

(c) $\sqrt{0.7 \times 0.3/60} = 0.0592$, $1.96 \times 0.0592 = 0.116$: the interval is about $0.70 \pm 0.12$, i.e.
0.58 to 0.82, a width of 0.23. Report it *with the interval* and a note that it cannot be compared with other groups
whose rates differ by less than about 0.1; do not drop it silently, and do not report 0.70 alone.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) $p = 0.6225$ and SD ≈ 0.044 | 2 |
| (a) about 8,500 respondents via $1/\sqrt n$ scaling | 2 |
| (b) 0.1 per day, with the one-region reason | 2 |
| (b) 3.0 per 30 days, with the "budgets add over repeated releases" reason | 2 |
| (c) interval ±0.12 and a reporting decision with the interval | 2 |

**Likely mistakes:**
- Using $p = 0.5 + \varepsilon$ or $p = e^{-\varepsilon}$ instead of $e^\varepsilon/(1+e^\varepsilon)$.
- (b) Multiplying by 12 regions: 1.2 per day. That would be right if a user could be in all 12 counts.
- (b) Saying "each day is a fresh ε of 0.1, so 0.1 forever": composition across releases is the whole point.
- (c) Computing the interval with $n$ = the group size instead of the number of positives (TPR is a rate among
  positives).

## Exercise 2 (code)

**Solution:** (b) and (c) in [`j2_5_documentation_governance_ex2.py`](j2_5_documentation_governance_ex2.py). Real
output:

```text
(b) answered 10 queries, then refused: spent 1.00 of 1.0; a query at 0.1 would exceed it
    mean of the 10 answers 984.5 (true 985): repeated queries average the noise away, which is exactly why they must spend budget
(c) sigma 4, 600 steps; noise std in the averaged gradient = sigma * C / batch
    batch  32: noise std 0.1250; accuracy 0.7944 (no noise 0.8146, cost +0.0202)
    batch 128: noise std 0.0312; accuracy 0.8135 (no noise 0.8148, cost +0.0012)
    batch 512: noise std 0.0078; accuracy 0.8132 (no noise 0.8135, cost +0.0003)
```

What a full-marks solution has:

- **(a)** The P9 card generated, not typed: every number (eval scores with CIs, slice results, snapshot id, base-model
  name and licence) read from the MLflow run, the eval table and the dataset manifest; safety findings from the F3.3
  red-team pass in the same format (prompt category, failure rate, example, mitigation); the judgement sections
  (intended use, out-of-scope uses, limitations) written by hand; and a check that raises if a required field is
  missing or `None`. The base-model licence is a VERIFY item: copy it from the model's page at the revision used.
- **(b)** The budget is checked *before* the query runs and spent whether or not the caller uses the answer. A float
  tolerance (ten times 0.1 is 0.9999999999999999), so exactly ten queries fit. A note that the
  tracker assumes every query is about the same people (sequential composition), the safe
  default.
- **(c)** The explanation: the noise in the averaged gradient has standard deviation $\sigma C/|B|$, so quadrupling the
  batch cuts it by 4. At batch 512 the cost is nearly gone. A strong answer adds that the privacy accounting also
  changes with the batch (a larger sampling rate $|B|/n$ spends more ε per step), so "just use bigger batches" is not
  free: for a fixed ε, an accountant trades batch size, steps and σ against each other.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) numbers read from the run and eval artefacts, not typed | 2 |
| (a) all P9-required sections present, including safety findings and licence | 1 |
| (a) fails loudly on a missing field | 1 |
| (b) budget checked before answering, refusal demonstrated after 1.0 | 2 |
| (b) explains why repeated queries must spend budget (averaging) | 1 |
| (c) three batch sizes run, cost explained by $\sigma C/|B|$ | 2 |
| (c) notes the accounting side of larger batches | 1 |

**Likely mistakes:**
- Spending budget only after a successful answer, so an exception path leaks free queries.
- Re-seeding the noise with the same seed for each query, so repeated queries return the same noisy answer. It looks
  safe but leaks if the seed is known, and breaks independence assumptions of the accounting.
- In (c), changing the batch without keeping the number of steps fixed, then attributing the change to noise alone.

## Exercise 3 (think)

**Strong answer:** "Keeping every prompt forever creates four problems. (1) *PII*: users paste names, emails, account
numbers and health details into prompts; an indefinite store of that is a breach waiting to happen and a GDPR
data-minimisation problem. (2) *Consent and purpose*: data collected to answer a question may not be usable for
training without telling users, depending on our terms and jurisdiction. (3) *Deletion requests*: we must find and
delete a user's prompts within the legal deadline; if they were already used to fine-tune, deleting the rows does not
remove them from the weights, so we would have to retrain or justify keeping the model. (4) *Cost and value*: most
raw logs are repetitive and low-quality for fine-tuning. Proposal: keep raw prompts and completions for **30 days**
for debugging, PII-redacted before writing, readable only through an audited tool by the on-call and eval owners;
keep **a 1–5% random sample** plus all thumbs-down/escalated conversations for **12 months** for evals, redacted and
pseudonymized; build the fine-tuning set from **opt-in** users or from that sample after human review, versioned as a
dataset (J1.2) with a datasheet, so a deletion request can be traced to which dataset versions and models it
touched. Questions for legal: whether our terms allow training use, the deletion deadline, whether any product use
counts as high-risk under the EU AI Act (VERIFY (as of 2026-12)), and data-residency rules for where logs are stored."

**Weak answer:** "We should keep the data because more data makes better models, but we should anonymize it first
and delete it if users ask."

**Why the weak one fails:** "anonymize" is undefined (redaction of free text is imperfect, pseudonyms are reversible
with the salt), it ignores consent and purpose, has no retention numbers or access rule, and promises deletion
without the weights caveat.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Names PII, consent/purpose, deletion and the weights point | 3 |
| A concrete counter-proposal with retention periods and sampling numbers | 3 |
| Redaction before writing, access control, audit | 2 |
| Specific questions for legal, regulation flagged as VERIFY | 2 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: DP mechanisms and composition → J2.5,
A5.2; intervals for small groups → A6.2, B4.6; logging, redaction and retention → J2.5, I4.1; model cards → B4.6,
J2.5.
