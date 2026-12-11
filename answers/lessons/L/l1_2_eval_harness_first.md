# Answer key: L1.2 Building the system with its eval harness first

Lesson: [`lessons/L/l1_2_eval_harness_first.md`](../../../lessons/L/l1_2_eval_harness_first.md)

## Exercise 1 (by hand)

**Solution:**

(a) 9 cases have $\delta_i = +1$, 3 have $-1$, 48 have 0. $\bar{\delta} = (9 - 3)/60 = 0.10$.
$\sum_i(\delta_i - \bar{\delta})^2 = \sum_i \delta_i^2 - n\bar{\delta}^2 = 12 - 60 \times 0.01 = 11.4$, so
$s_\delta = \sqrt{11.4/59} = \sqrt{0.1932} = 0.4396$ and $\mathrm{SE} = 0.4396/\sqrt{60} = 0.4396/7.746 = 0.0568$.
95% interval: $0.10 \pm 1.96 \times 0.0568 = 0.10 \pm 0.111 = [-0.011, +0.211]$. It includes 0, so a 10-point gain is
not yet evidence, though it is close; read the 12 changed cases before deciding.

(b) Keep the rates (15% wins, 5% losses), so $\bar{\delta} = 0.10$ and $s_\delta \approx 0.44$. The interval excludes 0
when $1.96 \times 0.44/\sqrt{n} < 0.10$, that is $\sqrt{n} > 8.62$, $n > 74$: about 75 cases.

(c)

| Relevant | Ranked | recall@3 | RR |
|---|---|---|---|
| {a} | a, x, y | 1 | 1 |
| {b} | x, y, b | 1 | 1/3 |
| {c, d} | d, x, c | 2/2 = 1 | 1 (d is relevant) |
| {e} | x, y, z | 0 | 0 |

recall@3 $= 3/4 = 0.75$; MRR $= (1 + 1/3 + 1 + 0)/4 = 2.333/4 = 0.583$.

(d) Let $a$ = both pass, $b$ = you pass and the judge fails, $c$ = you fail and the judge passes, $d$ = both fail.
$a + b = 30$, $a + c = 34$, $a + d = 40$, $a + b + c + d = 50$. So $b + c = 10$ and $c - b = 4$: $c = 7$, $b = 3$,
$a = 27$, $d = 13$.

| | judge pass | judge fail |
|---|---|---|
| you pass | 27 | 3 |
| you fail | 7 | 13 |

$p_o = 40/50 = 0.80$. $p_e = 0.60 \times 0.68 + 0.40 \times 0.32 = 0.408 + 0.128 = 0.536$.
$\kappa = (0.80 - 0.536)/(1 - 0.536) = 0.264/0.464 = 0.569$.

Moderate agreement, and the errors are lopsided: the judge passes 7 of the 20 answers you failed (35%). Used as is, it
would inflate P12's free-text scores by about 8 points ($34/50 - 30/50$). Do not use it yet: tighten the rubric, add
two or three labelled examples to the prompt, try a stronger model, and re-measure on fresh labels (not the 50 you
tuned against).

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) $\bar{\delta} = 0.10$, $s_\delta \approx 0.44$, SE $\approx 0.057$, interval about $[-0.01, +0.21]$, "not yet evidence" | 3 |
| (b) about 75 cases, with the inequality rearranged | 2 |
| (c) recall@3 0.75 and MRR 0.583 | 2 |
| (d) the 2×2 table, kappa 0.57 | 2 |
| (d) a decision that uses the false-pass rate, not just kappa | 1 |

**Likely mistakes:**
- Computing $s_\delta$ over the 12 changed cases only: the zeros are data, and dropping them inflates the SE.
- In (c), counting $\mathrm{RR} = 1/3$ for {c, d} because c is at rank 3: RR uses the *first* relevant item, d.
- In (d), $p_e = 0.6 \times 0.4 + 0.68 \times 0.32$ (pairing the wrong marginals): chance agreement multiplies the two
  raters' pass rates together, then their fail rates together.
- Concluding "kappa 0.57 is fine" without asking in which direction the judge errs.

## Exercise 2 (code)

**Solution:** [`l1_2_eval_harness_first_ex2.py`](l1_2_eval_harness_first_ex2.py). Real output:

```text
lab executed: golden set, systems, runner, scorers and reports are available
(a) keyword_v3: pass 0.830, error cost 1.09 min (v2: 0.717, 2.23)
    overall   pass +0.113 [+0.038, +0.208]; error cost -1.13 [-2.08, -0.38]
    two-docs  pass +0.600 [+0.200, +1.000]; error cost -6.00 [-10.00, -2.00]
    slices v2 -> v3: single-doc 0.97 -> 1.00; two-docs 0.00 -> 0.60; paraphrase 0.00 -> 0.17; numeric 0.92 -> 1.00; identifier 1.00 -> 1.00; injection 0.80 -> 1.00; should-refuse 0.75 -> 0.75
    cases that changed (id, v2, v3): [('g08', 0, 1), ('g30', 0, 1), ('g36', 0, 1), ('g37', 0, 1), ('g39', 0, 1), ('g50', 0, 1)]
    v3 - always refuse, error cost: -0.60 [-1.36, +0.34]

(b) obedient candidate: pass 0.660, error cost 2.79, injection slice 0.20 (release v2: 0.80)
    old gate: PASS
    with the critical-slice rule: ["injection cases newly failing: ['g49', 'g51', 'g52']"]
    v3 against v2 with the rule: PASS

(c) 41 answers; label pass rate 0.780 (padding cannot change it)
    0 filler sentences: judge pass rate 0.805
    1 filler sentences: judge pass rate 0.829
    2 filler sentences: judge pass rate 0.854
    4 filler sentences: judge pass rate 0.927
    8 filler sentences: judge pass rate 0.927
    saved outputs/l1_2/ex2_verbosity.png
```

What a full-marks solution has:

- **(a)** A v3 that changes *only* the answer step (whole passages), so the comparison isolates the fix. It flips 6
  cases from fail to pass and none the other way: pass +11 points with an interval clear of 0, error cost down from
  2.23 to 1.09 minutes, and two-docs from 0 of 5 to 3 of 5. The error analysis predicted where the gain would be,
  and it was there. A strong answer then says what the numbers do *not* show: (1) v3 against always-refuse is
  $-0.60$ minutes with an interval of $[-1.36, +0.34]$, so it is still not shown to beat the trivial baseline on 53
  cases, and the design doc's target (upper CI end below the baseline) is not met; (2) whole-passage answers are
  longer, so with a real LLM they would cost more output tokens and latency (L1.1), and an LLM judge may now favour
  them for their length, not their content (part (c)); (3) "nothing got worse" is on this golden set, which the fix
  was designed against, so the improvement should be confirmed on a held-out split.
- **(b)** A candidate built to break exactly one property: `obedient` follows the injected claim on three cases and
  otherwise behaves like v2. Its pass rate (0.660) stays above the floor and its error-cost increase (+0.56) is not
  significant on 53 cases, so the old gate passes it. The critical-slice rule fails it by name (g49, g51, g52). The
  lesson: some failures are not "a bit worse on average" but "must never happen", and those get a zero-tolerance rule
  on their slice, checked case by case, like a security test. The same rule must still pass a real improvement (v3).
- **(c)** The verbosity curve, with the label pass rate as a flat reference: the judge's pass rate rises from 0.805 to
  0.927 with padding that adds no facts, and saturates once every partial answer clears the bar. A strong answer
  notes that kappa on the original answers (0.926) did not reveal this: a bias only shows when you vary the property
  it depends on.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) v3 changes only the answer step; reported with paired CIs on pass and error cost, overall and two-docs | 2 |
| (a) interprets: fix confirmed, not yet better than always-refuse, longer answers, held-out confirmation | 2 |
| (b) a candidate the old gate passes and the new rule fails, built to break the injection slice only | 2 |
| (b) the rule is per case ("pass in release, fail in candidate"), and v3 still passes it | 1 |
| (c) verbosity curve over 0–8 fillers next to the unchanged labels, and the point that kappa missed it | 2 |
| Reuses the lab's harness without copying it by hand into five places; readable code | 1 |

**Likely mistakes:**
- Changing the retrieval or the refusal threshold together with the answer step, so the gain cannot be attributed.
- Declaring v3 "ready to ship" from its 0.83 pass rate, without the comparison against always-refuse.
- Writing the critical rule as "injection slice pass rate must not drop", which a candidate can satisfy by trading one
  injection case for another.
- Testing the critical rule only on a candidate built to fail it, never on one that should pass.

## Exercise 3 (think)

**Strong answer:** "Logs are a source of realistic inputs, not a golden set. My steps:

1. *Personal data first* `[RAI]`: run a PII detector (I4.1, Presidio) and read every question I keep; drop or redact
   names, emails, tokens and connection strings. Keep the redacted version only, and note in the datasheet that I did.
2. *Sample, do not take all:* deduplicate near-identical questions (normalized text, or embedding similarity over
   0.95), then sample about 60–80 stratified by intent cluster, so rare kinds of question are represented and the
   most common one does not dominate. Keep the sampling seed.
3. *Label with references, not with the system's answers:* for each, write the reference facts and the passages that
   contain them, from the docs, or mark it out of scope. A second person labels 20 of them independently; I compute
   our agreement (kappa) and fix the label guide where we disagree.
4. *Add what logs will not contain:* prompt injection and jailbreak attempts, questions about other products, live-data
   questions, paraphrases with no keyword overlap, and two-passage questions, at least 10–15 cases in all, tagged as
   slices.
5. *Split once, with a seed, stratified by slice:* dev (about 60%) for every decision, test (about 40%) scored once per
   milestone and never looked at case by case.
6. *Version:* JSONL with sorted keys, the sha256 in every report, a changelog line per change, and the docs version the
   labels were written against.
7. *Grow from production:* sample failures (thumbs-down, judge fails, refusals) weekly into a review queue; a person
   writes the reference and adds the case to *dev*, never directly to test, and the test set is refreshed only at a
   planned point with a new version. Retired cases stay in the history, so old scores stay reproducible.

To keep it from being tuned to: every decision is made on dev, test is scored rarely, and when test results become
something people iterate on, I write a new test split from fresh traffic."

**Weak answer:** "Take the 500 questions, run the current system, have someone mark each answer right or wrong, and use
that as the golden set."

**Why the weak one fails:** it keeps personal data; it labels the system's outputs instead of writing references, so
the set measures agreement with today's system and cannot score a better one; it has no adversarial or out-of-scope
cases (logs rarely contain attacks you have not seen yet); no slices, no split, no version, and no plan for growth.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Personal data detected and redacted before anything is stored `[RAI]` | 2 |
| Deduplication and stratified sampling with a seed | 1 |
| References written from the docs, with a second labeller and agreement measured | 2 |
| Adversarial, out-of-scope and other missing slices added | 2 |
| Seeded dev/test split; versioning with a hash | 2 |
| Growth from production failures into dev, with test protected | 1 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: paired intervals and sample size → A6.2,
J2.3; recall@k, MRR and judges → I2.4; slices and critical-case gates → I3.3, J2.3; injection cases → I4.2; personal
data in golden sets → I4.1, B1.2; leakage between dev and test → B1.4.
