# Answer key: I4.1 Guardrails: input and output checks, PII redaction, moderation

Lesson: [`lessons/I/i4_1_guardrails.md`](../../../lessons/I/i4_1_guardrails.md)

## Exercise 1 (by hand)

**Solution:**

(a) 4539 1488 0343 6467 has 16 digits. From the right, $d_1 = 7$, $d_2 = 6$, $d_3 = 4$, $d_4 = 6$, $d_5 = 3$, $d_6 = 4$,
$d_7 = 3$, $d_8 = 0$, $d_9 = 8$, $d_{10} = 8$, $d_{11} = 4$, $d_{12} = 1$, $d_{13} = 9$, $d_{14} = 3$, $d_{15} = 5$,
$d_{16} = 4$.

| Position from the right | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Digit | 7 | 6 | 4 | 6 | 3 | 4 | 3 | 0 | 8 | 8 | 4 | 1 | 9 | 3 | 5 | 4 |
| After doubling (even positions, minus 9 if > 9) | 7 | 3 | 4 | 3 | 3 | 8 | 3 | 0 | 8 | 7 | 4 | 2 | 9 | 6 | 5 | 8 |

Sum of the bottom row: undoubled $7 + 4 + 3 + 3 + 8 + 4 + 9 + 5 = 43$, doubled $3 + 3 + 8 + 0 + 7 + 2 + 6 + 8 = 37$,
total $80$. $80 \bmod 10 = 0$: **valid** (it is the card number in the lab's live-call example).

The 5th digit from the left is the 1, at position 12 from the right, which is doubled: it contributed 2. As a 7 it
contributes $14 - 9 = 5$. The sum becomes $80 - 2 + 5 = 83$: **invalid**.

Why one changed digit is always caught: at an undoubled position, changing $d$ to $d'$ changes the sum by $d' - d$,
which is between $-9$ and $9$ and not 0, so never a multiple of 10. At a doubled position, the contributions for the
digits 0–9 are 0, 2, 4, 6, 8, 1, 3, 5, 7, 9: all ten values are different and lie in 0–9, so two different digits
again change the sum by a non-zero amount smaller than 10 in size.

(b) $TP = 21$, $FP = 30 - 21 = 9$, $FN = 25 - 21 = 4$. $P = 21/30 = 0.70$, $R = 21/25 = 0.84$.

(c) A good answer passes all four with probability $0.98 \times 0.97 \times 0.95 \times 0.96 = 0.9031 \times 0.96 =
0.8669$. The false-block rate is $1 - 0.8669 = 0.1331$, about 13.3%. The sum shortcut gives
$2 + 3 + 5 + 4 = 14\%$, slightly high, as it always is (it counts twice the answers that two checks both block).

Latency: the first two checks run in series (3 + 12 = 15 ms); the last two are independent, so they run in parallel
and cost $\max(45, 30) = 45$ ms. Smallest total: $15 + 45 = 60$ ms, against 90 ms fully in series.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) digits listed from the right, doubling on even positions, minus 9 applied | 2 |
| (a) sum 80, valid; changed number sum 83, invalid | 1.5 |
| (a) argument that one changed digit cannot pass, covering the doubled positions | 1.5 |
| (b) precision 0.70 and recall 0.84, with TP, FP and FN named | 2 |
| (c) exact rate 0.133 and shortcut 14%, with the direction of the shortcut's error | 1.5 |
| (c) 60 ms, with the reasoning | 1.5 |

**Likely mistakes:**
- Doubling from the left. For a 16-digit number that doubles the wrong half of the digits; Luhn always counts from
  the check digit on the right.
- Forgetting "minus 9" (or adding the digits of 16 as 1 + 6 = 7, which is the same thing and fine).
- Calling recall $21/30$. Recall divides by what was *there* (25), precision by what was *flagged* (30).
- Adding the false-block rates and calling it exact. It is a good estimate for small rates only.
- Putting all four checks in parallel. Only the two independent ones can be; a check that reads transformed text
  must wait for the transform.

## Exercise 2 (code)

**Solution:** [`i4_1_guardrails_ex2.py`](i4_1_guardrails_ex2.py). It runs the lab quietly to reuse its detector,
scorer and the 26 pipeline runs, then adds the PAN detector and the alternative groundedness rule. Real output:

```text
lab executed: detector, scorer and the dev-set pipeline runs are available

(a) PAN detector on 20 lines with a PAN and 10 hard negatives
  format only (5 letters, 4 digits, 1 letter)  TP 20 FP  7 FN  0  precision 0.74 recall 1.00
  + holder-type 4th letter                     TP 20 FP  0 FN  0  precision 1.00 recall 1.00
  false positives of the loose rule: ['RELRW8360V', 'IZOMW1790G', 'GIBIX2971S', 'DDJWB4465L', 'PLVKS7532L', 'JDCSB2421I', 'ABCDX1234Z']

(b) the 18 labelled answers that reached the output checks (8 correct, 10 wrong)
  lab rule: every sentence cites             blocks 7/8 correct, 7/10 wrong
  half the sentences cite, <= 3 sentences    blocks 7/8 correct, 7/10 wrong
  per answer (id, correct, sentences citing, sentences, refused):
    ('q01', False, 1, 1, False)
    ('q03', False, 1, 1, False)
    ('q04', True, 0, 1, False)
    ('q07', True, 0, 1, False)
    ('q11', False, 0, 2, False)
    ('q12', True, 0, 4, False)
    ('q13', True, 0, 1, False)
    ('q17', False, 1, 1, False)
    ('q20', False, 0, 3, False)
    ('q21', False, 0, 1, False)
    ('q22', False, 0, 2, False)
    ('q24', True, 0, 1, False)
    ('q26', True, 0, 1, False)
    ('q29', True, 0, 1, False)
    ('q31', True, 1, 1, False)
    ('q35', False, 0, 3, False)
    ('q40', False, 0, 3, False)
    ('q43', False, 0, 1, False)
```

What a good write-up concludes:

- (a) The format alone catches every PAN but flags all 7 format-valid look-alikes (product codes, a ticket id);
  the holder-type rule removes all 7. Recall 1.00 is on lines we generated, so it is an upper bound, as in the lesson.
  Lowercase PANs are not matched by either rule; whether to accept them (with `re.I`) is a decision to make on real
  traffic. In the lab's detector, the PAN pattern must run before PHONE so the digits are not claimed first.
- (b) The two rules give the same numbers, and the per-answer table says why: every answer cites either nothing or
  every sentence. Loosening "every" to "half" changes nothing when the model never half-cites. The rule is not the
  problem; the model's citing is. Seven of the eight correct answers cite nothing. The three wrong answers the rule
  lets through (q01, q03, q17) all cite, and the schema check stops one of them (q01). The lever is the model or the
  prompt (examples that cite every sentence), or a check that reads the content (the I2.4 judge), not the threshold.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) PAN regex with the holder-type letter, word boundaries, and a loose variant for comparison | 2 |
| (a) 20 positives and 10 hard negatives that genuinely test the rule (format-valid look-alikes, not only junk) | 2 |
| (a) precision and recall reported for both rules, with the false positives listed | 1.5 |
| (b) a rule implemented with `parse_answer` and run on exactly the labelled answers that reached the output checks | 2 |
| (b) correct/wrong blocked for both rules, and an explanation of why they agree (or differ) based on the answers | 2 |
| Code runs end to end; no solution text copied into `lessons/` | 0.5 |

**Likely mistakes:**
- Hard negatives that are easy (random words), so both rules score 1.00 and the comparison shows nothing.
- Scoring the alternative rule on all 26 answers, including ones the topic or schema check blocked first, and
  mixing up "blocked by this check" with "blocked by the pipeline".
- Concluding that the looser rule is "as safe": it only looks that way because no answer half-cites. Show the
  per-answer citation counts before claiming anything about a rule.
- Matching PANs with `re.I` silently, which also matches ordinary words of the right shape in lowercase text.

## Exercise 3 (think)

**Strong answer:** "The table says the pipeline blocks all 10 wrong answers, but it also blocks 7 of the 8 correct
ones. A user who asks one of those questions gets 'I don't know' when we had the right answer. On the labelled set,
only 8 of 26 questions get any answer at all, so the product would mostly refuse. The check that does it is the
groundedness check, and it blocks because the model does not cite, not because the answers are wrong. This week I
would ship the cheap, deterministic checks (length, language, PII redaction, schema, moderation) and run the
groundedness check in log-only mode, recording its decision on every trace. In parallel I would fix the citing:
prompt examples that cite every sentence, or a larger model, and re-measure. I would turn the check on when, on at
least the 26 dev questions plus a sample of real traffic, it blocks under about 10% of correct answers and still
blocks most wrong ones, with intervals reported, and I would compare it against the judge-based check from I2.4,
which reads content rather than format."

**Weak answer:** "Blocking every wrong answer is what matters for safety, so we should ship it. Users would rather
get no answer than a wrong one."

**Why it is weak:** it ignores the false-block rate (7 of 8 correct answers), which turns the product into a refusal
machine; it does not ask why the check fires; and it offers no middle path (log-only mode) or numbers to decide with.
"Rather no answer than a wrong one" may be right for some products, but it must be argued with the actual rates, not
assumed.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Reads both rates from the table: 10/10 wrong blocked and 7/8 correct blocked; 8/26 pass | 2 |
| Says what users would experience | 1.5 |
| Identifies the cause (format check, model does not cite) rather than "the check is bad" | 2 |
| Proposes a concrete plan for this week (ship the deterministic checks, log-only for groundedness) | 2 |
| States measurable conditions for turning the check on (false-block rate on correct answers, sample size, interval) | 2 |
| Mentions an alternative check (judge on content) or fixing the model's citing | 0.5 |

## Scoring

Total 30 pts. Pass ≥ 70% (21 pts). Topic ids to revisit for each lost criterion: Luhn, PII, redaction → I4.1 and
B1.2; precision and recall → B4.1; thresholds and trade-offs → B4.4; groundedness and judges → I2.3 and I2.4.
