# Answer key: I2.4 Evals for RAG: golden sets, recall@k and MRR, faithfulness and answer quality, LLM-as-judge and its biases

Lesson: [`lessons/I/i2_4_rag_evals.md`](../../../lessons/I/i2_4_rag_evals.md)

## Exercise 1 (by hand)

**Solution.**

(a) $r = (1, 0, 0, 1, 1)$, $R = 3$.

- precision@5 $= 3/5 = 0.6$.
- RR: first relevant at rank 1, so $1/1 = 1$.
- DCG@5 $= \frac{1}{\log_2 2} + \frac{1}{\log_2 5} + \frac{1}{\log_2 6} = 1 + 0.4307 + 0.3869 = 1.8175$.
- IDCG@5 (three relevant at ranks 1–3) $= 1 + 0.6309 + 0.5 = 2.1309$.
- nDCG@5 $= 1.8175 / 2.1309 = 0.853$.

All three relevant chunks are in the top 5 and the first is at rank 1, but two sit at ranks 4 and 5 instead of 2 and 3,
which costs 15% of the ideal gain.

(b) Differences, second variant minus first: $d = (1 - 1, 1 - 0.5, 1 - 1, 0 - 0, 0.5 - 1) = (0, +0.5, 0, 0, -0.5)$,
mean $0$. The resample that drew questions 2, 2, 3, 5, 5 has differences $(+0.5, +0.5, 0, -0.5, -0.5)$, mean $0$. Both
variants have mean recall 0.7, and they differ on only two questions, in opposite directions. Most resamples will be
near 0, and the interval for the difference will straddle 0.

(c) The course author's labels and notes are in `labs/I/rag/labels_dev_local.jsonl` (8 of 18 correct, 11 of 18
faithful). A learner's relabelling is graded on method, not on matching. Did they read each answer *against the
reference* for correctness and *against the context* for faithfulness (two separate questions)? Did they write a
one-line reason per label? Did they compute kappa from their own 2×2 table? The borderline items are q22 (RECURSIVE:
the first sentence is roughly right, the second is invented) and q11 (ON CONFLICT DO NOTHING: the second sentence is
right, the first says the command does not execute). Reasonable labellers disagree on these, and a kappa of 0.7–0.9
with the course author's labels is normal. Disagreeing on q01, q03, q17, q40 or q43 (all clearly wrong) means the
labeller did not check against the reference.

(d) Let $x$ be the number both pass. The judge passes 18, so judge-pass-human-fail $= 18 - x$. The human passes 15, so
human-pass-judge-fail $= 15 - x$. Both fail $= 20 - x - (18 - x) - (15 - x) = x - 13$. Agreement $x + (x - 13) = 15$
gives $x = 14$.

| | judge pass | judge fail |
|---|---|---|
| human pass | 14 | 1 |
| human fail | 4 | 1 |

$p_o = 15/20 = 0.75$; $p_e = 0.75 \times 0.90 + 0.25 \times 0.10 = 0.675 + 0.025 = 0.70$;
$\kappa = (0.75 - 0.70)/(1 - 0.70) = 0.167$. 75% agreement, but the judge passes almost everything, so most of that
agreement is chance. It let 4 of the 5 answers the human failed through.

**Rubric (16 pts):**

| Criterion | Points |
|---|---|
| (a) precision, RR, DCG, IDCG with three terms, nDCG 0.853 | 5 |
| (b) differences, mean 0, the resample's differences and mean | 3 |
| (c) relabelling with reasons, correctness and faithfulness judged separately, own 2×2 table and kappa | 4 |
| (d) the 2×2 table, $p_o$, $p_e$, $\kappa = 0.167$ and the leniency remark | 4 |

**Likely mistakes:**

- (a) IDCG with only as many terms as relevant items *retrieved*, or with all 5 positions. It is $\min(R, k)$ terms of
  the ideal ordering.
- (b) Resampling the two variants' scores separately (unpaired), or averaging the resample over the 5 original
  positions instead of the drawn ones.
- (c) Labelling "correct" whenever the answer is in the context: that is faithfulness. Or labelling by the judge's
  verdict instead of independently.
- (d) $p_e = 0.5$ ("two labels, so chance is a coin flip"). Chance agreement uses each rater's own pass rate.

## Exercise 2 (code)

**Solution:** [`i2_4_rag_evals_ex2.py`](i2_4_rag_evals_ex2.py). It reruns the lab up to the judges (all from the
cassette), then scores each answer by one forward pass of the 360M model. It compares the probabilities of the first
tokens of "correct" and "incorrect" after the judge prompt and its worked examples. Real output (local backend):

```text
== (a) a probability judge ==
first tokens: 'correct' -> 'correct', 'incorrect' -> 'inc'
  q01 human incorrect P(correct) 0.058
  q03 human incorrect P(correct) 0.052
  q04 human correct   P(correct) 0.053
  q07 human correct   P(correct) 0.067
  q11 human incorrect P(correct) 0.028
  q12 human correct   P(correct) 0.021
  q13 human correct   P(correct) 0.128
  q17 human incorrect P(correct) 0.045
  q20 human incorrect P(correct) 0.015
  q21 human incorrect P(correct) 0.028
  q22 human incorrect P(correct) 0.015
  q24 human correct   P(correct) 0.060
  q26 human correct   P(correct) 0.031
  q29 human correct   P(correct) 0.105
  q31 human correct   P(correct) 0.090
  q35 human incorrect P(correct) 0.041
  q40 human incorrect P(correct) 0.018
  q43 human incorrect P(correct) 0.047
threshold 0.5: judge passes 0/18, agreement 0.556, kappa 0.000
best threshold on these 18 labels: 0.052 -> kappa 0.658 (optimistic: chosen on the same labels)
ranking quality: AUC 0.838 (0.5 = the probabilities do not separate correct from incorrect)

== (b) a stronger judge ==
no API key or GPU in this run: see the answer key for the expected outcome
```

Interpretation a strong answer gives:

- At the natural threshold (pass when $P(\text{correct}) > P(\text{incorrect})$) the probability judge behaves exactly
  like the text judge: it fails everything, $\kappa = 0$. The model's "incorrect" is always more likely, as the worked
  example that ends the prompt pulls it there.
- But the *ranking* carries signal: AUC 0.838, so a correct answer gets a higher $P(\text{correct})$ than an incorrect
  one 84% of the time. The text verdict threw that information away by rounding every answer to the same word.
- A threshold of 0.052 gives $\kappa = 0.658$. That threshold was chosen to maximize kappa on the same 18 labels it is
  scored on, so the number is optimistic, just as choosing a prompt on dev and reporting dev. A fair estimate needs
  the threshold chosen on one set of labelled answers and kappa measured on another (or cross-validation over the
  labels), and 18 labels are too few for either. The honest conclusion: "promising as a ranking signal, not validated
  as a judge".
- (b) Expected, without having run it: a stronger judge (the 1.7B model on a GPU, or an API model) should parse
  reliably, give a non-degenerate pass rate and a clearly positive kappa. That is the precondition for the verbosity
  and self-preference tests to say anything. Write down the expected numbers, then measure; do not report expectations
  as results.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| Correct use of the chat template and worked examples, and the first-token ids checked to differ | 3 |
| $P(\text{correct}) / (P(\text{correct}) + P(\text{incorrect}))$ per answer, printed next to the human label | 2 |
| Kappa at 0.5 and at the best threshold | 3 |
| Explains why the tuned threshold is optimistic and how to estimate it fairly | 3 |
| (b) run with a stronger judge, or a clearly labelled expectation without invented numbers | 3 |

**Likely mistakes:**

- Taking the probability of the token " correct" with a leading space, which is a different token from the one the
  model writes at the start of the assistant turn. Check the decoded token.
- Comparing whole-word probabilities by multiplying sub-token probabilities for "inc" + "orrect" against one token for
  "correct". That is fine in principle, but the first token already decides the greedy choice, which is what the text
  judge does.
- Reporting 0.658 as the judge's kappa.
- In (b), writing down numbers that were never run.

## Exercise 3 (think)

**Strong answer (a review comment):**

> Not ready to approve. The gain is 0.05 on 40 questions, which is two questions. What's missing:
>
> 1. *Is the judge valid?* Show its agreement with human labels on 30+ of these answers, as Cohen's kappa, not
>    percent agreement. Without it, 0.78 → 0.83 may be judge noise.
> 2. *Self-preference:* the judge is the same model that generates. A prompt change that makes answers sound more
>    like that model's own style could raise the score without making them more faithful. Re-judge with a different
>    model family, or with the human labels.
> 3. *Paired interval:* report the per-question difference with a paired bootstrap, and how many questions improved
>    and how many got worse. With $\pm 1$ question of noise on 40, the interval will likely include 0.
> 4. *What else moved?* Faithfulness is easy to raise by saying less or refusing more. Show refusal precision and
>    recall, judged correctness, and answer length for both prompts. A prompt that answers fewer questions is not
>    better.
> 5. *Verbosity and position:* if the new prompt changes answer length, show the judge is not rewarding length
>    (equal-length comparison or a padding test).
> 6. *Dev versus test:* if the prompt was tuned on these 40, they are dev. Report the held-out test set once, after
>    the decision.
> 7. *Cost and latency:* tokens in and out per question for both prompts.
>
> I'd approve with: a validated judge (kappa ≥ ~0.6), a paired interval above 0 or a larger question set, no drop in
> correctness or refusal recall, and the test-set number in the PR.

**Weak answer:** "0.83 is better than 0.78, ship it" or "LGTM, faithfulness went up 5 points." It treats a judged score
on 40 items as ground truth: no judge validation, no interval, no check of what else changed, and self-preference
ignored.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Asks for judge validation against human labels with kappa | 2 |
| Names self-preference (same model generates and judges) and a mitigation | 2 |
| Asks for a paired interval or notes that 0.05 on 40 is two questions | 2 |
| Checks the other metrics (correctness, refusals, length) that can explain or offset the gain | 2 |
| Keeps the test set held out and states clear approval conditions | 2 |

## Scoring

Total 40 pts. Pass ≥ 70% (28 pts). Topic ids to revisit for each lost criterion: ranking metrics → I2.4, B6.2;
bootstrap and paired comparisons → A6.2, A6.3a, I2.4; judges and kappa → I2.4; structured verdicts → I1.3; held-out
test sets → B1.4.
