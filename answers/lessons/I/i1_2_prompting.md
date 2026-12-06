# Answer key: I1.2 Prompting: clear instructions, examples, reasoning, prompts versioned and tested like code

Lesson: [`lessons/I/i1_2_prompting.md`](../../../lessons/I/i1_2_prompting.md)

## Exercise 1 (by hand)

**Solution.**

(a) $\hat{p}_A = 26/40 = 0.65$, $\hat{p}_B = 21/40 = 0.525$.
$\operatorname{SE}_A = \sqrt{0.65 \times 0.35 / 40} = \sqrt{0.0056875} = 0.0754$; interval
$0.65 \pm 1.96 \times 0.0754 = 0.65 \pm 0.148 = [0.502, 0.798]$.

(b) Both right 18. A right only: $26 - 18 = 8$. B right only: $21 - 18 = 3$. Both wrong: $40 - 18 - 8 - 3 = 11$.

| | B right | B wrong |
|---|---|---|
| **A right** | 18 | 8 |
| **A wrong** | 3 | 11 |

(c) Discordant items $n_{10} = 8$, $n_{01} = 3$, 11 in all. Under the null hypothesis
$X \sim \operatorname{Binomial}(11, 0.5)$:
$P(X \ge 8) = \big[\binom{11}{8} + \binom{11}{9} + \binom{11}{10} + \binom{11}{11}\big] / 2^{11}
= (165 + 55 + 11 + 1)/2048 = 232/2048 = 0.113$. Two-sided $p = 2 \times 0.113 = 0.227$. Not significant at 0.05: the
12.5-point difference rests on 11 disagreements, and an 8–3 split happens about one time in four when the prompts are
equally good. (scipy: `stats.binomtest(8, 11, 0.5).pvalue` = 0.227.)

(d) Solve $1.96\sqrt{0.65 \times 0.35 / n} = 0.05$: $n = 1.96^2 \times 0.2275 / 0.05^2 = 3.8416 \times 0.2275 / 0.0025
= 349.6$, so **350 items**. Halving the interval width needs four times the items.

(e) The best of 8 versions on the same 40 items is chosen partly because its noise was favourable, so its score is
biased upwards (the selection effect, the winner's curse); the expected production accuracy must be measured on items
that played no part in the choice. The fix is a dev set for choosing and a test set used once for the chosen version,
and the interval reported with it.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Both accuracies and the SE and interval for A | 3 |
| (b) Correct 2×2 table, cells sum to 40 | 2 |
| (c) Discordant counts, the binomial sum, $p \approx 0.23$, correct conclusion | 4 |
| (d) $n$ from the SE formula, about 350 | 2 |
| (e) Names the selection bias and the dev/test fix | 3 |

**Likely mistakes:**

- (b) Putting 26 and 21 in the cells (they are row and column totals, not cells).
- (c) Running a two-proportion z-test on 26/40 against 21/40, which ignores the pairing; or a one-sided p-value
  (0.113) without saying so; or including the 18 and 11 concordant items in the binomial.
- (d) Using $z = 1$ instead of 1.96, or the width ±0.05 as the full width 0.05 (gives 1,398).
- (e) "40 items is too few" alone: true, but the main problem is choosing and reporting on the same items, which more
  items would reduce but not remove.

## Exercise 2 (code)

**Solution:** [`i1_2_prompting_ex2.py`](i1_2_prompting_ex2.py). Real output (local backend, 30 dev rows):

```text
== (a) the new examples, from the pool ==
  cash_withdrawal_charge     'Why am I being charged for getting cash?'
  card_payment_fee_charged   'Why do I have to pay extra for using my card?'
  lost_or_stolen_card        'My wallet was stolen, along with my cards. How do I put a freeze on my cards and order a new one?'
  card_arrival               'Can I track the card you sent to me?'

== (b) v6 against v4 on the same dev rows (paired) ==
intent_v4_system_turns   dev accuracy 0.633 [0.467, 0.800]  parsed 1.00
intent_v6_contrast       dev accuracy 0.533 [0.367, 0.700]  parsed 0.93
difference v6 - v4 = -0.100, paired bootstrap 95% interval [-0.233, +0.033]
discordant: 1 only v6 right, 4 only v4 right; exact McNemar p = 0.375

== (c) order sensitivity of v4's six example turns ==
order 1: ['exchange_rate', 'lost_or_stolen_card', 'cash_withdrawal_charge', 'card_payment_fee_charged', 'top_up_failed', 'card_arrival'] -> dev accuracy 0.433, parsed 0.90
order 2: ['lost_or_stolen_card', 'card_arrival', 'card_payment_fee_charged', 'cash_withdrawal_charge', 'top_up_failed', 'exchange_rate'] -> dev accuracy 0.533, parsed 0.97
order 3: ['exchange_rate', 'card_payment_fee_charged', 'card_arrival', 'lost_or_stolen_card', 'top_up_failed', 'cash_withdrawal_charge'] -> dev accuracy 0.567, parsed 0.90
spread of the three orders plus the lab's order: 0.433 to 0.633 (0.200); v4's bootstrap interval width 0.333

== (d) the parse-rate assertion for the gate ==
added to test_i1_2_prompt_gate.py:  assert parsed_rate >= 0.95, f'parse rate {parsed_rate:.2f} < 0.95'
v4 parse rate on dev in this run: 1.00 -> PASS
```

What a strong submission concludes from these numbers:

- **(a)–(b) The "obvious" fix did not help.** Contrast examples plus two disambiguation rules scored 0.10 *lower*
  on dev, with a paired interval that includes 0 and $p = 0.375$ from 5 discordant items: no evidence either way, so
  v6 is not adopted. A plausible reason for the small model: four more turns and two more rules make a longer prompt
  it follows less well (the parse rate fell to 0.93). With a stronger model the same change often helps; that is a
  measurement, not a rule.
- **(c) Example order alone moved accuracy by 0.20** (0.433 to 0.633), more than half the width of the bootstrap
  interval. The lab's order happened to be the best of the four. Two consequences: part of v4's dev score is luck of
  ordering, so its test score (0.52) was always likely to be lower; and the example order belongs in the version file,
  fixed, because changing it is a prompt change.
- **(d)** The parse rate is a separate gate because a prompt can keep its accuracy while its format degrades (more
  answers rescued by the lenient parser), which is an early warning.
- The new examples came from `pool`, and the script asserts the pool is disjoint from dev and the original shots.

**Rubric (16 pts):**

| Criterion | Points |
|---|---|
| (a) A new version file (not an edit of v4); new examples from the pool, never dev or test, checked | 3 |
| (b) Paired bootstrap interval and McNemar on the same dev rows, with a correct conclusion (no evidence of improvement) | 4 |
| (c) At least three orders, the spread compared with the interval width, and the consequence for the version file | 4 |
| (d) A parse-rate assertion in the pytest gate that still runs from the cassette | 2 |
| Real numbers reported, honest when the change did not help; code reuses the lab's backend and harness | 3 |

**Likely mistakes:**

- Taking contrast examples from dev or test (leakage: the dev score then measures memory of the example).
- Reporting "v6 is worse" as a finding: the interval includes 0, so the honest result is "no detectable difference,
  keep v4".
- Comparing v6 and v4 with two separate intervals instead of a paired test on the same items.
- Running each order once on a different subset of items, so order and items are confounded.
- Editing `intent_v4_system_turns.txt` in place to add the examples, which invalidates the gate's cassette and the
  lab's recorded score.

## Exercise 3 (think)

**Strong answer:**

- *Data and splits:* a random sample of recent emails (for example 3,000), labelled by the current queue owners with
  a second labeller on a subset to measure human agreement (the ceiling); split by time if the email mix drifts (train
  on older, test on the newest month), and keep a test set neither system was tuned on. The 30,000 labelled emails
  remain the classifier's training data and can supply few-shot examples.
- *Prompt versions:* zero-shot with the 40 queue names and one-line descriptions; few-shot with one or two examples
  per queue as chat turns; a version with retrieved examples (the most similar labelled emails as shots, I2.1); each a
  versioned file, chosen on dev.
- *Metrics:* accuracy with a bootstrap interval, macro-F1 and per-queue recall (small queues matter: a rare "legal
  threat" queue can be the costliest to miss), a confusion matrix, the cost of each misroute (time to re-route), and
  calibration or an abstain rate if a confidence threshold is used.
- *Cost and latency:* tokens per email × 2 million × price (a 40-label prompt with examples can be 2,000+ input
  tokens; at illustrative \$1/M input that is \$4,000 a month for input alone, VERIFY current prices), p95 latency
  against the routing SLA, rate limits at peak hours, and the vendor's data-handling terms for customer emails.
- *Fair comparison:* both systems on the same test emails, paired (McNemar or paired bootstrap on the difference),
  with the classifier retrained on the same data the prompt could draw examples from.
- *Decision rule:* switch only if the LLM's accuracy is higher with a paired interval excluding 0 *and* the gain is
  worth the cost (for example, misroutes avoided × minutes per misroute × staff cost > API bill), or if it wins on a
  segment the classifier fails (new queues, rare languages).
- *Hybrid:* keep the classifier and send only low-confidence emails (for example the 15% with the lowest predicted
  probability) to the LLM; or use the LLM to label new queues quickly and train the classifier on its labels after a
  human check.
- *After launch:* the prompt version and model name in every log line; a weekly sample re-labelled by humans; the
  regression gate in CI on any prompt or model change; alerts on the per-queue distribution shifting; a pinned model
  version where the provider allows it.

**Weak answer:** "LLMs understand context, so they will beat a bag-of-words model. Try a few emails in the playground
and switch if it looks good." No labelled test set, no paired comparison, no cost calculation, no per-queue metrics,
and no plan for drift or model updates.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Labelled, held-out, possibly time-based test set; human agreement as a ceiling | 2 |
| Several versioned prompt variants chosen on dev | 1 |
| Metrics beyond accuracy (per-queue recall or macro-F1, misroute cost) with intervals | 2 |
| Cost and latency at 2 million emails a month, computed, and data-handling terms | 2 |
| Paired comparison and an explicit decision rule; a hybrid considered | 2 |
| Monitoring and regression gate after launch | 1 |

## Scoring

Total 40 pts. Pass ≥ 70% (28). Topic ids to revisit for each lost criterion: exercise 1 (a), (d) → A6.2; (b)–(c) →
A6.3a and the I1.2 math section; (e) → B1.1 and B1.4; exercise 2 → the I1.2 lab cells "the evaluation harness" and
"choose on dev, compare on test"; exercise 3 → I1.2 "In practice", B4.1 and B4.4 (per-class metrics and imbalance).
