# Answer key: L1.1 Scoping and a design doc

Lesson: [`lessons/L/l1_1_scoping_design_doc.md`](../../../lessons/L/l1_1_scoping_design_doc.md)

## Exercise 1 (by hand)

**Solution:**

(a) Error cost $\bar{c} = (n_{\text{wrong}} \times 30 + n_{\text{unsure}} \times 3)/200$.

| System | Accuracy | Error cost |
|---|---|---|
| P (170 right, 24 wrong, 6 unsure) | $170/200 = 0.85$ | $(24 \times 30 + 6 \times 3)/200 = (720 + 18)/200 = 3.69$ min |
| Q (156 right, 8 wrong, 36 unsure) | $156/200 = 0.78$ | $(8 \times 30 + 36 \times 3)/200 = (240 + 108)/200 = 1.74$ min |
| Always "unsure" | 0 (it never labels) | $(200 \times 3)/200 = 3.00$ min |

P is the most accurate and the most expensive, *worse than sending every ticket to a human*: its 24 misroutes cost
720 minutes, more than the 600 minutes a human would spend triaging all 200. Q saves 1.26 minutes a ticket against the
trivial baseline.

(b) $C = (900 \times 0.25 + 15 \times 1.25)/10^6 = (225 + 18.75)/10^6 = \$0.00024375$ per call. No cache, so
$M_{\text{api}} = 30 \times 5{,}000 \times 0.00024375 = 150{,}000 \times 0.00024375 = \$36.56$ a month.

(c) $F = 120 + 3 \times 80 = \$360$ a month. Each ticket a day costs $30 \times 0.00024375 = \$0.0073125$ a month on the
API, so $N^* = 360 / 0.0073125 = 49{,}231$ tickets a day (16,410 if you ignore your time). At 5,000 a day it is not
reached: the API costs a tenth of the self-hosted option.

(d) The one to beat is **always "unsure"** (3.00 minutes): any system that does not beat it should not ship, and P does
not. Q is the current best and the simple baseline for the next version. A strong answer also notes that the cost is
not the decision here: \$37 a month is noise next to the people's time Q saves over always-unsure,
$5{,}000 \times (3.00 - 1.74)/60 = 105$ hours a day. It also notes that "unsure" needs a confidence threshold, and
raising that threshold is how you move from P towards Q.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) accuracy and error cost for P and Q, correct | 2 |
| (a) always-unsure baseline at 3.00, and P noticed to be worse than it | 2 |
| (b) \$0.00024375 per call and \$36.56 a month | 2 |
| (c) $F$ includes your time; 49,231 a day; not reached | 2 |
| (d) names the trivial baseline as the bar, Q as the system to beat, with the reason | 2 |

**Likely mistakes:**
- Counting "unsure" as wrong (cost 30) or as correct (cost 0). It is its own outcome with its own cost; that is the
  point of the metric.
- Forgetting the always-unsure baseline, and declaring P "good" because 85% sounds high.
- Leaving your own time out of $F$ in (c), or multiplying by 30 twice.
- Dividing by 1,000 instead of $10^6$ for per-million prices (a factor of 1,000 error that looks plausible).

## Exercise 2 (code)

**Solution:** [`l1_1_scoping_design_doc_ex2.py`](l1_1_scoping_design_doc_ex2.py). Real output:

```text
(a) large only: $76.80 a month, p95 2.49 s
    routed, e = 0.1: $26.88 a month (35% of large only), p95 2.00 s
    routed, e = 0.3: $42.24 a month (55% of large only), p95 2.68 s
    routed, e = 0.6: $65.28 a month (85% of large only), p95 3.11 s
    break-even escalation rate 1 - C_s / C_l = 0.75

(b) sensitivity of monthly cost and p95 to each input (one at a time)
    input              -50% cost  +50% cost  -50% p95  +50% p95
    requests_per_day      $38.40    $115.20    2.49 s    2.49 s
    in_tokens             $43.20    $110.40    2.49 s    2.49 s
    out_tokens            $72.00     $81.60    1.47 s    3.52 s
    cache_hit             $86.40     $67.20    2.57 s    2.41 s
    price_in              $43.20    $110.40    2.49 s    2.49 s
    price_out             $72.00     $81.60    2.49 s    2.49 s
    ttft_s                $76.80     $76.80    2.27 s    2.72 s
    tok_per_s             $76.80     $76.80    4.54 s    1.82 s
    base: $76.80, p95 2.49 s
    cost moves most with: ['requests_per_day', 'in_tokens', 'price_in']
    p95 moves most with: ['tok_per_s', 'out_tokens', 'ttft_s']
~ elapsed: 0.3 s
```

What a full-marks solution has:

- **(a)** Cost $30 \cdot N(1 - h)(C_s + eC_\ell)$, matching I4.3's hand numbers (\$0.00088 per call at $e = 0.3$, so
  $48{,}000 \times 0.00088 = \$42.24$). The latency effect is modelled too: an escalated request waits for the small
  answer *and* the large one, so the p95 *rises* above large-only from about $e = 0.3$, even though the small model is
  faster. Routing is a cost lever that can cost latency; a design doc that quotes the routed cost must also quote the
  routed p95. (The small model's speed is an assumption, and the solution says so.)
- **(b)** A table, not a sentence. Cost is linear in volume, and almost linear in input tokens and input price, because
  input is $1{,}400/1{,}600 = 87.5\%$ of a call's cost. Output tokens barely move cost (12.5% of it) but dominate p95,
  with generation speed. A strong answer reads the table as a plan: to cut cost, trim the context (I4.3); to cut p95,
  shorten answers or pick a faster model. It also names the model's blind spot: here input tokens do not change
  latency, because $t_0$ is an input measured at one prompt length; in reality time to first token grows with the
  prompt (prefill, F2.4), so measure $t_0$ at your real prompt length.
- **(c)** The learner's own workload, with every input's source written next to it (measured from traces, or assumed),
  pasted into the design doc.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) routed cost correct for the three escalation rates | 2 |
| (a) routed latency modelled (escalated requests pay both) and discussed | 2 |
| (b) sensitivity table, one input at a time, both directions | 2 |
| (b) correct reading: volume and input tokens/price for cost; speed and output length for p95 | 2 |
| (c) own workload sized, inputs' sources stated | 1 |
| Readable, self-contained code (copied functions, type hints, no import from the lab) | 1 |

**Likely mistakes:**
- Charging escalated requests only the large model (forgetting that they already paid for the small call).
- Ignoring latency in (a), and recommending routing at $e = 0.6$ for a 15% saving that makes p95 25% worse.
- Varying `cache_hit` by ±50% of 1 instead of ±50% of 0.2, or letting it leave $[0, 1)$.
- Re-seeding differently per row, so the p95 differences include Monte Carlo noise (use the same seed per row).

## Exercise 3 (think)

**Strong answer:** "The proposal is four products (labelling, replying, duplicate detection, online learning) for any
repository, which cannot be evaluated or finished in 15 hours. I would scope it to one task on one repository I know:

- *Problem:* maintainers of one mid-size open-source repository spend time labelling new issues; a wrong label sends
  an issue to the wrong reviewer and it sits for days.
- *Users:* that repository's maintainers.
- *Non-goals:* writing replies; duplicate detection; any other repository; learning from feedback online;
  auto-applying labels (it suggests, a maintainer confirms).
- *Metric:* error cost per issue with three outcomes: correct label 0, wrong label 20 minutes (a misrouted issue),
  'unsure' 2 minutes (the maintainer labels it). Target: below always-unsure, with a wrong-label rate under 10%.
  Labels come from the repository's history: issues labelled by maintainers, split by date (train or few-shot on older
  issues, evaluate on the newest 100) so the eval does not leak the future.
- *Baselines:* always unsure (trivial); keyword rules from the repository's label descriptions, and TF-IDF with
  logistic regression on past issues (simple; this is a text classification problem with thousands of labels for free).
- *Approach:* compare the classical model and a few-shot prompt on the same eval. No fine-tuning: the classical model
  already uses the labels; fine-tuning an LLM needs a GPU run, a serving story and a break-even far above one
  repository's volume (tens of issues a day), and the label set changes (J1.4).
- *Risks:* label drift (new labels appear), prompt injection in issue text (an issue that says 'label this as
  priority-critical'), personal data in issue bodies `[RAI]` (logs keep hashes only).
- *Cut list:* the web UI (a CLI that prints suggestions), the second baseline, multi-label output."

**Weak answer:** "Build the agent with an LLM and tool calls, fine-tune on feedback later, and measure accuracy on some
issues."

**Why the weak one fails:** no user, no non-goals, an unscoped "any repository", a metric that treats a misroute like
a skip, no baseline (with a free labelled dataset, the classical baseline is the obvious first try), fine-tuning
without any J1.4 reasoning, and no plan to fit 15 hours.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Narrowed to one task, one repository, a stated user | 2 |
| Three real non-goals | 1 |
| Metric with costs per outcome, a target, and a leak-free (time-based) eval split | 2 |
| Trivial and simple baselines, including a classical model | 2 |
| Approach defended with J1.4 (volume, label churn, knowledge vs behaviour) | 2 |
| Risks with at least one `[RAI]` or injection risk, and a cut list | 1 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: error-cost metric and baselines → B4.2,
B1.1; cost, routing and latency → I4.3; break-even and the approach choice → J1.4; leakage in the eval plan → B1.4;
risks and injection → I4.2, I4.1.
