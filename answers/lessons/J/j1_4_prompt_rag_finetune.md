# Answer key: J1.4 Prompt versus RAG versus fine-tune

Lesson: [`lessons/J/j1_4_prompt_rag_finetune.md`](../../../lessons/J/j1_4_prompt_rag_finetune.md)

## Exercise 1 (by hand)

**Solution:**

(a) API: $c_a = (1200 \times 1.00 + 150 \times 4.00)/10^6 = (1200 + 600)/10^6 = \$0.0018$ per request,
**\$1.80 per 1,000**. Note that output tokens are a third of the cost here despite being an eighth of the tokens.
Self-hosted, kept busy: $\tau = 3 \times 3600 = 10{,}800$ requests per hour, $c_b = 0.60/10{,}800 = \$0.0000556$,
**\$0.056 per 1,000**.

(b) $N^* = F/(c_a - c_b)$ with $c_a - c_b = 0.0018 - 0.0000556 = 0.0017444$:

- GPU time only, $F = \$40$: $N^* = 40/0.0017444 = $ **22,930 requests**, under two weeks at 50,000 a month.
- With 2 days of engineer time, $F = 40 + 1200 = \$1{,}240$: $N^* = $ **710,828 requests**, about 14 months at
  50,000 a month. Engineer time dominates the fixed cost and changes the answer from "obviously" to "only if the
  service lives more than a year".

(c) Always on: $0.60 \times 730 = \$438$ a month (730 hours in an average month). The API at 50,000 requests costs
$50{,}000 \times 0.0018 = \$90$ a month. At this volume the self-hosted option costs almost 5× more, before its fixed
cost: the busy-machine price of \$0.056 per 1,000 is meaningless when the GPU is idle 98% of the time
($50{,}000 / 7{,}884{,}000$ of its capacity). The always-on GPU matches the API at $438/0.0018 = $ **243,333
requests a month**; spreading the \$1,240 over a year adds \$103 a month and moves the match to about 300,000. Above
that, self-hosting wins, with plenty of headroom (the GPU can serve about 7.9M requests a month at 3 per second). A
complete answer also notes that 0.91 against 0.90 must be checked with a paired interval before quality is called
equal (on 500 eval items, each score is uncertain by about ±0.026).

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) \$1.80 and \$0.056 per 1,000, with the formulas | 3 |
| (b) both break-even volumes (22,930 and ~711,000), converted to months | 3 |
| (c) \$438/month always-on against \$90/month API, and the 243,333 match volume | 3 |
| Notes the quality difference needs a paired interval before treating the options as equal | 1 |

**Likely mistakes:**
- Using the busy-machine cost per request when the machine must be on 24/7: utilization is the whole question in (c).
- Forgetting output tokens or pricing them at the input rate.
- Leaving engineer time out of the fixed cost, or counting it per request.
- Dividing by $c_a$ instead of $c_a - c_b$ for the break-even.

## Exercise 2 (code)

**Solution:** [`j1_4_prompt_rag_finetune_ex2.py`](j1_4_prompt_rag_finetune_ex2.py). It runs the lab up to its quality
cell (silenced), reloads a clean base model (the lab's `merge_and_unload()` merged the adapter into `model` in place),
then does (a)–(c).

```text
lab options reproduced: TF-IDF + LR 0.950, zero-shot 0.033, few-shot 0.450, RAG examples 0.817, fine-tuned 0.950

(a) retrieved examples: accuracy and prompt length against k
k =  2: accuracy 0.733, 210 tokens in; majority vote of the 2 neighbours alone 0.867
k =  6: accuracy 0.817, 324 tokens in; majority vote of the 6 neighbours alone 0.850
k = 12: accuracy 0.800, 500 tokens in; majority vote of the 12 neighbours alone 0.850
saved outputs/j1_4/ex2_rag_k.png

(b) fine-tuned model + 6 retrieved examples
accuracy 0.833 with 199 tokens in (fine-tuned alone 0.950 with 32); unparseable 2
predictions that changed: 11 of 60

(c) paired differences, 95% bootstrap intervals (row minus column)
TF-IDF + LR      - zero-shot       : +0.917  [+0.833, +0.983]  significant
TF-IDF + LR      - few-shot        : +0.500  [+0.367, +0.633]  significant
TF-IDF + LR      - RAG examples    : +0.133  [+0.017, +0.250]  significant
TF-IDF + LR      - fine-tuned      : +0.000  [-0.083, +0.083]  not significant
TF-IDF + LR      - fine-tuned + RAG: +0.117  [+0.017, +0.217]  significant
zero-shot        - few-shot        : -0.417  [-0.533, -0.300]  significant
zero-shot        - RAG examples    : -0.783  [-0.883, -0.667]  significant
zero-shot        - fine-tuned      : -0.917  [-0.983, -0.833]  significant
zero-shot        - fine-tuned + RAG: -0.800  [-0.900, -0.700]  significant
few-shot         - RAG examples    : -0.367  [-0.500, -0.233]  significant
few-shot         - fine-tuned      : -0.500  [-0.633, -0.367]  significant
few-shot         - fine-tuned + RAG: -0.383  [-0.533, -0.233]  significant
RAG examples     - fine-tuned      : -0.133  [-0.250, -0.017]  significant
RAG examples     - fine-tuned + RAG: -0.017  [-0.150, +0.117]  not significant
fine-tuned       - fine-tuned + RAG: +0.117  [+0.017, +0.217]  significant
15 comparisons: at 95% each, about 0.8 false 'significant' results are expected if no option differed (multiple comparisons; A6.3b)
~ elapsed: 360 s
```

Reading it:

- **(a)** More examples is not monotonically better: 0.733 at $k = 2$, 0.817 at 6, 0.800 at 12, while the prompt grows
  from 210 to 500 tokens. The telling line is the majority vote of the neighbours *without any LLM*: 0.85–0.87, better
  than the LLM reading the same examples. At 135M parameters the model is a worse voter than counting. Prompt cost
  grows linearly in $k$ and quality does not, so $k$ is a dev-set choice, not "as many as fit".
- **(b)** Adding retrieved examples to the fine-tuned model *hurts*: 0.950 to 0.833, changing 11 predictions, with 6×
  the prompt. The fine-tune was trained on prompts with no examples; at inference the prompt looks unlike anything
  in training (a distribution shift in the prompt format, the template-mismatch failure from J1.3). To combine a
  fine-tune with retrieval, train it on prompts that contain retrieved context. The paired interval (+0.117
  [+0.017, +0.217]) excludes 0, but only just: one more eval set could move it.
- **(c)** 13 of 15 differences are significant at 95%. With 15 comparisons about 0.8 false positives are expected if
  nothing differed, so the large differences are solid and the ones whose interval nearly touches 0 (the four with an
  end at ±0.017: TF-IDF against RAG and against fine-tuned + RAG, RAG against fine-tuned, fine-tuned against
  fine-tuned + RAG) deserve a bigger eval set before a decision rests
  on them. A Bonferroni correction (A6.3b) would use 99.67% intervals for each pair.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) three values of $k$ on the base model (not the merged one), accuracy and tokens plotted | 2 |
| (a) notes accuracy does not keep rising while cost does | 1 |
| (b) the fine-tuned model with retrieved examples, scored on the same eval set | 2 |
| (b) explains the drop as a train/inference prompt mismatch | 2 |
| (c) paired intervals from a common resample, for every pair | 2 |
| (c) mentions multiple comparisons | 1 |

**Likely mistakes:**
- Running (a) on the lab's `model` after `merge_and_unload()`, which silently scores the fine-tuned model instead of
  the base. The symptom is RAG accuracy near the fine-tune's.
- Retrieving examples from a set that includes the eval messages (leakage), which makes RAG look near-perfect.
- Unpaired intervals for differences: they are wider and can hide real differences.
- Declaring "fine-tuned + RAG is worse" or "better" from overlapping unpaired intervals.

## Exercise 3 (think)

**Strong answer:** a decision memo that rejects fine-tuning on the policies as the first step and says why.

*What to build:* RAG over the 400 policies with structured output and citations (I2.3, I1.3). Chunk by policy
section, keep the policy id, version and effective date as metadata, retrieve with hybrid search, and have the model
answer in the fixed format with the section ids it used. Re-index on every revision (monthly), and filter by
effective date so a question about last year's rule gets last year's text.

*Why not fine-tune on the policies:* the knowledge changes monthly, so a fine-tune is stale within weeks and must be
retrained and re-evaluated each time; models absorb facts from fine-tuning unreliably and cannot cite where an
answer came from; and a wrong legal answer with no source is the worst failure here.

*In order:* (1) the spec and an eval set with the legal team: about 200 real questions with the correct answer, the
correct citation, and some questions the policies do not answer (the right output is "not covered"); (2) a prompted
RAG baseline; (3) measure retrieval recall@k, answer correctness, citation accuracy, faithfulness and the
"not covered" rate (I2.4); (4) fix retrieval first if recall is low (chunking, hybrid search, reranking).

*What would change course:* if retrieval is good but the model keeps breaking the answer format or citing wrongly
at a volume where long prompts are expensive, fine-tune a small model *on the format*: training examples of
(question, retrieved sections, correct cited answer), refreshed when the format changes, not when the policies do.
If questions turn out to be mostly lookups of a few fields, a search interface may beat a generative answer.

**Weak answer:** "Fine-tuning will make the model know our policies, so fine-tune monthly on the latest version and
skip retrieval."

**Why it is weak:** it puts changing knowledge into weights, provides no citations, has no eval set to show it works,
ignores the cost and risk of a monthly retrain, and has no plan for questions the policies do not answer.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| RAG with citations and versioned, dated policy chunks | 2 |
| Says why fine-tuning on changing knowledge is the wrong first step | 2 |
| An eval set built with the legal team, including unanswerable questions | 2 |
| Named metrics: retrieval recall, correctness, citation accuracy, faithfulness | 2 |
| A concrete condition that would justify a fine-tune, and what it would be trained on | 2 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: token pricing and utilization → I4.3;
bootstrap and paired intervals → A6.2; multiple comparisons → A6.3b; RAG pipeline and its evals → I2.3, I2.4;
structured output → I1.3; prompt/template mismatch after fine-tuning → J1.3, F3.1.
