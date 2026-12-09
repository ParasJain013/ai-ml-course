# P9 reference notes and rubric

Brief: [`projects/P9/BRIEF.md`](../../../projects/P9/BRIEF.md). These notes are for the reviewer. P9 runs on a task,
a model and a GPU session the learner chooses, so there is no single right number; the review checks the method, the
invariants that must hold whatever the task, and whether the numbers in `REPORT.md` follow from the saved prediction
files. The J1.3 and J1.4 labs (week 28) print real numbers for a small CPU version of the same comparison; compare the
learner's numbers with those for plausibility, not equality. No GPU reference run exists: the QLoRA path was written
but not run when the course was generated (no CUDA on the authoring laptop).

## What a strong submission looks like

- **The eval set was frozen before anything was tuned.** `data_snapshot.json` holds a J1.2 snapshot id written at M0
  (its git commit predates `baselines.py` and the notebook), every MLflow run carries that id as a tag, and the eval
  file was never edited afterwards. At least 200 items, stratified by label; a separate dev split of 50–100 used for
  every prompt and hyperparameter choice; few-shot examples drawn from the training split.
- **One harness for every option.** A single `parse()` maps raw outputs to labels (or JSON fields); unparseable
  outputs count as wrong and are reported as their own column. All options score exactly the same eval items, and
  `evaluate.py` recomputes every number in the report from saved prediction files.
- **Fair baselines.** The base model zero-shot and few-shot use the same chat template and system prompt as the
  fine-tune at inference, apart from the examples; the API model gets the best prompt from dev, with the model name,
  version string and date written down (VERIFY on the day). Strong submissions also include a classical baseline
  (TF-IDF + logistic regression): in the J1.4 lab it tied the fine-tune on six intents, and with 20–77 intents it is
  the honest floor.
- **QLoRA done right and shown to be right.** `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)` on a T4; `prepare_model_for_kbit_training`;
  LoRA on the attention projections in one configuration and all linear layers (or a second rank or learning rate) in
  another; `bf16=False` and `fp16=True` in the `SFTConfig` on a T4; loss masked to the completion, with the evidence
  (the count of label positions that are not `-100` for one example, as the J1.3 lab prints); the same chat template
  at training and inference. Each configuration is an MLflow run with the config, the loss curve, the dev score, the
  GPU type, peak memory from `torch.cuda.max_memory_allocated()` and GPU minutes.
- **Quality with intervals and a paired decision.** A 95% bootstrap interval per option, and a *paired* interval for
  the fine-tune against the best prompted option (one set of resampled items for both).
- **A cost model a finance person could audit.** API options from the measured mean input and output tokens and
  the provider's prices (VERIFY, dated); self-hosted options from an hourly price and measured throughput, with the
  utilization assumption stated; the fine-tune's fixed cost (GPU time for training and evals, plus engineer time if
  they include it, stated separately); `cost_per_1k` from J1.4 or an equivalent.
- **Latency measured, one request at a time,** p50 and p95, on stated hardware; the API's from the learner's own
  calls.
- **Error analysis that teaches something.** 20 disagreements with input, every option's output, gold label and a
  one-line diagnosis; a count by diagnosis (label noise, ambiguous, format failure, genuinely hard) and a sentence on
  what it means (for example: "6 of 20 are label noise, so the ceiling is below 1.0").
- **A general-ability check with numbers.** Perplexity of the base and the fine-tuned (adapter applied) model on the
  same 200 general sentences, before and after, and a sentence on what it means for reusing the model.
- **A recommendation with a volume in it.** Which option at 10,000, 1 million and 10 million requests a month; the
  break-even volume against the best prompted option of similar quality; what would change the answer (latency,
  privacy, label churn, who maintains the adapter, base-model upgrades).
- **A model card draft** with intended use, out-of-scope uses, data and licence, metrics with intervals, the labels it
  fails on, and who is harmed by a wrong label.

## Reference approach and expected numbers

There is no reference GPU run. Check these instead.

**What the CPU labs measured** (SmolLM2-135M-Instruct, six Banking77 intents, 240 training and 60 eval messages; J1.3
and J1.4, run 2026-12):

| Option | Accuracy | 95% CI | Prompt tokens | API \$/1k (illustrative prices) |
|---|---|---|---|---|
| TF-IDF + LR | 0.950 | [0.883, 1.000] | — | — |
| zero-shot | 0.033 | [0.000, 0.083] | 157 | 0.0516 |
| few-shot (1 per intent) | 0.450 | [0.317, 0.583] | 355 | 0.0956 |
| retrieved examples, $k = 6$ | 0.817 | [0.717, 0.917] | 324 | 0.0890 |
| LoRA fine-tune (32 steps × 8) | 0.950 | [0.883, 1.000] | 32 | 0.0161 |

Paired: fine-tuned − few-shot $+0.500$ $[+0.367, +0.633]$; fine-tuned − TF-IDF $+0.000$ $[-0.083, +0.083]$.

On P9 expect: the 0.5B–1.5B base model to do much better zero-shot than 0.033 (a 135M model barely follows
instructions); the gap between the fine-tune and few-shot to shrink as the base model grows; the classical baseline to
fall behind as the number of intents grows; prompt lengths of several hundred tokens for few-shot with 20–77 labels
listed, and tens of tokens for the fine-tune. A fine-tune far *below* few-shot almost always means a bug (template
mismatch, adapter not applied, unmasked loss, `bf16` on a T4), not a finding.

**Invariants that hold for any task** (a violation is a bug, and the review should point to it):

- Every option has exactly as many predictions as eval items; the item ids match across files.
- Accuracy equals the mean of the saved per-item correctness; the bootstrap interval contains the point estimate.
- The paired difference equals the difference of the two accuracies.
- Unparseable count + parsed-right + parsed-wrong = number of items.
- The fine-tuned model's outputs differ from the base model's on the same prompts (otherwise the adapter was not
  applied).
- Trainable parameters equal $\sum r(d_{\text{in}} + d_{\text{out}})$ over the adapted matrices (check one by hand
  from the model config).
- Peak GPU memory is plausible: for a 0.5B model in NF4, the weights take about $0.5 \times 10^9 \times 0.516 \approx
  0.26$ GB, so a peak of 2–6 GB comes from activations, the LoRA optimizer state, the CUDA context and the logits
  (an estimate from the lesson's formula, not a measured number; VERIFY against the learner's own run). A peak above
  10 GB at sequence length 512 and batch 4 suggests the model was not loaded in 4 bits.
- API cost per request equals (mean input tokens × input price + mean output tokens × output price) / $10^6$.
- The break-even volume is $F/(c_a - c_b)$ and is reported as "never" if the fine-tune is not cheaper per request.

## Rubric

| Criterion | Weight | Full marks | Partial | Zero |
|---|---|---|---|---|
| Frozen, snapshotted eval set; fair baselines on the same harness | 15 | Snapshot id from M0 on every run; ≥ 200 stratified eval items; dev split for all choices; one parser; same template and system prompt for base and fine-tune; API model and date stated | Eval set right but a choice made on it, or baselines with different templates | Eval set edited after training, or options scored on different items |
| QLoRA fine-tune correct and tracked, two configurations | 20 | NF4 + double quant + fp16 compute; masking shown; same template at inference; two configurations as MLflow runs with config, loss curve, dev score, GPU type, peak memory, GPU minutes; adapter registered with the snapshot id | One configuration, or masking not shown, or peak memory missing | No 4-bit, or unmasked loss, or not tracked |
| Scores with bootstrap CIs and a paired difference | 15 | Interval per option, paired interval for the key comparison, unparseable reported | Intervals but unpaired comparison | Point estimates only |
| Cost model and latency from measured inputs | 15 | Measured tokens and latencies; prices dated and marked VERIFY; utilization stated for self-hosting; fixed cost separate | Cost from estimated tokens, or utilization ignored | Missing, or published latencies instead of measured |
| Error analysis and general-ability check | 15 | 20 disagreements diagnosed and counted; perplexity before and after on the same text with a conclusion | One of the two thin | Missing |
| Recommendation with break-even volume and conditions | 15 | A choice at three volumes, the break-even volume, quality tied to the paired interval, and what would change it | A choice without a volume, or a volume without quality | "Fine-tuning is better" without numbers |
| Reproducibility and model card | 5 | `evaluate.py` reproduces every number; seeds and versions logged; card complete | One of the two partial | Neither |

Pass ≥ 70. CP5 asks the learner to defend this recommendation with these numbers.

## Common mistakes and how to spot them in a review

- **The adapter was never applied at evaluation.** The fine-tune's predictions equal the base model's, or its scores
  match zero-shot. Check the model class used in the evaluation cell, or diff the two prediction files.
- **Template mismatch.** Training used one system prompt or chat template, inference another (or the base model's
  default system prompt crept in). Compare the rendered prompt strings in the notebook and in `baselines.py`.
- **Loss not masked.** No `completion_only_loss` (or equivalent), or a dataset format that silently turns it off;
  the training loss is low but the model writes prompts. Ask for the label mask of one example.
- **bf16 on a T4.** The run is extremely slow or errors; `bf16=True` is the `SFTConfig` default in recent `trl`
  (VERIFY). Check the config logged in MLflow.
- **Few-shot examples drawn from the eval set,** or the prompt tuned on eval scores. Check where `shots` come from.
- **Unparseable outputs dropped** instead of counted wrong, which inflates weak options.
- **Self-hosted cost at 100% utilization** for a service that would run at 2%: the cost is off by 50×.
- **Merging the adapter into the 4-bit weights** and evaluating that, which loses accuracy; merge into a 16-bit copy or
  keep the adapter separate.
- **The general-ability check run on the fine-tune's own training data,** or with the adapter disabled.
- **A recommendation that ignores a tie.** "The fine-tune wins, 0.91 against 0.89" with a paired interval that
  includes 0.

## Production questions to ask in the review

- The base model gets a new version next quarter. What happens to your adapter, and what does re-validation cost?
- Product adds five new intents. What do you retrain, how long does it take, and how do you score the old intents so
  you notice regressions?
- At 10 million requests a month, where would you serve the fine-tune, how many GPUs (or CPUs), and what is your
  p95 latency under load (J2.1)?
- A customer writes in a language the training data never contained. What does the fine-tune do, and how would you
  detect it in production (J2.2)?
- Who owns the adapter after you leave: where is it registered, what is its lineage, and what would they need to
  retrain it from scratch?
