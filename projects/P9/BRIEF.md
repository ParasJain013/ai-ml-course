# P9 LoRA fine-tune versus prompted baseline

Part J · starts week 28 · due course week 28 · GPU: required (free Colab or Kaggle T4, for M1 only) ·
~4 h of project time

## The goal

Pick one narrow task with an unambiguous metric, freeze an eval set, and answer one question with evidence: *for this
task, is a QLoRA fine-tune of a small open model worth it compared with prompting, and at what request volume does the
answer flip?* You measure at least four options on the same held-out eval set: the small base instruct model
zero-shot, the same model few-shot, a paid API model zero-shot (from Part I), and the same small model after a QLoRA
fine-tune. You report each option's score with a 95% bootstrap confidence interval, its cost per 1,000 requests and
its p50/p95 latency, read 20 disagreements by hand, check that the fine-tune did not damage the model's general
ability, and write a recommendation with the volume at which it would change.

## Why it matters for the job

"Should we fine-tune?" is one of the most common questions an applied LLM engineer is asked, and most answers are
slogans. This project shows that you can answer it the way an engineering lead wants: a frozen eval set, tracked and
reproducible runs, quality with error bars, a cost model you can defend, and a decision that names its own break-even
point. It also shows you can run a parameter-efficient fine-tune end to end on constrained hardware, which interviewers
ask about directly (LoRA rank, target modules, QLoRA memory, loss masking). CP5 asks you to defend this decision with
numbers.

## Data

Requirements: **one narrow task** with a fixed output format and a metric you can compute without judgement:
exact-match of JSON fields, or accuracy / macro-F1 over a fixed label set. **At least 1,000 labelled examples** in total
(a few thousand at most, so training fits one free GPU session), public, with source and licence recorded. Candidates
(VERIFY availability, licence and contents before you commit, as of 2026-12):

- **Banking77** (Casanueva et al., 2020; CC BY 4.0, VERIFY), the default. Customer-support messages labelled with 77
  intents (about 10,000 training and 3,000 test rows). Use all 77 intents or a documented subset of at least 20; you
  already know six of them from I1.2, J1.3 and J1.4, and the label descriptions make a good prompt. Download:
  `https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv` and `test.csv`
  into `data/p9/` (VERIFY the URLs).
- **Structured extraction:** a public dataset of short texts with fields to extract into JSON (for example dates,
  amounts and names from short records), scored by exact match per field. Pick one only if its labels are clean;
  check 30 examples by hand at M0.
- **Your own idea**, if it meets the requirements and contains no personal data. Ask for a review of M0 first.

The eval set (**at least 200 examples**, ideally 300–500) is frozen at M0 with J1.2's snapshot function and never used
for training, few-shot example selection or prompt tuning. Use a separate dev split (50–100 examples) for prompt and
hyperparameter choices. Never commit data, adapters or `mlruns/`.

## Milestones

| Milestone | Week | Deliverable | Hours |
|---|---|---|---|
| M0 Task, data and baselines | 28 (start) | `my-work/P9/TASK.md`: the task, the metric and why, the output format, the label set; `data_snapshot.json` with the J1.2 snapshot id of train/dev/eval; three baselines run on the eval set and logged to MLflow: base model zero-shot, base model 5-shot, API model zero-shot | 1 |
| M1 Fine-tune | 28 | `my-work/P9/finetune.ipynb` (Colab/Kaggle): QLoRA SFT with the loss masked to the response, at least two configurations (two ranks or two learning rates), each logged as an MLflow run; the best adapter registered in your local registry with its data snapshot id; eval-set predictions saved for each | 2 |
| M2 Comparison and report | 28 (end) | `my-work/P9/REPORT.md`: the comparison table, the cost model, the error analysis, the general-ability check, the recommendation and its break-even volume; `MODEL_CARD.md` (first draft; J2.5 finishes it) | 1 |

Commit after each milestone. The QLoRA run is the only part that needs a GPU: run the API and few-shot baselines on the
laptop while the GPU session trains.

## Requirements

1. **A frozen eval set.** Train, dev and eval splits are written once at M0, snapshotted with J1.2's `snapshot()`, and
   every run logs the snapshot id. The eval set is at least 200 examples, stratified by label if classification, and
   is used only for the final scores. Few-shot examples come from the training split.
2. **Same harness for every option.** One function maps a model's output to the label or JSON (I1.3's structured-output
   parsing); unparseable outputs count as wrong and are reported separately. Every option runs on exactly the same
   eval examples.
3. **Baselines that are fair.** The base model zero-shot and few-shot use the same chat template and system prompt as
   the fine-tune at inference, apart from the examples. The API model gets your best I1.2 prompt (tuned on dev, not
   eval). State the model names, versions and dates (VERIFY (as of the day you run them)).
4. **QLoRA done right.** Base model in 4-bit NF4 with double quantization and fp16 compute on a T4 (bf16 on newer
   GPUs); LoRA on the attention projections at least (all linear layers is a good second configuration); loss masked
   to the response (F3.1); the same chat template at training and inference. At least two configurations, each a
   tracked MLflow run with its config, training loss curve, dev score, GPU type, peak GPU memory
   (`torch.cuda.max_memory_allocated()`) and GPU minutes.
5. **Quality with uncertainty.** Each option's eval score with a 95% bootstrap CI (A6.2), and a *paired* bootstrap CI
   for the difference between the fine-tune and the best prompted option (the same eval items resampled for both).
6. **Cost per 1,000 requests** for every option from measured inputs (J1.4's `cost_per_1k`): API options from mean
   input and output tokens times the provider's prices (VERIFY (as of the day you run them)); self-hosted options
   from an hourly instance price divided by measured throughput; the fine-tune's one-off cost (GPU time for training
   and evals) stated separately.
7. **Latency:** p50 and p95 per option, measured one request at a time on stated hardware (and the API's from your
   own calls, not a published number).
8. **Error analysis:** 20 eval examples where the options disagree, each with the input, every option's output, the
   gold label, and your one-line diagnosis (label noise, ambiguous input, format failure, genuinely hard).
9. **General-ability check:** perplexity of the base and fine-tuned model on a small general text sample (F2.2), say
   200 sentences of Wikipedia-style text, before and after. Report the change and what it means for reusing the model.
10. **Recommendation and break-even:** which option you would ship at 10,000, 1 million and 10 million requests a
    month, and the volume at which the fine-tune becomes cheaper than the best prompted option of similar quality
    (J1.4). Say what else would change your answer (latency budget, privacy, how often the labels change, who
    maintains the adapter).
11. **Reproducibility:** `uv run python my-work/P9/evaluate.py` reproduces every eval score from the saved
    predictions; the notebook reproduces the fine-tune from the snapshot id and config. Seeds fixed; library versions
    logged.
12. **Model card** (`[RAI]`, template in STYLE_GUIDE 6.10), first draft: intended use, out-of-scope uses, data and
    licence, metrics with CIs, known limitations (labels or phrasings it fails on), and who could be harmed by a
    wrong label in your task.

## Deliverables

In `my-work/P9/`:

- `TASK.md`, `data_snapshot.json`, `download.py` (fetches the data into `data/p9/`, idempotent)
- `baselines.py` (zero-shot, few-shot, API; writes predictions and logs MLflow runs)
- `finetune.ipynb` (Colab/Kaggle; outputs cleared except the final cell's summary)
- `evaluate.py` (scores every saved prediction file, bootstrap CIs, paired difference, latency and cost table)
- `REPORT.md` with the comparison table, a quality-versus-cost plot with the Pareto front (`quality_vs_cost.png`),
  the error analysis, the general-ability check and the recommendation
- `MODEL_CARD.md` (draft)
- No data, no adapter weights, no `mlruns/` in git (keep them in `data/p9/` and on Drive).

## How it is graded

The rubric and scoring guide are in `answers/projects/P9/REFERENCE.md`. Criteria and weights:

| Criterion | Weight |
|---|---|
| Frozen, snapshotted eval set; fair baselines on the same harness | 15 |
| QLoRA fine-tune correct (4-bit, masking, template) and tracked, with two configurations | 20 |
| Scores with bootstrap CIs and a paired difference | 15 |
| Cost model and latency from measured inputs | 15 |
| Error analysis and general-ability check | 15 |
| Recommendation with break-even volume and the conditions that change it | 15 |
| Reproducibility and model card | 5 |

Pass ≥ 70%.

## Stretch goals

- A third configuration that adapts all linear layers, and a rank comparison plotted like the J1.3 sweep.
- Serve the merged model from the laptop CPU (F3.4 / J2.1) and measure its real latency and cost instead of a GPU
  estimate.
- A full fine-tune of the same small model on the same data (it fits a T4 at 0.5B in fp16 with a small batch; VERIFY)
  to see how much LoRA leaves on the table.
- Train on 25%, 50% and 100% of the training split and plot the fine-tune's score against training-set size: how
  much data did the task need?

## Topics used

J1.1, J1.2, J1.3, J1.4, F3.1, F3.4, F2.2, I1.2, I1.3, I2.4, I4.3, A6.2, B1.1, B1.4, B4.1, C4.1, C4.2
