# Answer key: F3.1 Instruction tuning (SFT): chat templates, data format, what changes in the model

Lesson: [`lessons/F/f3_1_instruction_tuning.md`](../../../lessons/F/f3_1_instruction_tuning.md)

## Exercise 1 (by hand)

**Solution.** The example has 12 tokens:

| token index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| token | `<\|user\|>` | l | e | n | : | ␣ | o | x | `<\|end\|>` | `<\|assistant\|>` | 2 | `<\|end\|>` |

(a) $P = 10$ (everything up to and including `<|assistant|>`). Inputs are tokens 0–10, targets tokens 1–11:

| position $j$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| input | `<\|user\|>` | l | e | n | : | ␣ | o | x | `<\|end\|>` | `<\|assistant\|>` | 2 |
| target | l | e | n | : | ␣ | o | x | `<\|end\|>` | `<\|assistant\|>` | 2 | `<\|end\|>` |
| label | −100 | −100 | −100 | −100 | −100 | −100 | −100 | −100 | −100 | 2 | `<\|end\|>` |

The first kept label is at position $P - 1 = 9$: the input there is `<|assistant|>`, and the model must predict `2`.

(b) $\frac{-\ln 0.6 - \ln 0.95}{2} = \frac{0.5108 + 0.0513}{2} = 0.2811$.

(c) The second example has 6 response tokens, each with loss $-\ln 0.9 = 0.1054$.

- Over all response tokens: $\frac{0.5108 + 0.0513 + 6 \times 0.1054}{8} = \frac{1.1943}{8} = 0.1493$.
- Per example first: $\frac{0.2811 + 0.1054}{2} = 0.1932$.

The per-example average gives the short example's two tokens a weight of $\frac{1}{4}$ each, against $\frac{1}{8}$ in
the token average, so short answers count more. Its result is higher here because the short example has the worse
loss. (The lesson's loss, and trl's, is the token average.)

(d) $1.7 \times 10^9 \times 16$ bytes $= 27.2$ GB before activations. bf16 weights alone: $1.7 \times 10^9 \times 2 =
3.4$ GB.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) $P = 10$, three arrays correct, first kept label at index 9 | 4 |
| (b) Masked loss 0.2811 with the end token included | 2 |
| (c) Both averages correct and the weighting explained | 4 |
| (d) 27.2 GB and 3.4 GB | 2 |

**Likely mistakes:**

- (a) Keeping the label on `<|assistant|>` itself (that is a prompt token; the off-by-one in the other direction) or
  masking the `2` (first response token lost).
- (b) Leaving out `<|end|>`: then the model is never taught to stop.
- (c) Saying the two averages are always equal. They are equal only when every example has the same number of response
  tokens.
- (d) Counting 4 bytes per parameter (weights only) or 8 (forgetting Adam's two moments).

## Exercise 2 (code)

**Solution:** [`f3_1_instruction_tuning_ex2.py`](f3_1_instruction_tuning_ex2.py). Real output:

```text
== (a) assistant-only labels for a multi-turn conversation ==
  '<|im_start|>'     -100
  'system'           -100
  '\n'               -100
  'You'              -100
  ' are'             -100
  ' ter'             -100
  'se'               -100
  '.'                -100
  '<|im_end|>'       -100
  '\n'               -100
  '<|im_start|>'     -100
  'user'             -100
  '\n'               -100
  '2'                -100
  '+'                -100
  '2'                -100
  '?'                -100
  '<|im_end|>'       -100
  '\n'               -100
  '<|im_start|>'     -100
  'ass'              -100
  'istant'           -100
  '\n'               -100
  '4'                LOSS
  '<|im_end|>'       LOSS
  '\n'               -100
  '<|im_start|>'     -100
  'user'             -100
  '\n'               -100
  'And'              -100
  ' times'           -100
  ' '                -100
  '3'                -100
  '?'                -100
  '<|im_end|>'       -100
  '\n'               -100
  '<|im_start|>'     -100
  'ass'              -100
  'istant'           -100
  '\n'               -100
  '1'                LOSS
  '2'                LOSS
  '<|im_end|>'       LOSS
  '\n'               -100
tokens with a loss, decoded: '4<|im_end|>12<|im_end|>'
check: only the two replies and their <|im_end|> get a loss: OK

== (b) part A with Shakespeare replay ==
base model: held-out Shakespeare loss 2.0923 (lab: 2.0923)
    f  Shakespeare loss  mean exact  per task
 0.00            4.2876       0.775  reverse 0.54, upper 0.62, vowels 0.94, length 1.00   (~82 s)
 0.25            2.1198       0.520  reverse 0.02, upper 0.16, vowels 0.90, length 1.00   (~61 s)
 0.50            2.0783       0.410  reverse 0.00, upper 0.00, vowels 0.72, length 0.92   (~38 s)

== done ==
```

(a) The function scans for the assistant header's token ids and keeps every token from there up to and including the
next `<|im_end|>`:

```python
ASSIST_HEADER = tok("<|im_start|>assistant\n").input_ids
...
if ids[i: i + h] == ASSIST_HEADER:
    j = i + h
    while j < len(ids) and ids[j] != IM_END:
        labels[j] = ids[j]; j += 1
    if j < len(ids):
        labels[j] = ids[j]            # the closing <|im_end|>
```

What a strong answer shows: the header is masked (the model does not need to learn to write it, since the serving code
adds it), each reply's `<|im_end|>` is kept, the newline after `<|im_end|>` is masked (the template adds it), and an
assert checks the decoded kept tokens exactly. Searching on token ids, not on decoded text, avoids the trap that
"assistant" is split into `ass` + `istant` by this tokenizer. trl can do this with `assistant_only_loss=True`, but
only for chat templates that mark the assistant turns with generation tags (VERIFY (as of 2026-12)); SmolLM2's
template does not, which is why writing the mask yourself is a real skill.

(b) The $f = 0$ row reproduces the lab exactly (Shakespeare 4.2876, the same per-task scores), which shows the
comparison is fair. The key change is in the batch:

```python
ex = [make_example(...) for _ in range(BATCH - n_text)]                 # SFT rows, prompt masked
win = [tr_text_ids[s: s + REPLAY_LEN + 1].tolist() for s in starts]     # text rows, loss on every token
x, y = collate_mixed(ex, win)
```

What a strong answer concludes from the numbers:

- **Replay removes the forgetting almost completely.** A quarter of each batch from Shakespeare keeps the held-out
  Shakespeare loss at 2.12 (base model 2.09, plain SFT 4.29).
- **In this budget it costs the task a lot.** Mean exact match falls from 0.775 to 0.520 ($f = 0.25$) and 0.410
  ($f = 0.5$); reversing collapses (0.54 → 0.02). With 500 fixed steps the model sees fewer SFT examples, and an
  800k-parameter model has little spare capacity to hold both skills.
- **So no setting here keeps most of both.** That is a valid conclusion if supported. The honest next steps are more
  steps at $f = 0.25$ (the same number of SFT examples as $f = 0$), a smaller $f$ such as 0.1, or a lower learning
  rate. A strong answer names at least one and says what it predicts. A real model with far more capacity loses much
  less to a small replay fraction; the lesson is that the trade-off must be measured, not assumed.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Correct labels on a multi-turn conversation: every reply and its end token kept, headers and user turns masked | 4 |
| (a) Printed token-by-label table and an automatic check | 2 |
| (b) Replay batches built correctly: text windows with loss on every token, SFT rows still masked | 3 |
| (b) Three runs from the same base model with the same SFT batches, both metrics reported | 3 |
| (b) Conclusion about the trade-off that is supported by the numbers | 2 |

**Likely mistakes:**

- (a) Masking by searching the decoded string for "assistant": it misfires when a user writes the word, and maps back
  to token positions wrongly.
- (a) Keeping only the last assistant turn: legal (some recipes do it) but not what was asked, and it wastes the other
  replies.
- (b) Applying the prompt mask to the text windows (then the replay rows get no loss at all), or replacing the SFT
  examples instead of a fraction of the batch, which changes the number of SFT steps between runs.
- (b) Comparing against a base model pretrained differently from the lab's (a different seed), so the $f = 0$ row does
  not match the lab's numbers.

## Exercise 3 (think)

**Strong answer:**

- **Check the data first.** Read 100 random tickets: are the historical labels right (categories reassigned later,
  priorities inflated)? Is the label distribution skewed? Are there duplicates or templated emails? Does the data
  contain personal data that must be removed or that the model could memorize and repeat (`[RAI]`)? Is the label set
  still current? Split by time, not at random, because next month's emails are the real test.
- **Try prompting first.** Write a prompt with the schema and 5–10 examples for a hosted model (with structured output,
  I1.3) and an open instruct model. Evaluate both on a few hundred held-out, freshly labelled emails. If accuracy,
  latency, cost and privacy requirements are met, stop: no training to maintain. Fine-tune when prompting misses the
  bar, when cost or latency at volume rules out a large model, or when the data cannot leave your network.
- **If fine-tuning:** SFT with the model's own chat template, the loss masked to the JSON, LoRA (J1.3) rather than full
  fine-tuning. Accept on a time-split held-out set: JSON validity rate (must be about 100%), per-field accuracy
  (macro-F1 for category, a confusion matrix for priority, B4.1), a human rating or judge score for summaries, and a
  breakdown by email type and language. Compare against the prompting baseline with confidence intervals (A6.2).
- **Forgetting:** keep a small general-ability check that matters to you (follows a different instruction, answers in
  the user's language, refuses what it should) and run it before and after. Watch for the model forcing every input
  into the ticket format. Mixing some general instruction data into training is the usual fix.

**Weak answer:** "Fine-tune on the 20,000 tickets with trl for 3 epochs and check that the validation loss goes down,
then deploy."

It is weak because it skips the data check (historical labels are often wrong or stale), never considers whether
prompting would do, and uses validation loss as the acceptance test. The loss says nothing about JSON validity, per-
field accuracy or forgetting, and a random split leaks near-duplicate emails into validation.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Concrete data checks: label quality, duplicates, personal data, time split | 3 |
| A prompting baseline and a clear rule for when fine-tuning is worth it | 2 |
| Acceptance metrics beyond loss: JSON validity, per-field metrics, compared with a baseline | 3 |
| A specific forgetting check | 2 |

## Scoring

Total 36 pts. Pass ≥ 70% (26 pts). Topic ids to revisit for each lost criterion: label shifting and masking → F3.1,
F1.4; loss averaging → C1.4; memory of training → C3.1, C4.2; forgetting → D2.1; evaluation design and intervals →
B4.1, A6.2; prompting vs fine-tuning → I1.2, J1.3.
