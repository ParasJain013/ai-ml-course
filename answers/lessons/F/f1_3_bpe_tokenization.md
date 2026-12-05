# Answer key: F1.3 BPE tokenization from scratch, compared with a production tokenizer

Lesson: [`lessons/F/f1_3_bpe_tokenization.md`](../../../lessons/F/f1_3_bpe_tokenization.md)

## Exercise 1 (by hand)

**Solution.** Chunks "low", "␣lower", "␣lowest" (each chunk counted once; checked by running the lab's training
functions on them). Ties go to the smaller pair, comparing ids left to right; ␣ = 32, letters 97–122, new tokens ≥ 256.

| Merge | Pair counts before it (top) | Chosen | Chunks after |
|---|---|---|---|
| 1 | lo 3, ow 3, ␣l 2, we 2, er/es/st 1 | **l + o → "lo"** (tie with "ow": (108, 111) < (111, 119)) | lo w · ␣ lo w e r · ␣ lo w e s t |
| 2 | low 3, ␣lo 2, we 2, ... | **lo + w → "low"** | low · ␣ low e r · ␣ low e s t |
| 3 | ␣low 2, lowe 2, er/es/st 1 | **␣ + low → "␣low"** (tie: (32, 257) < (257, 101)) | low · ␣low e r · ␣low e s t |
| 4 | ␣lowe 2, er/es/st 1 | **␣low + e → "␣lowe"** | low · ␣lowe r · ␣lowe s t |

Note "low" (no space, start of text) and "␣low" are different tokens.

(b) " lowly" = bytes ␣ l o w l y. Apply merges by rank: rank 1 (l o): ␣ lo w l y; rank 2 (lo w): ␣ low l y; rank 3 (␣ low):
␣low l y; rank 4 needs "e", absent. Result **["␣low", "l", "y"]**, 3 tokens. The second "l" is not merged with "y":
no merge for it was learned.

(c) " lowest" is **7 bytes** and **3 tokens** ("␣lowe", "s", "t").

(d) Model A: $3.2 \times 0.25 = $ **0.80 nats/char**. Model B: $2.3 \times 0.40 = $ **0.92 nats/char**. **A is better**, even
though its per-token loss is higher: its tokens are longer (4 characters each against 2.5), so each one carries more to
predict.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| Four merges in the right order, with the tie-breaks applied correctly | 5 |
| Chunks shown after each merge | 2 |
| (b) Encoding by merge rank, 3 tokens | 2 |
| (c) Bytes and tokens | 1 |
| (d) Both conversions and the right conclusion, with the reason | 2 |

**Likely mistakes:**

- Counting pairs across chunk boundaries ("w␣").
- Breaking the first tie towards "ow" (it has the same count; the rule decides).
- (b) Re-counting pairs in " lowly" instead of applying learned merges in rank order.
- (d) Comparing 3.2 with 2.3 per token and picking B.

## Exercise 2 (code)

**Solution:** [`f1_3_bpe_tokenization_ex2.py`](f1_3_bpe_tokenization_ex2.py). One training run with 7,744 merges; each
vocabulary size uses the first $V - 256$ merges, which is exactly what training to that size would give (merges are
learned in order and never revised).

```text
== (a) validation tokens per character against vocabulary size ==
learned 7744 merges once; each V uses the first V - 256 of them
V   300: 0.724 tokens/char (1.38 chars/token); embedding at d = 128:    38,400 parameters
V   500: 0.537 tokens/char (1.86 chars/token); embedding at d = 128:    64,000 parameters
V  1000: 0.445 tokens/char (2.25 chars/token); embedding at d = 128:   128,000 parameters
V  2000: 0.392 tokens/char (2.55 chars/token); embedding at d = 128:   256,000 parameters
V  4000: 0.346 tokens/char (2.89 chars/token); embedding at d = 128:   512,000 parameters
V  8000: 0.314 tokens/char (3.18 chars/token); embedding at d = 128: 1,024,000 parameters

== (b) randomized round-trip test ==
correct decoder: 1000 / 1000 random strings round-trip
broken decoder (per-token UTF-8): 58 / 1000 round-trip -> the test catches it
a failing case: 'नÌ*bãÝÈम🚀mÛ{öWâChCध8ÿल`é' -> '�����*b�������������m��{��W��ChC���8�����`��'
```

(a) Each doubling of $V$ from 1,000 buys about 10–12% fewer tokens (0.445 → 0.392 → 0.346 → 0.314), while the embedding
table doubles. For a 1M-parameter model at $d = 128$, $V = 8000$ would put a million parameters in the embedding alone,
more than all four blocks (793k): the model would be mostly lookup table, and many of the rare tokens would be seen too
few times to learn good vectors. 1,000–2,000 is the sensible range here; production models with billions of
parameters can afford 50k–200k.

(b) The broken decoder fails on 942 of 1,000 strings, every one that contains a multi-byte character whose bytes land
in different tokens. The 58 that pass are strings that happen to be ASCII-only or whose multi-byte characters each sit
inside one token. That is why a test suite needs *random* non-ASCII inputs: a handful of hand-picked examples might all
pass.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| Sweep over at least five sizes, trained on the train split only, evaluated on validation | 3 |
| Plot with log-scaled $V$ and labelled axes | 1 |
| Discussion of diminishing returns against embedding cost for a small model | 2 |
| Randomized test, seeded, mixing 1-, 2-, 3- and 4-byte characters and whitespace | 3 |
| Broken decoder implemented and shown to fail the test; explanation of why | 3 |

**Likely mistakes:**

- Training on the full text (validation included), which flatters the numbers.
- Retraining separately per size and getting slightly different merges (fine) but calling the differences meaningful.
- A random test that draws only ASCII, which passes the broken decoder.

## Exercise 3 (think)

**Strong answer:** "Price per token is not price per message. I would take a few hundred real support conversations in
each language (or translations of the same English ones, which controls for content), count tokens with each
candidate's own tokenizer (their published tokenizer library or a token-counting endpoint), and compute tokens per
message and tokens per character per language, plus the full prompt cost including the system prompt and retrieved
context. If one model's tokenizer needs 1.5 tokens per Hindi character and the other 0.3, the 'same price' model costs
up to 5 times more for Hindi users, its context window holds 5 times less Hindi text, and its latency is higher because
generation time scales with output tokens. I would also check Japanese, which has the same issue. Quality risk: a
tokenizer that splits a script into bytes means the model saw that language as long, fragmented sequences during
training, which usually goes with weaker performance in it; and with a fixed context budget, Hindi users get less
retrieved context and shorter history before truncation. I would run the evaluation in all three languages, not just
English, before deciding."

**Weak answer:** "They cost the same per token and score the same in English, so pick either; maybe the cheaper one per
token."

**Why the weak one fails:** ignores that token counts per message differ by language and tokenizer, measures nothing,
and evaluates quality only in English.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Measure tokens per message/character per language with each model's own tokenizer, on real or parallel text | 3 |
| Cost, context and latency consequences, quantified | 3 |
| A quality risk for non-English users (fragmented tokens, less context) | 2 |
| Evaluate in all three languages before deciding | 2 |

## Scoring

Total 34 pts. Pass ≥ 70% (24 pts). Topic ids to revisit for each lost criterion: BPE training and encoding (F1.3);
vocabularies fitted on training data only (E1.1); nats per character (E2.1, F1.4); cost and context budgets (I4.3).
