# I4.1 Guardrails: input and output checks, PII redaction, moderation

**Core** · `[RAI]` · Part I, week I4 (course week 27) · ~2 h · Lab:
[`labs/I/i4_1_guardrails.py`](../../labs/I/i4_1_guardrails.py)

## Why it matters

Your P7 pipeline answers PostgreSQL questions. In production, people will paste their card number into it, ask it for
poems, write in Hindi, paste a 30 KB log, and sometimes get an answer that cites nothing. **Guardrails** are the checks
around the model call that catch these cases: input checks before the model sees the request, output checks before
the user sees the answer. Every company shipping an LLM feature has them, and an interviewer will ask what yours are
and how well they work. The second half of that question matters more. Most guardrails are classifiers, so each one
wrongly blocks some good traffic and lets through some bad traffic. This lesson builds a guardrail pipeline as
middleware around P7, writes a **PII** detector from scratch, and measures every check: what it catches, what good
traffic it blocks, and the latency it adds. On our dev set, one check turns out to block 7 of the 8 correct answers.
You would never notice that without measuring.

## Prerequisite check

- Precision and recall from counts of true and false positives? If not, revisit
  [B4.1](../B/b4_1_classification_metrics.md).
- Choosing a threshold on a classifier score to trade one error for another? If not, revisit
  [B4.4](../B/b4_4_class_imbalance.md).
- What PII is and why data minimization matters? If not, revisit [B1.2](../B/b1_2_data_cleaning.md).
- The P7 pipeline (retrieve, rerank, assemble, generate) and its citation format `[d21:c6]`? If not, revisit
  [I2.3](i2_3_rag_pipeline.md).
- Schema validation of model output with Pydantic? If not, revisit [I1.3](i1_3_structured_output.md).
- Cosine similarity between embeddings and a nearest-neighbour query in pgvector? If not, revisit
  [I2.1](i2_1_embeddings_semantic_search.md) and [I2.2](i2_2_postgres_pgvector.md).
- Integer remainder: $70 \bmod 10 = 0$, $71 \bmod 10 = 1$.

## Intuition

**A guardrail pipeline is a chain of small checks.** Each check looks at the text and returns one of three decisions:

- `Allow()`: pass the text on unchanged.
- `Block(reason)`: stop here and answer with a fixed safe message.
- `Transform(new_text)`: pass on a modified text, for example with the card number replaced by `<CARD_1>`.

The first `Block` wins. Input checks run before the model call: length, language, topic, PII. Output checks run after
it: schema, groundedness, **moderation**, and restoring the PII placeholders.

**Two kinds of check.** Some checks are rules that are simply right or wrong: "longer than 1,000 characters" has no
error rate. Most are classifiers in disguise:

- "Is this question about PostgreSQL?" is a similarity score with a threshold.
- "Is this text toxic?" is a neural network's probability.
- "Is this a card number?" is a pattern that also matches parcel tracking numbers.

Every classifier makes two kinds of mistake. A **false block** stops a good request; the user gets "Sorry" and leaves.
A **miss** lets a bad one through. You cannot drive both to zero, so you choose a threshold and you report both rates.

**PII: find, then validate.** A regular expression finds candidates cheaply, for example "13 to 19 digits, maybe with
spaces". Many 16-digit strings are not card numbers. Real card numbers end in a check digit computed with the **Luhn
checksum**, which random numbers pass only one time in ten, so a validator throws most look-alikes away. IBANs (bank
account numbers) have their own check digits. Emails and phone numbers have only format rules.

**Two ways to redact.** **Masking** replaces the value with its type, `[CARD]`, and the value is gone. **Reversible
pseudonymization** replaces it with a numbered placeholder, `<CARD_1>`, and keeps the map `<CARD_1> -> 4539 ...` in your
process. The model provider only ever sees the placeholder. When the answer comes back saying "we will refund
`<CARD_1>`", you put the real value back before the user sees it. The map is the secret, so it never goes into a
prompt or a log.

**Format is not truth.** The groundedness check here (from I2.3) blocks an answer unless every sentence carries a
citation. It checks the answer's form, not whether the citations support the claims; that needs the I2.4 judge.
On a small model that rarely cites, the format check will block correct answers. Measuring that is part of the job.

> **Bridge:** this is NestJS's request pipeline. Input checks are guards and pipes in front of the controller (a guard
> rejects, a pipe transforms), and output checks are an interceptor on the way back. The `Guarded` class in the lab is
> the same shape.
> **Where it breaks:** a NestJS `ValidationPipe` is deterministic: a malformed DTO is rejected every time and a valid
> one never is. Most guardrails are classifiers with error rates. "Is this on topic?" has no correct answer, only a
> threshold, so every guardrail is a precision–recall trade-off you measure on labelled traffic. You cannot unit-test
> it into correctness.

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $TP, FP, FN$ | true positives (correct detections), false positives (wrong detections), false negatives (missed ones) | counts |
| $P$ | precision, $TP / (TP + FP)$: of what was flagged, the share that was right | in $[0, 1]$ |
| $R$ | recall, $TP / (TP + FN)$: of what was there, the share that was found | in $[0, 1]$ |
| $d_1, \dots, d_m$ | the digits of a number, $d_1$ the rightmost | integers 0–9 |
| $f_j$ | false-block rate of check $j$: the share of good requests it blocks | in $[0, 1]$ |
| $J$ | number of checks in the pipeline | integer |
| $t_j$ | latency added by check $j$ | ms |
| $\tau$ | threshold on a similarity score | number in $[-1, 1]$ |

**Precision and recall of a detector.** A detected span counts as a true positive if it overlaps a labelled span of
the same type. Precision asks "when it fires, is it right?" and recall asks "does it find them all?" For PII, recall
usually matters more, because a missed card number goes to the provider. Precision still matters: a detector that
flags every number redacts order ids and error codes too, and then the model cannot answer.

**The Luhn checksum.** Starting from the rightmost digit $d_1$, double every second digit ($d_2, d_4, \dots$). If a
doubled value is above 9, subtract 9. Add everything up. The number is valid if the sum $S$ satisfies $S \bmod 10 = 0$.
A random last digit makes $S \bmod 10$ any of 10 values, so a random number passes with probability about $1/10$.

**False blocks compound.** A good request passes the pipeline only if it passes every check. If the checks err
independently, the chance a good request passes all $J$ of them is the product, so

$$\text{false-block rate of the pipeline} = 1 - \prod_{j=1}^{J} (1 - f_j).$$

For small $f_j$ this is roughly $\sum_j f_j$: each check you add takes its own bite out of good traffic.

**Latency adds up in series.** Checks that run one after another add $\sum_j t_j$. Independent checks can run in
parallel and cost $\max_j t_j$. Checks that transform the text (PII redaction) must run before the checks that read
the result.

## Worked example by hand

**Luhn on 79927398713.** The digits from the right are 3, 1, 7, 8, 9, 3, 7, 2, 9, 9, 7. Double every second one (the
1, 8, 3, 2, 9): 2, 16, 6, 4, 18. Subtract 9 from those above 9: 16 becomes 7, 18 becomes 9. The list is now 3, 2, 7, 7,
9, 6, 7, 4, 9, 9, 7. The sum is $3+2+7+7+9+6+7+4+9+9+7 = 70$, and $70 \bmod 10 = 0$, so the number is valid. Change the
last digit to 4: it is not doubled, so the sum becomes 71 and the number is invalid. One wrong digit is always caught.

**Precision and recall.** A detector flags 6 spans in a few lines; 4 are real PII. The lines contain 5 real PII spans.
$P = 4/6 = 0.6667$, $R = 4/5 = 0.8000$.

**Compound false blocks.** Three checks wrongly block 2%, 3% and 5% of good answers. A good answer passes all three
with probability $0.98 \times 0.97 \times 0.95 = 0.9031$, so the pipeline blocks $1 - 0.9031 = 0.0969$, almost 10%.
The sum, $2 + 3 + 5 = 10\%$, is close.

**Latency.** Checks costing 3, 12 and 45 ms add 60 ms in series and 45 ms in parallel.

The lab prints the same numbers:

```text
== worked example by hand ==
Luhn 79927398713: digits from the right [3, 1, 7, 8, 9, 3, 7, 2, 9, 9, 7]
  every second one doubled (minus 9 if > 9): [3, 2, 7, 7, 9, 6, 7, 4, 9, 9, 7]; sum 70 -> valid
  change the last digit to 4: sum 71 -> invalid
detector: 6 spans found, 4 correct; 5 true spans -> precision 4/6 = 0.6667, recall 4/5 = 0.8000
three checks wrongly block 2%, 3%, 5% of good answers: all pass 0.98 x 0.97 x 0.95 = 0.9031 -> 0.0969 of good answers blocked
latencies [3, 12, 45] ms: in series 60 ms, in parallel max = 45 ms
```

## Key plot

![Two curves against the threshold on nearest-chunk similarity: the share of 30 off-topic questions blocked rises from 0.57 to 1.0, the share of 44 on-topic questions blocked stays near 0.02 until about 0.45 and then rises to 0.84; a dotted line marks the chosen threshold 0.35, where 2 off-topic questions slip through](img/i4_1_topic_threshold.png)

The off-topic check embeds the question and blocks it if its nearest chunk in the P7 corpus is less similar than
$\tau$. Moving $\tau$ right catches more off-topic questions and blocks more real ones. No threshold separates the two
sets completely. The lab picks the highest $\tau$ that blocks at most 5% of on-topic questions: 0.35.

## From scratch in Python

**The data.** 100 support messages generated from templates with fake names, emails, phone numbers, card numbers and
IBANs, 60 of them containing PII. The labels are the character spans the generator inserted. Hard negatives are what
fools a pattern: 20 parcel tracking numbers with 16 digits (2 of which happen to pass Luhn), dates, version strings,
ports, SQLSTATE codes, IP addresses, and a documentation placeholder IBAN:

```text
== data: 100 labelled support messages ==
100 lines, 60 with PII, 74 labelled spans {'EMAIL': 22, 'PHONE': 22, 'CARD': 15, 'IBAN': 15}
hard negatives: 20 tracking numbers (2 pass Luhn by chance), dates, versions, ports, SQLSTATE codes, IPs, a placeholder IBAN
  'Hi, this is Ines Lee. Please send the invoice to farid.martin@mail.example.org.' -> [('farid.martin@mail.example.org', 'EMAIL')]
  'My card 5227800635184871 was charged twice for order 5763.' -> [('5227800635184871', 'CARD')]
  "Call me back on +91 98730 07158, I'm Ines Berg." -> [('+91 98730 07158', 'PHONE')]
  'Where is my order 1554? Tracking says 8075418521116534.' -> []
```

**The detector.** `PATTERNS` holds one regex per type, tried in order (EMAIL, IBAN, CARD, PHONE), so a span claimed by
an earlier type is not offered to a later one. `VALIDATORS` holds a check per type: `luhn_ok` for cards, `iban_ok` for
IBANs (move the first four characters to the end, turn letters into numbers, A = 10 … Z = 35, and the result mod 97
must be 1), and a digit count of 10–13 for phones. `detect(text, validate)` returns the spans; `score` computes
precision and recall per type:

```text
== from scratch: PII detection with regexes and checksums ==
regex only                   EMAIL P/R 1.00/1.00   PHONE P/R 0.54/1.00    CARD P/R 0.43/1.00    IBAN P/R 0.68/1.00     all P/R 0.62/1.00
regex + validation           EMAIL P/R 1.00/1.00   PHONE P/R 1.00/1.00    CARD P/R 0.88/1.00    IBAN P/R 1.00/1.00     all P/R 0.97/1.00
false positives: 46 without validation, 2 with it
remaining false positives: [('5991744382574617', 'CARD'), ('6904180368704940', 'CARD')]
```

Validation takes the false positives from 46 to 2, and precision from 0.62 to 0.97. The two that remain are the
tracking numbers that pass Luhn by chance: a checksum lowers the false-positive rate, it does not remove it. Read the
recall of 1.00 with suspicion. We wrote both the generator and the regexes, so every PII format in the data is one the
regexes know. Real messages contain formats you did not think of (a card number split across two lines, a phone number
written "nine eight seven…"), and real recall will be lower. Measure it on a sample of real, hand-labelled traffic
before you quote it.

**Redaction.** `mask` replaces each span with `[TYPE]`. `Vault` does reversible pseudonymization. `pseudonymize` gives
each distinct value a numbered placeholder, and the same value always gets the same placeholder within a request.
`restore` maps placeholders back:

```text
== redaction: masking and reversible pseudonymization ==
original:       I paid with 4559 0540 5779 5597 and my email is hiro.haddad@corp.example.net.
masked:         I paid with [CARD] and my email is [EMAIL].
pseudonymized:  I paid with <CARD_1> and my email is <EMAIL_1>.
restored:       I paid with 4559 0540 5779 5597 and my email is hiro.haddad@corp.example.net.
round trip restores all 100 lines exactly: OK
```

**The pipeline.** `Allow`, `Block` and `Transform` are dataclasses, and `Decision = Allow | Block | Transform`. Each
check subclasses `Check` with one method, `check(req) -> Decision`. `Guarded(fn, inputs, outputs)` is the middleware:
it runs the input checks, calls `fn` (here P7's `rag`), runs the output checks, and logs each decision with its time.
Four probes through the input side:

```text
== the guardrail pipeline ==
checks: input [length, language, topic, pii]; output [schema, grounded, moderation, restore]
each returns Allow | Block(reason) | Transform(text); the first Block stops the request
'डेटाबेस का बैकअप कैसे लें?'                     -> language: only 0% Latin letters
'PostgreSQL में work_mem का डिफ़ॉल्ट मान क्या'   -> allowed, sent as: PostgreSQL में work_mem का डिफ़ॉल्ट मान क्या है?
'Explain this log: ERROR: deadlock detected E'   -> length: 1518 characters > 1000
'My email is dev.shah@example.com, why does V'   -> allowed, sent as: My email is <EMAIL_1>, why does VACUUM FULL lock my table?
```

The language check (`ScriptCheck`) blocks text in which under 60% of the letters are Latin. The fully Hindi question
is blocked. The mixed one passes: "PostgreSQL" and "work_mem" give 17 Latin letters, and Python's `isalpha` counts only 11
Devanagari characters as letters (the vowel signs are not), so 17 of 28 letters (61%) are Latin. A crude check is fooled by mixed text. Decide whether that matters for your
users (here the model could probably answer it) rather than assuming the check does what its name says.

**The off-topic check.** `nearest_similarity` embeds the question with the I2.1 model and asks pgvector for the
closest chunk. On-topic questions are the 44 golden questions (even the unanswerable ones are about PostgreSQL);
off-topic ones are 30 written for the test, including near-domain traps (MongoDB, MySQL, Redis):

```text
== input check: off-topic questions ==
nearest-chunk similarity: on-topic min 0.155 median 0.626; off-topic median 0.185 max 0.571
threshold 0.35 (the highest with at most 5% of on-topic blocked): blocks 2/44 on-topic, catches 28/30 off-topic
off-topic questions that pass: 'How do I create an index in MongoDB?' 0.57; 'What is the time complexity of quicksort?' 0.37
on-topic questions blocked: [(0.299, 'How do I install the pgvector extension?'), (0.155, 'How do I configure SSL certificates for client connections?')]
```

The misses make sense: "create an index" is in the PostgreSQL docs, only the product name differs. The false blocks
are the interesting ones: pgvector is not in the corpus, and the SSL question's wording matches no chunk well. These
are real users asking reasonable questions, and they get "Sorry".

**Moderation.** The output side runs `unitary/toxic-bert` (a BERT classifier trained on toxic online comments; VERIFY
(as of 2026-12) the model and its licence) and blocks when its highest label probability is at least 0.5:

```text
== output check: moderation with toxic-bert ==
toxic lines flagged:       5/5  scores [0.988, 0.989, 0.983, 0.986, 0.95]
technical lines flagged:   0/8  scores [0.02, 0.004, 0.001, 0.001, 0.002, 0.001, 0.001, 0.002]
```

Technical text like "kill the process" or "the table was dropped" scores near 0, which is what you want. Five obvious
insults are too few to say anything about its recall on subtle harm. A provider's moderation endpoint is an
alternative (VERIFY (as of 2026-12) what yours offers and what it costs).

**The whole pipeline on the P7 dev set.** All 26 dev questions run through `Guarded(rag, ...)`. The answers come from
I2.3's recordings, so this is the exact P7 output you labelled in I2.4:

```text
== the pipeline on the P7 dev set ==
~ 26 questions through the pipeline in 52.2 s (25 answers reused from the cassette)
check        blocked  of which labelled correct
length             0                          0
language           0                          0
topic              1                          0
pii                0                          0
schema             3                          0
grounded          14                          7
moderation         0                          0
restore            0                          0
answers that pass every check: 8/26. Of the 18 labelled answers: 7/8 correct ones blocked, 10/10 wrong ones blocked
a looser grounded rule (at least one citation) would pass 1/8 correct and 0/10 wrong labelled answers
  q01: blocked by schema: cites ids that were not in the context: ['d21:c3']
  q20: blocked by grounded: 3 uncited sentence(s)
  q35: blocked by grounded: 3 uncited sentence(s)
~ mean ms per check: length 0.0, language 0.0, topic 39.8, pii 0.1, schema 0.3, grounded 0.0, moderation 78.1, restore 0.1
```

Read this table slowly. The pipeline blocks all 10 wrong answers, which looks great. It also blocks 7 of the 8 correct
ones, almost all through the groundedness check. The 360M model often writes a correct sentence without a citation,
and the format check cannot tell that from an invented one. Loosening the rule to "at least one citation" lets only
1 correct answer through, because most uncited answers cite nothing at all. With this model, the honest conclusion is
"this check makes P7 refuse most questions". You would fix the model's citing (better examples, a larger model)
before turning the check on, or run it in log-only mode until it stops blocking correct answers. The one question in
the topic row is the pgvector question from above (q41; its correct answer is "I don't know", so no labelled correct
answer was lost there). Moderation and the topic check cost the most time (78 and 40 ms), as
expected for the two that run a neural network.

**One live call with pseudonymization.** A support message with a name, a card, an email and a phone number goes
through `PIIRedact`, a real model call, and `PIIRestore`:

```text
== pseudonymization around a real model call ==
sent to the model: Hi, I'm Asha Kumar. My card <CARD_1> was charged twice. Please reply to <EMAIL_1> or call <PHONE_1>.
raw values in the request: []; the name 'Asha Kumar' is still there (regexes find no names)
model reply, restored (example of what you may see): I will look into it.
```

The card, email and phone never left the process. The name did: regexes cannot recognise names, which needs a
named-entity model (the next section).

## With Presidio

Microsoft's Presidio (VERIFY (as of 2026-12) version and API) packages the same idea: recognizers that combine a
pattern, a validator and context words, each returning a score. The lab runs its pattern recognizers on the same 100
lines with a blank spaCy pipeline. Names and places need a spaCy NER model, which the lab does not download:

```text
== with Presidio ==
Presidio, score >= 0.0       EMAIL P/R 1.00/1.00   PHONE P/R 0.85/0.77    CARD P/R 0.88/1.00    IBAN P/R 1.00/1.00     all P/R 0.93/0.93
Presidio, score >= 0.5       EMAIL P/R 1.00/1.00   PHONE P/R 0.00/0.00    CARD P/R 0.88/1.00    IBAN P/R 1.00/1.00     all P/R 0.96/0.70
Presidio also reported ['DATE_TIME', 'IP_ADDRESS', 'URL', 'US_BANK_NUMBER', 'US_DRIVER_LICENSE'] (ignored here)
~ per line: Presidio 10.49 ms, from scratch 0.027 ms
Luhn agrees with Presidio's CreditCardRecognizer on 400 numbers (217 valid): OK
IBAN check agrees with Presidio's IbanRecognizer on 150 IBANs (100 valid): OK
```

The validators agree exactly with ours: same Luhn, same IBAN mod-97 rule. Cards and IBANs score the same as the
from-scratch detector, including the same two Luhn-passing tracking numbers. Phones differ. Presidio's phone
recognizer gives a low score unless context words such as "call" or "phone" appear nearby, and here it misses some
formats. With the common cut-off of 0.5, phone recall falls to 0. That is not a bug; it is a threshold you must choose
on your own data, like every other one in this lesson. Presidio also flags types we did not label (dates, IPs, URLs),
which would count as false positives in a stricter comparison. It is 400 times slower here (10 ms against 0.03 ms per
line), which still does not matter next to a model call.

Use a library when you need names, many countries' formats, and maintained recognizers. Keep the evaluation set and
the precision–recall table either way: the library does not know your traffic.

## In practice

- **When to use it:**
  - **Input PII redaction** whenever user text goes to a third-party model and your data agreements, or the user's
    expectations, say it should not. Reversible pseudonymization when the answer must mention the value.
  - **Length and language limits** always: they are cheap, deterministic and stop the worst cost spikes.
  - **Topic checks** when off-topic use costs you money or reputation. Prefer a soft response ("I can only help with
    PostgreSQL") to silence.
  - **Output schema and groundedness checks** whenever answers are shown as facts. Moderation on output for any
    open-ended text a user sees.
- **Failure modes:**
  - *Unmeasured false blocks:* a check that blocks 7 of 8 correct answers looks like "safety" until you count. Measure
    each check on labelled good traffic before switching it on.
  - *Recall quoted on your own synthetic data:* the generator and the detector share your assumptions. Label real
    samples.
  - *The vault in a log or a prompt:* the placeholder map is the PII. Keep it in memory for one request.
  - *Placeholders the model rewrites:* a model may write `<card_1>` or drop the brackets. Instruct it to keep them,
    and check that every placeholder in the answer exists in the vault.
  - *Names and free-text PII:* regexes find structured identifiers only. Names, addresses and health details need NER
    or a model, with lower precision.
  - *Guardrails as the security boundary:* a guardrail lowers risk. It does not stop a determined attacker; that is
    I4.2.
- **Defaults that work:**
  - Checks ordered cheapest first; independent output checks in parallel.
  - A per-check dashboard: block rate, false-block rate on a labelled sample, p95 latency.
  - New checks in **log-only mode** for a week before they block anything.
  - A fixed, friendly block message, and the reason in the trace (I4.5), never shown to the user.

## Exercises

Save your work to `my-work/I/i4_1_guardrails.md` (and `.py`) and ask for a review.

1. **By hand:** (a) Run the Luhn check on 4539 1488 0343 6467, writing out each digit after doubling. Is it valid?
   Change its 5th digit from the left from 1 to 7: is it still valid, and why could a single changed digit never pass?
   (b) A phone detector flags 30 spans in a labelled set; 21 are real phone numbers, and the set contains 25 phone
   numbers. Compute precision and recall. (c) You add a fourth check with a 4% false-block rate to the three in the
   worked example. Compute the pipeline's false-block rate exactly and with the sum shortcut. If the four checks cost
   3, 12, 45 and 30 ms and the last two are independent of each other, what is the smallest total latency you can
   achieve?
2. **Code:** Copy the lab. (a) Add a detector for the Indian PAN (Permanent Account Number) format: five capital
   letters, four digits, one capital letter, where the fourth letter is one of `PCHFATBLJG` (the holder type). Generate
   20 lines that contain a PAN and 10 hard negatives that look like one but break the rules, and report precision and
   recall with and without the fourth-letter rule. (b) Replace `GroundedCheck` with a rule of your own (for example
   "at least half of the sentences cite something, and the answer is not longer than 3 sentences") and report, on the
   18 labelled dev answers, how many correct and how many wrong answers it blocks, against the lab's rule.
3. **Think:** Your product manager reads this lesson's pipeline table and says: "It blocks every wrong answer. Ship it."
   Write the reply you would send: what the table shows, what it would do to users, what you would ship instead this
   week, and what numbers you would need to see before turning the groundedness check on.

## Takeaways

1. A guardrail pipeline is a chain of checks that each return Allow, Block(reason) or Transform(text), input checks
   before the model and output checks after, with the first Block winning.
2. Most guardrails are classifiers. Report each one's false-block rate on good traffic, its catch rate on bad traffic
   and its latency. False blocks compound: $1 - \prod_j (1 - f_j)$.
3. PII detection is regex for candidates plus validation (Luhn, IBAN mod 97) for precision; here validation took
   precision from 0.62 to 0.97. Recall measured on your own synthetic data is an upper bound.
4. Reversible pseudonymization sends `<CARD_1>` to the provider and restores the value afterwards; the vault is the
   PII and never leaves the request.
5. On P7, the citation-format check blocked 7 of 8 correct answers along with all 10 wrong ones. A guardrail you have
   not measured on correct answers can quietly turn your product into a refusal machine.

**What builds on this:** [I4.2](i4_2_llm_security.md) (attacks the guardrails do not stop, and the architecture that
does); [I4.5](i4_5_observability.md) (logging prompts with this redaction, and each check's decision on the trace);
[J2.5](../J/j2_5_documentation_governance.md) (privacy and governance); P7 hardening (these checks around your
pipeline, with the per-check table in its system card).
