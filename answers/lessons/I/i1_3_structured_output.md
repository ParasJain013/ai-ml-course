# Answer key: I1.3 Structured output: JSON schemas, Pydantic validation, repair and retry

Lesson: [`lessons/I/i1_3_structured_output.md`](../../../lessons/I/i1_3_structured_output.md)

## Exercise 1 (by hand)

**Solution.**

(a) Step 1, nothing emitted yet. A token is allowed if it is the start of one of `yes`, `no`, `unsure`: `y`, `no`,
`un`. (`es` and `sure` only continue a word; `maybe` matches nothing.) Their logits are 0.5, 1.2, 0.3;
$e^{0.5} = 1.649$, $e^{1.2} = 3.320$, $e^{0.3} = 1.350$, sum $6.319$. Masked probabilities: `y` 0.261, `no` 0.525,
`un` 0.214, all others 0. Greedy picks `no`, which completes an option, so decoding stops: output `"no"`.
Unconstrained greedy would pick `maybe` (logit 3.0), which is not an allowed answer. Had step 1 picked `un`, step 2
would allow only `sure` (probability 1).

(b) With $q = 0.7$ and independent attempts:

| repairs $R$ | valid rate $1 - 0.3^{1+R}$ | expected calls $\sum_{k=0}^{R} 0.3^k$ |
|---|---|---|
| 0 | 0.700 | 1.00 |
| 1 | 0.910 | 1.30 |
| 2 | 0.973 | 1.39 |

(c) Reasons the attempts are not independent: (1) the repair sees the same document and the same model, at
temperature 0, so a failure caused by what the model does not understand (which key is wanted, how to read "eighteen
euros") repeats; failures are systematic, not random. (2) The repair prompt is longer (the bad output and the error
are added), and a small model follows long prompts worse, so its success rate on a repair is lower than $q$, not
equal to it. (3) The error text ("(object): Value error, ...") may not be something the model can act on. The number
to use instead is the measured **conditional fix rate**, $P(\text{valid after repair} \mid \text{first attempt
invalid})$: 0 of 6 in the lab.

(d) Line items: $3 \times 19.99 + 2 \times 5.25 = 59.97 + 10.50 = 70.47$. Stated total 70.50; the difference 0.03 is
above the 0.01 tolerance, so validation fails. The validator says the object is inconsistent, not which field is
wrong. Here a unit price of 20.00 instead of 19.99 gives exactly $60.00 + 10.50 = 70.50$, so a misread price is likely;
but the invoice itself could also be wrong (rounding, an unlisted fee or tax). Do not "fix" the total automatically;
send it to repair once, then to review.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Allowed set at each step, masked probabilities that sum to 1, the pick, and the unconstrained `maybe` | 4 |
| (b) Three valid rates and three expected call counts | 3 |
| (c) Two valid reasons and the conditional fix rate as the replacement | 4 |
| (d) 70.47 computed, fails the 0.01 tolerance, ambiguity about which field is wrong | 3 |

**Likely mistakes:**

- (a) Allowing `es` or `sure` at step 1 (they only continue a prefix), or renormalizing over all six tokens.
- (b) Adding the call counts instead of weighting by the probability of needing the repair (1 + 1 + 1 = 3 calls).
- (c) "The model is random" as the reason; at temperature 0 it is the opposite.
- (d) Concluding "the total is wrong" without considering the line items.

## Exercise 2 (code)

**Solution:** [`i1_3_structured_output_ex2.py`](i1_3_structured_output_ex2.py). Real output:

```text
tokens that can close a string: 161, of which end with the quote: 36; e.g. ['",', '":', '.",', ' ",']

== (b) the lab's decoder against the fixed one, same 8 documents ==
lab decoder (quote must end the token)   schema-valid 0.62  vendor 0.50  invoice_date 0.88  currency 1.00  total 1.00  line_items 0.62
~   50 s
fixed decoder (closers like '",')        schema-valid 0.62  vendor 1.00  invoice_date 0.88  currency 1.00  total 0.88  line_items 0.62
~   38 s
document 0, lab:   {"vendor": "Granite Cloud Hosting", "invoice_date": "2026-06-07", "currency": "GBP", "line_items": [{"description": "desk chair (1 x) at \u00a3122.31 each", "quantity": 1, "unit_price": 122.31}], "total": 122.31}
document 0, fixed: {"vendor": "Granite Cloud Hosting", "invoice_date": "2026-06-07", "currency": "GBP", "line_items": [{"description": "desk chair", "quantity": 1, "unit_price": 122.31}], "total": 122.31}
doc 1 vendor: lab 'Acme Paper Co., Ltd. (India) Limited (India) Limited (India) Limited (India) Limited (' -> fixed 'Acme Paper Co.' (right: 'Acme Paper Co.')
doc 3 vendor: lab 'Orchid Print Studio, Ltd. (India) Limited (OPSL), Pune, India (India) (' -> fixed 'Orchid Print Studio' (right: 'Orchid Print Studio')
doc 5 vendor: lab 'Northwind Supplies Ltd. (Northwind), UK; 2026-06-11; ' -> fixed 'Northwind Supplies' (right: 'Northwind Supplies')
doc 6 vendor: lab 'Orchid Print Studio, Inc. (India) Limited (OPSIL) Limited (OPSIL) Limited' -> fixed 'Orchid Print Studio' (right: 'Orchid Print Studio')

== (c) the model's total against the total computed from its line items (fixed decoder) ==
doc 0 (clean          ) model total    122.31  computed    122.31  right    122.31  agree
doc 1 (clean          ) model total    818.66  computed    530.34  right    818.66  DISAGREE
doc 2 (date_in_words  ) model total      25.2  computed      25.2  right      25.2  agree
doc 3 (two_dates      ) model total     10.87  computed     10.87  right     10.87  agree
doc 4 (total_in_words ) model total        18  computed      18.0  right      18.0  agree
doc 5 (code_not_symbol) model total     476.3  computed    179.74  right     476.3  DISAGREE
doc 6 (clean          ) model total    231.21  computed      23.1  right    344.94  DISAGREE
doc 7 (clean          ) model total     94.72  computed     94.72  right     94.72  agree
3 of 8 documents disagree
```

The key ideas:

- **(a) The fix.** Precompute every token that contains a quote with clean text before it (161 tokens). When a string
  is followed by the structure `after` (for the vendor, `, "invoice_date": "`), allow a closing token if the text after
  its quote is a prefix of `after` (`",` qualifies, `":` does not), and make the next `force()` skip the characters
  the token already wrote. The model can now close a string the way its tokenizer naturally does.
- **(b) The effect.** Vendor accuracy went from 0.50 to 1.00, and document 0's description stopped absorbing the rest
  of the line. The four broken vendors show what the lab's decoder did: with `",` forbidden, the model kept the string
  open and invented company suffixes until the 24-token limit. Schema-valid stayed 0.62 (the line-item failures are a
  different problem) and one total got worse (document 6), which is a reminder that every change to the decoding
  changes the model's later choices. It is also faster (38 s against 50 s): strings end sooner.
- **(c) The honest total.** In two of the three disagreements (docs 1 and 5) the model's total is the document's stated
  total and the computed total is wrong, because a line item is missing. So the system should **store the
  total stated in the document** (it is what the supplier asks to be paid) and use the computed total only as a
  **check**: when they disagree, the extraction or the invoice is wrong, so the document goes to repair once and then
  to a human queue. Overwriting the total with the computed sum would have silently replaced two right values with
  wrong ones. Document 6 shows the third case, both wrong (231.21 and 23.10 against 344.94): the check still catches
  it.

**Rubric (16 pts):**

| Criterion | Points |
|---|---|
| (a) Closing tokens with a tail allowed when the tail is a prefix of the following structure; the structure not written twice; output always parses | 6 |
| (b) Same 8 documents, schema-valid and five field accuracies compared with the lab's, with the vendor change explained | 4 |
| (c) Computed against stated totals reported per document, with the decision: store the stated total, use the sum as a check, route disagreements to review | 4 |
| Code reuses the lab's prompt and documents unchanged so the comparison is fair | 2 |

**Likely mistakes:**

- Allowing any token that contains a quote, so `":` or `"}` ends a vendor string and the JSON breaks.
- Forgetting to skip the already-written comma, producing `"Acme",, "invoice_date"` (invalid JSON).
- Changing the prompt or the documents at the same time as the decoder, so the comparison measures two changes.
- In (c), overwriting the model's total with the computed sum because "arithmetic is always right": the arithmetic
  is right, its inputs (the extracted line items) are not.

## Exercise 3 (think)

**Strong answer:**

- *Schema:* one Pydantic model for the 40 fields with types (dates, decimals with currency, enums for payment terms),
  optional fields marked as optional with an explicit "not found" value instead of a guess, and validators for the
  cross-field rules (end date after start date, payment schedule sums to the contract value, currency consistent
  across amounts). Each field also returns the quoted source text or page, so a reviewer can check it in seconds.
- *Getting structured output:* the provider's schema mode, or a constrained local runtime if contracts may not leave
  the network; long contracts split by section with field groups extracted from the relevant sections (retrieval over
  the document, I2), and `max_tokens` sized for the full object, with truncation treated as an error.
- *Retries and fallback:* Pydantic validation after every call; at most one or two repairs with the field-path errors;
  then a stronger model for the failures; then a human queue. Never invent a value to pass validation.
- *Measuring before launch:* a labelled set of 100+ contracts across suppliers and templates, double-labelled for the
  payment-critical fields; per-field accuracy with intervals (a field that is wrong 3% of the time on 3,000 contracts
  is 90 wrong rows a month), the "not found" precision (does the model say not found when the field is absent), and
  the valid rate and repairs per document.
- *After launch:* a weekly sample re-checked by finance; field-level error rates tracked per supplier and template;
  alerts when validation failures or repairs rise; the prompt and model version on every row.
- *Human checks:* every field that moves money (amounts, currency, payment dates, bank details) is confirmed by a
  person before payments are scheduled, at least until the measured error rate is near zero for months; bank details
  always, because a wrong account is an irreversible loss and a fraud vector.
- *Per-document log:* document id and hash, prompt and model version, schema version, tokens and cost, latency,
  validation stage, repairs used, which fields failed, the reviewer's corrections.

**Weak answer:** "Use JSON mode so the output is always valid, and retry until it parses." Valid output is treated as
correct, retries are unbounded, there is no labelled evaluation, and money-moving fields go to finance unchecked.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Schema with types, optional fields, cross-field validators and source quotes | 2 |
| Structured-output method suited to long documents and data constraints; truncation handled | 2 |
| Bounded repair, fallback, and a human queue; no invented values | 2 |
| Labelled per-field evaluation before launch and sampling after | 2 |
| Human confirmation for money-moving fields, and a per-document log | 2 |

## Scoring

Total 40 pts. Pass ≥ 70% (28). Topic ids to revisit for each lost criterion: exercise 1 (a) → I1.3 worked example and
F2.4; (b)–(c) → I1.3 math section ("repair, if attempts were independent"); (d) → I1.3 "From scratch" (the
validator); exercise 2 → the I1.3 lab cell "approach 3" and F1.3 (tokenization); exercise 3 → I1.3 "In practice",
then I2.3 and I4.1 when you reach them.
