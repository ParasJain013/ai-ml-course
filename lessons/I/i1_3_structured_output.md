# I1.3 Structured output: JSON schemas, Pydantic validation, repair and retry

**Core** · Part I, week I1 (course week 24) · ~2 h · Lab:
[`labs/I/i1_3_structured_output.py`](../../labs/I/i1_3_structured_output.py)

## Why it matters

Most LLM calls in a real system are not chat: they feed code. An extraction step fills a database row, a router
returns a queue name, a judge returns a score, an agent returns a tool call. Code needs a fixed shape, and a model
returns text. The gap between the two causes a whole class of production incidents: a parser that crashes on a code
fence, a date written as "March 3", a missing field, a total that does not add up, all at a rate of a few percent,
which at a million calls a day is tens of thousands of bad rows. This lesson defines the target shape once, as a
Pydantic model, and compares three ways to make the model's output fit it: parse and hope, repair and retry, and
constrain the decoding so that invalid output cannot be produced. Then it measures what none of them fixes: output
that is valid and wrong.

## Prerequisite check

- Can you describe the decoding loop: logits, softmax, pick a token, append, repeat? If not, revisit
  [F2.4](../F/f2_4_decoding.md).
- Do you know that a model's vocabulary is subword tokens, so one word or one piece of JSON can be several tokens? If
  not, revisit [F1.3](../F/f1_3_bpe_tokenization.md).
- Can you write a prompt with a system message and an example as earlier turns, and evaluate it on a labelled set? If
  not, revisit [I1.2](i1_2_prompting.md).
- Do you know the client from [I1.1](i1_1_llm_apis.md) (`llm()`, `stop_reason`, usage, the cassette)?

## Intuition

**Define the shape once, in code.** A **JSON schema** is a JSON document that describes another JSON document: which
keys it must have, the type of each value, which strings are allowed (an `enum`), a date format. A **Pydantic** model
is a Python class that generates that schema and also validates data against it, with errors that name the field.
Pydantic can also check what a JSON schema cannot express, such as "the total equals the sum of the line items",
with a validator function. That one class is the contract for the prompt, the parser, the provider's schema mode,
and the database row.

**Three ways to get output that fits:**

1. **Instructions plus parsing.** Describe the shape in the prompt, then strip code fences, `json.loads` the text, and
   validate. Cheap and works with any model; fails at whatever rate the model fails.
2. **Repair and retry.** When validation fails, send the model its own output and the validation error ("currency:
   Field required") and ask for a corrected version, at most once or twice. Each repair is another paid call, and a
   model that misunderstood the task often repeats the mistake.
3. **Constrained decoding.** At each step of generation, set the logit of every token that would make the output
   invalid to $-\infty$, so its probability is 0, and choose among the rest. The output then follows the grammar by
   construction. Providers offer this as a JSON-schema or structured-output mode; with a local model you can write it
   yourself, which this lesson does.

**Valid is not correct.** A schema can force `"currency"` to be one of four codes; it cannot make the model choose
the right one. Constrained decoding removes format errors and moves the remaining errors into the values, where only
a field-level evaluation against known answers can see them. So the lab measures two things for every approach: the
**valid-output rate** and the **field accuracy**.

> **Bridge:** this is request validation with a DTO and `class-validator` in NestJS: one class describes the shape,
> invalid input gets a 400 with the field path, and nothing malformed reaches the service. **Where it breaks:** the
> "client" sending you bad input is your own dependency, it is paid per attempt, you can ask it to try again (which a
> 400 never does), and you can even reach inside it and forbid the bad bytes before they are written. And a DTO that
> passes validation is usually what the client meant; an extraction that passes validation may still have the wrong
> date.

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $V$ | vocabulary size of the model | integer (49,152 for SmolLM2) |
| $\mathbf{z}_t$ | logits for the next token at step $t$ | $(V,)$ |
| $y_{<t}$ | the tokens generated before step $t$ | sequence |
| $A_t$ | the set of token ids allowed at step $t$ by the grammar | subset of $\{1, \dots, V\}$ |
| $\tilde{\mathbf{z}}_t$ | masked logits | $(V,)$ |
| $q$ | probability that one attempt produces valid output | in $[0, 1]$ |
| $R$ | maximum number of repair attempts | integer |

**Masking.** The allowed set $A_t$ depends on what has been written so far: after `{"currency": "` only tokens that
continue one of `USD`, `EUR`, `GBP`, `INR` are allowed. The masked logits are

$$\tilde{z}_{t,v} = \begin{cases} z_{t,v} & v \in A_t \\ -\infty & v \notin A_t \end{cases}
\qquad\Longrightarrow\qquad
p(v \mid y_{<t}) = \frac{e^{\tilde{z}_{t,v}}}{\sum_{u \in A_t} e^{z_{t,u}}}\ \text{ for } v \in A_t,\ 0 \text{ otherwise}.$$

Since $e^{-\infty} = 0$, masked tokens get probability exactly 0, and the allowed tokens share all the probability in
the same proportions as before. Greedy decoding picks the largest allowed logit. As long as every grammar state has at
least one allowed token and the grammar can always be completed, every output is valid.

**Repair, if attempts were independent.** If each attempt is valid with probability $q$, the chance that at least one
of $1 + R$ attempts is valid is $1 - (1 - q)^{1 + R}$, and the expected number of calls is
$\sum_{k=0}^{R} (1 - q)^k$. With $q = 0.8$ and $R = 2$: $1 - 0.2^3 = 0.992$, at $1 + 0.2 + 0.04 = 1.24$ calls on
average. The catch is the word *independent*. A repair sees the same document with the same model at temperature 0; if
the model failed because it did not understand the field, the repair fails the same way, and $q$ for the repair is far
below $q$ for the first attempt. The lab measures it.

## Worked example by hand

**Masking.** A toy model has six tokens and must produce `{"label": "<one of exchange_rate, top_up_failed>"}`. The
decoder writes `{"label": "` itself; the model chooses the value. The logits for the first value token are:

| token | `ex` | `top` | `Sure` | `change_rate` | `_up_failed` | `"` |
|---|---|---|---|---|---|---|
| $z$ | 1.0 | 0.5 | 2.0 | 0.2 | −0.3 | 0.1 |

Unconstrained, softmax gives `Sure` the highest probability: $e^{2.0} / \sum_v e^{z_v} = 7.389 / 14.82 = 0.498$, and
the output would start "Sure, here is...". Constrained, step 1: the empty prefix plus a token must start one of the two
labels, so only `ex` and `top` are allowed. Their probabilities become
$e^{1.0}/(e^{1.0} + e^{0.5}) = 2.718/4.367 = 0.622$ and $0.378$; greedy picks `ex`. Step 2: after `ex`, only
`change_rate` continues a label, so it gets probability 1. The result `{"label": "exchange_rate"}` is valid by
construction. Whether `exchange_rate` is the right label is still decided by the model's logits.

**Repair arithmetic.** With $q = 0.25$ for every attempt and $R = 1$: the valid rate would be $1 - 0.75^2 = 0.4375$,
at $1 + 0.75 = 1.75$ calls per document. Keep these numbers for the lab's result.

```text
== worked example by hand: masking logits ==
unconstrained: p = [0.183, 0.111, 0.498, 0.082, 0.05, 0.075] -> greedy picks 'Sure'
step 1: emitted so far ''; allowed ['ex', 'top']; masked p = [0.622, 0.378, 0.0, 0.0, 0.0, 0.0] -> 'ex'
step 2: emitted so far 'ex'; allowed ['change_rate']; masked p = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0] -> 'change_rate'
result {"label": "exchange_rate"} is valid by construction; whether it is RIGHT is still the model's job
```

## Key plot

![Bar chart for three approaches over 8 documents: schema-valid output 0.25, 0.25 and 0.62; field accuracy 0.60, 0.62 and 0.80](img/i1_3_valid_vs_correct.png)

For the two parsing approaches only a quarter of the outputs passed the Invoice model, yet field accuracy was about
0.6, because many invalid outputs had most fields right. Constrained decoding raised both, and still left a third of
the documents invalid (a cross-field rule the decoder does not know) and a fifth of the fields wrong.

## From scratch in Python

**The target.** One Pydantic model with types, constraints, `extra="forbid"` (unknown keys are errors), and a
cross-field validator:

```python
class Invoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vendor: str = Field(min_length=1)
    invoice_date: date
    currency: Literal["USD", "EUR", "GBP", "INR"]
    line_items: list[LineItem] = Field(min_length=1)   # LineItem: description, quantity int >= 1, unit_price >= 0
    total: float = Field(ge=0)

    @model_validator(mode="after")
    def total_matches_items(self) -> Invoice:
        items = sum(li.quantity * li.unit_price for li in self.line_items)
        if abs(items - self.total) > 0.01:
            raise ValueError(f"total {self.total} does not equal the sum of the line items {items:.2f}")
        return self
```

`Invoice.model_json_schema()` turns it into a JSON schema, the form providers accept:

```text
== the target schema ==
JSON schema: 946 characters; top-level required ['vendor', 'invoice_date', 'currency', 'line_items', 'total']
currency enum ['USD', 'EUR', 'GBP', 'INR']; invoice_date format date; line item fields ['description', 'quantity', 'unit_price']
not in the JSON schema: the rule 'total == sum of quantity x unit_price' (only the Python validator knows it)
```

**The data.** A generator writes 50 documents with a known right answer: formal invoices and chatty emails, from 8
vendors in 4 currencies, with one or two line items. Every third document has a deliberate mess: the date in words,
two dates (invoice and due), the total in words, or a currency code instead of a symbol. Because the generator knows
the answer, every field can be scored exactly. On the CPU the lab uses the first 8 documents (all 50 with
`GPU_SCALE` or the API).

```text
== data: synthetic invoices and emails ==
generated 50 documents, this run uses 8; kinds: {np.str_('clean'): np.int64(4), np.str_('code_not_symbol'): np.int64(1), np.str_('date_in_words'): np.int64(1), np.str_('total_in_words'): np.int64(1), np.str_('two_dates'): np.int64(1)}
--- clean ---
INVOICE
From: Granite Cloud Hosting
Invoice date: 2026-06-07
1 x desk chair at £122.31 each
Total due: £122.31
-> {"vendor": "Granite Cloud Hosting", "invoice_date": "2026-06-07", "currency": "GBP", "line_items": [{"description": "desk chair", "quantity": 1, "unit_price": 122.31}], "total": 122.31}
--- clean ---
Hi there, this is Acme Paper Co.. On 2026-07-18 we delivered 3 x cloud hosting (month) at ₹176.78 each; 2 x support hours at ₹144.16 each. That makes ₹818.66 in total. Thanks!
-> {"vendor": "Acme Paper Co.", "invoice_date": "2026-07-18", "currency": "INR", "line_items": [{"description": "cloud hosting (month)", "quantity": 3, "unit_price": 176.78}, {"description": "support hours", "quantity": 2, "unit_price": 144.16}], "total": 818.66}
--- total_in_words ---
INVOICE
From: Blue Harbor Logistics
Invoice date: 2026-05-11
1 x printer paper (box) at €18.00 each
Total due: eighteen euros
-> {"vendor": "Blue Harbor Logistics", "invoice_date": "2026-05-11", "currency": "EUR", "line_items": [{"description": "printer paper (box)", "quantity": 1, "unit_price": 18.0}], "total": 18.0}
all 50 right answers pass the Invoice model: OK
```

(The `np.str_(...)` wrappers are NumPy 2's way of printing its own string and integer types; read them as plain
`'clean': 4`. The doubled full stop in "Acme Paper Co.." is the generator's, kept so the vendor name is exact.)

**The prompt** is the I1.2 recipe: a system prompt that lists the keys, the types and the formats ("YYYY-MM-DD; the
date of the invoice, not a due date"; "numbers without currency symbols"), and one example document with its JSON as
an earlier user and assistant turn.

**Parsing and validating by hand.** `parse_json` strips code fences with a regex, cuts the text to the outermost
braces (models like to add "Here is the JSON:"), and calls `json.loads`. `check_by_hand` checks the keys, the types,
the date format, the enum, and the total, the way a hand-written validator would. On six test objects it must agree
with Pydantic about valid versus invalid:

```text
== from scratch: parsing and a hand-written validator ==
by hand: valid                                                   | pydantic: valid
by hand: total: does not equal the sum of the line items         | pydantic: (object): Value error, total 228.54 does not equal the sum of the line items 227.54
by hand: currency: must be USD, EUR, GBP or INR                  | pydantic: currency: Input should be 'USD', 'EUR', 'GBP' or 'INR'
by hand: invoice_date: YYYY-MM-DD is required                    | pydantic: invoice_date: Input should be a valid date or datetime, invalid character in year
by hand: keys ['vendor'] missing or unexpected                   | pydantic: vendor: Field required
by hand: keys ['notes'] missing or unexpected                    | pydantic: notes: Extra inputs are not permitted
our validator and Pydantic agree on valid / invalid: OK
note: pydantic in its default "lax" mode accepts quantity "2" (a string) and coerces it to 2: 4
```

Forty lines of hand-written checks and still less precise messages than Pydantic's: that is the argument for the
library. Note the last line. By default Pydantic **coerces** compatible values (the string `"4"` becomes the integer
4), which is usually what you want for model output; `strict=True` turns it off. The error text with the field path
("currency: Field required") is what the repair loop sends back to the model.

**Scoring.** Every output gets a stage (`json` if it did not parse, `schema` if Pydantic rejected it, `ok` if it
passed) and five 0/1 field scores against the right answer: vendor, date, currency, total, and line items (all
quantities and prices right). A field is scored even when the whole object is invalid, so "almost right" is visible.

**Approaches 1 and 2.** Approach 1 is one call and `try_validate`. Approach 2 continues from the same first attempt:
while the stage is not `ok` and fewer than `MAX_REPAIRS` repairs were made, append the model's output as an
assistant turn and a user turn with the error, and call again:

```python
msgs = msgs + [{"role": "assistant", "content": first.text},
               {"role": "user", "content": f"That JSON is not valid:\n{error}\nReply with the corrected JSON only."}]
```

```text
== approaches 1 and 2: parse, then repair and retry ==
1 instructions + parse     valid JSON 0.88  schema-valid 0.25  vendor 0.88  invoice_date 0.75  currency 0.75  total 0.38  line_items 0.25
2 + repair (max 1 retry)   valid JSON 0.88  schema-valid 0.25  vendor 0.88  invoice_date 0.88  currency 0.75  total 0.38  line_items 0.25
repairs used: 6 calls for 6 invalid first attempts; fixed 0
example failure (clean, schema): currency: Field required
    model output: '{"vendor": "Granite Cloud Hosting", "invoice_date": "2026-06-07", "total_amount": "122.31"}'
~ approaches 1 and 2 took 97 s
```

- **Valid JSON is easy, schema-valid is not.** 7 of 8 outputs parsed as JSON, but only 2 of 8 passed the model. The
  example failure is typical: right vendor, right date, then an invented key `total_amount`, no currency and no line
  items.
- **Repair fixed nothing** with this 360M model: 6 extra calls (3,026 more input tokens, nearly doubling the bill) and
  0 documents fixed; one date improved as a side effect. Compare the independence arithmetic: at $q = 0.25$ one repair
  "should" have lifted validity to 0.44. Repairs are not independent attempts. With a strong model repair usually
  does fix a large share of failures (VERIFY on your own run with `LLM_BACKEND=api`); the lesson is to measure the
  fix rate, not to assume it.
- With MAX_REPAIRS = 1 on the CPU (the syllabus allows 2; the API and `GPU_SCALE` runs use 2).

**Approach 3: constrained decoding from scratch.** The decoder writes the JSON's structure itself (braces, keys,
quotes, commas) and lets the model choose only the values, each with its own mask over the vocabulary:

| Value | Allowed tokens |
|---|---|
| a string (vendor, description) | tokens with no quote, backslash or control character, or a token that ends with a quote (which closes the string) |
| the date | a fixed pattern `dddd-dd-dd`: at each position, tokens of digits, or the `-`, that fit the remaining pattern |
| the currency | tokens that extend the text so far towards one of `USD`, `EUR`, `GBP`, `INR` |
| a number | digit tokens (plus one decimal point for prices); after the first digit, also a token that would end the number, which stops it without being emitted |
| another line item? | compare the model's logits for `,` and `]` without emitting either |

The masks are boolean arrays over the whole vocabulary, computed once from the text of every token:

```python
TOKSTR = [TOK.decode([i]) for i in range(len(TOK))]                         # the text of every token id
CLEAN = np.array([bool(s) and not BAD.search(s) for s in TOKSTR])           # may appear inside a JSON string
CLOSE = np.array([s.endswith('"') and not BAD.search(s[:-1]) for s in TOKSTR])  # ends a string
def pick(self, allowed):                                                    # greedy among allowed ids
    z = self.logits(); z[torch.from_numpy(~allowed)] = -torch.inf; return int(z.argmax())
```

```text
== approach 3: constrained decoding from scratch ==
vocabulary 49,152: 48,477 tokens can appear inside a string, 36 can end one, 10 are all digits
document 0, constrained: {"vendor": "Granite Cloud Hosting", "invoice_date": "2026-06-07", "currency": "GBP", "line_items": [{"description": "desk chair (1 x) at £122.31 each", "quantity": 1, "unit_price": 122.31}], "total": 122.31}
model-chosen tokens 49; the rest of the text was forced by the decoder
3 constrained / schema mode valid JSON 1.00  schema-valid 0.62  vendor 0.50  invoice_date 0.88  currency 1.00  total 1.00  line_items 0.62
still invalid (clean): (object): Value error, total 818.66 does not equal the sum of the line items 530.34
still invalid (code_not_symbol): (object): Value error, total 476.3 does not equal the sum of the line items 179.74
still invalid (clean): (object): Value error, total 344.94 does not equal the sum of the line items 23.10
~ approach 3 took 48 s
```

- **Valid JSON 1.00, by construction.** Currency is right on every document (the enum forbids "£"), the date always
  has the right shape, and every number is a number.
- **Schema-valid only 0.62.** All three failures are the cross-field rule, which is in the Python validator and not in
  the grammar. The model got every total right and the line items wrong: in the first case 530.34 is exactly $3 \times 176.78$, the first of the two items, so it stopped after one. A
  grammar could not have caught it; only the validator could.
- **Vendor fell from 0.88 to 0.50, and document 0's description absorbed the rest of the line.** This is a classic
  constrained-decoding pitfall, the **token-boundary problem**. SmolLM2's tokenizer writes the end of a string and the
  following comma as one token, `",`. Our string mask allows only tokens that *end* with a quote, so `",` is
  forbidden, the model's preferred way to close the string is gone, and its next choice continues the string instead
  (`" (1 x) at £122.31 each"`). The mask was correct about validity and still changed the model's behaviour. Real
  constrained-decoding libraries handle this by matching the grammar character by character across token boundaries
  rather than token by token. Exercise 2 asks you to fix it here.
- **It is also faster and cheaper here:** 478 model-chosen output tokens for 8 documents against 629 for approach 1,
  because the decoder writes the keys and punctuation itself and the model never writes extra text.

**Where the errors are.** Field accuracy for approach 2 by the kind of mess, and the token bill per approach:

```text
== errors by kind of document ==
clean            n=4  vendor 0.75  invoice_date 0.75  currency 0.50  total 0.50  line_items 0.25
code_not_symbol  n=1  vendor 1.00  invoice_date 1.00  currency 1.00  total 1.00  line_items 1.00
date_in_words    n=1  vendor 1.00  invoice_date 1.00  currency 1.00  total 0.00  line_items 0.00
total_in_words   n=1  vendor 1.00  invoice_date 1.00  currency 1.00  total 0.00  line_items 0.00
two_dates        n=1  vendor 1.00  invoice_date 1.00  currency 1.00  total 0.00  line_items 0.00
approach 1         calls   8  input tokens  3,139  output tokens   629
approach 2 repairs calls   6  input tokens  3,026  output tokens   424
approach 3         calls   8  input tokens  3,139  output tokens   478
```

With one document per messy kind, these rows are anecdotes, not rates (n = 1). They show where to look, not how
often things go wrong; the 50-document run on the API or `GPU_SCALE` gives real rates per kind.

## With the provider's structured-output mode

With `LLM_BACKEND=api`, approach 3 sends the same schema to the provider instead of decoding locally. The lab adds
`additionalProperties: false` to every object (strict schema modes generally require it) and sends:

```json
{"model": "...", "max_tokens": 200, "system": "...", "messages": [...],
 "output_config": {"format": {"type": "json_schema", "schema": { "...the Invoice schema..." }}}}
```

What such a mode guarantees differs by provider and changes over time, so read the current documentation before
relying on it (VERIFY (as of 2026-12)): whether output is guaranteed to parse, guaranteed to match the schema, or
only encouraged to; which schema features are supported (string formats, `minLength`, numeric bounds, recursive
schemas); what happens when generation stops at `max_tokens` in the middle of an object (then the JSON is incomplete
whatever the mode); and whether a refusal can replace the JSON. In every case, the cross-field rule and the
correctness of every value are still yours to check. Keep validating with Pydantic after a schema mode, and count
failures.

Libraries do the same for local models with full JSON schemas or general grammars, compiling the schema into a
state machine over tokens and handling token boundaries: for example Outlines, llama.cpp's GBNF grammars and
`json_schema` option, and the structured-output support in vLLM (VERIFY (as of 2026-12) names and APIs). Instructor-style
libraries wrap the repair loop around Pydantic models for API calls. Use them in production; the from-scratch decoder
is here so you know what they do and where they can go wrong.

## In practice

- **When to use it:**
  - **Schema mode or constrained decoding** whenever code consumes the output and the provider or runtime supports
    it: it removes format failures at little or no extra cost.
  - **A repair loop** as the safety net behind it (for the cross-field rules and for providers without schema mode),
    capped at one or two retries, with the fix rate measured.
  - **Plain parsing** only for prototypes, or when the output is a single word you can match against a list (I1.2).
- **Failure modes:**
  - *Treating valid as correct:* a 100% valid rate with 60% field accuracy. Always score fields against labelled
    answers.
  - *A schema that is looser than the database:* the schema allows any string for a date, the column does not. Generate
    the schema from the same Pydantic model the code uses.
  - *Cross-field rules only in a comment:* totals that do not add up, end dates before start dates. Put them in a
    validator, so they fail loudly and can drive a repair.
  - *Unbounded repair loops:* a model that cannot fix it will not fix it on attempt five, and you pay for every
    attempt. Cap at 1–2 and route the rest to a fallback (a stronger model, a human queue, or "could not extract").
  - *Truncation:* `stop_reason == "max_tokens"` in the middle of an object. Size `max_tokens` for the largest
    plausible object (many line items) and treat truncation as a separate error.
  - *Coercion surprises:* lax parsing turns `"1,200"` into an error but `"12"` into 12. Decide strict or lax per field.
  - *Hand-rolled constrained decoding:* the token-boundary problem above, or an allowed set that becomes empty and
    deadlocks. Use a maintained library.
- **Defaults that work:**
  - One Pydantic model per output; `extra="forbid"`; enums as `Literal`; dates as `date`; validators for cross-field
    rules; the JSON schema generated from it.
  - Provider schema mode or a grammar-constrained local runtime, plus Pydantic validation after it.
  - At most 2 repairs, sending back Pydantic's field-path errors; log the stage, the repairs used and the final
    outcome of every call.
  - Report valid rate, field accuracy per field, repairs per document and tokens per document, on a labelled set.

## Exercises

Save your work to `my-work/I/i1_3_structured_output.md` (and `.py`) and ask for a review.

1. **By hand:** (a) A toy model must output one of `"yes"`, `"no"` or `"unsure"` (the quotes are written by the
   decoder). The vocabulary is `y`, `es`, `no`, `un`, `sure`, `maybe`, with logits 0.5, 1.5, 1.2, 0.3, 2.5, 3.0.
   Do greedy constrained decoding step by step: at each step list the allowed tokens, give their masked
   probabilities, and the pick. What would unconstrained greedy decoding have produced? (b) An extraction prompt is
   valid on its first attempt 70% of the time. Assuming independent attempts, give the valid rate and the expected
   number of calls per document with 0, 1 and 2 repairs. (c) The lab measured that repairs fixed 0 of 6. Give two
   reasons why the independence assumption fails, and say what measured number should replace it. (d) An invoice has
   line items 3 × 19.99 and 2 × 5.25 and a stated total of 70.50. Does it pass the `Invoice` validator (tolerance
   0.01)? What does that tell you about where the error is?
2. **Code:** Extend the lab's constrained decoder. (a) Fix the token-boundary problem for strings: also allow tokens
   that close the string and then continue with exactly the structure the decoder would write next (for example `",`
   when a comma follows, `"}` when the object ends), and make the decoder skip writing the part the token already
   wrote. (b) Re-run approach 3 on the same 8 documents and report schema-valid rate and the five field accuracies
   against the lab's numbers. (c) Make the total impossible to get wrong in a way that is honest: let the model write
   the line items, then compute the total yourself and compare it with the total the model would have written;
   report how many documents disagree. Which value should the system store, and what should it do when they disagree?
3. **Think:** Your team extracts 40 fields from supplier contracts (PDF converted to text, 5–40 pages each) into a
   PostgreSQL table, 3,000 contracts a month, and finance uses the table to schedule payments. Design the extraction
   pipeline: the schema and validators, how you would get structured output, the retry and fallback policy, how you
   would measure accuracy before launch and after it, what you would do with documents that fail validation, and
   which fields need a human check before they are trusted. Include what you would log for each document.

## Takeaways

1. Define the output once as a Pydantic model (types, enums, `extra="forbid"`, cross-field validators) and generate
   the JSON schema from it; the same class is the prompt's contract, the parser and the database row's shape.
2. Parsing with instructions gave valid JSON 7 of 8 times but schema-valid output only 2 of 8 times on the small
   model; measure both rates.
3. Repair loops are not independent retries: here 6 repairs fixed 0. Cap them at 1–2 and measure the fix rate.
4. Constrained decoding masks invalid tokens to $-\infty$ and makes the format valid by construction (valid JSON 8 of
   8), but not the values, and not rules outside the grammar (3 totals still did not add up). Token boundaries can make
   a correct mask change the model's behaviour.
5. Valid is not correct: report field-level accuracy on labelled data next to every valid rate.

**What builds on this:** [I1.4](i1_4_tool_use.md) (tool arguments are structured output checked by a Pydantic model);
[I2.3](i2_3_rag_pipeline.md) (answers with citations parsed into a model); [I2.4](i2_4_rag_evals.md) (LLM-judge
verdicts as structured output); [I4.1](i4_1_guardrails.md) (output validation as a guardrail).

**References:** Pydantic documentation, "Models", "Validators" and "JSON Schema" (VERIFY (as of 2026-12)). JSON Schema
specification, draft 2020-12 (VERIFY link). B. Willard and R. Louf, "Efficient Guided Generation for Large Language
Models", 2023 (the method behind Outlines; VERIFY link). llama.cpp grammars documentation (GBNF; VERIFY link). Anthropic
API documentation, structured outputs (VERIFY (as of 2026-12)).
