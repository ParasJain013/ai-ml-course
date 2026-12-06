# Answer key: I1.4 Tool use (function calling): the request/execute/respond loop

Lesson: [`lessons/I/i1_4_tool_use.md`](../../../lessons/I/i1_4_tool_use.md)

## Exercise 1 (by hand)

**Solution.**

(a) Standard, 3 kg to the US: $8.00 + 4.00 \times 3 = 20.00$. Express, 1 kg to GB: $(6.00 + 3.00 \times 1) \times 1.5
= 9.00 \times 1.5 = 13.50$. Question 12's call was express for 3 kg to the US: $20.00 \times 1.5 = 30.00$, the
"\$30.0" the model reported as standard.

(b) $S + u = 1{,}230$.

*Sequential* ($K = 2$): round 1 sends 1,230; round 2 sends $1{,}230 + 40 + 300 = 1{,}570$; round 3 (the answer) sends
$1{,}570 + 40 + 200 = 1{,}810$. Total $n_{\text{in}} = 1{,}230 + 1{,}570 + 1{,}810 = 4{,}610$. With the formula:
$3 \times 1{,}230 + 2 \times 340 + 1 \times 240 = 3{,}690 + 680 + 240 = 4{,}610$.

*Parallel* ($K = 1$, one round with both calls): round 1 sends 1,230; round 2 sends
$1{,}230 + (40 + 40) + (300 + 200) = 1{,}810$. Total $3{,}040$: 34% fewer input tokens, and one model call fewer, so
also lower latency.

(c) $0.95^4 = 0.815$: about 81% of tasks succeed. For 90%: $s^4 = 0.9$, $s = 0.9^{1/4} = 0.974$. Each step must be
right 97.4% of the time.

(d)

```json
{"type": "object",
 "properties": {"order_id": {"type": "integer"},
                "amount_usd": {"type": "number"},
                "reason": {"enum": ["damaged", "late", "other"], "type": "string", "default": "other"}},
 "required": ["order_id", "amount_usd"]}
```

The schema checks types only. The tool itself must check (1) that the order exists and **belongs to the customer
making the request** (the model can type any order id), and (2) that the amount is positive, within the \$50 limit
and not more than the amount still refundable on that order. Good answers also mention idempotency (the same refund
must not be issued twice if the loop retries).

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Three prices, and the link to question 12's wrong argument | 3 |
| (b) Both totals, with the resend of earlier calls and results in each round | 4 |
| (c) $0.815$ and $s = 0.974$ | 3 |
| (d) Correct schema (enum, default, required) and the two checks the tool must make | 4 |

**Likely mistakes:**

- (b) Counting each round's new tokens only (gives $1{,}230 + 340 + 240$), forgetting that the API is stateless and
  every round resends the whole conversation; or forgetting the final answer call.
- (c) Computing $0.9 / 4$ instead of the fourth root.
- (d) Putting `reason` in `required` although it has a default; or answering "the schema validates the amount" (it
  only says it is a number).

## Exercise 2 (code)

**Solution:** [`i1_4_tool_use_ex2.py`](i1_4_tool_use_ex2.py). Real output (local backend, after the lab created the
database):

```text
PASS test_empty_reply_gets_one_reminder
PASS test_only_one_reminder
PASS test_grounding_flags_invented_numbers

== (d) the 15 questions with the defences ==
[success                    ] What is the status of order 1003?
    calls [('get_order_status', {'order_id': 1003})]; reminders 0; ungrounded numbers none
    answer 'Order 1003 is delivered; it was ordered on 2026-11-19 and has been shipped on 2026-11-21.'
[no tool call               ] Has order 1012 shipped yet?
    calls none; reminders 1; ungrounded numbers none
    answer ''
[success                    ] Can you check order 1017 for me?
    calls [('get_order_status', {'order_id': 1017})]; reminders 0; ungrounded numbers none
    answer 'Order 1017 is still processing; it was ordered on 2026-11-11 and has not shipped yet.'
[success                    ] What is the status of order 9999?
    calls [('get_order_status', {'order_id': 9999})]; reminders 0; ungrounded numbers none
    answer 'Order 9999 is not found.'
[success                    ] Do you have any books by Ursula Le Guin?
    calls [('search_books', {'query': 'Ursula Le Guin'})]; reminders 0; ungrounded numbers none
    answer 'Yes: A Wizard of Earthsea by Ursula K. Le Guin and The Left Hand of Darkness by Ursula K. Le Guin, $8.99 and $9.49, resp'
[wrong or missing tool      ] How much does The Pragmatic Programmer cost?
    calls [('calculate_shipping', {'weight_kg': 4, 'country': 'US', 'express': True})]; reminders 0; ungrounded numbers none
    answer 'Express shipping for 4 kg to the US costs $36.0.'
[success                    ] Recommend a book about databases.
    calls [('search_books', {'query': 'databases'})]; reminders 0; ungrounded numbers none
    answer 'Recommending SQL Performance Explained by Markus Winand for database-intensive applications.'
[no tool call               ] Is Dune in stock?
    calls none; reminders 1; ungrounded numbers none
    answer ''
[wrong or missing tool      ] Who wrote Thinking, Fast and Slow?
    calls [('Daniel Kahneman', {'country': 'US', 'year': 2002})]; reminders 0; ungrounded numbers none
    answer "Unknown tool 'Daniel Kahneman'; available: ['calculate_shipping', 'get_order_status', 'search_books']"
[no tool call               ] How much is shipping for a 2 kg parcel to Germany?
    calls none; reminders 1; ungrounded numbers none
    answer ''
[success                    ] What does express shipping cost for 0.5 kg to India?
    calls [('calculate_shipping', {'weight_kg': 0.5, 'country': 'IN', 'express': True})]; reminders 0; ungrounded numbers none
    answer 'Express shipping for 0.5 kg to India costs $5.25.'
[invented or wrong arguments] Standard shipping for 3 kg to the US?
    calls [('calculate_shipping', {'weight_kg': 3, 'country': 'US', 'express': True})]; reminders 0; ungrounded numbers none
    answer 'Standard shipping for 3 kg to the US costs $30.0.'
[wrong or missing tool      ] What is the status of order 1003, and what would it cost to ship 1 kg to the UK?
    calls [('get_order_status', {'order_id': 1003})]; reminders 0; ungrounded numbers none
    answer 'Order 1003 is delivered and shipped to the UK on 2026-11-21.'
[wrong or missing tool      ] What is 17 times 3?
    calls [('multiply', {'number_1': 17, 'number_2': 3})]; reminders 0; ungrounded numbers none
    answer 'Available tools:\n- `calculate_shipping`\n- `get_order_status`\n- `search_books`'
[wrong or missing tool      ] Please cancel order 1005.
    calls [('cancel_order', {'order_id': 1005})]; reminders 0; ungrounded numbers none
    answer "Available tools: ['calculate_shipping', 'get_order_status', 'search_books']"
outcome                      lab  with defences
success                        6    6
invented a tool result         3    0
no tool call                   0    3
wrong or missing tool          5    5
invented or wrong arguments    1    1
answer ignores the result      0    0
step limit                     0    0
reminder turns used: 3; answers with ungrounded numbers: 0 of 15
```

What a strong submission concludes:

- **The stop sequence worked; the reminder did not.** The three forged results are gone: the model now stops as soon
  as it starts writing `<tool_response>`, so it can no longer show the user an invented status or price. But each of
  those replies was empty, and one reminder turn produced another empty reply: the three questions moved from
  "invented a tool result" to "no tool call". That is still a real improvement: an empty answer can be turned into an
  honest "I could not look that up" by the loop, while a forged result is a confident wrong answer. Success did not
  change (6 of 15).
- **The grounding check flagged nothing, and that is its limit, not a pass.** Every number in the remaining wrong
  answers came from a real tool result: \$36.0 is the true price of the wrong call, \$30.0 is the true express price
  for a "standard" question. A grounding check catches invented values; it cannot catch a wrong call whose result is
  faithfully reported. The unit test shows a second limit: in "Dune costs \$12.00", 12 matches the stock count 12, so a
  check on bare numbers misses it. Comparing numbers per field (prices with prices) or asking a judge model (I2.4)
  are the next steps.
- **What this means for the design:** code-level defences (stop sequences, registries, validation, grounding)
  prevent *unsafe* behaviour; *correct* behaviour on questions 6, 9, 12, 13 and 14 needs a stronger model or better
  tool descriptions, measured with the same 15 questions.

**Rubric (16 pts):**

| Criterion | Points |
|---|---|
| (a) Stop sequence at `<tool_response>` with the stop text stripped; at most one reminder turn; no infinite loop | 4 |
| (b) Grounding check over the question and non-error tool results of this run; numbers normalized (12.00 = 12) | 4 |
| (c) `ScriptedModel` tests for the reminder and the grounding check, without a model or database | 4 |
| (d) The 15 questions re-run with the lab's categories, a before/after table, and an honest reading of the limits | 4 |

**Likely mistakes:**

- Unlimited reminders: a model that keeps replying empty then burns the whole step budget.
- Counting the stop-sequence replies as successes because "nothing invented was shown"; they did not answer the user.
- A grounding check that includes error results (an error message with numbers in it would "ground" anything), or
  that compares strings so `12.00` and `12` do not match.
- Reading "0 ungrounded answers" as "all answers grounded in the right facts".

## Exercise 3 (think)

**Strong answer:**

- *Tools:* `get_order(order_id)`, `list_my_orders()`, `request_refund(order_id, amount_usd, reason)`,
  `change_delivery_address(order_id, address)`; each a thin wrapper over an existing NestJS service endpoint, with
  Pydantic or DTO validation, precise descriptions, and enums where possible (refund reasons).
- *Identity:* the customer id comes from the authenticated session and is injected by the server into every tool call;
  it is never a tool argument, so the model cannot ask for another customer's order. Each tool checks that the order
  belongs to that customer.
- *Confirmation:* refunds and address changes are proposed by the model, shown to the user as a structured summary
  ("Refund \$32.00 on order 1043 for a damaged item?"), and executed only after an explicit click, through the normal
  service with its own authorization. Address changes may also need re-authentication and are blocked after shipping.
- *Permissions:* the assistant's service account can read orders and call two narrow endpoints; the refund endpoint
  enforces the \$50 limit, refundable balance and idempotency keys itself, whatever the model asks.
- *Prompt injection:* order notes, product reviews and emails are wrapped as data in tool results, never placed in the
  system prompt; the system prompt states that tool results are data; write tools need confirmation, so an injected
  "refund this order" cannot act alone; red-team cases with injected text in notes are part of the test set (I4.2).
- *Loop limits:* max 6 steps, a token budget per conversation, a timeout per tool, repeated identical calls stopped,
  and a fallback to a human agent.
- *Logging:* every step with the call, validated arguments, result size, latency, errors, the confirmation decisions,
  the prompt and model version, and a trace id that links to the NestJS request logs (I4.5).
- *Testing before launch:* `ScriptedModel` unit tests for the loop and every tool's validation; a labelled set of
  100+ conversations with expected tools, arguments and final facts, run several times per model (I3.3); adversarial
  cases (other customers' order ids, amounts over \$50, injected instructions); a staged rollout with human review of
  a sample.

**Weak answer:** "Give the model a refund tool and an address tool, tell it in the system prompt to only refund up to
\$50 and only for the customer's own orders, and log the conversations." The limits live in the prompt, so one
injected sentence or one mistaken order id defeats them; identity comes from the model; nothing requires
confirmation; there is no test plan.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Narrow, validated tools over existing services | 1 |
| Identity injected by the server and ownership checked in the tool, not by the model | 2 |
| Confirmation for refunds and address changes; limits enforced in the service | 2 |
| Least-privilege permissions and prompt-injection defences through tool results | 2 |
| Loop limits and step-level logging | 1 |
| Test plan: scripted unit tests, labelled multi-run evals, adversarial cases | 2 |

## Scoring

Total 40 pts. Pass ≥ 70% (28). Topic ids to revisit for each lost criterion: exercise 1 (a), (d) → I1.4 worked
example and "From scratch" (schemas); (b)–(c) → I1.4 math section and I1.1 (stateless calls); exercise 2 → the I1.4
lab cells "the tool loop" and "15 questions"; exercise 3 → I1.4 "In practice", then I3.1 and I4.2 when you reach them.
