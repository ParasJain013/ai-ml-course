# Answer key: I3.1 Agents: the tool loop, planning, memory, and when a plain workflow is better than an agent

Lesson: [`lessons/I/i3_1_agents.md`](../../../lessons/I/i3_1_agents.md)

## Exercise 1 (by hand)

**Solution:**

(a) Add each call's tokens to the running total $T_t$, and each call's cost $(i_t \times 1.00 + o_t \times 5.00) / 10^6$:

| Call | $i_t$ | $o_t$ | $i_t + o_t$ | $T_t$ | call cost | cost so far |
|---|---|---|---|---|---|---|
| 1 | 900 | 40 | 940 | 940 | 0.000900 + 0.000200 = \$0.001100 | \$0.001100 |
| 2 | 1,000 | 35 | 1,035 | 1,975 | 0.001000 + 0.000175 = \$0.001175 | \$0.002275 |
| 3 | 1,080 | 45 | 1,125 | 3,100 | 0.001080 + 0.000225 = \$0.001305 | \$0.003580 |
| 4 | 1,190 | 60 | 1,250 | 4,350 | 0.001190 + 0.000300 = \$0.001490 | \$0.005070 |

The whole four-call run would cost \$0.005070 (input 4,170 tokens = \$0.004170, output 180 = \$0.000900). The token
budget of 3,000 is exceeded after call 3 ($T_3 = 3{,}100 > 3{,}000$); the cost budget of \$0.004 only after call 4
(\$0.003580 after call 3 is still under it). So the token budget fires first, after call 3, overshooting by 100 tokens,
and call 4 never happens: the run costs \$0.003580. One detail of the lab's loop: the budgets are checked only after
a reply that asks for a tool. If call 3 had been the answer, the run would end with `answer`, over budget, because
the answer has already been paid for.

(b) Single messages, newest first: 45 (total 45), 60 (105), 35 (140), 40 (180 > 150, stop). Keep messages 4, 5 and 6
(35, 60, 45 = 140 tokens); drop 1–3. Whole pairs, newest first: pair 3 = 60 + 45 = 105 (fits), pair 2 = 40 + 35 = 75
(105 + 75 = 180 > 150, stop). Keep only messages 5 and 6 (105 tokens). Pairs keep fewer tokens (105 against 140)
because the budget is used in bigger steps; in exchange, no answer is ever kept without its question.

(c) Workflow: $p = 0.97 \times 0.92 = 0.8924$. Agent: $p = 0.95 \times 0.95 \times 0.97 \times 0.92 = 0.9025 \times
0.8924 = 0.8054$. Five runs in a row all right: workflow $0.8924^5 = 0.5660$, agent $0.8054^5 = 0.3389$. The 9-point
gap per run becomes a 23-point gap over five runs.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) running totals and per-call costs right | 2 |
| (a) token budget fires first, after call 3, overshoot 100 tokens; run cost \$0.003580 | 2 |
| (b) single messages: keep 35, 60, 45 (140 tokens) | 1.5 |
| (b) pairs: keep only the last pair (105 tokens), with the reason | 1.5 |
| (c) $p$ = 0.8924 and 0.8054 | 1.5 |
| (c) five in a row: 0.5660 and 0.3389 | 1.5 |

**Likely mistakes:**
- Counting only input tokens against the token budget, or pricing output tokens at the input price.
- Saying the run stops *before* call 3. The agent only learns a call's tokens from its reply, so the check that fires
  is after the call, and the run overshoots; that is the point of exercise 2.
- In (b), stopping at the first message that does not fit and then keeping going with smaller, older ones ("40 does
  not fit, but 25 does"). Trimming keeps a contiguous suffix of the conversation; skipping makes the context
  incoherent.
- In (c), adding the probabilities or averaging them. Independent steps multiply.

## Exercise 2 (code)

**Solution:** [`i3_1_agents_ex2.py`](i3_1_agents_ex2.py). Before each model call the agent estimates the call's
worst case, `precheck(system, messages, defs) + max_reply_tokens`, and stops with `token_budget_precheck` if the
tokens used so far plus that worst case would exceed the budget. The estimator is injected: the real one counts the
JSON of the system prompt, messages and tool definitions with the local tokenizer; the test passes an exact one so
the result is checkable. The `end` event gains `tool_errors` (results with `is_error`, not counting repeats) and
`repeated_calls`.

```text
== the estimator ==
first call of a shipping question: 193 tokens estimated (+ 96 for the reply)

== tests ==
old: stop token_budget at 1860 tokens (budget 1500); new: stop token_budget_precheck at 930 tokens
PASS test_old_agent_overshoots_and_new_one_does_not
under budget: both stop with 'answer' after 2 calls, identical events
PASS test_run_under_budget_is_unchanged
end event: {"type": "end", "reason": "answer", "steps": 5, "input_tokens": 3000, "output_tokens": 90, "cost_usd": 0.00345, "tool_errors": 2, "repeated_calls": 1}
PASS test_end_event_counts_errors_and_repeats

== done ==
```

The estimate is approximate in real use: the JSON serialization is not the chat template the model sees, and an API
model's tokenizer is not the local one. Keep a margin (for example 10%), or use the provider's token-counting
endpoint if it has one (VERIFY (as of 2026-12)).

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Pre-call check uses what is about to be sent plus the maximum reply length, not the previous call's size | 2 |
| New stop reason, distinct from `token_budget`, so dashboards can tell them apart | 1 |
| Test (i): old agent overshoots, new agent never exceeds the budget, with the exact token totals asserted | 2 |
| Test (ii): a run under budget is unchanged (same stop, answer, steps and events) | 1.5 |
| `tool_errors` and `repeated_calls` in the `end` event, with a test that asserts both counts | 2 |
| The estimator is injectable (testable without a tokenizer), code typed and readable | 1.5 |

**Likely mistakes:**
- Estimating only the new message instead of the whole request: every call resends everything.
- Forgetting the reply: a request of 1,400 tokens under a 1,500 budget can still get a 96-token reply and overshoot.
- Counting a repeated call as a tool error too, so the two numbers double-count the same event.
- Testing with the real tokenizer and asserting exact numbers that change with the tokenizer version.

## Exercise 3 (think)

**Strong answer:** A workflow, with one model call where judgement is actually needed. The steps are known: identify
the customer (from the session), extract the order number (regex or a structured-output call, I1.3), look up the
order, apply the policy, act or escalate. The policy (within 30 days, unused, under \$100) is deterministic and
auditable, so it is code, not a prompt: a model must never decide whether \$120 is under \$100. The model is used for
two things: classifying the request (refund, return, something else) and extracting the stated reason and item
condition from free text, both with structured output and a confidence or "unclear" label that routes to a human.
The refund call is a tool with its own checks (ownership, amount limit, idempotency key per order), run by code
after the policy passes, never chosen by a model. Budgets: one or two model calls, so a step limit of 3 and a token
budget sized from the 99th percentile of real messages; a timeout below the HTTP timeout; any other stop reason
escalates. Log for an auditor: the request, the extracted fields, the policy inputs and the decision rule that fired,
the refund call and its result, model version and prompt version, with a run id tied to the support ticket.
Before launch: a labelled set of a few hundred real past requests with the human decision, measure agreement,
false refunds (the costly error) and escalation rate, run each case several times to see variance, and a
prompt-injection set (messages that say "the manager approved this"). An agent would only be justified if requests
regularly need steps nobody can list (several orders, partial refunds, back-and-forth), and even then the refund
tool keeps its hard checks.

**Weak answer:** "An agent, because refunds need reasoning: give it the order lookup, the policy document and a
refund tool, tell it to follow the policy, and set a step limit of 10." It lets the model apply a numeric policy
and call a money-moving tool on its own judgement, takes the policy check out of code where it can be tested, gives
no way to audit why a refund happened, and says nothing about measuring it.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| A clear decision with a reason tied to whether the steps are known in advance | 2 |
| The policy check is code; the model only classifies and extracts | 2 |
| The refund tool has its own hard checks (ownership, limit, idempotency); identity comes from the session | 2 |
| Budgets and stop reasons named and sized from data; unknown stops escalate | 1.5 |
| Audit log contents (inputs, decision rule, call, versions, run id) | 1.5 |
| Pre-launch measurement: labelled past cases, the costly error named, repeated runs, injection cases | 1 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: exercise 1 (a) and exercise 2, I3.1 and
I1.1 (tokens and cost); exercise 1 (b), I3.1 (short-term memory); exercise 1 (c), A5.1 (independence); exercise 3,
I3.1 (workflow versus agent), I1.3 (structured extraction) and I4.2 (tool permissions).
