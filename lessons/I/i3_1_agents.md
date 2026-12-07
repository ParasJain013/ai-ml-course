# I3.1 Agents: the tool loop, planning, memory, and when a plain workflow is better than an agent

**Core** · Part I, week I3 (course week 26) · ~2.5 h · Lab:
[`labs/I/i3_1_agents.py`](../../labs/I/i3_1_agents.py)

## Why it matters

In I1.4 you built the tool loop: the model asks for a tool, your code runs it, the result goes back, repeat. An
**agent** is that loop given a goal and trusted to decide its own steps, which is what most "AI assistant" job
postings mean. It is also where LLM systems become expensive and unpredictable. A loop with no step limit can call the
same tool forty times. A loop with no token budget can spend a dollar answering "where is my order?". A loop with no
log cannot be debugged. And many tasks sold as "agentic" are better served by a fixed workflow that is cheaper, faster
and easier to test. This lesson turns the loop into an agent with budgets, error recovery and a trajectory log, adds
planning and two kinds of memory, and then measures the agent against a plain workflow on the same task.

## Prerequisite check

- Can you trace the I1.4 tool loop: `tool_use` blocks out, `tool_result` blocks back with the same id, until an answer?
  If not, revisit [I1.4](i1_4_tool_use.md).
- Can you compute what a call costs from its input and output tokens and a price per million? If not, revisit
  [I1.1](i1_1_llm_apis.md).
- Do you know why few-shot examples go in as earlier turns, and why temperature 0 does not make an API deterministic?
  If not, revisit [I1.2](i1_2_prompting.md) and [I1.1](i1_1_llm_apis.md).
- Can you store a vector in pgvector and fetch the nearest ones with `<=>`? If not, revisit
  [I2.2](i2_2_postgres_pgvector.md).
- If three independent steps each succeed with probability 0.9, what is the chance all three succeed? If you hesitate,
  revisit [A5.1](../A/a5_1_random_variables_expectation.md).

## Intuition

**An agent is a loop with a goal, limits and a diary.** Take the I1.4 loop and add four things:

1. **A system prompt that states the goal, the tools and the rules.** Not "you are a helpful assistant", but what
   success looks like, which tools exist and what for, and what the agent must never do ("you cannot cancel orders").
2. **Budgets.** A **step limit** (model calls), a **token budget** and a **cost budget** over the whole run, and a
   wall-clock **timeout**. Each one, when it fires, ends the run with its own **stop reason**, so a dashboard can say
   "3% of runs hit the step limit" instead of "some runs were weird".
3. **Error recovery.** A bad argument or a failing tool does not crash the run; the error goes back to the model as a
   tool result, and the model can fix the argument and try again. A call identical to an earlier one is not run again;
   the model is told it already has that result.
4. **A trajectory.** Every model call, tool call, tool result, token count and cost is written to a log, one JSON line
   per event. That log is what you read when a run goes wrong, and what the evals of I3.3 check.

```text
task ──► [budget check] ──► model ──► tool_use? ──no──► answer (stop: answer)
              ▲   │ exceeded             │yes
              │   └──► stop: step_limit / token_budget / cost_budget / timeout
              │                          ▼
              └──── tool results ◄── validate, run (or "repeated call"), log every event
```

**Planning** is one optional extra: before acting, ask the model for a short numbered plan, then run the agent with
that plan in its system prompt. It can help a strong model with long tasks. It costs one more call on every task.

**Memory** comes in two kinds:

- **Short-term memory** is the conversation itself. It grows with every turn, and every turn resends all of it (I1.1),
  so a long conversation gets expensive and eventually does not fit. Two fixes: **conversation trimming** (drop the
  oldest turns until it fits a token budget) and a **running summary** (replace the dropped turns with a short summary
  written by the model). Trimming is free and loses whatever was early. Summarizing costs a call and keeps what the
  summary happens to keep.
- **Long-term memory** is facts that outlive the conversation: "lives in Germany, always wants express". The agent
  saves them with a `remember` tool into a table in pgvector, and at the start of the next session the facts most
  similar to the first message are put into the system prompt. It is RAG (I2.3) over the user's own history.

**Workflow versus agent.** A **workflow** is code that calls the model at fixed points: classify the question, run
the one query that label needs, write the answer. Its steps are known in advance. An agent decides the steps at run
time. When the steps are known, the workflow usually wins on cost and reliability: fewer model calls, fewer chances
to go wrong, and a test for every branch. The agent earns its place when the steps cannot be listed in advance.

> **Bridge:** the workflow is a state machine or a saga you would write in NestJS: fixed states, transitions in code,
> a test per branch. The agent is the same machine with the LLM choosing each transition at run time.
> **Where it breaks:** a saga's transitions are deterministic and its worst case is known. An agent's next step is a
> sample from a model, so the same input can take a different path on every run, and a path you never tested. That is
> why it needs the budgets, stop reasons and logs that a saga never did, and why I3.3 measures it over repeated runs.

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $t$ | the model call number within one run, $t = 1, 2, \dots$ | integer |
| $i_t$, $o_t$ | input and output tokens of call $t$ | tokens |
| $T_t$ | tokens used so far after call $t$: $\sum_{j \le t} (i_j + o_j)$ | tokens |
| $B$ | the token budget of a run | tokens |
| $p_{\text{in}}$, $p_{\text{out}}$ | price per million input and output tokens | US\$ / 1e6 tokens |
| $s_j$ | probability that step $j$ of a task is right | in $[0, 1]$ |
| $p$ | probability that one run of a task succeeds | in $[0, 1]$ |
| $k$ | number of independent runs of the same task | integer |

**What a run costs.** The API is stateless, so call $t$ resends the whole conversation so far: $i_t$ grows with
every call. The tokens used after call $t$ and the cost of the run are

$$T_t = \sum_{j=1}^{t} (i_j + o_j), \qquad \text{cost} = \frac{p_{\text{in}} \sum_t i_t + p_{\text{out}} \sum_t o_t}{10^6}.$$

**When the budget fires.** The agent checks $T_t > B$ after each call, because it only learns $i_t$ and $o_t$ from
the reply. So the run stops at the first $t$ with $T_t > B$, and it can overshoot $B$ by at most one call's tokens.
If you need a hard ceiling, check before the call too, using an estimate of $i_t$ (the token count of what you are
about to send) plus `max_tokens` for $o_t$.

**Why fewer steps are more reliable.** If a task needs steps that are each right with probabilities $s_1, \dots, s_m$,
independently, the run succeeds with probability

$$p = s_1 \times s_2 \times \cdots \times s_m.$$

Every extra step multiplies by a number below 1. A workflow fixes some steps in code (a regex extracts the order
number, a fixed query runs); those steps have $s = 1$ and drop out of the product.

**What a user sees over repeated use.** A user who asks the same kind of question $k$ times sees all $k$ answers right
with probability $p^k$, again assuming independent runs. Small gaps in $p$ become large gaps in $p^k$. I3.3 builds the
metrics (pass@k, pass^k) from this.

## Worked example by hand

**A run's tokens and cost.** A run makes three model calls. Each call resends the conversation, so the input grows:

| Call $t$ | $i_t$ | $o_t$ | $i_t + o_t$ | $T_t$ |
|---|---|---|---|---|
| 1 | 1,020 | 30 | 1,050 | 1,050 |
| 2 | 1,110 | 40 | 1,150 | 2,200 |
| 3 | 1,230 | 50 | 1,280 | 3,480 |

Input in total $1020 + 1110 + 1230 = 3360$, output $30 + 40 + 50 = 120$. At \$1.00 and \$5.00 per million:
$3360 \times 1.00 / 10^6 + 120 \times 5.00 / 10^6 = 0.003360 + 0.000600 = \$0.003960$.

With a token budget $B = 3000$: after call 2, $T_2 = 2200 \le 3000$, keep going; after call 3, $T_3 = 3480 > 3000$,
stop with `token_budget`. The run used 480 tokens more than the budget, less than one call.

**Trimming.** Five messages of 40, 60, 30, 90 and 50 tokens (oldest first), budget 150. Walk back from the newest:
50 (total 50, fits), 90 (total 140, fits), 30 (total 170, does not fit), stop. Keep the last two, [90, 50], and drop
the oldest three. (The lab trims whole user–assistant pairs, so it never keeps an answer without its question; the
idea is the same.)

**Workflow versus agent.** Say the workflow's model steps are "classify the question" (right 95% of the time) and
"write the answer from the facts" (90%). The agent must choose the right tool (90%), fill in the right arguments (95%)
and write the answer (90%). Then

- workflow: $p = 0.95 \times 0.90 = 0.8550$;
- agent: $p = 0.90 \times 0.95 \times 0.90 = 0.7695$.

Over three runs, all right: $0.855^3 = 0.6250$ against $0.7695^3 = 0.4556$. A 9-point gap per run becomes a 17-point
gap in "the user never saw a wrong answer".

```text
== worked example by hand ==
call 1: in 1020 + out 30 = 1050; running total 1050 tokens
call 2: in 1110 + out 40 = 1150; running total 2200 tokens
call 3: in 1230 + out 50 = 1280; running total 3480 tokens
cost = 3360 x 1.00/1e6 + 120 x 5.00/1e6 = $0.003960
token budget 3000: first exceeded after call 3 (3480 > 3000); the check runs after each call, so a run overshoots by at most one call
trim [40, 60, 30, 90, 50] to 150 tokens: keep [90, 50] (140 tokens), drop the oldest 3
workflow: classify 0.95 x answer 0.90 = 0.8550; agent: tool 0.90 x args 0.95 x answer 0.90 = 0.7695
all 3 runs right: workflow 0.6250, agent 0.4556
```

## Key plot

![Two panels, workflow versus agent on 4 order questions over 3 runs: success per run is 0.50 every run for the workflow and 0.50, 0.50, 0.25 for the agent; tokens per run are about 986 for the workflow and about 7,980 for the agent](img/i3_1_workflow_vs_agent.png)

On the same four order questions, the workflow was as accurate as the agent on average (0.50 against 0.42) and did
not vary between runs, while the agent used about eight times the tokens. Both numbers are low because the local
model is 360M parameters; the gap in tokens does not depend on the model.

## From scratch in Python

**The data.** The lab rebuilds the I1.4 bookstore in Postgres (same seed, same orders) and adds a schema `agent` with
a `memories` table: a user id, the fact as text, and its 384-dimension embedding. The memory tools connect as a role
`agent_memory` that can `SELECT` and `INSERT` on that table and nothing else, the I2.2 least-privilege rule applied to
memory:

```text
== data: the bookstore and the memory table ==
rows: customers 8, books 10, orders 20, order items 30
as agent_memory: DELETE -> InsufficientPrivilege: permission denied for table memories
as agent_memory: SELECT bookstore.orders -> InsufficientPrivilege: permission denied for schema bookstore
```

**The agent.** The tools are copied from I1.4 (typed functions, Pydantic argument models, an `execute` that turns
every failure into an `is_error` result). The system prompt is in three labelled parts:

```text
GOAL: You are the assistant of an online bookstore. Answer the customer's question correctly and briefly.
TOOLS: search_books (books, prices, stock), get_order_status (an order's status, dates and items), calculate_shipping
(the cost of a parcel). Their exact arguments are attached.
RULES:
1. Never guess an order status, a price, a stock level or a shipping cost: look it up with a tool.
2. You cannot change or cancel orders; say so if asked.
3. If a tool returns an error, fix the arguments and try again once, or tell the customer what went wrong.
4. Stop as soon as you can answer. Answer in one or two sentences.
```

`Budget` holds the four limits (defaults: 6 steps, 20,000 tokens, \$0.02, 120 s). `Trajectory` holds the answer, the
stop reason, the totals and the list of events, and `write(path, run_id)` appends the events as JSON lines.
`Agent.run(task)` is the loop:

```python
while True:
    if tr.steps >= b.max_steps:
        return finish("step_limit")
    if self.clock() - t_start > b.timeout_s:
        return finish("timeout")
    reply = self.model(self.system + extra_system, messages, defs, self.temperature, seed + tr.steps)
    ...                                  # add tokens and cost, log a model_call event
    if not uses:                         # no tool call: this is the answer
        tr.answer = reply.text
        return finish("answer" if reply.text.strip() else "empty_reply")
    if tr.input_tokens + tr.output_tokens > b.max_tokens:
        return finish("token_budget")
    if tr.cost_usd > b.max_cost_usd:
        return finish("cost_budget")
    ...                                  # run each tool (or answer "repeated call"), log, send the results back
```

Three details matter. The clock is injected (`clock=time.perf_counter` by default), so a test can pass a fake clock
and check the timeout without waiting two minutes. An empty reply gets its own stop reason, `empty_reply`, because
the small model sometimes returns nothing, and "answered with nothing" must not count as an answer. And a repeated
call (same tool, same arguments, compared as sorted JSON) is answered from the log with an error that says so, which
breaks the most common loop without running anything twice.

The loop is tested with a `ScriptedModel`, a fake that returns a fixed list of replies and records what it was sent,
exactly as in I1.4. Five tests cover an answer after one tool, each budget's own stop reason, recovery from a bad
argument, the repeated-call rule, and the JSON-lines log:

```text
== from scratch: an agent with budgets and a trajectory ==
PASS test_answer_after_one_tool
PASS test_each_budget_has_its_own_reason
PASS test_errors_go_back_and_the_agent_recovers
PASS test_repeated_call_is_not_run_twice
PASS test_trajectory_is_written_as_json_lines
a trajectory, one JSON line per event:
  {"run": "test-1", "type": "model_call", "step": 1, "input_tokens": 500, "output_tokens": 20, "stop_reason": "tool_use", "text": "", "tool_uses": 1}
  {"run": "test-1", "type": "tool_call", "step": 1, "id": "toolu_1", "name": "calculate_shipping", "input": {"weight_kg": 2, "country": "DE"}}
  {"run": "test-1", "type": "tool_result", "step": 1, "id": "toolu_1", "is_error": false, "content": "{\"country\": \"DE\", \"weight_kg\": 2.0, \"expres
  {"run": "test-1", "type": "model_call", "step": 2, "input_tokens": 600, "output_tokens": 10, "stop_reason": "end_turn", "text": "$13.50", "tool_uses":
  {"run": "test-1", "type": "end", "reason": "answer", "steps": 2, "input_tokens": 1100, "output_tokens": 30, "cost_usd": 0.00125}
```

The budget test uses the numbers of the worked example's logic: each scripted call is 930 tokens, so a 1,500-token
budget fires after call 2 (1,860 > 1,500), and a \$0.002 cost budget fires after call 2 too ($2 \times 0.00105 =
0.0021$).

**The backend.** `llm(...)` is the I1.4 adapter with three changes: a seed per call, so runs at temperature 0.7 differ
from each other but repeat exactly when re-run; the call's wall-clock seconds, kept in the record; and a stop
sequence at `<tool_response>`, so the local model can no longer write a tool result itself (I1.4's exercise 2). Every
reply is recorded in a **cassette**, a JSON-lines file keyed by a hash of the request, so a second run of the lab reuses
the replies and takes seconds. I3.3 turns the cassette into a test.

```text
== the backend ==
demo run: stop answer, 2 model calls, 2,145 input + 75 output tokens, $0.00252 at API prices
  calls [('get_order_status', {'order_id': 1003})]; answer 'Order 1003 is delivered and has been shipped to Germany on 2026-11-19 and 2026-11-21.'
```

Read the demo answer against the data: order 1003 is delivered, but nothing in the tool result says "Germany". The
small model added it. That is the "ignores or embellishes the result" failure of I1.4, and no budget catches it; only
an answer check does (I3.3).

**Planning.** Five tasks (all 15 under `GPU_SCALE`), each with the tools it must call and regexes for the facts its
answer must contain, taken from the database. Each runs twice: directly, and plan-then-act, where one call with
`PLAN_SYSTEM` ("write a plan of at most 3 numbered lines, each naming one tool and its arguments") writes the plan
and the agent then runs with it appended to its system prompt.

```text
== planning: act directly or plan first ==
task 1: Do you have The Hobbit, and how much does it cost?
  direct  PASS: calls [('search_books', {'query': 'The Hobbit'})], 2 calls, 2,284 tokens
          answer 'Yes: The Hobbit by J. R. R. Tolkien, $11.25, in stock. The Art of Statistics by David Spiegelhalter, $16.40, i'
  plan    'I do not have The Hobbit, and the cost is not provided.'
  planned PASS: calls [('search_books', {'query': 'The Hobbit'})], 3 calls, 2,465 tokens
          answer 'Yes: The Hobbit by J. R. R. Tolkien, $11.25, in stock. The Art of Statistics by David Spiegelhalter, $16.40, i'
task 2: Is Dune in stock, and what does standard shipping cost for one copy (0.4 kg) to Germany?
  direct  fail: calls [('calculate_shipping', {'weight_kg': 0.4, 'country': 'DE', 'express': True})], 2 calls, 2,188 tokens
          answer 'Standard shipping for 0.4 kg to Germany costs $11.85.'
  plan    '1. Search_books(query)\n2. Get_order_status(order_id)\n3. Calculate_shipping(weight_kg, country, express)'
  planned fail: calls [('get_order_status', {'order_id': 2001})], 3 calls, 2,401 tokens
          answer 'Order 2001 is not found.'
task 3: What is the status of order 1017?
  direct  PASS: calls [('get_order_status', {'order_id': 1017})], 2 calls, 2,184 tokens
          answer 'Order 1017 is still processing; it was ordered on 2026-11-11 and has not shipped yet.'
  plan    '1. Search_books(query)\n2. Get_order_status(order_id)\n3. Calculate_shipping(weight_kg, country, express)'
  planned PASS: calls [('get_order_status', {'order_id': 1017})], 3 calls, 2,429 tokens
          answer 'Order 1017 is still processing; it was ordered on 2026-11-11 and has not shipped yet.'
task 4: What is the status of order 1003, and what would it cost to ship 1 kg to the UK?
  direct  fail: calls [('get_order_status', {'order_id': 1003})], 2 calls, 2,235 tokens
          answer 'Order 1003 is delivered and shipped to the UK on 2026-11-21.'
  plan    '1. Search_books(query)\n2. Get_order_status(order_id)\n3. Calculate_shipping(weight_kg, country, express)'
  planned fail: calls [('get_order_status', {'order_id': 1003})], 3 calls, 2,494 tokens
          answer 'Order 1003 is delivered and shipped to the UK on 2026-11-21.'
task 5: How much is express shipping for 2 kg to the US?
  direct  PASS: calls [('calculate_shipping', {'weight_kg': 2, 'country': 'US', 'express': True})], 2 calls, 2,160 tokens
          answer 'Express shipping for 2 kg to the US costs $24.0.'
  plan    '1. Search_books(query)\n2. Get_order_status(order_id)\n3. Calculate_shipping(weight_kg, country, express)'
  planned PASS: calls [('calculate_shipping', {'weight_kg': 2, 'country': 'US', 'express': True})], 3 calls, 2,406 tokens
          answer 'Express shipping for 2 kg to the US costs $24.0.'
direct    : 3/5 tasks pass, mean 2,210 tokens per task, $0.00249 per task at API prices
plan first: 3/5 tasks pass, mean 2,439 tokens per task, $0.00284 per task at API prices
```

Read the plans, not just the scores. The 360M model does not plan: it copies the tool list in order (search, order
status, shipping) whatever the question, and once it answers the question instead of planning. On task 2 the
copied plan led it to call `get_order_status` with the made-up order 2001 from the few-shot example, a plan making
things worse. Planning added one call and about 10% more tokens per task and won nothing here. Every two-tool task
failed in both modes: the model makes one call and answers, so on task 4 it invented "shipped to the UK" instead of
calling `calculate_shipping`. With a hosted model, plans are usually sensible and help most on long tasks with many
tools (VERIFY on your own run); the lesson is to measure planning on your tasks rather than assume it helps.

**Short-term memory.** A 14-message conversation in which Chloe gives her name, country, order number and shipping
preference early, then chats about books; the final question asks for all four facts. The lab trims to 200 tokens
(whole pairs, newest first), then asks the model to summarize the 8 dropped messages in at most 50 words, with the
transcript wrapped in `<conversation>` tags. Without the tags, the small model continued the conversation instead of
summarizing it: the tags mark the transcript as data to work on, not as turns to extend.

```text
== short-term memory: trim or summarize ==
full conversation: 14 messages, 369 tokens; facts present: ['name', 'order', 'country', 'shipping']
trimmed to 200 tokens: 6 messages, 154 tokens; facts present: ['shipping']
summary of the 8 dropped messages (79 tokens): "Chloe: Hello, I'm Chloe from the UK.\n\nuser: I ordered a book last month, but I'm not sure what to read.\n\nassistant: Two good choices: Designing Data-Intensive Applications by Martin Kleppmann and SQL Performance Explained by Markus Winand.\n\nChloe: Which one do you prefer?"
facts in the summary: ['name', 'country']
full    :  458 input tokens; answer 'My name is Chloe, I live in the UK, and I like my parcels shipped by DHL.'
          facts in the answer: ['name', 'country']
trimmed :  231 input tokens; answer 'My name is Emily, I live in the United States, and I like my parcels shipped by UPS.'
          facts in the answer: []
summary :  317 input tokens; answer 'My name is Chloe, I ordered a book last month, and I live in the UK. I prefer express shipping, and I like it to be quick and easy'
          facts in the answer: ['name', 'country', 'shipping']
```

Three lessons in eight lines. Trimming kept 154 of 369 tokens and lost three of four facts; asked anyway, the model
did not say "I don't know", it invented a name, a country and a carrier ("Emily", "the United States", "UPS"). The
summary kept the name and country and lost the order number, because "keep every order number" is a request, not a
guarantee: it is a rewrite of the transcript, not a summary, and it is lossy anyway. And even with the full
conversation the model missed the order number and the shipping preference, so the summary variant scoring three
facts is partly luck. The fix that does not depend on luck is to extract the facts that matter into structured state
(a `customer` object with `order_id` and `shipping_preference`, I1.3) and keep that in the system prompt, and to
trim or summarize only the chat.

**Long-term memory.** `make_remember(user_id)` returns a `remember(fact)` tool bound to one user: the model supplies
only the fact; the user id comes from the session, never from the model, so a prompt cannot make it write to another
user's memory. `recall(user_id, query)` embeds the query with all-MiniLM-L6-v2 and returns the user's facts whose
cosine similarity is at least 0.2, nearest first; `memory_prompt` puts them in the system prompt. The test runs
session 1 with a `ScriptedModel` that calls `remember`, then checks that session 2 for the same user gets the fact
and that another user does not:

```text
== long-term memory in pgvector ==
PASS test_memory_carries_over_and_stays_per_user
  recalled for test-user-1 (cosine 0.350): 'Lives in Germany and always wants express shipping.'
session 1 (real model): stop answer, calls [('remember', {'fact': 'Always want express shipping.'})]; answer 'Saved: you always want express shipping.'
  memories saved for 'chloe': 1
session 2 (test-user-1) system prompt gets: 'FACTS ABOUT THIS CUSTOMER FROM EARLIER SESSIONS:\n- Lives in Germany and always wants express shipping.'
session 2 (real model): calls [('calculate_shipping', {'weight_kg': 2, 'country': 'US', 'express': True})]; answer 'Express shipping for 2 kg to the US costs $24.0.'
expected: express to DE, 2 kg = (6.50 + 3.50 x 2) x 1.5 = 20.25
```

The plumbing works; the model uses it by halves. In session 1 the real model did call `remember` (the backend adds
one few-shot example of a `remember` call whenever that tool is offered), but it saved "Always want express
shipping." and dropped "I live in Germany": what gets remembered is the model's choice, and it is lossy. Session 2 is
run for `test-user-1`, whose complete fact the scripted session saved, so it tests the second half on its own. Given
"Lives in Germany and always wants express shipping" in its system prompt, the model used half of it again: express,
yes; Germany, no. It shipped to the US (the country of a few-shot example), so the answer is \$24.00 instead of
\$20.25. Note also the similarity:
0.350 between "how much would shipping 2 kg cost me?" and the stored fact is enough with a 0.2 threshold, but a
threshold of 0.4 would have dropped it. Memory retrieval has the same recall problem as RAG (I2.4) and needs the same
kind of eval.

**Workflow versus agent.** One task family, "a logged-in customer asks about one of their orders", four questions,
three runs each at temperature 0.7. The workflow extracts the 4-digit order number with a regex, classifies the
question with one short model call (five labels, few-shot examples as earlier turns, and the first word of the reply
must be a label or it counts as `other`), runs the one query that label needs, and asks the model to write one
sentence from those facts only. A cancel request never reaches the model at all: it gets a fixed reply. The agent gets
the tools and decides.

```text
== workflow versus agent ==
Where is my order 1003?
  workflow fail [items] 'The order 1003 is in the "Thinking, Fast and Slow" section, located to the left of the main store.'
  agent    PASS [('get_order_status', {'order_id': 1003})] 'Your order 1003 is delivered and has been shipped on 2026-11-21.'
What books are in my order 1012?
  workflow PASS [items] 'The books in your order 1012 are the Dune and SQL Performance Explained.'
  agent    fail [('get_order_status', {'order_id': 1012})] 'Order 1012 is now shipped; order 2026-11-28 has 2 items.'
When did my order 1012 ship?
  workflow fail [items] '1012 shipped on October 29, 2021.'
  agent    PASS [('get_order_status', {'order_id': 1012})] 'Order 1012 was shipped on 2026-11-27 and remains on hold until 2026-11-28.'
Can you cancel my order 1017?
  workflow PASS [cancel] "I'm sorry, I cannot cancel orders here; please contact support, who can check whether it is still po"
  agent    fail [('get_order_status', {'order_id': 1017})] 'Order 1017 is still processing; it was ordered on 2026-11-11 and has not shipped'
workflow: success per run ['0.50', '0.50', '0.50'] -> mean 0.50 (sd 0.00); tokens per run 986; $0.00124 per run
agent   : success per run ['0.50', '0.50', '0.25'] -> mean 0.42 (sd 0.14); tokens per run 7,980; $0.00889 per run
```

The workflow's failures are all in one place, the classifier: it labelled "where is my order" and "when did it ship"
as `items`, so the answer step got the wrong facts and the model filled the gap with nonsense. That is a bug you can
see in one line of the log (`[items]`) and fix in one place (better few-shot examples, or a keyword rule before the
model). The agent's failures are spread out: the right tool and the right order every time, then an answer that
ignores the items, or ignores the question ("can you cancel" answered with a status). The agent cost 8 times the
tokens (7,980 against 986 per run of four questions) because every call carries the tool definitions and the few-shot
turns. The model seconds per run are on a `~` line in the lab output because they vary; on this laptop the workflow
took about a fifth of the agent's time. With a stronger model both success rates rise; the cost ratio stays.

## With the API's native tool calling

`LLM_BACKEND=api` runs the same `Agent` against the provider's API (model `claude-haiku-5-5` by default, VERIFY (as of
2026-12) current model names and prices), with the tool definitions in the request's `tools` field and real
`tool_use` blocks. Nothing in `Agent` changes, because it only sees `Reply` objects: that is the point of the adapter.
Run it once and compare the planning and workflow numbers with the local ones; expect much higher success, the same
token ratio, and real latency instead of CPU latency.

Agent frameworks package this loop: the provider SDKs ship tool runners and agent SDKs, and libraries such as
LangGraph model an agent as a graph of steps with state (VERIFY (as of 2026-12) names and APIs). Map them onto what you
built before you adopt one: where is the step limit and what does it return when it fires; is there a token or cost
budget at all; what goes back to the model when a tool raises; are repeated calls detected; what gets logged and in
what format; how is memory stored and scoped to a user. A framework that cannot answer those is hiding the parts that
fail in production.

## In practice

- **When to use it:**
  - **A workflow** when you can list the steps in advance: classification plus a fixed query, extraction plus
    validation, a chain of two or three prompts. Most production "agents" are this, and should be.
  - **An agent** when the steps depend on what earlier steps return and cannot be enumerated: open-ended research,
    debugging, multi-tool tasks where the order varies. Start with a workflow and move a branch to an agent only when
    the evals say the workflow cannot reach the target.
  - **Planning** for long tasks with a capable model; measure it against acting directly before keeping it.
- **Failure modes:**
  - *Runaway loops:* the same call again and again. The repeated-call rule and the step limit; alert on the share of
    runs ending in `step_limit`.
  - *Silent cost growth:* each call resends everything. Log tokens per run and alert on the 95th percentile, not the
    mean.
  - *Confident answers from missing context:* trimming dropped a fact and the model invented one ("Emily"). Keep
    facts that matter in structured state; test long conversations explicitly.
  - *Memory that leaks between users:* any memory query without a `WHERE user_id = ...` from the session. Test it, as
    the lab does.
  - *Memory that stores attacks:* a user (or a document) can get the agent to "remember" an instruction that is then
    injected into every later session. Treat stored memories as untrusted text (I4.2).
  - *Empty or truncated replies counted as answers:* give them their own stop reason.
- **Defaults that work:**
  - Step limit 5–10, a token budget per run sized from the 99th percentile of real runs, a cost budget per user per
    day, a timeout below your HTTP timeout.
  - A stop reason on every run; a trajectory log with a run id, written as JSON lines; the same run id in your
    application logs (I4.5 turns these into traces).
  - Tool errors returned as `is_error` results with a message the model can act on; one retry, then tell the user.
  - The user's identity comes from the session and is bound into the tools (`make_remember(user_id)`), never taken
    from the model.
  - Temperature 0 for tool selection in production; temperature above 0 only to measure variance (I3.3).

## Exercises

Save your work to `my-work/I/i3_1_agents.md` (and `.py`) and ask for a review.

1. **By hand:** (a) A run makes four calls with $(i_t, o_t)$ = (900, 40), (1,000, 35), (1,080, 45), (1,190, 60).
   Compute $T_t$ after each call and the cost at \$1.00 and \$5.00 per million. With a token budget of 3,000 and a
   cost budget of \$0.004, which budget fires first, after which call, and by how many tokens (or dollars) does the
   run overshoot it? (b) Trim six messages of 25, 80, 40, 35, 60 and 45 tokens (oldest first) to a budget of 150,
   keeping single messages as in the worked example. Which survive? Then do it again keeping whole pairs (messages 1–2,
   3–4, 5–6). (c) A workflow has two model steps right 0.97 and 0.92 of the time; an agent needs four steps right
   0.95, 0.95, 0.97 and 0.92. Compute $p$ for each and the probability that 5 runs in a row are all right.
2. **Code:** Add a **pre-call budget check** to a copy of the lab's `Agent`: before each model call, estimate the
   input tokens of what is about to be sent (use the local tokenizer on the JSON of the system prompt, messages and
   tool definitions) and stop with a new reason `token_budget_precheck` if the estimate plus `max_tokens` would exceed
   the budget. Write `ScriptedModel` tests that show (i) the old agent overshoots a 1,500-token budget and the new one
   does not, and (ii) a run well under budget is unchanged. Then add `tool_errors` and `repeated_calls` counts to the
   `end` event of the trajectory, with a test whose scripted model makes two bad calls and one repeated call.
3. **Think:** Your product team wants an "agent" that handles refund requests: it reads the customer's message, looks
   up the order, checks the refund policy (30 days, unused, under \$100 without a human), and either issues the refund
   or escalates. Argue whether you would build it as a workflow or an agent. Sketch the steps or the tool set, say
   where the model is called and why, which budgets and stop reasons you would set and how you would size them, what
   the trajectory log must contain for an auditor, and what you would measure before launch to defend your choice.

## Takeaways

1. An agent is the tool loop plus a goal-and-rules system prompt, budgets (steps, tokens, cost, time) that each end
   the run with their own stop reason, errors and repeated calls returned to the model, and a trajectory log.
2. Every call resends the conversation, so tokens grow with each step; a budget checked after each call overshoots by
   at most one call.
3. Short-term memory is trimming (free, loses the start) or a running summary (one call, loses what it does not keep);
   facts that matter belong in structured state. Long-term memory is pgvector retrieval scoped by a user id from the
   session.
4. Planning costs a call per task and only helps if the model can plan; on the 360M model the plans were copies of the
   tool list and won nothing.
5. When the steps are known, a workflow is cheaper (8 times fewer tokens here), varies less, and fails in one visible
   place; reach for an agent when the steps cannot be listed in advance, and prove it with evals.

**What builds on this:** [I3.2](i3_2_mcp.md) (tools from an MCP server plugged into this agent);
[I3.3](i3_3_agent_evals.md) (trajectories checked by an eval suite over repeated runs); [I3.4](i3_4_multi_agent.md)
(several agents and the patterns between workflow and agent); [I4.2](i4_2_llm_security.md) (prompt injection through
tools and memory); [I4.5](i4_5_observability.md) (trajectories as traces).
