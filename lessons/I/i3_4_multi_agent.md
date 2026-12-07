# I3.4 Multi-agent patterns and orchestration

**Depth** · Part I, week I3 (course week 26) · ~1 h · Lab:
[`labs/I/i3_4_multi_agent.py`](../../labs/I/i3_4_multi_agent.py)

## Why it matters

"Multi-agent" is one of the most hyped words in applied LLM work, and system-design interviews ask about it. Most of
the patterns behind it are ordinary software structure: a pipeline, a router, a fan-out, a retry with a reviewer.
Each one adds model calls, so each one adds cost and latency and new places to fail, and it is only worth it if
answer quality rises by more than that. Teams that skip the measurement ship systems that cost four times as much and
answer no better. This lesson names the patterns, builds two of them with `asyncio` (orchestrator–workers and
evaluator–optimizer), and measures them against a single RAG call on the same questions.

## Prerequisite check

- Can you build an agent loop with budgets and read its token counts? If not, revisit [I3.1](i3_1_agents.md).
- Can you run a RAG call: retrieve passages, put them in the prompt with their source ids, ask for citations? If
  not, revisit [I2.3](i2_3_rag_pipeline.md).
- Do you know why an LLM judge needs checking, and what a deterministic checklist score is? If not, revisit
  [I2.4](i2_4_rag_evals.md).
- Can you compare two agent designs over repeated runs, and say why a few questions decide nothing? If not, revisit
  [I3.3](i3_3_agent_evals.md).
- Do you know what `async`/`await`, `Promise.all` and a concurrency limit do in TypeScript? Python's `asyncio` has
  the same ideas; the lab uses `asyncio.gather` and `asyncio.Semaphore`.

## Intuition

**Five patterns, from the simplest.** The names follow a widely cited write-up by Anthropic, "Building effective
agents" (Schluntz and Zhang, 2024), which also draws the line between a **workflow** (code decides the steps) and an
**agent** (the model decides), as I3.1 did.

1. **Prompt chaining:** a fixed sequence of calls, each working on the last one's output (outline, then draft, then
   translate), with code checks between steps. A workflow.
2. **Routing:** one call (or a classifier) picks which prompt, tool set or model handles the input. I3.1's workflow
   was a router: classify the order question, then run the one right query. Also used to send easy questions to a
   cheap model and hard ones to an expensive one.
3. **Parallelization:** independent calls at the same time, then a combine step. Two kinds: *sectioning* (different
   parts of the task) and *voting* (the same task several times, then majority or best-of).
4. **Orchestrator–workers:** a model call (the orchestrator) decides how to split the task at run time, sends the
   parts to workers that each have their own context, and merges their answers. Unlike parallelization, the parts are
   not known in advance.
5. **Evaluator–optimizer:** one call writes, another critiques against criteria, the first revises; repeat until the
   critic is satisfied or a round limit is hit.

"Multi-agent" usually means 4 or 5, or several full agents (each with its own loop and tools) handing work to each
other. All of them are built from the same parts you already have: model calls, prompts, tools, and code that
connects them.

**What each split buys and costs.** Splitting a question across workers buys focus (each worker has a short context
about one part) and wall-clock time (workers run in parallel). It costs extra calls (decompose and merge), tokens (the
instructions and sources are repeated in every worker), and two new failure points: the decomposition can split the
question badly, and the merge can lose or distort what the workers found. A critic loop buys a second look and costs
a critic call plus a revision per round, done one after another, so it adds latency too.

> **Bridge:** orchestrator–workers is `Promise.all` over a fan-out of service calls behind an API gateway, with a
> concurrency limit: the same `asyncio.gather` and `Semaphore` shape. Evaluator–optimizer is a retry loop whose
> condition is a reviewer's verdict. **Where it breaks:** a microservice returns a typed response or an error code. A
> worker returns text that may be wrong, partly right or off-topic, with no error at all, and the merge step is
> another model call that may drop or invent things. Nothing in the plumbing tells you the answer got worse; only an
> eval does.

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $W$ | number of workers | integer |
| $\ell_d$, $\ell_w$, $\ell_m$ | latency of the decompose call, one worker call, the merge call | seconds |
| $n_d$, $n_w$, $n_m$ | tokens of the decompose call, one worker call, the merge call | tokens |
| $s$ | probability that one step is right | in $[0, 1]$ |
| $R$ | maximum rounds of critique and revision | integer |
| $n_c$, $n_r$ | tokens of one critic call and one revision call | tokens |
| $q$ | probability that the critic accepts the answer in a given round | in $[0, 1]$ |

**Latency.** Workers in sequence: $\ell_d + W \ell_w + \ell_m$. Workers in parallel: $\ell_d + \max_i \ell_{w,i} +
\ell_m$, so with equal workers $\ell_d + \ell_w + \ell_m$. Parallelism removes the $W$ but never the decompose and
merge steps: orchestrator–workers is always slower than one call of the same size.

**Tokens.** Parallelism does not save tokens: $n_d + W n_w + n_m$, against one call's $n$. The ratio is the price of
the pattern.

**Errors compound.** If the decomposition, each of $W$ workers and the merge must all be right, independently with
probability $s$, the answer is right with probability $s^{W + 2}$ (I3.1's product rule). The split only pays if each
step's $s$ is higher than the single call's, because each step has an easier job.

**Expected cost of a critic loop.** Each round runs a critic call ($n_c$ tokens); if the critic is not satisfied
(probability $1 - q$) a revision follows ($n_r$), and only then does the next round start, up to $R$ rounds. So one
round that runs costs, on average, $n_c + (1 - q)\,n_r$. Round 1 always runs; round 2 runs only if round 1's critic
rejected, probability $1 - q$; round 3 only if both rejected, $(1 - q)^2$; and so on. Adding up:

$$\mathbb{E}[\text{extra tokens}] = \big(n_c + (1 - q)\,n_r\big)\,\big(1 + (1 - q) + \dots + (1 - q)^{R-1}\big).$$

For $R = 2$ the second bracket is $1 + (1 - q)$. The worst case, a critic that never accepts, is $R\,(n_c + n_r)$.
The cap $R$ is the budget: without it a critic that never says "OK" loops forever.

## Worked example by hand

**Latency.** Decompose 1.0 s, each worker 3.0 s, merge 2.0 s, a single call 3.0 s, $W = 3$.

- Single agent: 3.0 s.
- Workers in sequence: $1.0 + 3 \times 3.0 + 2.0 = 12.0$ s.
- Workers in parallel: $1.0 + 3.0 + 2.0 = 6.0$ s, twice the single call even with perfect parallelism.

**Tokens.** Single call 1,500 tokens. Orchestrator: decompose 200, three workers of 1,000, merge 900: $200 + 3 \times
1{,}000 + 900 = 4{,}100$ tokens, which is $4{,}100 / 1{,}500 = 2.73$ times the single call.

**Compounding.** Each of 3 workers right with $s = 0.9$: $0.9^3 = 0.729$. With the decompose and merge steps also at
0.9: $0.9^5 = 0.590$. If a single call is right 0.75 of the time, the split must raise every step's reliability well
above 0.9 to win.

**Critic loop.** $R = 2$, $n_c = 300$, $n_r = 1{,}200$, $q = 0.5$. One round costs on average $300 + 0.5 \times
1{,}200 = 900$ tokens; round 2 runs with probability 0.5, so the expected extra is $900 \times (1 + 0.5) = 1{,}350$
tokens on top of the first answer, and at most $2 \times (300 + 1{,}200) = 3{,}000$.

```text
== worked example by hand ==
single agent: 1 call = 3.0 s
orchestrator, workers in sequence: 1.0 + 3 x 3.0 + 2.0 = 12.0 s
orchestrator, workers in parallel: 1.0 + max(3.0, ...) + 2.0 = 6.0 s
tokens: single 1500; orchestrator 200 + 3 x 1000 + 900 = 4100 (x2.73)
every one of 3 workers right at 0.9: 0.9^3 = 0.729; with the decompose and merge steps also at 0.9: 0.590
evaluator-optimizer, at most 2 rounds, critic 300 + revise 1200 tokens, critic says OK with p = 0.5: per round 300 + 0.5 x 1200 = 900; round 2 runs with p 0.5: expected extra = 900 x (1 + 0.5) = 1350 tokens (at most 3000)
```

## Key plot

![Scatter of fact coverage against tokens per question for 4 questions: single agent around 650 tokens with mean coverage 0.19, orchestrator-workers around 1,400 tokens with mean 0.25, evaluator-optimizer around 3,700 tokens with mean 0.19](img/i3_4_quality_vs_tokens.png)

The orchestrator used about twice the tokens of one call and the evaluator–optimizer between five and six times as
many. Mean coverage moved from 0.19 to 0.25 for the orchestrator, and that small gain came from one question where
the merge copied the source text (see below). The critic loop gained nothing. On four questions and a 360M model,
none of this is evidence for either pattern. That is the lesson: measure before you add agents.

## From scratch in Python

**The data.** The PostgreSQL docs from I2.3, and eight "compare X and Y" questions (four by default, all eight under
`GPU_SCALE`). Each question comes with a checklist of 3–4 facts a good answer states, written from the docs' own
sentences and checked by hand against `rag.chunks`, with a regex for each. **Fact coverage**, the share of checklist
facts an answer states, scores quality without a model. Retrieval is P7's full-text search (the half of the hybrid
search that needs no embedder). For every question the right page comes back:

```text
== data: comparison questions and their checklists ==
Compare the json and jsonb data types. (4 facts, page datatype-json); single-agent retrieval: ['datatype-json', 'datatype-json', 'datatype-json', 'datatype-json']
Compare GIN and GiST indexes for full-text search. (4 facts, page textsearch-indexes); single-agent retrieval: ['textsearch-indexes', 'textsearch-indexes', 'textsearch-indexes', 'textsearch-tables']
Compare stored and virtual generated columns. (4 facts, page ddl-generated-columns); single-agent retrieval: ['ddl-generated-columns', 'ddl-generated-columns', 'ddl-generated-columns', 'ddl-generated-columns']
Compare standard VACUUM with VACUUM FULL. (4 facts, page routine-vacuuming); single-agent retrieval: ['routine-vacuuming', 'routine-vacuuming', 'sql-vacuum', 'routine-vacuuming']
```

A regex checklist is a blunt instrument: it counts a fact as stated whenever the words appear, including when the
answer pastes a source verbatim. It is used here because it is deterministic and the 360M model is a poor judge
(I2.4); with the API, add the I2.4 judge for faithfulness and keep the checklist as a cross-check.

**Fan-out with `asyncio`.** Before any model is involved, a fake worker that sleeps 0.2 s shows the mechanics:
`asyncio.gather` runs the workers concurrently and returns their results in the order they were submitted, whatever
order they finish in; an `asyncio.Semaphore(2)` lets at most two run at once (your provider's rate limit, or your
budget):

```text
== from scratch: fan-out and gather with asyncio ==
gather keeps order: ['answer from worker A', 'answer from worker B', 'answer from worker C']
start/end order with no limit: ['start worker A', 'start worker B', 'start worker C', 'end worker A', 'end worker B', 'end worker C']
start/end order with Semaphore(2): ['start worker A', 'start worker B', 'end worker A', 'end worker B', 'start worker C', 'end worker C']
3 workers of 0.2 s: parallel takes about the time of one; Semaphore(2) about two; sequential about three: OK
```

**The backend.** The local model is one process on one CPU, so it cannot serve two calls at once: `allm` (the async
version of `llm`) runs the call in a thread with `asyncio.to_thread`, and a `threading.Lock` around the model makes
the calls take turns. The code is written for a parallel API; on the laptop it runs one call at a time, and the lab
also reports the time the run *would* take if independent calls overlapped, computed from each call's recorded
seconds (on `~` lines, because times vary). Retrieval runs in a thread too, so a worker waiting on Postgres does not
block the event loop.

**The three methods.**

- `single_agent(q)`: retrieve 4 passages, one call with `ANSWER_SYSTEM` ("using only the sources given, cite the
  slug in brackets after each claim, at most 4 sentences").
- `orchestrator_workers(q)`: a decompose call (`DECOMPOSE_SYSTEM`: "split into exactly two short questions, one per
  line"); each part goes to a worker that retrieves its own 3 passages and answers; a merge call combines the
  findings ("keep the citations, add no facts"). If the decomposition yields fewer than two parts, the orchestrator
  falls back to the whole question and says so in its notes.
- `evaluator_optimizer(q, first)`: starting from the single agent's answer, a critic call (`CRITIC_SYSTEM`: "list at
  most 3 specific problems, or reply with exactly OK"), then a revision, at most `MAX_ROUNDS = 2` times, stopping
  early on "OK". Every call depends on the previous one, so nothing can run in parallel.

Each answer is scored for fact coverage and for citations: at least one `[slug]`, and every cited slug among the
passages that were actually retrieved (a citation to a page nobody retrieved is invented).

```text
== single agent, orchestrator-workers, evaluator-optimizer ==
Compare the json and jsonb data types.
  single        : coverage 0.00, citations ok False, 1 calls, 631 tokens
                  'The json and jsonb data types in PostgreSQL are used to store JSON data. The json data type is used for storing JSON primitive types such as strings, '
  orchestrator  : coverage 0.50, citations ok True, 4 calls, 1,386 tokens
                  'Question: Compare the json and jsonb data types.\nFindings:\n- JSON (JavaScript Object Notation):: Sources:\n[datatype-json] JSON Types: # JSON Types JSO'
                  parts ['JSON (JavaScript Object Notation):', 'JSONb (JSON with binary data):']
  eval-optimizer: coverage 0.00, citations ok False, 5 calls, 3,603 tokens, 2 revision round(s)
                  'The json and jsonb data types in PostgreSQL are used to store JSON data. The json data type is used for storing JSON primitive types such as strings, '
Compare GIN and GiST indexes for full-text search.
  single        : coverage 0.25, citations ok False, 1 calls, 685 tokens
                  'GIN (Generalized Inverted Index) and GiST (Generalized Search Tree) indexes are two types of indexes used for full-text search in PostgreSQL. The main'
  orchestrator  : coverage 0.00, citations ok False, 5 calls, 1,977 tokens
                  '- What are the disadvantages of using GIN and GiST indexes: GIN and GiST indexes are more complex and require more maintenance than GIN indexes.'
                  parts ['What are GIN and GiST indexes?', 'What are the differences between GIN and GiST indexes?', 'What are the advantages of using GIN and GiST']
  eval-optimizer: coverage 0.25, citations ok False, 5 calls, 3,739 tokens, 2 revision round(s)
                  'GIN (Generalized Inverted Index) and GiST (Generalized Search Tree) indexes are two types of indexes used for full-text search in PostgreSQL. The main'
Compare stored and virtual generated columns.
  single        : coverage 0.50, citations ok False, 1 calls, 612 tokens
                  'Stored generated columns are computed when they are written (inserted or updated) and occupy storage as if they were a normal column. They are similar'
  orchestrator  : coverage 0.25, citations ok False, 4 calls, 1,321 tokens
                  '- What are the differences between stored and virtual columns?: Stored columns are computed columns that are always computed from other columns. They '
                  parts ['What are the differences between stored and virtual columns?', 'How do stored and virtual columns differ in terms of performance?']
  eval-optimizer: coverage 0.50, citations ok False, 5 calls, 3,508 tokens, 2 revision round(s)
                  'Stored generated columns are computed when they are written (inserted or updated) and occupy storage as if they were a normal column. They are similar'
Compare standard VACUUM with VACUUM FULL.
  single        : coverage 0.00, citations ok False, 1 calls, 678 tokens
                  'Standard VACUUM and VACUUM FULL are both used to perform routine vacuuming of a database, but they serve different purposes and have different effects'
  orchestrator  : coverage 0.25, citations ok False, 3 calls, 835 tokens
                  'standard disk space. It is typically used for routine cleaning and maintenance tasks.\n\nVACUUM FULL, on the other hand, is a more advanced operation th'
                  decompose gave fewer than 2 parts; fell back to the whole question; parts ['Compare standard VACUUM with VACUUM FULL.']
  eval-optimizer: coverage 0.00, citations ok False, 5 calls, 3,838 tokens, 2 revision round(s)
                  'Standard VACUUM is used to reclaim disk space and improve performance for active sessions. It is typically used to free up space in tables that are no'
method         coverage  citations  calls  tokens  cost$ (API prices)
single         0.19      0.00       1.0      652  0.00105
orchestrator   0.25      0.25       4.0    1,380  0.00230
eval-optimizer 0.19      0.00       5.0    3,672  0.00521
```

Read the failures, because they are the failure modes the patterns are known for:

- **Bad decomposition.** For json and jsonb the orchestrator split the question into two headings ("JSON (JavaScript
  Object Notation):"), not questions. For GIN and GiST it produced three generic questions, the first two about
  *both* indexes, ignoring "exactly two, one about each". For VACUUM it produced fewer than two parts and fell back to
  the whole question, so that run was a single agent with extra calls. The decomposition is the step everything
  else depends on, and the small model gets it wrong in three of four questions.
- **Lost context in the merge.** The GIN/GiST answer is one worker's sentence about "disadvantages" that compares GIN
  with itself ("more maintenance than GIN indexes"); the merge kept the worst finding and dropped the rest.
- **A score fooled by copying.** The json/jsonb orchestrator answer is the only one with a correct citation and the
  best coverage (0.50), because the worker pasted its sources and the merge pasted the findings: the "answer" is the
  documentation. A checklist counts the words; a reader would not accept it. This is why I2.4 checks faithfulness and
  answer quality separately, and why exercise 2 adds a copy check.
- **A critic that changes nothing.** The critic never replied "OK", so every question used both rounds, and three of
  the four "revised" answers start exactly like the first draft. Five calls and 5.6 times the tokens for no change.
  With a capable model, critique-and-revise does improve answers against clear criteria (VERIFY on your own run);
  with this one, the loop is pure cost. The round cap is what kept it bounded.
- **No valid citations from the single agent.** None of the single-agent answers has a valid `[slug]` citation, despite the instruction. A
  pattern cannot fix a model that does not follow the format; a structured-output step (I1.3) can.

**Cost.** At the illustrative API prices, per question: single \$0.00105, orchestrator \$0.00230 (2.2 times), critic
loop \$0.00521 (5 times). The orchestrator's ratio (2.1 times the tokens) is below the worked example's 2.73 because
its workers got 3 passages each against the single agent's 4 and wrote short answers. The time ratios are on the
`~` lines; on the laptop, calls take turns, so the orchestrator was slower than the single call even though its
workers are written to run in parallel.

## With an agent framework

Frameworks package these patterns (VERIFY (as of 2026-12) names and APIs before you use any of them):

- **LangGraph** models an application as a graph: nodes are functions or model calls, edges (including conditional
  ones) decide what runs next, and a typed state object is passed along and can be checkpointed. Your
  `orchestrator_workers` is a decompose node, a fan-out to worker nodes (its `Send` API), and a merge node; the
  evaluator–optimizer is a conditional edge from the critic back to the writer with a counter in the state for the
  round limit.
- **Provider agent SDKs** (for example OpenAI's Agents SDK and Anthropic's Claude Agent SDK) give you an agent loop
  with tools, and **handoffs** or **subagents**: one agent delegating a task to another with its own instructions and
  context. That is orchestrator–workers where the workers are full agents.

Map any framework onto the questions this lesson asks: where is the round limit, what does each worker see (its own
context, or everything?), how are parallel calls limited, how are tokens and cost reported per step, and how do you
replay a run for an eval (I3.3). Hand-written `asyncio` is about 40 lines here; a framework earns its place when you
need checkpointing, human-in-the-loop pauses or many nodes, not for a fan-out of three.

## In practice

- **When to use it:**
  - **Prompt chaining and routing** first: cheap, testable, and usually enough (I3.1's workflow).
  - **Parallel sectioning** when the parts are independent and known in advance (summarize each of 10 documents).
  - **Orchestrator–workers** when the parts are not known in advance and each needs its own long context (research
    across many sources, changes across many files). Measure it against one call with a larger context first.
  - **Evaluator–optimizer** when there are clear, checkable criteria the critic can apply (a style guide, a test
    suite, a schema) and measured evidence that revision improves the score.
  - **Voting** for high-stakes classification where several samples disagreeing is itself a useful signal.
- **Failure modes:**
  - *Bad decomposition:* parts that overlap, miss the question, or are not questions. Validate the orchestrator's
    output (count, format) and fall back, as the lab does; log the parts.
  - *Lost context:* workers do not see each other or the original intent; the merge drops findings. Pass the original
    question to every worker; check the merge against the findings.
  - *Cost multiplication:* tokens scale with workers and rounds. Budget the whole run, not each call; cap workers
    with a semaphore and rounds with a counter.
  - *Compounding errors:* $s^{W+2}$. Fewer, more reliable steps beat many steps.
  - *Critics that never approve, or always approve:* a critic that always says "OK" adds cost with no effect; one that
    never does burns every round. Log the critic's verdicts and measure the score before and after revision.
  - *Copy-through:* workers or merges that paste sources. Check for long verbatim overlaps with the sources.
- **Defaults that work:**
  - Start with one call with good retrieval; add a pattern only when an eval (I3.3, I2.4) shows a gain worth its cost.
  - A concurrency limit on fan-out (a `Semaphore`), a total token budget per request, a round cap of 1–2.
  - Report quality, tokens, cost and latency per pattern side by side, on the same questions, with enough questions
    to see a difference (eight is a demo, not a decision).

## Exercises

Save your work to `my-work/I/i3_4_multi_agent.md` (and `.py`) and ask for a review.

1. **By hand:** (a) An orchestrator splits a question into $W = 4$ parts. Decompose takes 0.8 s and 250 tokens, each
   worker 2.5 s and 1,100 tokens, the merge 1.5 s and 1,000 tokens. A single call takes 3.5 s and 2,000 tokens.
   Compute latency in sequence and in parallel, the token ratio, and the cost of each at \$1.00 per million input
   tokens (treat every token as input). (b) Each step is right with probability 0.93. What is the probability that the
   orchestrator's answer is right, if all six steps must be? What would the single call's reliability need to be for
   the two to tie? (c) An evaluator–optimizer loop has $R = 3$, $n_c = 250$, $n_r = 900$, and the critic accepts in
   each round with probability 0.4, independently. Round 1 always runs the critic; a revision follows only when it
   does not accept, and round $r + 1$ runs only after a revision. Compute the expected extra tokens.
2. **Code:** Copy the lab and make two changes. (i) A **copy check**: flag an answer that shares a run of 12 or more
   consecutive words with any retrieved passage, and report coverage both with and without flagged answers counted.
   (ii) A **fixed decomposition** for the orchestrator: split "Compare X and Y" (or "X with Y") in code into "What is
   X?" and "What is Y?", with the model decomposition as a fallback only when the pattern does not match. Run the four
   default questions on `local` and report coverage, citations, tokens and the number of flagged answers for the
   single agent, the original orchestrator and your version.
3. **Think:** A team proposes a "multi-agent research assistant" for internal engineering questions: a planner agent,
   five specialist agents (databases, networking, security, frontend, infrastructure), each with its own tools, a
   writer agent and a reviewer agent. Write the review you would give in a design meeting. Estimate its calls,
   tokens and latency per question against a single agent with routing, list the failure modes you expect, say what
   you would build first instead and what measurement would justify moving to the full design.

## Takeaways

1. The patterns are prompt chaining, routing, parallelization, orchestrator–workers and evaluator–optimizer; the first
   three are workflows, the last two let the model decide part of the structure. All are built from calls, prompts,
   tools and code.
2. Parallel workers cut latency to decompose + slowest worker + merge, never below one call; they never cut tokens,
   which grow with workers ($n_d + W n_w + n_m$) and with critic rounds.
3. Errors compound across steps ($s^{W+2}$), and the known failure modes are bad decomposition, context lost in the
   merge, copy-through, and critics that never or always approve.
4. On four questions with the 360M model the orchestrator used about twice the tokens and the critic loop about 5.6
   times for no real gain in coverage. The only "gain" came from copied sources.
5. Add agents only when an eval on enough questions shows a quality gain worth the extra cost and latency; build the
   simplest pattern that passes, with a concurrency limit, a round cap and a total budget.

**What builds on this:** [I4.3](i4_3_cost_latency.md) (budgeting cost and latency across calls);
[I4.5](i4_5_observability.md) (tracing multi-step runs); [L2.2](../L/l2_2_ml_system_design.md)
(multi-agent designs in system-design interviews); P12 (a capstone that may use one of these patterns, with its eval).
