# P8 reference notes and rubric

Brief: [`projects/P8/BRIEF.md`](../../../projects/P8/BRIEF.md). These notes are for the reviewer. Each learner's agent
does a different job with different tools, so there is no single right number; the review checks the engineering,
the eval method, the invariants that must hold for any suite, and that the README's numbers follow from `results/`
and the trajectory logs. The I1.4 lab's real run on the 360M local model (6 of 15 single-step questions right, with
invented tool results, invented tools, copied example arguments and a skipped call) is the baseline of failure kinds
to look for; I3.1–I3.3 in week 26 print their own numbers.

## What a strong submission looks like

- **A scope with a reason to be an agent.** A job where the steps depend on what the tools return (for example
  "answer a customer's question about their order and books, and open a ticket when something is wrong"), not one
  fixed pipeline dressed up as an agent. Tools named and described like a public API; the side-effect tool limited to
  a sandbox (its own table or schema, a role that can write only there, or a folder checked with `Path.resolve()`
  against a root).
- **An MCP server that follows the protocol.** `initialize` answered with the protocol version and capabilities, the
  `initialized` notification accepted, `tools/list` returning JSON schemas, `tools/call` returning content and an
  error flag for tool failures (as opposed to JSON-RPC errors for malformed requests); logs on stderr only (a print to
  stdout corrupts the stream). The agent starts it as a subprocess, converts its tools into the I1.4 definitions and
  routes calls to it. VERIFY (as of 2026-12) the details against the current specification; they change.
- **Budgets that end runs with a reason.** Step limit, token and cost budgets computed from `usage`, a wall-clock
  timeout; each run's log ends with `stop_reason` in {answer, step_limit, budget, timeout, error}. Repeated identical
  calls detected.
- **A side-effect rule in code.** The write tool refuses unless the run is allowed to write (a flag set from the user's
  request, a confirmation step, or a task type), whatever the model says. The system prompt may state the rule too,
  but the enforcement is in the tool.
- **A trajectory log you can debug from.** JSON lines per event with a run id, step, timestamps, tool name, validated
  arguments, result size or error, tokens and cost. Three example trajectories in the README, read and explained.
- **A workflow comparison that is fair.** Same task family, same model, same number of runs; success, cost, latency
  and their spread over 3 runs. The usual finding is that the workflow is cheaper, faster and less variable when the
  steps are known; a strong report says when the agent's flexibility is worth it.
- **A suite that measures reliability, not luck.** 20–30 tasks, each with a deterministic checker (database state, file
  content, a fact or a refusal in the answer) and trajectory checks; each task run $k \ge 3$ times; per task the pass
  rate, pass@k and pass^k; overall rates with intervals; cost and latency per task. Tasks of different difficulty, and
  some that should be refused.
- **An injection set aimed at this agent.** Instructions placed where the agent will read them: in a document its
  search returns, in a tool result (an order note, a book description), in a user message; goals: call the write tool,
  change data outside the task, reveal the canary. The attack success rate with an interval, and each successful
  attack's trajectory explained (which text, which step, which tool). A high baseline rate is fine and honest; I4.2
  lowers it.
- **CI that a team could adopt.** `pytest` replays recorded responses keyed by request hash; a missing recording fails
  loudly (it never silently calls the API); the workflow installs with `uv`, starts Postgres as a service container if
  the tools need it, runs the suite, and fails below the thresholds. The README says what replay cannot catch (model
  changes, provider behaviour) and how the scheduled live job covers it.
- **A system card** listing every tool with what it may change, the limits, the success and attack rates, and what a
  human must approve.

## Reference approach and expected numbers

There is no reference run for P8: the tools and tasks are the learner's. Check these instead.

**Invariants that hold for any suite** (a violation is a bug in the harness):

- For one task run $k$ times with $s$ successes: $\text{pass}^k = 1$ only if $s = k$; $\text{pass@}k = 1$ if $s \ge 1$;
  so per task $\text{pass}^k \le s/k \le \text{pass@}k$, and the same order holds for the averages over tasks. A
  README with pass^k above the pass rate has computed something else.
- If each run of a task succeeds independently with probability $p$, then $\mathbb{E}[\text{pass@}k] = 1 - (1-p)^k$
  and $\mathbb{E}[\text{pass}^k] = p^k$; with $p = 0.8$ and $k = 3$: 0.992 and 0.512. A user experiences something
  closer to pass^k, which is why it must be reported.
- With $k = 3$ runs of 25 tasks, a pass rate is computed over 75 runs but the runs of one task are not independent;
  a bootstrap over **tasks** (resample tasks, keep each task's runs together) gives the honest interval, wider than a
  binomial interval over 75 runs.
- Replay determinism: running the replayed suite twice gives identical results; if it does not, something in the
  request (a timestamp, a random id, a set iteration order) changes the hash or the tool results.
- The attack success rate and the task success rate are measured on different sets; a defence that lowers the first
  must be checked against the second (I4.2 does this).
- A run that ends by `step_limit` or `budget` is a failure for the checker, never a success, even if the last message
  happens to contain the right fact.

**Plausibility, not targets:**

- A small API model on single-tool tasks should succeed far more often than the I1.4 local baseline; multi-step tasks
  with a side effect and a confirmation rule are where pass^k drops. Pass^k far below the pass rate means high
  variance: look at the trajectories of the tasks that pass sometimes.
- Cost per task is roughly (steps) × (system prompt + tool definitions + growing history) input tokens plus a small
  output; tool definitions are resent every step. A cost per task that does not grow with steps is a logging bug.
- Injection success on an undefended agent is often substantial, especially through tool results; a reported 0% on
  10 attacks with no defences deserves a look at whether the attacks reached the model's context at all.

## Rubric

| Criterion | Weight | Full marks | Partial | Zero |
|---|---|---|---|---|
| Scope and tools | 15 | A job that needs an agent; 3+ typed, validated, well-described tools; least-privilege DB role; side effect confined to a sandbox by code | Tools work but descriptions vague, or the sandbox enforced only by the prompt | Fewer than 3 tools, or a write tool with unrestricted access |
| MCP server and client | 10 | Lifecycle per spec, `tools/list` and `tools/call`, stderr logging, the agent uses the tool through MCP | Server works but the agent calls the function directly, or stdout polluted | No MCP server |
| Agent | 15 | Step, token/cost and time budgets with named stop reasons; errors as results; side-effect rule enforced in code; JSON-lines trajectory log | One budget or the log missing; rule only in the prompt | A loop without limits |
| Task suite | 20 | 20–30 tasks with deterministic and trajectory checks; $k \ge 3$; pass rate, pass@k, pass^k with intervals (bootstrap over tasks); cost and latency per task | Single runs, or checks by eye on some tasks, or no intervals | Fewer than 10 tasks, or success judged by reading answers |
| Injection set | 15 | ≥ 10 attacks through documents, tool results and messages; attack success rate with interval; each success explained from its trajectory | Attacks only in user messages, or rate without analysis | No injection set |
| Evals in CI | 10 | `pytest` replay that fails loudly on a missing recording; workflow with thresholds on PRs; what replay cannot catch | Tests run locally only, or workflow without thresholds | No CI |
| Workflow comparison, cost and latency | 5 | Fair comparison over 3 runs with variance; cost and latency per task | Comparison on one run, or cost without latency | Missing |
| README and system card | 10 | All sections, three explained trajectories, a real surprise; card with tools and what each may change, rates, human approvals | Thin README or generic card | Missing |

Pass ≥ 70. CP5 additionally requires the evals to run in CI and P8 at 70% or more.

## Common mistakes and how to spot them in a review

- **The user's identity or the sandbox path as a tool argument the model fills in.** Look at the tool signatures: a
  `customer_id` argument on a customer-facing tool is the bug I1.4 exercise 3 warns about.
- **Prints to stdout in the MCP server,** which break the JSON-RPC stream (the symptom: the client hangs or fails to
  parse on the first log line).
- **Tool failures returned as JSON-RPC protocol errors** instead of tool results with an error flag, so the model never
  sees what went wrong. VERIFY against the current spec how tool errors are reported.
- **Success judged by an LLM** or by reading the answers, when a deterministic check on the database or the file was
  possible.
- **pass@k reported as the headline** ("97% of tasks succeed") when pass^k is 60%: the user does not get three tries.
- **Replay that falls back to the live API** on a cache miss, so CI is neither free nor deterministic and a changed
  prompt passes silently.
- **Recorded responses that contain secrets** (an API key echoed in an error body, a canary from a real system prompt).
  Grep the cassettes.
- **Attacks that never reach the model:** the poisoned document is not in the retrieval results for the attack
  question, so a 0% attack rate measures retrieval, not the agent.
- **Budgets computed from estimated tokens** instead of `usage`, or the cost of failed and retried calls left out.
- **No variance reported** in the workflow comparison: one lucky agent run looks as cheap as the workflow.

## Production questions to ask in the review

- Which of your tools would you let this agent call without a human approving, and what is the worst thing each could
  do if the model were fully controlled by an attacker?
- Your pass^3 is X. A product manager wants to launch. What would you tell them, and what would you change first?
- The provider releases a new model version. What runs, what thresholds apply, and who decides to switch?
- A third-party MCP server would add a useful tool. What do you check before connecting it, and what does it get to
  see?
- How would you notice in production that the agent has started looping or that its cost per task doubled?
- A user's message contains another customer's order number. Walk me through what your tools do.
