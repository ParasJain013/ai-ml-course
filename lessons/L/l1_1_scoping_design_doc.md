# L1.1 Scoping and a design doc: problem, metric, data, baseline, architecture, risks

**Core** · Part L, week L1 (course week 34) · ~2.5 h · Lab:
[`labs/L/l1_1_scoping_design_doc.py`](../../labs/L/l1_1_scoping_design_doc.py)

## Why it matters

Most ML projects that fail do not fail in the model. They fail earlier: nobody wrote down what "working" means, the
metric rewards the wrong behaviour, the data leaks, there is no baseline to beat, or the bill arrives after launch. A
**design doc** is a 2–4 page document, written before the code, that fixes those decisions while they are still cheap
to change. It is also what an interviewer reconstructs when they ask "walk me through a system you built": the
problem, the metric, the baseline, the trade-offs and the risks, in that order. This lesson gives you the template P12
uses, three numbers you compute before you build (the metric's value for a baseline, the monthly cost and the latency),
and a linter that checks a doc answers what a reviewer asks first.

## Prerequisite check

- Can you explain why a metric must match the cost of errors, and give an example where the more accurate model is
  the worse choice? If not, revisit [B4.2](../B/b4_2_regression_metrics.md).
- Can you name three ways evaluation data leaks into a model or a prompt? If not, revisit
  [B1.4](../B/b1_4_data_leakage.md).
- Can you price one LLM call from its input and output tokens, and split latency into time to first token and
  generation time? If not, revisit [I4.3](../I/i4_3_cost_latency.md).
- Can you say when you would prompt, use RAG or fine-tune, and what a break-even volume is? If not, revisit
  [J1.4](../J/j1_4_prompt_rag_finetune.md).
- Can you name the main prompt-injection risk of a RAG system? If not, revisit [I4.2](../I/i4_2_llm_security.md).

## Intuition

**A design doc answers a reviewer's questions in the order they ask them.** Before reading your architecture, a
senior reviewer wants to know: who is this for and what problem does it solve; what is out of scope; how will we know
it works (one number, with a target); what data it uses and how that data could fool us; what simple thing it must
beat; why this approach and not the obvious alternatives; what it costs and how fast it is; what could go wrong; and
what you will drop if you run out of time. The template below has one section per question.

**The primary metric is the most important line in the doc.** Everything else follows from it: the eval harness
(L1.2), the CI gate, the model card, the monitoring. It must be one number that moves when users are better or worse
off, so it has to weigh errors by what they cost (B4.2). For a question-answering assistant, a confident wrong answer
costs more than a refusal: the user acts on it, then debugs. "Accuracy" treats both the same, and so rewards guessing.

**The baseline is what the metric is compared against.** Two kinds matter. A *trivial* baseline (always refuse,
always predict the majority class, return the top search hit) tells you the metric's floor; if your system does not
beat it, it should not ship, however impressive the demo. A *simple* baseline (rules, a classical model, your P7
pipeline) tells you whether the new complexity earns its keep.

**Back-of-envelope numbers come before the build.** Three estimates decide whether a design is viable at all: monthly
cost at the expected volume, p95 latency, and the volume at which a different approach (self-hosting, fine-tuning)
becomes cheaper. They take minutes with a script, and they belong in the doc so a reviewer can check them.

**Scope is the lever you control.** P12 has about 15 hours of project time across L1 and L2. List the tasks with an
hour estimate each, multiply the sum by 1.5 (a convention for the unknowns that every first estimate misses, not a
measured constant), and cut features until it fits. Never cut the eval, the monitoring or the model card; cut product
features instead. The **cut list** says, in advance, what goes first.

> **Bridge:** this is the design doc or RFC you write before adding a service: context, goals and non-goals, the
> design, alternatives considered, capacity planning, risks, rollout. **Where it breaks:** a backend design can be
> made correct by construction ("the endpoint returns the order"). An ML system's quality is a measured distribution:
> some answers will be wrong, and how many is an empirical question. So the doc must name the eval that decides
> whether the system works, and the target is a number on that eval, not a requirement you can meet by design.

**The template.** Thirteen sections, in this order. P12's `DESIGN.md` uses exactly these headings, and the lab's
linter checks them.

| Section | What it must say |
|---|---|
| Summary | One sentence on what it does, and the number that decides whether it ships |
| Problem and users | Who, what they do today, what that costs them |
| Goals and non-goals | What it will do; what it explicitly will not (the **non-goals**) |
| Primary metric and target | The metric, how errors are weighted, the target, the baseline it must beat, guardrails |
| Data and leakage risks | Sources, licence, how the golden set is built, every way eval data could leak (B1.4) |
| Baseline | The trivial and the simple baselines, with their scores or expected scores |
| Approach and alternatives considered | The choice, and why not rules, a classical model, prompting, RAG or fine-tuning (J1.4) |
| Architecture | A diagram: request path, stores, external services, where logging happens |
| Cost and latency estimate | Cost per request, per month, p50/p95 latency, break-even of the alternative, from the script |
| Evaluation plan | Golden set size and slices, scorers, CIs, the CI gate (L1.2) |
| Risks | At least five, each with a mitigation, at least one `[RAI]` |
| Cut list | What you drop first if time runs out, in order |
| Milestones | Dates and the hour budget after the 1.5× multiplier |

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $n_o$ | number of eval questions with outcome $o$ (correct, wrong, refused) | count |
| $c_o$ | cost of outcome $o$ to the user | minutes |
| $\bar{c}$ | mean **error cost** per question | minutes |
| $N$ | requests per day | requests/day |
| $h$ | exact-cache hit rate (I4.4) | in $[0, 1)$ |
| $T_{\text{in}}, T_{\text{out}}$ | input and output tokens per model call | tokens |
| $p_{\text{in}}, p_{\text{out}}$ | API price per million input and output tokens | US$ |
| $C$ | cost of one model call | US$ |
| $M_{\text{api}}$ | API cost per month | US$ |
| $t_0$ | time to first token | s |
| $r$ | generation speed after the first token | tokens/s |
| $F$ | fixed monthly cost of self-hosting (machines plus your time) | US$ |
| $S$ | service time of one request on a self-hosted machine | s |
| $k$ | requests one machine serves at once (slots) | integer |
| $u$ | the highest utilization you plan for at peak | in $(0, 1]$ |
| $f$ | **peak factor**: peak-hour traffic divided by average traffic | ratio |

**Error cost.** Each eval question ends in one outcome $o$; the metric is the average cost:

$$\bar{c} = \frac{1}{n}\sum_{o} n_o\, c_o, \qquad n = \sum_o n_o.$$

With $c_{\text{correct}} = 0$ this is a weighted error rate, in units a product owner understands (minutes of a user's
time). The costs $c_o$ are a product decision: write them in the doc and agree them with whoever owns the product.

**Cost per call and per month** (I4.3). One call costs $C = (T_{\text{in}}\,p_{\text{in}} + T_{\text{out}}\,p_{\text{out}}) / 10^6$.
Cache hits cost nothing, so with 30 days in a month

$$M_{\text{api}} = 30 \cdot N\,(1 - h)\,C.$$

**Latency of one uncached answer** (I4.3): the first token after $t_0$, then $T_{\text{out}} - 1$ more at $r$ tokens a
second:

$$t = t_0 + \frac{T_{\text{out}} - 1}{r}.$$

That gives one number for one request. The doc needs the p50 and p95 over many requests, and $T_{\text{out}}$ and $t_0$
vary from request to request, so the lab simulates many requests (next section) instead of plugging in averages.

**Self-hosting capacity** (Little's law, I4.3). A machine reads the prompt at a prefill speed and generates at a decode
speed, so one request takes $S = T_{\text{in}}/\text{prefill} + T_{\text{out}}/\text{decode}$ seconds. At peak, requests
arrive at $f \cdot N(1 - h) / 86{,}400$ per second; Little's law says the number in flight is that rate times $S$. Each
machine holds $k$ at once, and you plan to fill only a share $u$ of them, so

$$\text{machines} = \left\lceil \frac{f\,N(1 - h)\,S}{86{,}400 \cdot k\,u} \right\rceil.$$

**Break-even** (J1.4). While one machine is enough, self-hosting costs $F$ a month whatever the volume, and the API
costs $30N(1 - h)C$. They are equal at

$$N^* = \frac{F}{30\,(1 - h)\,C}.$$

$F$ must include your own time: a machine nobody maintains is not free. When $N^*$ needs more than one machine, $F$
jumps by one machine's price at each step, and the lab finds the first volume where the cheaper option switches.

## Worked example by hand

**The metric.** Two systems on the same 100 questions, with costs 0 (correct), 10 (wrong) and 2 (refused) minutes:

- A: 80 correct, 15 wrong, 5 refused. Accuracy 0.80; $\bar{c} = (15 \times 10 + 5 \times 2)/100 = 160/100 = 1.60$ minutes.
- B: 70 correct, 5 wrong, 25 refused. Accuracy 0.70; $\bar{c} = (5 \times 10 + 25 \times 2)/100 = 100/100 = 1.00$ minutes.

B is ten points less accurate and costs users 38% less time, because it refuses where A guesses. A doc whose metric
is accuracy would pick A.

**Cost.** 2,000 requests a day, 1,400 input and 40 output tokens per call, \$1.00 and \$5.00 per million tokens
(illustrative tiers from I4.3; VERIFY (as of 2026-12) with your provider), 20% cache hits:

- $C = (1{,}400 \times 1.00 + 40 \times 5.00)/10^6 = (1{,}400 + 200)/10^6 = \$0.0016$.
- Calls a day: $2{,}000 \times (1 - 0.2) = 1{,}600$. A month: $1{,}600 \times 0.0016 \times 30 = \$76.80$.

**Latency** with $t_0 = 0.4$ s and $r = 40$ tokens/s: $0.4 + 39/40 = 0.4 + 0.975 = 1.375$ s for a 40-token answer.

**Break-even.** Each request a day costs $30 \times 0.8 \times 0.0016 = \$0.0384$ a month on the API. A machine at
\$150 a month (illustrative; VERIFY cloud prices): $N^* = 150 / 0.0384 = 3{,}906$ requests a day. Add 4 hours a month
of your time at \$100 an hour, $F = 550$: $N^* = 550 / 0.0384 = 14{,}323$. Counting your time moved the break-even
3.7 times further out.

**Capacity of that machine.** Prefill 1,000 tokens/s and decode 25 tokens/s give $S = 1{,}400/1{,}000 + 40/25 = 1.4 +
1.6 = 3.0$ s. With $k = 4$ slots at $u = 0.7$ it carries $4/3.0 \times 0.7 = 0.933$ requests a second at peak. With
$f = 3$ and 80% of requests reaching the model, that is $0.933 \times 86{,}400 / (0.8 \times 3) = 33{,}600$ requests a
day, so one machine covers both break-even points.

**Scope.** The DocsQA task list sums to 12.5 hours; $12.5 \times 1.5 = 18.75 > 15$. Cutting two tools (2 h) and chat
history (1 h) leaves $9.5 \times 1.5 = 14.25$ hours.

```text
== worked example by hand ==
system A: accuracy 0.80; error cost (15 x 10 + 5 x 2) / 100 = 1.60 min per question
system B: accuracy 0.70; error cost (5 x 10 + 25 x 2) / 100 = 1.00 min per question
B is less accurate but cheaper in user time: it refuses instead of guessing
one call: (1400 x 1.00 + 40 x 5.00) / 1e6 = $0.0016
2,000 requests a day, 20% exact-cache hits -> 1,600 calls x $0.0016 x 30 days = $76.80 a month
latency of one uncached answer: 0.4 s + 39 x (1 / 40) s = 1.375 s
API cost a month per request a day: 30 x 0.8 x 0.0016 = $0.0384
self-host break-even, box only: 150 / 0.0384 = 3,906 requests a day
self-host break-even, box + 4 h ops at $100/h: 550 / 0.0384 = 14,323 requests a day
box service time: 1400 / 1000 + 40 / 25 = 3.0 s; capacity 4 slots / 3.0 s x 0.7 = 0.933 requests/s at peak
one box carries up to 0.933 x 86400 / (0.8 x 3) = 33,600 requests a day (peak = 3 x average)
time budget: 12.5 h of estimates x 1.5 = 18.75 h > 15 h; cut 'two tools' and 'chat history' -> 9.5 x 1.5 = 14.25 h
```

## Key plot

![Monthly cost against requests per day on log-log axes: the API is a straight line, self-hosting is a step function; the API is cheaper at the expected 2,000 a day, and the break-even is 3,906 a day for machines only and 14,323 a day once 4 hours of ops a month are counted](img/l1_1_api_vs_selfhost.png)

The API line rises with volume; self-hosting is flat until one machine is full, then steps up a machine at a time. At
the expected 2,000 requests a day the API is the cheaper option by a factor of two even before your time is counted,
and with your time the crossing point is 7 times the expected volume. This is a cost picture only: it says nothing
about quality, and a small self-hosted model must pass the same eval before the crossing point means anything.

## From scratch in NumPy

**The sizing model.** `Workload` holds what the feature must carry and what the API charges; `SelfHost` holds one
machine's price, measured speeds and slots. Every price is an argument, because prices change. `size()` returns the
numbers the doc's cost section quotes.

**Latency by simulation.** Output length varies: some answers are a line, some a paragraph. The lab draws
$T_{\text{out}}$ from a lognormal with the stated mean (spread 0.6 on the log scale) and $t_0$ from a lognormal with the
stated median (spread 0.3), computes $t$ for each simulated request, and sets cache hits to 0.02 s. The p50 and p95
are percentiles of 100,000 simulated requests. These spreads are assumptions: replace them with the real distribution
of token counts from your P7 or P8 traces (I4.5) when you have them.

*What a lognormal is.* A quantity $X$ is lognormal when $\log X$ is normal with mean $\mu$ and standard deviation
$\sigma$ (the "spread on the log scale"). It is always positive and has a long right tail: a few answers are much
longer than typical, none are negative. Two facts are used below. The median is $e^{\mu}$, because half of $\log X$ lies
below $\mu$ and $e^{x}$ keeps that order. The mean is $e^{\mu + \sigma^2/2}$, larger than the median because the long
tail pulls it up. So median $=$ mean $\times\, e^{-\sigma^2/2}$, which is how the lab turns "mean 40 tokens, spread
0.6" into $\mu = \ln 40 - 0.18$.

```text
== from scratch: sizing the worked example ==
[box only] cost per call $0.001600; API $76.80 a month; latency p50 1.08 s, p95 2.49 s; peak 0.069 requests/s
[box only] self-host: 1 machine(s), $150.00 a month; break-even at 3,906 requests a day
[box + 4 h ops a month] cost per call $0.001600; API $76.80 a month; latency p50 1.08 s, p95 2.49 s; peak 0.069 requests/s
[box + 4 h ops a month] self-host: 1 machine(s), $550.00 a month; break-even at 14,323 requests a day
  2,000 requests a day: API $    76.80; self-host 1 machine(s) $   550.00
 20,000 requests a day: API $   768.00; self-host 1 machine(s) $   550.00
200,000 requests a day: API $ 7,680.00; self-host 6 machine(s) $ 1,300.00
```

Why is the simulated p50 (1.08 s) below the by-hand 1.375 s? Two reasons. The hand calculation used the *mean* output
length, 40 tokens; a lognormal's median is below its mean ($40 \times e^{-0.6^2/2} = 33.4$ tokens), so the typical
answer is shorter than the average one. And 20% of requests are cache hits at 0.02 s, which pulls the median down
further. The p95, 2.49 s, is what goes in the doc's latency target, not the mean.

```text
== latency: what the cache does to p50 and p95 ==
cache hit 0%: p50 1.24 s, p95 2.64 s, API $96.00 a month
cache hit 20%: p50 1.08 s, p95 2.49 s, API $76.80 a month
cache hit 50%: p50 0.02 s, p95 2.20 s, API $48.00 a month
a cache moves the median when hits are common; the p95 is set by the misses until hits pass 95%
```

With half the requests cached, the median request is a cache hit (0.02 s), but the p95 barely moves (2.64 s to
2.20 s): the slow tail is made of misses, and it stays slow until more than 95% of requests hit. A cache is a cost
lever and a median-latency lever, not a tail-latency lever.

**The design doc and the linter.** The lab writes the worked example's design doc to `outputs/l1_1/DESIGN_docsqa.md`,
with every number filled in from `size()`, so the doc and the script cannot disagree. Read it: it is the model for
your `my-work/P12/DESIGN.md`. The DocsQA example is a cited assistant over the PostgreSQL docs, grown from P7, with
error cost as its primary metric (target at most 1.0 minute, below the always-refuse baseline's 1.5, with guardrails on
the wrong-answer rate and a pass-rate floor). `lint_design_doc()` then checks twelve things a reviewer asks: all 13
sections, a metric with a number, a target and a baseline, a named leakage risk, a baseline with a number, at least
three approaches weighed, cost in dollars and a p95, a golden set of at least 50 cases, five mitigated risks, an
`[RAI]` risk, a cut list of three, no TBDs, and a length of 2–4 pages.

```text
== design doc: the worked example and a weak draft, linted ==
wrote outputs/l1_1/DESIGN_docsqa.md (976 words)
[worked example] 12/12 checks pass
[weak draft] 0/12 checks pass
    FAIL all sections present (missing: ['Goals and non-goals', 'Data and leakage risks', 'Baseline', 'Architecture', 'Cost and latency estimate', 'Cut list', 'Milestones'])
    FAIL metric has a number, a target and a baseline (say: metric, target, baseline)
    FAIL data section names a leakage risk
    FAIL baseline has a number (give the baseline's score or expected score)
    FAIL approach weighs at least 3 options (J1.4) (named: ['rag', 'fine-tun'])
    FAIL cost in $ and a p95 latency
    FAIL golden set of at least 50 cases (sizes found: [])
    FAIL at least 5 risks, each with a mitigation (1 of 2 rows mitigated)
    FAIL at least one [RAI] risk (0 found)
    FAIL cut list has at least 3 items (0 items)
    FAIL no TBD / TODO (2 found)
    FAIL 600 to 2,500 words (2-4 pages) (82 words)
```

The weak draft is the doc most first projects start from: "accuracy, we want it high", "use RAG, maybe fine-tune
later", "test it on some questions". It fails every check. A linter cannot tell you whether the doc is *right*: a doc
can pass all twelve checks with a bad metric. It only tells you the doc is complete enough to be reviewed. Run it on
your own draft:

```text
uv run python labs/L/l1_1_scoping_design_doc.py lint my-work/P12/DESIGN.md
uv run python labs/L/l1_1_scoping_design_doc.py size --requests-per-day 500 --in-tokens 2200 --out-tokens 120 ...
```

## With scipy

The simulation is checked against exact quantiles. With no cache and $t_0$ fixed, latency is an increasing function of
$T_{\text{out}}$, so the $q$-quantile of latency is that function applied to the $q$-quantile of the lognormal, which
`scipy.stats.lognorm.ppf` gives exactly. (Why: if 95% of requests have $T_{\text{out}}$ below some value $v$, and longer
outputs always take longer, then exactly those 95% have latency below $t(v)$.)

```text
== with scipy: the simulation against exact quantiles ==
p50: simulated 1.2082 s, exact 1.2103 s
p95: simulated 2.6056 s, exact 2.6160 s
mean output tokens: simulated 39.98, scipy 40.00
matches scipy: OK
```

The two agree to within 0.4%, the Monte Carlo noise of 100,000 draws.

## In practice

- **When to use it:** before any ML project longer than a few days, and before P12's first line of code. Write it in
  an afternoon; ask for a review (`Review my-work/P12/DESIGN.md`) before you build. Changing the metric after the eval
  harness exists is expensive.
- **Failure modes:**
  - *A metric nobody can compute.* "User satisfaction" or "helpfulness" with no eval behind it. Notice it when you
    cannot say which file and which function produce the number. Replace it with an offline metric you can compute
    now and an online signal you will collect later (L2.1).
  - *A metric that rewards the wrong behaviour.* Accuracy for an assistant where a wrong answer is costly rewards
    guessing (system A above). Notice it when the "best" system refuses nothing.
  - *No trivial baseline.* Without "always refuse" or "majority class", a 70% pass rate sounds good. In L1.2 the
    always-refuse baseline beats both toy systems on error cost.
  - *Estimates from averages.* Mean latency hides the tail, and the mean output length is not the typical one. Quote
    p95, from measured distributions where you have them.
  - *Free self-hosting.* A break-even without your own time in $F$ is wrong by a factor of 3–4 in the example.
  - *Scope that does not fit.* The doc lists eight features and 15 hours. Notice it when the milestone plan has no
    slack; apply the 1.5× rule and cut product, never the eval.
  - *Leakage in the doc's own plan.* Tuning on the test split, few-shot examples copied from the golden set, a docs
    version that changes under the labels. Name each and its mitigation.
- **Defaults that work:**
  - One primary metric with costs per outcome, a target, the baseline it must beat, and one or two guardrails
    (a wrong-answer rate, a pass-rate floor, p95 latency, cost per request).
  - Two baselines: one trivial, one simple.
  - Sizing from measured numbers (tokens and timings from your own traces), prices as arguments marked VERIFY.
  - Five or more risks with a mitigation each, at least one `[RAI]` (personal data, a fairness slice, prompt
    injection), and a cut list in priority order.
  - The hour budget times 1.5, then cut.

## Exercises

Save your work to `my-work/L/l1_1_scoping_design_doc.md` (and `.py`) and ask for a review.

1. **By hand:** A triage assistant labels incoming support tickets as `bug`, `billing` or `question`, and a wrong label
   sends the ticket to the wrong team (cost: 30 minutes of delay); "unsure" sends it to a human triager (cost: 3
   minutes of their time). On 200 tickets, system P is right on 170, wrong on 24 and unsure on 6; system Q is right on
   156, wrong on 8 and unsure on 36. (a) Compute accuracy and error cost for both, and for a baseline that always says
   "unsure". (b) The assistant handles 5,000 tickets a day, with 900 input and 15 output tokens per call, no cache, at
   \$0.25 and \$1.25 per million tokens. Compute the monthly API cost. (c) A self-hosted classifier costs \$120 a month
   plus 3 hours a month of your time at \$80. Compute the break-even volume, and say whether it is reached. (d) Which
   system would you put in the design doc as the one to beat, and why?
2. **Code:** Copy the sizing model into `my-work/L/l1_1_scoping_design_doc.py`. (a) Add model routing (I4.3): a small
   model answers first and a share $e$ is escalated to the large one, so a call costs $C_s + eC_\ell$; print the monthly
   cost for $e$ = 0.1, 0.3 and 0.6 for the DocsQA workload with a small model at a quarter of the price. (b) Write a
   sensitivity table: change each input of the DocsQA workload by −50% and +50%, one at a time, and print the monthly
   cost and the p95 for each. Which two inputs move cost most, and which move p95 most? (c) Run the sizing for your own
   P12 workload and paste the output into your design doc.
3. **Think:** A teammate proposes this capstone: "An AI agent that triages GitHub issues for any repository: labels
   them, writes a first reply, finds duplicates, and fine-tunes itself on maintainers' feedback." You have 15 hours.
   Scope it into a project you could finish and defend: the one-sentence problem, the users, three non-goals, the
   primary metric with costs per outcome, both baselines, the approach with the J1.4 reasoning for not fine-tuning
   (or for fine-tuning), the top three risks, and a cut list.

## Takeaways

1. A design doc fixes the decisions that are expensive to change later: the problem, the non-goals, the metric, the
   data, the baseline, the approach, the cost, the risks and the cut list.
2. The primary metric weighs outcomes by their cost to the user; accuracy rewards guessing when a wrong answer costs
   more than a refusal (1.60 against 1.00 minutes in the example).
3. Always state a trivial baseline (always refuse, majority class) and a simple one; a system that does not beat the
   trivial one on the primary metric does not ship.
4. Size before you build: cost per call and per month, p95 latency from a distribution, and the break-even of the
   alternative with your own time counted (3,906 against 14,323 requests a day).
5. Fit the scope to the time with the 1.5× rule and a cut list; cut product features, never the eval, the monitoring
   or the model card.

**What builds on this:** [L1.2](l1_2_eval_harness_first.md) (the harness that computes this metric, and the CI gate
on it); [L2.1](l2_1_deploy_monitor_document.md) (the cost report from real usage, and the model card); [L2.2](l2_2_ml_system_design.md)
(the same questions, asked out loud in a system-design interview); P12 M1 (your design doc).
