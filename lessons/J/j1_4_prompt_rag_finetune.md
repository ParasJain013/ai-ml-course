# J1.4 Prompt versus RAG versus fine-tune

**Core** · Part J, week J1 (course week 28) · ~1.5 h · Lab:
[`labs/J/j1_4_prompt_rag_finetune.py`](../../labs/J/j1_4_prompt_rag_finetune.py)

## Why it matters

"Should we fine-tune?" comes up in almost every applied LLM project, and in interviews. The usual answers are slogans:
"fine-tuning is for style, RAG is for knowledge", "always start with prompting". The slogans are not wrong, but they
do not settle a real case, because the real question has numbers in it: how good is each option on *this* task's eval
set, with what uncertainty, at what cost per request, at what latency, and at what volume does a one-off training
cost pay for itself. This lesson measures five ways to solve one task on the laptop, prices them, finds the Pareto
front and the break-even volume, and ends with a decision framework you can reuse in P9, the CP5 defence and the
capstone design doc.

## Prerequisite check

- Can you build zero-shot and few-shot prompts and parse a model's answer into a label? If not, revisit
  [I1.2](../I/i1_2_prompting.md) and [I1.3](../I/i1_3_structured_output.md).
- Do you know what a RAG pipeline retrieves and why? If not, revisit [I2.3](../I/i2_3_rag_pipeline.md).
- Can you compute a bootstrap confidence interval for an accuracy? If not, revisit
  [A6.2](../A/a6_2_confidence_intervals_bootstrap.md).
- Can you price a request from its input and output tokens? If not, revisit [I4.3](../I/i4_3_cost_latency.md).
- Have you run J1.3's lab? This lab uses the LoRA adapter it saves. If not, run
  [J1.3](j1_3_lora_qlora.md)'s lab first.

## Intuition

**Two things a model can lack, three places to put them.** A pretrained instruct model lacks two kinds of things
for your task:

- **Knowledge:** facts it never saw or that changed since training: this week's refund policy, your product catalogue,
  a customer's order history. Knowledge goes in the *prompt*, retrieved at request time: **RAG** (I2.3). Retrieval
  can be updated in seconds and you can show the source.
- **Behaviour:** a label set, an output format, a tone, a decision rule that you can *demonstrate* with examples but
  struggle to describe. Behaviour can go in the *prompt* (instructions and few-shot examples) or in the *weights*
  (**fine-tuning**, J1.3).

When the behaviour is in the prompt, you pay for it on every request: a few-shot prompt can be ten times longer than
the question. When it is in the weights, you pay once to train (plus a retrain whenever the behaviour changes), and
each request is short. So fine-tuning is a fixed cost traded for a smaller per-request cost, and whether it pays
depends on volume.

> **Bridge:** this is the build-time versus runtime trade-off you already know. Few-shot prompting is interpreting a
> config on every request; fine-tuning is compiling it in. RAG is a database lookup: data that changes goes in a
> store you query, not in the binary. **Where it breaks:** a compiled binary does exactly what the config said; a
> fine-tune learns the behaviour only approximately and can lose other abilities (J1.3's forgetting). And you
> cannot "diff" what the weights learned: the eval set is the only spec you can check.

**Measure before you argue.** Each option gets a point on a chart: accuracy (with a confidence interval) against
cost per 1,000 requests. An option is **dominated** if another option is at least as accurate and cheaper. The
options that are not dominated form the **Pareto front**: the only ones worth discussing. Which point on the front to
pick depends on the business: how much one extra point of accuracy is worth.

**The break-even volume.** Option $b$ (a fine-tune) has a one-off cost $F$ and a per-request cost $c_b$; option $a$
(few-shot) has no fixed cost and per-request cost $c_a > c_b$. After $N$ requests the totals are $N c_a$ and
$F + N c_b$; they are equal at

$$N^* = \frac{F}{c_a - c_b}.$$

Above $N^*$ the fine-tune is cheaper, if its quality is at least as good. Below, it is not, however elegant.

## The math

**Symbols**

| Symbol | Meaning |
|---|---|
| $t_{\text{in}}, t_{\text{out}}$ | mean input and output tokens per request, measured |
| $p_{\text{in}}, p_{\text{out}}$ | API price per million input and output tokens (US\$) |
| $c$ | cost per request (US\$); $1000c$ is the cost per 1,000 requests |
| $h$ | price of a self-hosted machine per hour (US\$) |
| $\tau$ | measured throughput, requests per hour, of that machine |
| $F$ | one-off cost of an option: training runs, eval runs (US\$) |
| $N$ | number of requests over the period you are deciding for |
| $N^*$ | break-even volume |
| $\hat{p}$ | accuracy on the eval set, $n$ items |

**Cost per request.** On a per-token API:

$$c_{\text{api}} = \frac{t_{\text{in}}\,p_{\text{in}} + t_{\text{out}}\,p_{\text{out}}}{10^6}.$$

Self-hosted, on a machine you pay for by the hour and keep busy:

$$c_{\text{self}} = \frac{h}{\tau}, \qquad \tau = \frac{3600}{\text{seconds per request}}.$$

Self-hosted cost assumes the machine is busy. An idle machine still costs $h$ per hour, so at low volume the real
cost per request is $h \times \text{hours} / N$, much higher. Batching requests (J2.1) raises $\tau$.

**Total cost and break-even.** Over $N$ requests, an option costs $F + Nc$. Two options cross at
$N^* = (F_b - F_a)/(c_a - c_b)$; with $F_a = 0$, $N^* = F_b/(c_a - c_b)$. If $c_b \ge c_a$ they never cross: the
option with the fixed cost is never cheaper.

**Quality with uncertainty.** $\hat{p}$ on $n$ items has a standard error of about $\sqrt{\hat{p}(1-\hat{p})/n}$
(A6.2): with $n = 60$ and $\hat{p} = 0.8$, about $0.05$, so a 95% interval is roughly $\pm 0.10$. The bootstrap
interval resamples the $n$ items with replacement and takes the 2.5th and 97.5th percentiles of the resampled
accuracies. To compare two options, bootstrap the *paired* difference: resample items once and compute both options'
accuracies on the same resample, because items that are hard for one option are usually hard for the other, and
pairing removes that shared variation.

**The Pareto front.** Sort the options by cost, cheapest first. Walk the list and keep an option only if it is more
accurate than every cheaper one kept so far. The kept options are the front.

## Worked example by hand

A classifier gets 2,000 requests a day. Few-shot prompting uses 600 input tokens; a fine-tuned model needs only 80
(no examples, no label descriptions). Both output 5 tokens. Prices: \$0.25 per million input tokens, \$1.25 per
million output tokens (illustrative; VERIFY (as of 2026-12) any real price). The fine-tune costs \$20 once.

1. Few-shot: $c_a = (600 \times 0.25 + 5 \times 1.25)/10^6 = (150 + 6.25)/10^6 = \$0.00015625$ per request,
   \$0.156 per 1,000.
2. Fine-tuned: $c_b = (80 \times 0.25 + 5 \times 1.25)/10^6 = (20 + 6.25)/10^6 = \$0.00002625$, \$0.026 per 1,000.
3. Break-even: $N^* = 20 / (0.00015625 - 0.00002625) = 20 / 0.00013 = 153{,}846$ requests: 77 days at 2,000 a day.
4. Self-hosted instead: a \$0.20/hour machine that answers 2 requests a second ($\tau = 7200$ per hour) costs
   $0.20/7200 = \$0.0000278$ per request, \$0.028 per 1,000, if it is kept busy. At 2,000 requests a day it is busy
   for 17 minutes a day and idle the rest: paying for 24 hours costs \$4.80 a day, \$2.40 per 1,000 requests.

So at this volume the fine-tune pays for itself in about 11 weeks on an API, if it is at least as accurate; and a
dedicated self-hosted box is the most expensive option of all unless it is shared or the volume grows.

```text
== worked example by hand ==
few-shot: (600 x 0.25 + 5 x 1.25) / 1e6 = $0.00015625 per request = $0.1562 per 1,000
fine-tuned, short prompt: (80 x 0.25 + 5 x 1.25) / 1e6 = $0.00002625 per request = $0.0263 per 1,000
fixed cost of the fine-tune $20: break-even N* = 20 / (0.00015625 - 0.00002625) = 153,846 requests
at 2,000 requests a day that is 77 days
self-hosted: a $0.20/hour box serving 2 requests/s costs 0.20 / (2 x 3600) x 1000 = $0.0278 per 1,000 (if it is kept busy)
```

## Key plot

![Accuracy with 95% bootstrap intervals against US$ per 1,000 requests, log scale, for five options on 60 held-out banking messages, with the option on the Pareto front ringed](img/j1_4_quality_vs_cost.png)

TF-IDF and logistic regression (top left) is as accurate as the best LLM option and over a hundred times cheaper, so
it is alone on the Pareto front. Among the LLM options, the fine-tune (top middle) dominates: as accurate as anything,
and the cheapest LLM option because its prompt is short. The prompted options sit at the right, more expensive and
less accurate; zero-shot is near zero. The error bars are wide (60 eval items): the two 0.95 options cannot be told
apart, but the fine-tune and few-shot can. The x positions are illustrative prices, not quotes: the ranking by cost
follows from the token counts, which are measured.

## The lab: five options, one eval set

**The task.** Classify a banking customer's message into one of the six intents from I1.2 (Banking77). 240 labelled
training messages (40 per intent), 60 held-out eval messages (10 per intent), never used for any choice.

```text
== data: one task, five ways to solve it ==
240 labelled training messages, 60 held-out eval messages, 6 intents
```

**Option 1: no LLM.** TF-IDF and logistic regression (B2.1), trained on the 240 messages. Every LLM option must beat
it, or explain why it is worth more.

```text
== option 1: TF-IDF + logistic regression ==
accuracy 0.950
~ 1.34 ms per request
```

**Options 2–4: one small instruct model (SmolLM2-135M-Instruct), three prompts.** All use one system prompt that
names the six intents with a one-line description each and asks for the name only.

- *Zero-shot:* the system prompt and the message.
- *Few-shot:* plus one fixed example per intent, as earlier user and assistant turns.
- *RAG examples:* plus the $k = 6$ most similar labelled training messages, retrieved by TF-IDF cosine for each
  request. This is RAG over labelled examples rather than over documents: the same pipeline (I2.3), retrieving
  demonstrations instead of facts.

One function, `parse`, maps every output to a label: the exact name, or the one name it contains; anything else is
unparseable and counted wrong.

```text
== options 2-4: zero-shot, few-shot and retrieved examples (RAG) on one small model ==
zero-shot     accuracy 0.033, 157 tokens in, 10.0 out per request; unparseable 57
few-shot      accuracy 0.450, 355 tokens in, 5.6 out per request; unparseable 9
RAG examples  accuracy 0.817, 324 tokens in, 6.4 out per request; unparseable 2
RAG for 'Could you send me and up date on the arrival of my card?': retrieved labels ['card_arrival', 'card_arrival', 'lost_or_stolen_card', 'card_arrival', 'exchange_rate', 'lost_or_stolen_card']
```

**Option 5: the same model with J1.3's LoRA adapter**, merged, with J1.3's short system prompt and no examples.

```text
== option 5: the same model with J1.3's LoRA adapter ==
adapter from J1.3: 32 steps x 8 examples of the same 240 training messages, system prompt 'Banking intent classifier.'
~ it took 83 s to train on cpu
fine-tuned    accuracy 0.950, 32 tokens in, 6.6 out per request; unparseable 1
```

## Quality, cost and the decision

**Accuracy with 95% bootstrap intervals**, and the paired difference between the fine-tune and few-shot:

```text
== quality: accuracy with 95% bootstrap intervals ==
TF-IDF + LR   0.950  [0.883, 1.000]
zero-shot     0.033  [0.000, 0.083]
few-shot      0.450  [0.317, 0.583]
RAG examples  0.817  [0.717, 0.917]
fine-tuned    0.950  [0.883, 1.000]
fine-tuned minus few-shot, paired: +0.500  [+0.367, +0.633]
fine-tuned minus TF-IDF + LR, paired: +0.000  [-0.083, +0.083]
```

Option by option:

- **Zero-shot (0.033):** a 135M-parameter model told "answer with the intent name only" mostly ignores the
  instruction: 57 of 60 outputs run to the 10-token cap without a label in them. A larger model (P9's 0.5B, or an API
  model) does far better zero-shot; small models need examples or training.
- **Few-shot (0.450):** one example per intent teaches the format (only 9 unparseable) but not the distinctions.
- **RAG examples (0.817):** retrieving the 6 most similar labelled messages helps a lot. For the card-arrival message
  above, three of the six neighbours are `card_arrival`: the model mostly has to copy the majority label of close
  neighbours, which is k-nearest neighbours (B2.3) with an LLM as the voter.
- **Fine-tuned (0.950)** and **TF-IDF + LR (0.950):** the same score. The paired difference between them is exactly
  0 with an interval of $[-0.083, +0.083]$: no evidence either way. The paired difference between the fine-tune and
  few-shot, $+0.50$ $[+0.37, +0.63]$, excludes 0 by a wide margin.

The fine-tune beat every prompted option, which is the usual pattern when a small model must learn a fixed label set.
But a classical model trained on the same 240 messages matched it. Six intents with distinctive words ("exchange
rate", "top up", "ATM") are an easy task for a bag of words. With 77 intents, paraphrases and fewer examples per
intent, the gap usually opens up; P9 is where you find out. Add TF-IDF + LR to P9 as an extra option: it costs ten
minutes.

**Cost per 1,000 requests** from the measured tokens and latencies:

```text
== cost per 1,000 requests ==
option        tokens in  p50 s  p95 s  API $/1k self-host $/1k
~ TF-IDF + LR           0  0.001  0.001    0.0000         0.0001
~ zero-shot           157  0.684  0.733    0.0516         0.0380
~ few-shot            355  0.822  0.874    0.0956         0.0457
~ RAG examples        324  0.760  0.947    0.0890         0.0422
~ fine-tuned           32  0.263  0.411    0.0161         0.0146
~ fine-tune fixed cost: 83 s of training x 4 (train + evals) at $0.2/h = $0.0184
tokens in per request: few-shot 355 vs fine-tuned 32 (11.2x): the prompt carries what the weights do not
```

The rows sit on `~` lines because they share a line with the latencies, which vary by machine and run; the API column
itself follows from the token counts alone and does not vary. The fine-tune's prompt is 32 tokens against 355 for
few-shot (11.2× shorter), so it costs \$0.016 per 1,000 requests against \$0.096. (Pricing the fine-tune at the same
per-token rate assumes someone hosts it at the base model's price; providers that host fine-tuned models often charge
more per token, VERIFY (as of 2026-12).) The fine-tune is also about 3× faster at the median (0.26 s against 0.82 s on
this laptop), because prefilling a 355-token prompt costs more than generating 6 tokens (I4.3).
Self-hosted costs here assume a \$0.20/hour CPU box kept busy, one request at a time. TF-IDF costs a hundredth of a
cent per 1,000 requests, because it answers in about a millisecond.

The fine-tune's fixed cost in this lab is tiny: 83 s of CPU training, counted four times (one training run and three
eval runs) at \$0.20/hour, \$0.018. A real P9 fine-tune costs more: an hour of GPU time, several configurations, the
evals, and above all engineer time. The lab uses \$20 as a stand-in.

**Break-even and the Pareto front:**

```text
== break-even volume and the Pareto front ==
API pricing, per request: few-shot $0.00009562, fine-tuned $0.00001612
~ break-even with this lab's fixed cost ($0.0184): 231 requests
break-even with a P9-size fixed cost ($20): 251,572 requests
Pareto front (API prices; TF-IDF self-hosted): ['TF-IDF + LR']
Pareto front of the LLM options only: ['fine-tuned']
```

With the lab's \$0.018, the fine-tune pays for itself after 231 requests. With a P9-size \$20, it needs 251,572
requests to break even against few-shot at these prices: about 4 months at 2,000 requests a day, or one week at a
million a month. Both cases assume equal or better quality, which holds here (+0.50).

The two Pareto fronts give the decision for this task:

1. If a classical model is acceptable (a fixed label set, no explanations needed), ship TF-IDF + LR: same accuracy,
   millisecond latency, almost no cost, nothing to retrain on a GPU.
2. If it must be an LLM (the same model also has to write replies, or the label set will grow and the classical
   model starts to fail), the fine-tune dominates the prompted options on quality, cost and latency, provided the
   volume passes break-even and someone owns retraining.
3. Prompting alone is not on either front for this model. It would still be the right *first* step if there were no
   labelled data: few-shot needs 6 examples, the fine-tune and TF-IDF needed 240.

**Your numbers.** The lab ends with `MY_OPTIONS`, empty until P9 M2. Then put in your P9 options (accuracy, interval,
cost per 1,000) and P7's RAG cost from I4.3, and rerun the cell for your own front.

## The decision framework

The lab's `recommend()` encodes it; here it is in words, in order.

1. **Is there a spec and an eval set?** If not, stop. Write them (I1.2, I2.4). Without an eval set, no option can be
   compared with another, and "the fine-tune feels better" decides.
2. **Baselines:** the best prompt you can write, tuned on a dev split, scored on the eval set. Cheap to try, and
   often enough. If the task is classification and you have a hundred or more labelled examples, also a classical
   model (TF-IDF + logistic regression, B2.1): in this lab it matched the fine-tune.
3. **Missing knowledge → RAG.** If answers need facts the model does not have, retrieve them. Especially if the facts
   change often: a fine-tune would be stale the day after training, and retraining is slow. Fine-tuning is a poor way
   to add facts: models memorize them unreliably and cannot cite them.
4. **Missing behaviour or format → examples first, then fine-tune.** Few-shot or retrieved examples cost nothing to
   try. Fine-tune when (a) the gap on the eval set persists, (b) you have a few hundred or more good labelled
   examples, and (c) volume or a latency budget makes a long prompt expensive, or you need a small model you host
   yourself (privacy, cost, offline).
5. **They combine.** A fine-tuned model can still use RAG: the fine-tune teaches the format and how to use retrieved
   context, retrieval supplies the facts.

**What changes the answer:**

- *Volume:* below the break-even volume, prompting; above, a fine-tune (if quality holds).
- *Latency budget:* long prompts are slow to prefill (I4.3); a fine-tuned small model with a short prompt is fast.
- *Privacy:* data that may not leave your network rules out a hosted API and favours a self-hosted model, prompted or
  fine-tuned.
- *How often the knowledge or labels change:* weekly changes favour RAG and prompts; a fine-tune must be retrained
  and re-evaluated each time.
- *Who maintains it:* a fine-tune is a model to version (J1.2), monitor (J2.2) and retrain when the base model is
  upgraded. A prompt is a string in a repository. Count engineer time in $F$.

## In practice

- **When to use it:** every time someone proposes a fine-tune, and in any design doc that picks a model.
- **Failure modes:**
  - *Unfair baselines:* the fine-tune was tuned for a week, the prompt for ten minutes. Tune every option on the same
    dev split.
  - *Eval leakage:* few-shot examples or retrieval drawn from the eval set, or prompt tweaks scored on it. Draw
    examples from the training split only.
  - *Overlapping intervals read as a ranking:* with 60 items, intervals are about ±0.1 wide. Use the paired
    difference, and more eval items, before declaring a winner.
  - *Self-hosting priced as if always busy:* the formula assumes full utilization. Price the hours you pay for.
  - *Forgetting the fixed costs that recur:* every base-model upgrade or label change means retraining and
    re-evaluating. A "one-off" cost that recurs every quarter is a running cost.
  - *Comparing on a different metric than the business cares about:* accuracy when a wrong "lost or stolen card" is
    far worse than a wrong "exchange rate"; weight the errors or report per-class recall.
- **Defaults that work:** a frozen eval set of a few hundred items, bootstrap intervals on everything, paired
  differences for the decision, cost per 1,000 requests from measured tokens and latencies, and a stated volume.

## Exercises

Save your work to `my-work/J/j1_4_prompt_rag_finetune.md` (and `.py`) and ask for a review.

1. **By hand:** An extraction service gets 50,000 requests a month. A large API model with a 1,200-token prompt
   (instructions plus 5 examples) and 150 output tokens scores 0.91 exact match; prices \$1.00 and \$4.00 per million
   input and output tokens (illustrative). A QLoRA fine-tune of a 1.5B model scores 0.90, self-hosted on a GPU at
   \$0.60/hour that processes 3 requests per second when busy; training and evals cost \$40 of GPU time plus 2 days
   of engineer time at \$600 a day. (a) Cost per 1,000 requests for each, with the GPU kept busy. (b) The break-even
   volume, with and without the engineer time. (c) The GPU is needed 24/7 for latency; what is the real monthly cost
   of the self-hosted option at this volume, and at what monthly volume would the always-on GPU match the API?
2. **Code:** Extend the lab. (a) Run the RAG-examples option with $k = 2, 6, 12$ and plot accuracy and mean input
   tokens against $k$. (b) Add a sixth option: the fine-tuned model *plus* the $k = 6$ retrieved examples in its
   prompt. Does it help, hurt, or neither, and why might that be? (c) Compute the paired bootstrap interval for every
   pair of options and print which differences are significant at 95%.
3. **Think:** A legal team wants a model that answers questions about the company's 400 internal policies, which are
   revised about once a month, in a fixed answer format with a citation. Someone proposes fine-tuning on the
   policies. Write the half-page decision memo: what you would build, in which order, what you would measure, and
   what result would make you change course.

## Takeaways

1. Knowledge that changes goes in the prompt via retrieval; a behaviour or format you can demonstrate can go in the
   prompt (examples) or in the weights (fine-tune); without a spec and an eval set, do neither yet.
2. Fine-tuning trades a fixed cost for a shorter prompt; break-even $N^* = F/(c_a - c_b)$, and it only counts if
   quality is at least as good.
3. Cost per request: $(t_{\text{in}}p_{\text{in}} + t_{\text{out}}p_{\text{out}})/10^6$ on an API, $h/\tau$
   self-hosted when busy; an idle machine costs the same per hour.
4. Report quality with bootstrap intervals and decide on paired differences; with 60 items, ±0.1 is normal.
5. Only the Pareto front is worth discussing; the choice on it depends on what accuracy is worth to the business.
6. In the lab the LoRA fine-tune beat every prompt (0.95 against 0.45 few-shot) and tied a TF-IDF classifier that
   costs almost nothing: always include the boring baseline.

**What builds on this:** P9 (the same comparison, done properly on a GPU), CP5 (defending the decision), J2.1
(serving the chosen option), L1.1 (the capstone design doc's model choice).
