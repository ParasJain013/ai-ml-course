# P12 reference notes and rubric

Brief: [`projects/P12/BRIEF.md`](../../../projects/P12/BRIEF.md). These notes are for the reviewer. The learner chooses
the capstone, so there is no reference system and no single right number. The review checks that the decisions were
made in the right order (doc, then golden set and harness, then system), that every claim has a number with an
interval next to a baseline, and that the deployment is something a team could operate. The reference numbers below
come from real runs of course code (the L1.1 and L1.2 labs and answer keys, I4.3, J2.3); use them for plausibility, not
equality.

## What a strong submission looks like

**M1, the design doc.**
- One sentence a hiring manager understands ("a cited assistant that answers questions about X's docs and says when it
  does not know"), one user, and non-goals that actually remove work (no multi-turn chat, one docs version, no live
  data).
- A primary metric with a cost per outcome, written down and justified: for an assistant, a wrong answer costs several
  times a refusal (L1.1 used 10 and 2 minutes). Accuracy as the primary metric for an assistant that can refuse is a
  red flag (L1.1's systems A and B: 0.80 accuracy at 1.60 minutes against 0.70 at 1.00).
- A trivial baseline with its value computed in the doc: always refuse scores $(\text{answerable share}) \times
  c_{\text{refused}}$, for example $(45 \times 2)/60 = 1.5$ minutes. A target below it, with a guardrail floor so that
  refusing everything cannot meet the target.
- Sizing from the L1.1 script with measured inputs where they exist (token counts from P7 or P8 traces). Plausible
  ranges at the course's illustrative prices (\$1/\$5 per million tokens, VERIFY): \$0.001–0.004 per RAG request
  (I4.3 measured \$0.0016 for a 1,400-in, 40-out call and \$0.0036 with a hosted reranker), so tens of dollars a month
  at a few thousand requests a day. Self-hosting break-even far above the expected volume once ops time is counted
  (3,906 against 14,323 requests a day in L1.1).
- The J1.4 argument in numbers: knowledge that changes goes in retrieval; fine-tuning only with a behaviour the prompt
  cannot hold and a volume above break-even.
- Five or more risks with real mitigations, including prompt injection and personal data in questions or logs.
- A cut list ordered by what can go without breaking the eval, the monitoring or the model card.

**M2, golden set, harness and first version.**
- 50–80 cases, 10–20 adversarial or out of scope, every case tagged; a `GoldenCase`-style model that rejects
  inconsistent labels; JSONL with sorted keys and a version hash in every report; a seeded dev/test split stratified by
  slice.
- The harness tested on the baselines first: the trivial baseline scores 0 or 1 exactly on the slices where it must.
- Intervals of the right size. At $n = 50$ and $p \approx 0.7$ a pass-rate CI is about ±0.13; a slice of 10 cases is
  about ±0.3; a slice of 5 at 0 of 5 has a bootstrap interval of $[0, 0]$ and a Wilson interval of $[0, 0.43]$. A
  submission whose CIs are much narrower than this has a bug (often resampling per slice with too few cases, or
  bootstrapping outputs instead of cases).
- Paired comparisons for decisions. In L1.2, v2 against v1 was +0.189 $[+0.075, +0.321]$ (11 wins, 1 loss): real. A
  refusal-threshold tweak was −0.019 $[-0.094, +0.038]$: noise. A strong submission treats changes like the second one
  as undecided and reads the flipped cases.
- The baselines' numbers next to the system's, honestly. In L1.2 the always-refuse baseline (error cost 1.70) beat
  keyword_v2 (2.23) and the system did not ship by its own metric. A learner who reports "my first version does not
  beat the trivial baseline yet" has understood the metric; one who switches to accuracy to make it look better has not.
- An LLM judge, if used, with kappa against at least 30 of the learner's own labels and a bias check. I2.4's local
  135M/360M models had kappa near 0; a strong submission either shows a judge with kappa of roughly 0.6 or more on its
  own labels, or drops the judge for deterministic checks.
- Error analysis grouped by the stage that failed and sorted by cost, with one category picked. In L1.2 the answer
  step held 60 of 118 minutes of error cost; fixing only that step (L1.2 exercise 2, keyword_v3) moved pass rate by
  +0.113 $[+0.038, +0.208]$ and error cost by −1.13 $[-2.08, -0.38]$ with no case lost, and still did not prove it beat
  always-refuse ($-0.60$, $[-1.36, +0.34]$).

**M3, deployed, monitored, documented.**
- The fix from M2 with a paired CI on the primary metric overall and on the targeted slice.
- A CI workflow with the gate as a required check, the LLM part cached and capped (J2.3: a 20–50 case subset per pull
  request, the full suite nightly), and one deliberately bad pull request shown blocked. A zero-tolerance rule on the
  injection slice: in L1.2 exercise 2 an "obedient" candidate that followed three injections passed the average-based
  gate (pass 0.660, error cost +0.56, not significant) and was caught only by the per-case rule.
- At least 10 injection cases with the success count before and after mitigations; indirect injection through
  retrieved documents if the system retrieves.
- A deployment a team could run: health check, rate limit or key, spend cap, rollback tested once, smoke test after
  each deploy; the image built in CI from a pinned lockfile.
- Logs with a prompt hash instead of text, a dashboard with the four RED-style numbers plus a quality signal, and alert
  thresholds with a reason for each.
- A model card generated from the latest harness report (so its numbers cannot drift), with per-slice results and CIs,
  failure modes from the error analysis, and `[RAI]` notes.
- A cost report from at least 300 requests that compares measured cost and p50/p95 with the design doc's estimates and
  explains the gaps (typically: longer outputs than assumed, a lower cache hit rate on real traffic, time to first
  token growing with prompt length).

**Due, README and demo.** A first screen with the sentence, the headline number next to the baseline with its CI, and
one run command; a demo with three requests against the live endpoint including an injection attempt.

## Reference approach and expected numbers

There is no reference implementation: the reference is the set of course labs P12 assembles. Plausibility checks from
real runs:

| Quantity | Reference value (source) | What to check |
|---|---|---|
| Cost per RAG call, 1,400 in / 40 out at \$1/\$5 | \$0.0016 (L1.1, I4.3) | order of magnitude; input dominates |
| Monthly API cost, 2,000 requests a day, 20% cached | \$76.80 (L1.1) | the learner's own volume and cache rate |
| Simulated p50 / p95, $t_0$ 0.4 s, 40 tokens/s, 20% cached | 1.08 s / 2.49 s (L1.1) | p95 quoted, not the mean |
| Self-hosting break-even with 4 h of ops a month | 14,323 requests a day (L1.1) | ops time counted |
| Pass-rate CI half-width, $n = 50$, $p = 0.7$ | ±0.127 (L1.2) | CIs not narrower than this |
| Always-refuse error cost on 45 answerable of 53 cases (costs 0/2/10) | 1.70 minutes (L1.2) | trivial baseline computed and reported |
| Runner without retries at 15% transient failures | 6 of 53 cases lost (L1.2) | errors counted apart from wrong answers |
| PR eval subset cost, 30 cases × 2 runs at \$0.004 | \$0.24 per push (J2.3) | cache and cap present |

## Rubric

| Criterion | Weight | Full marks | Partial | Zero |
|---|---|---|---|---|
| Design doc | 15 | All 13 sections; metric with costs, target, trivial baseline value and guardrail; sizing from the script with sources; J1.4 reasoning; 5+ mitigated risks incl. `[RAI]`; cut list; linter passes; reviewed before code | Metric without costs or without a baseline value, or sizing from guesses without saying so | No doc, or written after the system |
| Golden set and harness | 20 | ≥ 50 cases, ≥ 10 adversarial; slices; validated; versioned by hash; seeded dev/test split; runner with retries and stored outputs; scorers checked by hand; judge with kappa and a bias check (or no judge); per-slice CIs; paired comparisons | Missing split or version, or CIs only overall, or an unchecked judge | Fewer than 30 cases, or scores without intervals |
| Baselines, first version, error analysis | 10 | Both baselines and the first version scored by the same harness and logged in MLflow; 10 worst cases by stage, sorted by cost; the fix with paired CIs overall and on its slice | Baselines present but the fix shown without CIs, or error analysis by hunch | No baseline |
| CI gate | 10 | Required check; same-version test, floor, primary-metric regression on a paired CI, zero-tolerance security slice; cached and capped; a blocked PR shown | Gate on pass rate only, or not required on `main` | No gate |
| Deployment and security | 15 | Public HTTPS, health check, key or rate limit, spend cap, rollback tested, smoke test; ≥ 10 injection cases with before/after counts | Deployed but no rollback or no spend cap, or injection cases without results | Not deployed |
| Monitoring | 10 | Structured logs with prompt hashes; rate, errors, p50/p95, cost/day and a quality signal; alert thresholds with reasons | Logs and latency but no quality signal | No monitoring |
| Model card and cost report | 12 | Card generated from the harness report, per-slice CIs, failure modes, `[RAI]` notes; cost report from ≥ 300 requests against the estimates, with the gaps explained and a 10× projection | Card or report with hand-typed numbers that differ from the harness, or no comparison with the estimates | Missing |
| README, demo, honesty | 8 | First screen as in L3.3; working run command; demo with an injection; limits stated; nothing beyond the evidence | Thin README or a demo without the injection | Missing |

Pass ≥ 70%. CP6 also needs the two mocks at "lean hire" or better.

## Common mistakes and how to spot them in a review

- **The golden set was written after the system.** Look at the git history: `golden/` should predate the pipeline's
  first commit. Cases that read like the system's own outputs are another sign.
- **Thresholds tuned on test.** Search the commits for test-split reports between milestones; ask how the refusal
  threshold or top-k was chosen.
- **Accuracy as the primary metric, or a switch of metric after the first results.** Compare the design doc's metric
  with the README's headline number.
- **No trivial baseline in the results table**, or one computed with a different harness.
- **CIs too narrow** for the case count (see the table above), usually from bootstrapping the wrong unit.
- **Infrastructure errors scored as wrong answers**, so an outage looks like a quality drop. Look for an `error`
  outcome in the report.
- **An LLM judge used without kappa**, or with kappa computed on the cases used to write its rubric.
- **A CI gate that never fails.** Ask for the blocked pull request. A gate with a zero margin on 50 cases fails at
  random instead; ask how often it has been re-run.
- **Model-card numbers typed by hand** that differ from the latest report. Diff them.
- **Prompt text or personal data in logs.** Read ten log lines.
- **Secrets in the repository or the CI log**: search for `sk-`, `key=`, `.env` in the history.
- **A cost report from the design doc's estimates rather than from logged usage**, or without the comparison.

## Production questions to ask in the review

- "The golden set has 60 cases. How large a regression can your gate detect, and what would it take to detect a
  5-point drop?" (Roughly: half-width $1.96\, s_\delta/\sqrt{n}$; for small disagreement rates, hundreds of cases.)
- "Your provider updates the model behind the same name tomorrow. What tells you, and how fast?" (Pinned versions, the
  nightly uncached run, the online quality signal and its alert.)
- "Traffic grows 10×. What breaks first: cost, rate limits, latency or the database?" (From the cost report and the
  L1.1 capacity numbers.)
- "A user reports a confidently wrong answer. Walk me from the report to a fix that cannot regress." (Find it by
  request id in the logs, add the case to dev with a new version, fix, gate.)
- "Which of your risks has actually happened, and what did you change?"
- "What would you cut if you had half the time, and what would you never cut?"
