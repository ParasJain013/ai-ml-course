# P12 Capstone, deployed end to end

Part L · starts week 34 · due course week 36 · GPU: depends on the capstone (none for the default; a free Colab or
Kaggle GPU for a LoRA training run only, never for serving) · ~16 h of project time (7.5 in L1, 6.5 in L2, 2 in L3)

## The goal

Build, deploy and document one ML system of your choice that uses at least two parts of the course, and prove with
numbers that it works. You write a design doc before any code, a hand-labelled golden set and an eval harness before
the system, and then the simplest version that runs end to end, scored next to its baselines. In week 35 you fix the
largest error category, deploy the system as a Docker image behind a public HTTPS endpoint with the eval as a merge
gate, monitoring, a model card and a cost report. In week 36 you add the README and a demo. The question it answers:
*can you take an ML system from a one-line idea to a monitored deployment, and show at every step how you know it
works?*

## Why it matters for the job

This is the project an interviewer will ask about first, and the one the project deep-dive mock (L3.2) is built on.
Many candidates can show a demo; few can show a design doc with a metric tied to the cost of errors, a golden set with
slices and intervals, a CI gate that has blocked a bad change, a dashboard with a quality signal, a model card with
per-slice results, and a cost report from real traffic. Together they show that you can own a system in production,
not only build a model. It also gives you the material for the system-design interview (L2.2), because you will have
made every decision that interview asks about, with numbers.

## Data

Whatever your capstone needs, downloaded into `data/p12/` (gitignored) or loaded into your own Postgres, never committed.
Three shapes fit the time budget (see `course/PART_L.md` for the trade-offs):

- **LLM product with evals (default):** a question-answering or triage assistant over a document set you know, grown
  from P7 and P8. Documents only if their licence allows this use (VERIFY (as of 2026-12) the licence page and record
  the date); nothing private, internal or containing personal data.
- **Tabular model plus an LLM layer:** your P2 model scoring records, with an LLM that explains each decision in plain
  language, checked for faithfulness to the model's actual top features.
- **Fine-tuned specialist:** your P9 LoRA model for one narrow task, trained on a free GPU in week 34 and served merged
  and quantized on CPU, compared with the prompted baseline.

**The golden set** is the exception to "never commit data": it is small, hand-labelled and the most valuable file in
the repository. Commit it (`my-work/P12/golden/`), unless it contains personal data, in which case commit a redacted
version and say so (B1.2, I4.1).

**Money.** Set a hard spend limit with your LLM provider before the endpoint is public, cap requests per client, and
keep a local open-weights model (F3.4) as the fallback. Prices, free hosting tiers and model names change: VERIFY
(as of 2026-12) each one before you rely on it, and write the date next to it.

## Milestones

| Milestone | Week | Deliverable | Hours |
|---|---|---|---|
| M1 Design doc | 34 | `my-work/P12/DESIGN.md` in the L1.1 template, passing the L1.1 linter, with the sizing script's output pasted in. Ask for a review before writing code | 3 |
| M2 Eval harness and first version | 34 | the golden set (≥ 50 cases, ≥ 10 adversarial or out of scope, dev/test split, version hash); the L1.2 harness wired into the repository; a GitHub Actions job running it; both baselines and the first end-to-end version scored and logged in MLflow; `ERROR_ANALYSIS.md` with the 10 worst cases grouped by cause | 4.5 |
| M3 Deployed, monitored, documented | 35 | the top error category fixed, with the score change and its CI; the Docker image on a public HTTPS endpoint; the eval as a required check on `main`; a post-deploy smoke test; request logging and the dashboard; `MODEL_CARD.md`; `COST_REPORT.md`; ≥ 10 prompt-injection cases in the harness with the success count. Ask for a review | 6.5 |
| Due: README and demo | 36 | `README.md` (L3.3), the demo, and fixes from the M3 review | 2 |

Commit after each milestone. The L1.2 lab's harness, the L2.1 lab's logging and model-card generator, and the L1.1
sizing script are written to be copied into this repository; copy them rather than importing from `labs/`.

## Requirements

1. **Two parts or more.** The README names the parts the system uses (for example I and J plus B) and which component
   comes from which.
2. **Design doc** (M1), in the L1.1 template: summary; problem and users; goals and non-goals; one primary metric with a
   cost per outcome, a target, the baseline it must beat and at least one guardrail; data and every leakage risk with a
   mitigation; a trivial and a simple baseline; the approach with the J1.4 reasoning against at least two alternatives;
   an architecture diagram; cost per request and per month, p50/p95 latency and the break-even of the alternative,
   from the L1.1 script; the evaluation plan; at least five risks with a mitigation each, at least one `[RAI]`; a cut
   list; milestones with the hour budget after the 1.5× rule. `uv run python labs/L/l1_1_scoping_design_doc.py lint
   my-work/P12/DESIGN.md` passes.
3. **Golden set** (M2). At least 50 cases written before the system, at least 10 adversarial or out of scope, each
   tagged with slices; validated on load by a Pydantic model; stored as JSONL with a sha256 version that every report
   records; split once, with a seed, into dev (about 60%) and test (about 40%). Test is scored once per milestone.
4. **Eval harness** (M2). One command scores any `predict(input) -> output`: a runner with a concurrency limit, retries
   and stored outputs; deterministic scorers where the answer is checkable; retrieval recall@k and MRR if there is
   retrieval; an LLM judge only where nothing cheaper works, with its agreement with at least 30 of your own labels
   (kappa) and one bias check (position or verbosity) reported; the primary metric and the pass rate per slice with
   bootstrap 95% CIs; paired bootstrap intervals for every comparison you make a decision on.
5. **Baselines and first version** (M2). The trivial and the simple baseline and the first end-to-end version, all
   scored by the same harness on dev, logged as MLflow runs with the golden-set version as a parameter.
6. **Error analysis** (M2, updated in M3). The 10 worst dev cases grouped by the stage that failed, sorted by error
   cost, and the one category you will fix first. In M3, the fix and its effect: the paired difference on the primary
   metric overall and on the slice it targeted, with CIs.
7. **CI gate** (M2 job, M3 required check). A GitHub Actions workflow that runs unit tests and the eval gate on every
   pull request: same golden-set version as the release, the guardrail floor, and the primary metric not clearly worse
   than the release (paired CI), plus a zero-tolerance rule for the security slice. LLM calls cached and cost-capped
   (J2.3). The check is required on `main`. Open one pull request that lowers the score on purpose and show that it
   cannot merge (a screenshot or the run link).
8. **Security** (M3). At least 10 prompt-injection cases (I4.2), direct and indirect if the system reads documents or
   tool output, in their own slice; report how many succeed before and after your mitigations.
9. **Deployment** (M3, J2.4). A Docker image built in CI; a public HTTPS endpoint with a health check; an API key or a
   per-client rate limit; the provider spend limit set; a one-command rollback to the previous image, tested once; a
   smoke test that runs three requests against the live endpoint after each deploy.
10. **Monitoring** (M3, J2.2, I4.5, L2.1). One structured JSON log line per request (request id, latency, status, model,
    tokens, cost, cache hit, a hash of the prompt instead of its text); a dashboard (or a script that prints it) with
    request rate, error rate, p50/p95 latency, cost per day and one quality signal (a sampled online eval, user
    feedback, or a drift statistic against the golden set); a stated alert threshold for each.
11. **Model card** (M3, `[RAI]`, STYLE_GUIDE 6.10 adapted as in J2.5). Intended use and out-of-scope uses; data and
    the golden set; eval results per slice with CIs next to the baselines, generated from the latest harness report;
    known failure modes from the error analysis; fairness, privacy and security notes; how it is monitored; version and
    date.
12. **Cost report** (M3, I4.3, I4.4). From at least 300 real or replayed requests: cost per request, the share of each
    component, the effect of caching (and routing, if you use it), the measured p50/p95 next to the design doc's
    estimates with the reason for any gap, and a projection at 10× traffic.
13. **README and demo** (due, L3.3). The first screen states what it does, the headline number next to its baseline,
    and the run command; the demo is a recording or a scripted run of three requests against the live endpoint, one
    of them an injection attempt that the system handles.
14. **Hygiene.** No secrets, weights, checkpoints or downloaded data in git; `.env` for keys; every fast-moving fact
    (model name, price, free tier) marked VERIFY with a date.

## Deliverables

In `my-work/P12/` (or a separate repository linked from `my-work/P12/README.md`):

- `DESIGN.md`, `ERROR_ANALYSIS.md`, `MODEL_CARD.md`, `COST_REPORT.md`, `README.md`
- `golden/golden_dev.jsonl`, `golden/golden_test.jsonl` (redacted if needed) and `golden/CHANGELOG.md`
- the system's code, `eval/` (harness, scorers, report, gate test), `Dockerfile`, `.github/workflows/ci.yml`
- `results/`: the harness reports (JSON) for each scored version, the dashboard screenshot or output, the key plot
  (primary metric per slice with CIs for the baselines and each version)
- `demo/`: the recording or the scripted demo and its output
- No weights, checkpoints, keys or downloaded data in git.

## How it is graded

The rubric and scoring guide are in `answers/projects/P12/REFERENCE.md`. CP6 needs 70% or more. Criteria and weights:

| Criterion | Weight |
|---|---|
| Design doc: metric tied to the cost of errors, baselines, approach defended, sizing, risks, scope | 15 |
| Golden set and harness: size, slices, versioning, split, scorers, judge checked, CIs | 20 |
| Baselines, first version, error analysis and the fix, with paired CIs | 10 |
| CI gate: required, on the primary metric with a floor, security slice, a blocked PR shown | 10 |
| Deployment and security: endpoint, rate limit, spend cap, rollback, smoke test, injection results | 15 |
| Monitoring: structured logs, dashboard, quality signal, alert thresholds | 10 |
| Model card and cost report, generated from real numbers | 12 |
| README, demo and honesty (limits stated, nothing claimed beyond the evidence) | 8 |

Pass ≥ 70%.

## Stretch goals

- A canary deploy (J2.4): route 10% of traffic to the new image and compare its online quality signal with the old
  one's before promoting it.
- Model routing (I4.3) with the escalation rate, cost and p95 measured on replayed traffic.
- A second shape for the same task (for example the fine-tuned specialist against your prompted system) on the same
  golden set, with the J1.4 break-even computed from your own numbers.
- A feedback loop (I4.5): thumbs-down answers go to a review queue, and reviewed cases are added to the dev split with a
  new golden-set version.

## Topics used

L1.1, L1.2, L2.1, L3.3, J1.1, J1.2, J1.4, J2.1, J2.2, J2.3, J2.4, J2.5, I1.1, I1.3, I2.3, I2.4, I3.3, I4.1, I4.2, I4.3,
I4.4, I4.5, B1.1, B1.4, B4.2, B4.6, A6.2
