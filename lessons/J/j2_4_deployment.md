# J2.4 Deployment

**Core** · Part J, week J2 (course week 29) · ~2 h · Lab:
[`labs/J/j2_4_deployment.py`](../../labs/J/j2_4_deployment.py)

## Why it matters

Deploying a model is deploying a service, so everything you know about images, pipelines and rollouts applies. Two
things are new. The artifact that changes most often is the model, not the code, so you want to change models without
rebuilding or redeploying anything. And a bad model does not crash: it returns plausible numbers, so a rollout that
only watches HTTP errors and latency promotes it to 100% of users. This lesson builds a small, reproducible Docker
image for the J2.1 service, writes the workflow that deploys it to a free target, and then rehearses **shadow** and
**canary** rollouts with a **rollback** rule that watches what the model predicts.

## Prerequisite check

- Can you explain what a Docker image layer is and why the order of `COPY` and `RUN` lines changes build time? If not,
  read the "Intuition" section slowly; you have used this at work, the lesson only reminds you.
- Can you describe the J2.1 service's endpoints (`/healthz`, `/readyz`, `/predict`) and why it loads the model by
  alias? If not, revisit [J2.1](j2_1_model_serving.md) and [J1.2](j1_2_data_model_versioning.md).
- Do you know what PSI measures and why it is noisy on small samples? If not, revisit
  [J2.2](j2_2_monitoring_drift.md).
- Can you read the J2.3 workflow and say what `needs:` does? If not, revisit [J2.3](j2_3_ci_for_ml.md).
- Do you know what train/serve skew is? If not, revisit [B1.3](../B/b1_3_feature_engineering.md).

## Intuition

**The image.** A **Docker image** for a model service should be small, reproducible and safe:

- *Reproducible:* the base image pinned by **digest** (`python:3.12-slim@sha256:...`), not by a tag that moves; the
  dependencies installed from a **lockfile** that pins every package, including transitive ones, to the versions the
  model was trained with. A model pickled or saved under scikit-learn 1.9 and loaded under 1.10 may load and give
  different answers, or not load at all.
- *Small:* a **multi-stage build**. The first stage has the installer (`uv`) and builds a virtual environment; the
  second stage copies only that environment and the code onto a fresh slim base. Build tools never reach production.
- *Safe:* the process runs as a non-root user, the image contains no secrets, and `.dockerignore` keeps local files
  (data, `.env`, model files) out of the build context.
- *Fast to rebuild:* copy the lockfile and install dependencies *before* copying the code, so a code change only
  rebuilds the last, tiny layer.

**Bake the model in, or pull it at startup?** Baking the model file into the image makes each image a complete, exact
record (image digest = code + model), and it starts faster with no network dependency. Pulling the model at startup by
alias (from a registry, a bucket, a mounted volume) lets you promote or roll back a model by moving the alias and
reloading, with no rebuild. Many teams bake in for regulated, rarely changing models, and pull by alias for models
retrained weekly. The lab pulls by alias from a mounted store and shows a rollback in two HTTP calls.

**Rollouts.** You already know **blue–green** (two full environments, switch the load balancer) and **canary** (send a
small share of traffic to the new version, watch, then grow it). Model rollouts add a step before the canary:

- **Shadow deployment:** every request goes to the current version (v1), which answers the user. A copy goes to the
  new version (v2), whose answer is logged and compared, never returned. No user is affected, and you learn how
  often v2 disagrees with v1 and how its score distribution differs. It costs double compute and tells you nothing
  about how users react to v2.
- **Canary:** a stable share of users (10%, by a hash of the user id so each user sees one version) gets v2's answers.
  A **rollback rule** compares v2 with v1 and sets v2's share to zero automatically when it trips.

> **Bridge:** this is the canary you configure in Argo Rollouts, Cloud Run traffic splitting or a load balancer, and
> the `latest`-tag versus digest discussion from your Terraform and Docker work. **Where it breaks:** a service canary
> rolls back on 5xx rates and latency. A model canary must also roll back on *what it predicts*: a model trained with a
> feature in the wrong unit returns 200 OK in 10 ms and approves the wrong people. The rule needs model metrics (the
> share of positive predictions, the score distribution, later the labelled quality), compared on the same requests.

## The math

**Symbols**

| Symbol | Meaning | Unit |
|---|---|---|
| $w$ | share of traffic sent to v2 | in $[0, 1]$ |
| $N$ | requests in a rollout stage | int |
| $n = wN$ | requests v2 serves in that stage | int |
| $e_1, e_2$ | error rates of v1 and v2 | in $[0, 1]$ |
| $r_1, r_2$ | share of requests predicted positive by v1 and by v2 | in $[0, 1]$ |
| $\tau_e, \tau_r$ | rollback thresholds for the error gap and the positive-rate shift | in $[0, 1]$ |

**Exposure.** A stage exposes $n = wN$ requests to v2. If v2 is bad, those are the users harmed before the rule can
trip, so a small first stage limits the damage, and a rule that trips within the first stage is what makes the canary
worth having.

**The rule, paired.** In the lab's canary, v1 *also* scores every request v2 serves (cheap for a tabular model). The
rule compares the two versions on the same $n$ requests:

$$\text{roll back if } e_2 - e_1 > \tau_e \ \text{ or } \ \lvert r_2 - r_1 \rvert > \tau_r \ \text{ or } \ (n \ge 500 \text{ and } \mathrm{PSI}(v_2 \text{ vs } v_1) > 0.25).$$

Why paired: two different random samples of users differ by chance. With about 100 requests per side, the share of
positives in each has a standard error of about $\sqrt{0.2 \times 0.8 / 100} = 0.04$, and the PSI of two
100-request samples is often 0.1–0.2 with no real difference (J2.2). Scoring the *same* requests with both versions
removes the between-user noise: any difference comes from the models.

**Detecting an error-rate gap.** With $n$ canary requests, the expected number of v2 errors is $n e_2$. If $e_1 = 1\%$
and $e_2 = 5\%$, then 200 canary requests give about 2 errors from v1 and 10 from v2. A gap of 4 points is clear at
$n = 200$; a gap of 0.5 points would need thousands. Choose the stage length from the smallest degradation you need to
catch.

## Worked example by hand

- 2,000 requests in the first stage at $w = 10\%$: $n = 200$ go to v2.
- v1 at 1% errors: $200 \times 0.01 = 2$ expected errors on those requests; v2 at 5%: $200 \times 0.05 = 10$.
- Rule $\tau_e = 0.02$: $0.05 - 0.01 = 0.04 > 0.02$, roll back. 200 users saw v2, not 2,000.
- Layers: base 180 MB, dependencies about 350 MB, the code 0.1 MB. If the dependency layer comes before the code
  layer, a code change rebuilds and pushes 0.1 MB; if the code is copied first, every change reinstalls 350 MB.

```text
== worked example by hand ==
v1 error rate 1%: expected errors in 200 canary requests = 200 x 0.01 = 2
v2 error rate 5%: expected errors in 200 canary requests = 200 x 0.05 = 10
rule 'v2 errors exceed v1 by more than 2%': 0.05 - 0.01 = 0.04 > 0.02 -> roll back
users who saw v2 before the rollback: 10% of 2,000 = 200; with a full rollout it would have been 2,000
image layers: base 180 MB + dependencies 350 MB + app 0.1 MB; a code change rebuilds only the last layer (0.1 MB) if the dependency layer comes first
```

## Key plot

![Share of traffic on v2 against requests served, for two candidates. The good v2 goes from 10% to 50% to 100% at 1,000-request stages; the bad v2 starts at 10% and drops to 0% after the first stage and stays there](img/j2_4_canary_rollout.png)

Both candidates start the same way. The good one is promoted at each check; the bad one, whose errors are invisible
to HTTP monitoring, is rolled back by the positive-rate rule after serving 95 requests.

## From scratch in Python

**Three model versions.** v1 is trained on 6,000 Adult rows and v2 on 16,000. A third version, "v2 bad", is trained
on the same 16,000 rows with `hours_per_week` divided by 5 (hours per day). Someone changed a feature's unit in the
training pipeline, while the service still sends hours per week. Offline it looks as good as v2 (its validation set
went through the same pipeline); as served, it is worse than v1. This is **train/serve skew**, and no offline eval
catches it.

```text
== data ==
UCI Adult: v1 trains on 6,000 rows, v2 on 16,000; validation 4,000; 3,000 rows of simulated traffic
```

```text
== the model store: versions and a champion alias ==
v1                                validation AUC 0.9226
v2 good                           validation AUC 0.9275
v2 bad, offline (its own units)   validation AUC 0.9275
v2 bad, as served                 validation AUC 0.9152
store: ['1.json', '1.skops', '2.json', '2.skops', '3.json', '3.skops', 'aliases.json']; aliases {'champion': '1'}
```

The store is a folder: one `.skops` file per version and `aliases.json` mapping `champion` to a version. It stands in
for the J1.2 MLflow registry or a bucket; the service only needs "resolve an alias, read the file".

**The deployable project** (`outputs/j2_4/app/`):

- `service.py`: the J2.1 service reduced to its core: `create_app(store, ref)` resolves the alias, loads the model
  with skops, and serves `/healthz`, `/readyz` (with the model version), `/predict` and `/admin/reload`, which re-reads
  the alias. A model failure returns a 500 with a reason, not a stack trace.
- `router.py`: the rollout router (below).
- `requirements.in` with seven direct pins (the versions in the course's `pyproject.toml`, which trained the models),
  and `requirements.txt`, the lockfile `uv pip compile` produced for Linux and Python 3.12.
- `Dockerfile`: two stages. Stage `build` copies the `uv` binary from its official image, creates `/opt/venv` and
  installs the lockfile. The runtime stage starts again from the digest-pinned slim base, creates user `app` (uid
  10001), copies only the venv and the two Python files, switches to that user, and runs `uvicorn service:app` on port
  7860. The model is not in the image: `MODEL_STORE=/models` is mounted read-only at run time.
- `Dockerfile.naive` (for comparison: full `python:3.12` base, `COPY . .`, `pip install`, root), `.dockerignore`,
  `compose.yaml` (two versions of the image plus the router, for a local rehearsal), `README.md` with the Hugging Face
  Space header, and `deploy_job.yml`, the job to append to the J2.3 workflow.

```text
== the deployable project ==
lockfile: 7 direct pins -> 28 locked packages for linux / Python 3.12
Dockerfile: stages ['build', 'runtime'], base pinned by digest, runs as uid 10001, model read from /models at startup
files: ['.dockerignore', 'Dockerfile', 'Dockerfile.naive', 'README.md', 'compose.yaml', 'deploy_job.yml', 'requirements.in', 'requirements.txt', 'router.py', 'service.py']; compose, Space header and deploy job parse as YAML: OK
```

Seven pins became 28 locked packages: numpy, scipy, joblib, starlette, pydantic and the rest. Pinning only the direct
dependencies would leave 21 packages free to change under you.

**Build and run** (only when Docker Desktop is running; these lines vary, so they start with `~`):

```text
== Docker: build, size, run ==
~ built adult-income-service:dev in 25 s
~ image size 531 MB (base 177 MB + 354 MB of venv and code)
~ the container runs as uid 10001 (not root)
~ container ready in 5.9 s: {'status': 'ready', 'model_version': '1'}
~ POST /predict from the container: {'probability': 0.005533211998581576, 'model_version': '1'} = the local v1 model: OK
~ alias champion -> 2, POST /admin/reload: {'model_version': '2'}
~ alias champion -> 1 (rollback), reload: {'model_version': '1'} - no rebuild, no redeploy
```

The venv is 354 MB, mostly numpy, scipy, scikit-learn and pandas: for a tabular model the dependencies, not the base
image, dominate. To cut further you would drop pandas from serving (build the feature array directly), or export the
model to ONNX and serve it with `onnxruntime` alone (J2.1). Setting `J2_4_NAIVE=1` also builds the naive image for
comparison; it pulls the full `python:3.12` base (about 1 GB) first. The container's prediction equals the local
model's to within $10^{-12}$, which shows that the locked versions reproduce the training environment. Then moving the
alias and calling `/admin/reload` switched the running container to v2 and back.

**Deploying to a free target.** The default is a **Hugging Face Space** with the Docker SDK: a git repository whose
`README.md` header says `sdk: docker` and `app_port: 7860`; the Space builds the Dockerfile and runs it on a free CPU
that sleeps when idle (VERIFY (as of 2026-12): free tier limits, sleep behaviour and the CLI). The `deploy` job runs
only on pushes to `main`, only after the J2.3 `tests` and `llm-evals` jobs pass (`needs:`), optionally behind a
manual approval (`environment: production`). It builds the image, starts it and checks `/readyz` (a smoke test),
then uploads the folder to the Space with the `HF_TOKEN` secret. For a Space the model must reach the container
somehow: upload the model file with the Space (baked in) or let the service download it from a private Hugging Face
model repository at startup with a read token. Google Cloud Run with Terraform is the optional second target: the same
image, pushed to Artifact Registry, with a `google_cloud_run_v2_service` resource whose `traffic` blocks split
traffic between revisions, a canary you already know how to write (VERIFY (as of 2026-12): free tier and billing
requirements).

**The router.** `create_router(stable, candidate, mode, weight, rules)` is a FastAPI app with two HTTP clients, one
per version (in the lab they talk to the two service apps in-process through `httpx.ASGITransport`, so no ports are
needed; in `compose.yaml` they would be `http://stable:7860` and `http://candidate:7860`).

- `bucket(request_id)` hashes the id to 0–99. A request goes to the candidate when its bucket is below
  $100w$, so the same user always lands on the same side.
- In **shadow** mode both versions score every request; the stable answer is returned, the pair is logged.
- In **canary** mode a candidate request is scored by both, and the candidate's answer is returned; other requests
  only go to stable.
- `check()` applies the rule to the pairs logged since the last check and sets the weight to 0 if it trips.

```text
== shadow mode: v2 sees every request, users only see v1 ==
v2 good: 1000 mirrored requests, users served by {'stable'}; decisions agree 97.0%; mean |p1 - p2| 0.0377; PSI(v2 vs v1) 0.037; predicted positive v1 0.203, v2 0.207
v2 bad: 1000 mirrored requests, users served by {'stable'}; decisions agree 91.3%; mean |p1 - p2| 0.0731; PSI(v2 vs v1) 0.176; predicted positive v1 0.203, v2 0.122
```

Shadow mode is already decisive and harmed nobody: the bad v2 would predict "high income" for 12.2% of people
instead of 20.3%, and it flips 8.7% of decisions. Notice that its PSI, 0.176, is *below* the 0.25 rule of thumb: the
shift is concentrated around the decision threshold, where it matters most, while the overall score distribution
moved only moderately. That is why the rule also watches the share of positive decisions.

```text
== canary mode: 10% -> 50% -> 100%, with an automatic rollback rule ==
v2 good, stage 1 (weight 10%):   95 requests on v2, scored by both; error gap +0.000; predicted positive v1 0.274 v2 0.263 (shift 0.011); PSI n/a (< 500 requests) -> continue
v2 good, stage 2 (weight 50%):  488 requests on v2, scored by both; error gap +0.000; predicted positive v1 0.211 v2 0.195 (shift 0.016); PSI n/a (< 500 requests) -> continue
v2 good, stage 3 (weight 100%): 1000 requests on v2, scored by both; error gap +0.000; predicted positive v1 0.235 v2 0.228 (shift 0.007); PSI 0.043 -> continue
v2 good: 1583 of 3000 requests were served by v2; final weight 100%
v2 bad, stage 1 (weight 10%):   95 requests on v2, scored by both; error gap +0.000; predicted positive v1 0.274 v2 0.168 (shift 0.105); PSI n/a (< 500 requests) -> ROLL BACK: positive-rate shift
v2 bad: 95 of 3000 requests were served by v2; final weight 0%
rule: roll back when, on the same requests, v2's error rate exceeds v1's by > 2 points, its predicted-positive rate differs by > 5 points, or (from 500 requests) its prediction PSI against v1 > 0.25
```

- 10% of 1,000 requests by hash gave 95, not exactly 100: hashing is random, not a counter.
- The good v2 differed from v1 by at most 1.6 points on the same requests and was promoted to 100%.
- The bad v2 had no HTTP errors at all (error gap 0). On the same 95 requests it predicted positive for 16.8% against
  v1's 27.4%, a 10.5-point shift, and was rolled back after its first stage. 95 users saw it; without the model rule
  it would have reached all 3,000.
- PSI is not used below 500 requests: on small samples it is noise (J2.2).

**Rolling back a second way.** If v2 had reached 100% and a problem showed up later (say, in the delayed labels of
J2.2), the rollback is the alias: point `champion` back at version 1 and reload or restart the service. The image
does not change. Keep the previous version's files: a rollback needs something to roll back to (J1.2).

## In practice

- **When to use it:** shadow first for any model whose mistakes are costly (credit, fraud, medical, anything that
  acts automatically); then a canary with model-aware rules; full rollout only after the canary passes. Use a fast
  rollback path (alias or traffic weight) that does not require a build.
- **Failure modes:**
  - *Unpinned environments:* the image installs a newer library than training used; predictions change silently.
    Notice it by scoring a fixed set of rows in CI with the built image and comparing to stored outputs (the lab's
    container check).
  - *Root containers and secrets in images:* an `ENV API_KEY=...` line or a copied `.env` ends up in a public image
    layer forever. Use a non-root user, `.dockerignore`, and runtime secrets.
  - *A canary that watches only 5xx and latency:* bad models pass. Add positive rate, score PSI, and later labelled
    quality, compared on the same requests.
  - *Unsticky routing:* the same user bounces between versions and sees inconsistent decisions. Route by a hash of a
    user id.
  - *Stages too short for the rule:* 20 canary requests cannot show a 1-point shift. Size stages from the smallest
    change you must catch (exercise 1).
  - *Shadow traffic with side effects:* the shadow model sends emails or writes to the database. Shadow calls must be
    read-only, and their cost (double compute) must be budgeted.
  - *Rollback that needs a rebuild:* at 2 a.m. the pipeline is broken too. Keep alias rollback and traffic-weight
    rollback independent of CI.
- **Defaults that work:**
  - Multi-stage Dockerfile, base pinned by digest, lockfile installed with `uv`, non-root user, `.dockerignore`,
    dependencies before code, a smoke test of `/readyz` and one known prediction in CI.
  - Model pulled by alias at startup (or baked in, with the trade-off written down), the version in every response.
  - Shadow for a day or a few thousand requests, then canary 5–10% → 50% → 100%, with rules on errors, latency,
    positive rate and score PSI (once the sample is big enough), compared on the same requests.
  - Deploy job after the CI gates, on `main` only, with a manual approval for production.

## Exercises

Save your work to `my-work/J/j2_4_deployment.md` (and `.py`) and ask for a review.

1. **By hand:** (a) A canary runs at 5% of 40,000 requests per hour. How many requests does v2 serve per hour? (b) v1
   predicts positive for 20% of requests. You want to catch v2 if its positive rate is 3 points away (17% or 23%).
   With paired comparisons the noise in $r_2 - r_1$ comes only from requests where the versions disagree; if they
   disagree on 6% of requests, about how many canary requests do you need for a 95% interval of half-width 1.5 points
   (use the J2.3 formula for a paired difference: $\delta_i \in \{-1, 0, 1\}$ with equal +1 and −1 counts, so the
   mean is about 0 and $s_\delta^2$ is about the disagreement rate)? How long
   is that stage? (c) An image has a 180 MB base, a 350 MB dependency layer and a 0.1 MB code layer. You deploy 20 code
   changes and 2 dependency changes a month. How many MB are pushed per month with dependencies before the code, and
   with the code copied before the dependencies?
2. **Code:** Copy the lab. (a) Add a latency rule: roll back if v2's p95 latency on the paired requests is more than
   1.5× v1's; make v2 slow (sleep 30 ms in its predict) and show the rule trips while the accuracy rules do not.
   (b) Add a "hold" outcome: when the stage has fewer requests than a minimum you choose, the rule neither promotes nor
   rolls back, and the stage is extended. (c) Measure how often the rule wrongly rolls back a *good* v2: run the
   canary 50 times with different request-id salts and report the false-rollback rate at $\tau_r$ = 0.03, 0.05 and
   0.08.
3. **Think:** Your company wants every model deployed with a fully automatic pipeline: merge to `main`, build,
   canary, promote, no humans. Argue for or against it for (i) a product-recommendation model retrained nightly and
   (ii) a loan-approval model retrained quarterly. For each, say what you would automate, where a human must approve,
   what the rollback rule watches, and whether you would bake the model into the image or pull it by alias.

## Takeaways

1. A model image should be reproducible (base pinned by digest, a full lockfile with the training versions), small
   (multi-stage, dependencies before code) and safe (non-root, no secrets); here 7 pins locked 28 packages and the
   container reproduced the local predictions exactly.
2. Pulling the model by alias at startup makes rollback an alias move and a reload, with no rebuild; baking it in
   makes each image a complete record. Choose per model and write the reason down.
3. Shadow mode compares v2 with v1 on live traffic without affecting anyone: the skewed v2 flipped 8.7% of decisions
   while returning only 200s.
4. A canary rollback rule must watch model behaviour (positive rate, score distribution, later labels), not only
   errors and latency, and compare versions on the same requests to remove between-user noise.
5. The bad v2 was rolled back after 95 requests at 10% weight; without a model-aware rule it would have served
   everyone.

**What builds on this:** [J2.5](j2_5_documentation_governance.md) (what the deployed service may log, and the model
card that ships with it); P12 (the capstone deployed end to end with this pipeline); L2.2 system design cases
(rollouts and rollbacks).
