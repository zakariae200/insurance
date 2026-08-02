# Deployment Architecture

How the claim approval system runs in production on AWS, and why each piece was chosen.

Every number in this document is measured from the working prototype, not estimated.

---

## What is being deployed

```
a claim arrives (9 fields, one of them free text)
        │
        ├─► ML scoring        risk 0.686, 4.36x normal, "review"
        │                     + the factors behind it
        │
        └─► GenAI explanation  customer: plain language, no score
                               adjuster: the number, the wording, what to verify
```

Two workloads with **opposite characteristics**, and that difference drives most of the design:

| | `/predict` | `/explain` |
|---|---|---|
| needs the 90 MB embedding model | **yes** | **no** |
| duration | **0.28 s** warm | **17-50 s**, measured across personas |
| bottleneck | CPU | **waiting on an external API** |
| cost per call | negligible | LLM tokens |
| traffic | steady | bursty |

---

## The architecture

```
                          Internet
                              │
                      ┌───────▼────────┐
                      │ Route 53 + WAF │   DNS, and common exploits blocked at the edge
                      └───────┬────────┘
                              │
                      ┌───────▼────────┐
                      │  API Gateway   │   one front door, two backends,
                      └───┬────────┬───┘   separate throttles per endpoint
                /predict  │        │  /explain
                          │        │
          ┌───────────────▼──┐  ┌──▼─────────────────┐
          │  ALB (private)   │  │      Lambda         │
          │        │         │  │  no model loaded    │
          │  ┌─────▼──────┐  │  │  scales to zero     │
          │  │ECS Fargate │  │  └──┬──────────────────┘
          │  │ model warm │  │     │ PrivateLink
          │  │ in memory  │  │     ▼
          │  └─────┬──────┘  │  ┌──────────────────────┐
          └────────┼─────────┘  │ Bedrock eu-central-1 │
                   │            └──────────────────────┘
        ┌──────────▼─────────┐
        │ S3 (versioned)     │  model artefacts, fetched at deploy time
        │ + Model Registry   │  @champion alias = what is live
        └────────────────────┘

  everything in private subnets, one VPC
  CloudWatch collects logs and metrics from all of it
```

---

## 1. Compute — the central decision

**Scoring and explaining are split across two services because their workload profiles are opposite.**

### `/predict` → ECS Fargate

The model takes **~20 seconds to load** (a 90 MB embedding model plus the LightGBM bundle). On Fargate that happens **once when the task starts**; the container then serves thousands of requests from a warm model.

**Startup scores a throwaway claim before accepting traffic.** Both heavy objects are built lazily — the embedder and the SHAP explainer — so without that step the *first real request* pays for them: measured at **24 seconds, against 0.28 for every request after it**. Warming them in the lifespan handler brought the first request to **3.2 seconds**. It also converts a class of failure: a missing `shap` or a corrupt bundle now breaks at startup, where the orchestrator sees it and withholds traffic, instead of surfacing as a 500 on a customer's claim while `/health` still reports `ok`.

**Rejected alternatives:**

| option | why not |
|---|---|
| **Lambda** | the 20-second load becomes a cold start on every scale-out. An adjuster hitting the first request of the morning waits 20 seconds. Lambda also costs ~3x Fargate above a modest volume |
| **SageMaker Real-Time Endpoint** | billed 24/7 whether used or not. A claims queue is quiet at night — this rents an idle instance |
| **EKS** | a Kubernetes cluster to run one container is operational cost with no benefit at this scale |

Fargate bills per second at **$0.04048 per vCPU-hour**, needs no cluster management, and no GPU: inference is CPU-only.

### `/explain` → Lambda

This endpoint **holds no model**. It takes an already-scored result and calls Bedrock, spending tens of seconds *waiting* rather than computing — measured at 17 s for a customer explanation and up to 50 s for an adjuster note. Paying for a warm Fargate task to sit idle on HTTP is waste; Lambda scales to zero.

**The second reason is blast radius.** If Bedrock is throttled or slow, `/explain` degrades and `/predict` is untouched. Scoring keeps working. Isolating the unreliable dependency is worth as much as the cost saving.

**The same isolation is needed inside a single process, and getting it wrong is easy.** The endpoint was originally written `async def`, which reads like the right choice for something that spends its time waiting. It is the opposite: the work underneath is a *blocking* HTTP call, so on the event loop it froze every other request in the process. Measured with one explanation in flight, `/health` went from 130 ms to the full duration of the LLM call — and the container healthcheck gives up after 5 seconds, three times, so a single slow explanation was enough to have the task killed mid-request. Declaring the endpoint `def` puts it in FastAPI's threadpool, and `/health` answers in **131 ms** while an explanation runs.

> Waiting on I/O only belongs on the event loop if the client is actually async. A synchronous client inside `async def` is worse than no concurrency at all.

> **In one sentence:** compute is split by workload profile — scoring needs a warm 90 MB model so it is a long-running container; explaining holds no model and waits on an external API so it is serverless, which also isolates LLM failures from the scoring path.

---

## 2. The language model — Bedrock, and why it is not optional

The claims are **Dutch, Swedish and Finnish** — EU personal data describing incidents.

### Why Bedrock over calling a provider directly

**GDPR.** Calling OpenAI or OpenRouter directly means a data-processor relationship with that vendor, a transfer mechanism, and — on a routed free tier — no control over which upstream provider actually receives the text. Through Bedrock there is **one AWS DPA**; the model vendor is a sub-processor of AWS. Anthropic's Bedrock terms explicitly prohibit training on customer data.

**Data residency.** Running in **`eu-central-1` (Frankfurt)** keeps the data in the EU. Cross-Region Inference offers EU-only profiles if capacity must span regions without leaving the boundary.

**PrivateLink.** With a VPC interface endpoint, calls from the private subnet reach Bedrock **without traversing the public internet**. Claim narratives never leave AWS's network.

**It removes the API key.** With a third-party API you store a secret, rotate it, and worry about leaking it. With Bedrock you attach an **IAM role** — there is no secret to leak.

### What the prototype used, and why that is stated openly

The prototype ran on **OpenRouter's free tier**: zero cost, immediate to build, and its limits were measured rather than assumed —

- **50 requests/day**, 20/minute (exhausted in one afternoon by a batch embedding job)
- **no SLA**; seven free endpoints were delisted in a nine-day window
- `response_format={"type":"json_object"}` is forwarded to the upstream provider and **not reliably honoured** — `gpt-oss-20b` returned fenced JSON despite it

Acceptable for a demo. Not acceptable for customer-facing traffic, and not defensible for EU personal data.

---

## 3. Storage and model versioning

### The problem this solves

Model artefacts are **not source code**. They are large, binary, produced by computation, and versioned on a different schedule. Git-centric tooling assumes the repository is self-sufficient, which is false for ML — so a missing model surfaces repeatedly as a blocker: in the container build, in CI, and on a fresh clone.

**The fix is one artefact store that every consumer reads from.**

```
S3 (versioned bucket)
  └── models/claim-model/v1/claim_model.joblib

Model Registry
  └── claim-model  v1  @champion      ← what is live
```

### How it works in practice

- **`@champion` is a movable alias.** Promotion repoints it at a new version; rollback repoints it back. No retraining, no redeploy.
- *(MLflow deprecated `Staging`/`Production` stages in 2.9 — aliases are the current mechanism.)*
- **The model is not baked into the container image.** It is mounted or fetched at deploy time, so a retrain does not require an application rebuild, and the image builds on a machine that has never seen the artefact.
- **The embedding model *is* baked in**, deliberately: it is a fixed dependency of the code rather than a trained artefact, and downloading it at boot would mean the service cannot start when HuggingFace is unreachable.

### Container images — ECR

Image size was reduced from **11.2 GB to 3.33 GB** across two fixes, both of which only became visible when building in a clean Linux container:

| fix | saved |
|---|---|
| install torch from the CPU-only index — the default PyPI wheel bundles the entire CUDA stack, useless without a GPU | 6.1 GB |
| a serving-only requirements file, excluding the notebooks, benchmarked-but-unshipped model families, the tuning library and the test runner | 1.8 GB |

This is not cosmetic: Fargate **pulls the whole image before a task can start**, so image size is directly cold-start latency, and ECR bills per GB-month for every version retained.

---

## 4. Networking and security

```
VPC
├── public subnets   → ALB only
└── private subnets  → Fargate tasks, Lambda
    └── VPC endpoints (PrivateLink): Bedrock, S3, ECR, CloudWatch, Secrets Manager
```

**Why endpoints for everything:** with PrivateLink covering each dependency, the workload may need **no NAT Gateway at all**. That is both a security posture (no route to the internet from the subnet holding personal data) and a cost saving — NAT Gateways are a well-known source of surprise AWS bills.

**IAM roles throughout**, never static keys: a task role for Fargate, an execution role for Lambda.

---

## 5. MLOps

### Training is a command, not a ritual

Before, the only way to produce a model was to open a notebook and run 48 cells by hand — unschedulable, unautomatable, and leaving no record of what produced the file.

```bash
python train.py --promote      # train, evaluate, register, move @champion
```

Every run records:

| logged | why it matters |
|---|---|
| parameters | reproducibility |
| **per-segment metrics** | see below — this is the important one |
| `git_commit` | which code produced it |
| **hashes of every `SKILL.md`** | which *prompts* were live |
| the model artefact | the thing itself |

### Monitoring must be per segment

The measured breakdown:

```
overall                AUC 0.713      PR-AUC 0.396  (baseline 0.157)

auc_smartphone  0.712        auc_se  0.731
auc_tablet      0.638        auc_nl  0.707
auc_wearable    0.556        auc_fi  0.577
auc_laptop      0.552   ← barely above guessing
auc_theft       0.583
```

**A single global AUC of 0.71 looks healthy while laptops sit at 0.552.** Worse, the model is weakest exactly where risk is highest — wearables decline at 45% and laptops at 30%, and those are the two segments it understands least, because the training data holds only 62 and 50 of them.

So the dashboard breaks down by **country, device class and claim type**, and each segment gets its own alarm threshold. `train.py` logs these automatically on every retrain, so degradation shows up as a trend rather than being rediscovered by hand.

**Why laptops are weak is not a mystery.** Feature importance says the model never splits on `device_class` at all — it is rank 452 of 456, with an importance of exactly zero. Three claims identical but for the product code all score `0.6861`. The narrative carries **98.1%** of the signal, cost and excess 1.8%, and the structured device and policy columns contribute nothing measurable. So the model is not *slightly worse* on laptops; it does not know a laptop from a phone, and the 0.552 follows from that. More laptop claims would help far more than another round of tuning.

### Reliability travels with the model, not with the prompt

The per-segment figures are not only a dashboard. Two things downstream need them at request time:

1. **Routing.** A low score in a segment the model cannot rank is not evidence of anything, so it must not earn an automatic approval.
2. **The adjuster's note.** Telling a human "0.69" without "and the model is guessing on this kind of claim" invites exactly the over-trust the score should not command.

Both were originally solved by writing the AUC figures into `skills/adjuster-explanation/SKILL.md` by hand. That is **two sources of truth for one measurement**, and it failed the first time it was tested: after a retrain the prompt still claimed Finland was 0.65 when it had moved to 0.577, and Liquid Damage 0.60 when it had risen to 0.625 and was no longer weak at all. Nothing broke. The adjuster was simply told something false about how much to trust the number in front of them.

The figures now travel inside the model artefact:

```
train.py                     measures per-segment AUC on held-out folds
   └─► claim_model.joblib     bundle["segment_auc"]
        └─► ClaimScorer.reliability_for(claim)
             ├─► band = "review" when verdict is weak   ← routing
             └─► facts["model_reliability"]             ← the prompt reads it
```

`reliability_for` reports the **weakest** dimension rather than a blend — a Finnish laptop theft is weak three times over, and averaging would hide that. The prompt no longer states any figure; it explains how to read the object it is given, and ends with *"never state a number that does not appear in the facts you were given"*, which is enforced in code rather than requested.

Measured end to end: identical narrative, identical score, different routing.

```
SMARTPHONE / NL / Accidental   risk 0.0885   auto-approve   NL     0.707  ok
LAPTOP     / NL / Accidental   risk 0.0885   review         LAPTOP 0.552  weak
SMARTPHONE / FI / Theft        risk 0.0885   review         Theft  0.583  weak
```

The cost is roughly **9.6% of volume** routed to a human that a global threshold would have cleared. In exchange, the category "the model guessed and we believed it" stops existing.

> The general rule this follows: **a system prompt carries policy and voice; the payload carries facts.** A measured number is a fact. Putting one in a prompt couples prompt versioning to model versioning, and the copy goes stale the next time anyone retrains.

### What else to monitor

| signal | why |
|---|---|
| input distribution by country / device / claim type | the weak segments could grow |
| prediction distribution | a shift in average risk means something changed upstream |
| decline rate by cohort | it already moved from ~15% (2022-23) to 24% / 36% / 43% across 2024 quarters |
| per-segment AUC once labels arrive | the global figure hides the laptop problem |
| **LLM output guardrails** | built, not planned — see below. The metric to watch is the *share of replies rejected*: a rise means the model started breaking rules it used to keep |
| LLM latency, error rate, token cost | one structured line per call, so all three come from the same place |

Every call to the language model emits:

```
llm_call persona=adjuster model=openai/gpt-oss-20b:free outcome=ok
         latency_ms=33516 prompt_tokens=1173 completion_tokens=926 total_tokens=2099
```

`total_tokens` is the bill — on Bedrock the dominant variable cost, and it has to be attributable per call rather than discovered on an invoice. `latency_ms` is the user-facing number. `outcome` is quality: `ok`, `rejected` (the reply broke a rule), or `api_error`. A drift in the third would otherwise only be found by reading explanations by hand.

### Guardrails — the rules the skills state, restated as code that refuses

A skill *asks* for a shape and for behaviour. Asking is not enforcing, and the gap is not hypothetical. Running the live model against the first version of the skills produced two replies that were valid JSON and would have been served with a 200:

| what the model wrote | why it was wrong |
|---|---|
| *"the amounts … reduce the likelihood of a claim being **approved**"* | the fact said `reduces risk`, i.e. the opposite. The translation table had no row for that direction, so the model invented a mapping and inverted it |
| *"we will contact you within **5 business days**"* | a commitment the insurer never made, absent from the facts |

Both prompts were fixed, and both failures are now regression tests. On top of that, `src/explain.py` validates every reply before a reader sees it:

- **Schema** — a Pydantic model per persona, `extra="forbid"`. A reply missing `next_steps` is refused rather than served incomplete.
- **The customer never sees the score** — decimals, percentages, and the words *score / model / probability / algorithm / AUC / prediction* are all refusals.
- **No invented commitments** — any timeline expressed in days, weeks, hours or months is refused.
- **The adjuster may quote figures, but only the ones it was given.** Every number in the reply must appear in the facts. Rounding is allowed (`0.71` for a measured `0.713`); inventing an AUC is not.

A rejected reply returns the existing error contract and surfaces as a **502**, carrying the rejected text for debugging. The endpoint never serves an explanation that broke a rule.

**A guardrail that blocks correct answers gets switched off**, so the numeric check needed one more fix found only by running it: the facts carried `1449` and the model wrote `1,449`. The first live call was rejected over a thousands separator. Numbers are now compared in a canonical form, which also covers the decimal comma used in Dutch, Swedish and Finnish.

### CI/CD — for prompts as well as models

```
push code
   ├── pytest                      ← includes the anti-drift gate below
   └── docker build                ← proves the image builds on a clean machine

edit skills/*.md
   └── pytest tests/test_explain.py    ← 29 tests, no network, 2.7s
       the hard rules are enforced in code, so a prompt edit that
       reintroduces a known failure fails the build

retrain (scheduled, or triggered by a drift alarm)
   ├── train.py → evaluate → register a new version
   └── promote @champion after approval
```

**The gate that matters:** `test_predictions_match_training` asserts that `pipeline.py` rebuilds exactly the features `train.py` trained on. It exists because of a real bug — `other or ""` returns `NaN` in Python because NaN is truthy, which silently glued the string `"nan"` onto 78% of narratives and shifted predictions without any error. **Nothing crashed. The answers were just wrong.** Reintroducing that bug today moves the first prediction from 0.130 to 0.288, and the test fails. That must block a deploy.

**How it compares matters as much as what it compares, and CI is what proved it.** The test originally pinned five numbers written into the test file. That reads as equivalent and is not: because CI retrains before testing, hardcoded values quietly asserted something far stronger — that training reproduces bit-for-bit on any machine. It does not. Perturbing the embeddings by **1e-7**, the order of a float32 rounding difference between MKL on Windows and OpenBLAS on Linux, moves one of these predictions from **0.10 to 0.05**: a tree split is a threshold, and a value that drifts across one flips a leaf. With 384 embedding columns carrying 98% of the signal, one is always near an edge.

So `train.py` now records those five predictions into the bundle, and the test reads them from there. Same machine, same run, platform removed from the comparison — and the tolerance tightened from 1e-3 to 1e-4, because two code paths on one machine have no excuse to differ. This is the same rule the reliability figures follow: **a measured value travels inside the artefact; it is never copied out by hand.** Both cases were found the same way, by something failing that had looked correct.

**Prompt changes are product changes.** Skills live in `skills/*/SKILL.md`, so editing what a customer reads is a reviewed pull request with a diff — not a string buried in Python. The honest limit: automated checks can enforce the hard rules but cannot judge whether an explanation is *good*. Tone needs a human reviewer or an LLM-as-judge, and the pipeline should say so rather than imply coverage it does not have.

---

## 6. Evaluation and monitoring

Section 5 covers how the system is built and shipped. This one covers how anyone knows it still works, and what would tell them it had stopped.

### What "good" means, component by component

| what | metric | today | why this one |
|---|---|---|---|
| **ML ranking** | PR-AUC | **0.396** (baseline 0.157) | 15.7% of claims are declined; accuracy would score 0.843 for approving everything |
| **ML per segment** | AUC by country / device / claim type | 0.552 – 0.731 | the headline hides laptops at chance level |
| **ML calibration** | Brier | **0.119** | `times_baseline` is a ratio of a probability to the base rate. If the probabilities drift out of calibration, "4.36x normal" becomes meaningless while still looking precise |
| **Explanation conformance** | share of replies rejected by the guardrail | 0 in live testing | a rise means the model started breaking rules it used to keep |
| **Explanation cost** | tokens per call | ~1,900 | the dominant variable cost on Bedrock |
| **Latency** | `/predict` warm, `/explain` end to end | **0.28 s** / 17–50 s | two workloads, two expectations, two alarms |
| **Service** | `/health`, container restarts | healthy | startup scores a throwaway claim, so an unhealthy task never receives traffic |

The gap in that table is deliberate and worth naming: **nothing yet measures whether an explanation is *good*** — only whether it is *permitted*. That is the subject of the two sections below.

### Two kinds of check, and why both are needed

Conflating these is the most common mistake in LLM evaluation.

| | **guardrail** (built) | **evaluation** (designed) |
|---|---|---|
| when | inline, in the request path | offline, against a fixed set |
| coverage | **100% of traffic** | a sample |
| cost | zero — regex and Pydantic | one LLM call per criterion |
| determinism | total | a judge model, which can be wrong |
| effect | **blocks** the reply | **scores** it |
| answers | "is this allowed?" | "is this any good?" |

A guardrail cannot judge tone, and a judge must never sit in the request path — it would double latency and cost to gate on a model that is itself fallible. They are complementary, not alternatives.

### Detecting drift before the labels arrive

Claims data drifts, and this dataset already proves it: the decline rate moved from **~15% across 2022-23 to 24%, 36% and 43% over the 2024 quarters**. A model trained on the earlier period is scoring a different world.

The hard part is timing. **A claim decided today produces a label weeks later**, so accuracy metrics are always looking at the past. Three signals, in the order they become available:

| signal | needs labels? | what it catches |
|---|---|---|
| **input drift** — feature distributions vs the training set | no | the mix of countries, devices or claim types shifting |
| **prediction drift** — the distribution of `risk` | no | the model scoring systematically higher or lower; the **early warning** |
| **concept drift** — per-segment AUC once outcomes land | yes | the relationship itself changing; the **confirmation**, weeks late |

**Tooling: [Evidently](https://www.evidentlyai.com/ml-monitoring).** It ships 20+ statistical tests for tabular drift, handles prediction drift as a first-class case, and emits both an HTML report and JSON — so the same run feeds a human and a Grafana alarm. The reference distribution is the training set, which `train.py` already has in hand. Chosen over writing KS tests by hand because drift detection is a solved problem, and over a managed platform because this needs no account and no data leaving the VPC.

Per-segment thresholds, not one global alarm: a 5% shift in a segment holding 50 laptops means something different from the same shift across 2,678 smartphones.

### Evaluating the explanations

The design is a small fixed evaluation set — 5 to 10 claims chosen to cover the corners: strong and weak segments, sudden and gradual narratives, all three languages, an unknown segment. Both personas are generated for each, then scored.

**Deterministic scorers — free, and more of the criteria than expected fall here:**

| check | why it is measurable without a judge |
|---|---|
| summary length within the 80–120 words the skill asks for | the skill states a number and nothing currently enforces it |
| when `verdict` is `weak`, the adjuster note names the segment and its AUC | the whole point of carrying reliability into the prompt |
| readability of the customer text | "plain language" becomes a Flesch score rather than an opinion |
| every figure traceable to the facts | already enforced inline |

**LLM-as-judge — sampled, offline, never blocking:**

| criterion | why a regex cannot do it |
|---|---|
| **groundedness** of claims, not just numbers | a regex sees figures, not assertions |
| **no decision announced** to the customer | *"your claim is not covered"* and *"gradual wear is not covered"* share their words and invert their meaning. A live reply landed on exactly this boundary |
| **actionability** of the adjuster's checks | *"review the file"* is filler; *"confirm the incident date"* is work |
| tone | not reducible to a rule |

**Tooling: [`mlflow.genai.evaluate()`](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/)**, with code-based scorers for the first table and LLM judges for the second. Chosen for one reason above its features: **MLflow already holds the model metrics, the prompt hashes and the `@champion` alias**, so explanation quality lands on the same run as the model and the prompts that produced it. Adding [DeepEval](https://deepeval.com/) — pytest-native and a fine tool — would create a second, parallel record of what worked. One source of truth beats two better ones.

**[RAGAS](https://docs.ragas.io/) was considered and rejected:** its metrics are faithfulness, context precision and context recall, all of which score a *retrieval* step. There is no retrieval here. The facts are computed, not fetched.

**The honest constraint:** the prototype runs on a free tier capped at 50 requests a day. Ten claims across two personas is 20 calls to generate and roughly 60 more to judge — over the daily budget before anything is measured twice. The evaluation set is therefore small by necessity, and the judge stays a scheduled offline job rather than something that runs per release. On a paid endpoint neither limit applies.

### Responsible AI

**Fairness.** The model is materially weaker on small groups, and section 12 of the notebook measured it rather than assumed it: laptops 0.552, wearables 0.556, Finland 0.577, theft 0.583, against 0.713 overall. A single global threshold would mean something different for each of them while appearing even-handed. The system therefore **never auto-approves a claim in a segment it cannot rank**, whatever the score. That costs roughly 9.6% of volume routed to a human, and removes the category "the model guessed and we believed it".

The underlying cause is worth stating plainly because it points at the fix: feature importance shows the model **never splits on device type at all** — rank 452 of 456. It cannot tell a laptop from a phone. More laptop claims would help far more than more tuning.

**Transparency.** Three separate mechanisms, aimed at three different readers:

- **SHAP** turns 456 columns into four groups a person can argue with. The values are additive, so grouping them is exact rather than a summary.
- **Two audiences, one set of facts.** The customer gets plain language and no score; the adjuster gets the number, the wording that drove it and what to verify. Because both read the same facts object, the two accounts of a claim cannot contradict each other.
- **The model's own limits travel with it.** The adjuster is told `segment_auc` and `verdict` for the claim in front of them, read from the model bundle. No number is asserted by a prompt.

**Accountability.** The model ranks; a human decides. Nothing in the system issues a decline, and the adjuster skill forbids implying that the model decided anything.

**Data minimisation.** The API accepts 9 fields out of the 35 in a raw claim record. Everything else is refused rather than ignored — including `status`, the real outcome, which can therefore never reach the model or the language model.

### What is not measured, and why

Stating this is part of the plan, not an omission from it.

| gap | why it is open |
|---|---|
| explanation quality in production | no live traffic, and no user feedback loop to learn from |
| whether an adjuster agreed with the score | needs the decision recorded next to the prediction; that is the first thing to instrument in a real deployment |
| fairness across protected attributes | age, gender and postcode are not in the dataset, deliberately. Proxy discrimination through device value would need a separate audit |
| tone and helpfulness | the judge above is designed, not connected — see the free-tier constraint |

---

## 7. Cost

| component | driver | control |
|---|---|---|
| Fargate | per second, $0.04048/vCPU-hour | scale tasks, not workers — each worker holds its own copy of the model |
| Lambda | per invocation + duration | scales to zero when no explanations are requested |
| **Bedrock** | **per token — the dominant variable cost** | see below |
| ECR | per GB-month | 3.33 GB per image version, down from 11.2 GB |
| S3 | per GB-month | model artefacts are 17 MB each |
| NAT Gateway | hourly + per GB | **avoided entirely** via VPC endpoints |

**Controlling LLM cost** is the main lever, and the architecture already supports it:

- `/predict` is free of LLM cost — explanations are requested separately, not generated for every claim
- most claims are auto-approved and need no explanation at all
- API Gateway throttles `/explain` independently of `/predict`
- explanations are deterministic given a claim (`temperature=0`), so they are cacheable

---

## 8. What was actually built

The brief asks for a design *and*, where possible, a demonstration. Built and verified locally:

| | evidence |
|---|---|
| **REST API** | `src/api.py` — `/`, `/health`, `/predict`, `/explain`; warm at startup, `/health` answers in 131 ms while an explanation runs |
| **Container** | `Dockerfile` — builds, runs, healthcheck passes, **predictions identical to local (0.6861)** |
| **Model registry** | MLflow — `claim-model`, `@champion`, per-segment metrics, prompt hashes |
| **Training as code** | `train.py` — schedulable, CI-runnable, and the single source of the reliability figures the serving side reads |
| **Segment-aware routing** | a claim in a segment the model cannot rank is never auto-approved, whatever its score |
| **Input validation** | Pydantic rejects a claim with no narrative, and rejects `status` (the real outcome) being smuggled in |
| **Output validation** | schema *and* behavioural guardrails on every LLM reply; a breach is a 502, not a 200 |
| **Cost and quality telemetry** | one `llm_call` line per request: tokens, latency, outcome |
| **CI** | `.github/workflows/ci.yml` — retrains the model on a clean runner, then runs the suite against it, plus an independent `docker build`. No secret required |
| **Test suite** | **64 tests**, including the pipeline-drift gate and regression tests for two real LLM failures |

**Designed but not connected:** the Evidently drift job, the LLM-as-judge scorers, and a Terraform module. The first two are blocked on things a prototype does not have — production traffic and a paid LLM endpoint — rather than on effort; section 6 states which, and why. Terraform is left out because a module that has never been applied demonstrates less than a CI run anyone can click on, and the brief asks for IaC to be described rather than implemented.

**What running it actually taught us**, none of which was visible from reading the code:

| found by | what it was |
|---|---|
| retraining | the AUC figures hardcoded in a prompt had already gone stale |
| feature importance | `device_class` is never used — the model cannot tell a laptop from a phone |
| the first live LLM call | the customer explanation inverted a factor's meaning, and invented a 5-day SLA |
| the first live call after adding the guardrail | the guardrail itself rejected a correct reply over a thousands separator |
| timing a cold start | the first real request paid 24 seconds for lazily-built objects |
| holding a request open | `async def` on a blocking call froze the entire process |

---

## 9. Deliberately not chosen

| option | why not |
|---|---|
| **SageMaker endpoints** | 24/7 billing for a workload that is idle at night |
| **EKS** | cluster operations without cluster-scale problems |
| **Lambda for scoring** | 20-second model load becomes a cold start |
| **Multi-agent LLM orchestration** | the routing information — which audience, whether to score — is already known from the request. An orchestrator would add two LLM round-trips, triple latency, and create a failure mode where an internal note quoting model AUCs reaches a customer |
| **A feature store** | eight structured features on one dataset; the operational cost exceeds the benefit |
| **Fine-tuning an LLM** | 2,880 rows with 453 positives. Prompting reaches the ceiling this data supports |

> The guiding principle: start with the simplest architecture that meets the requirement and add governance as the portfolio grows. This is a claims queue, not a high-traffic API — Fargate plus Lambda plus Bedrock is proportionate, and recommending more would be over-engineering.
