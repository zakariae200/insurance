# GenAI-Powered Claim Approval Agent

[![CI](https://github.com/zakariae200/insurance/actions/workflows/ci.yml/badge.svg)](https://github.com/zakariae200/insurance/actions/workflows/ci.yml)

Predicts whether a device-insurance claim will be declined, and explains the result in
two registers — one for the policyholder, one for the adjuster who decides the case.

The claims are Dutch, Swedish and Finnish. The policy covers **sudden accidental damage**
and excludes gradual wear, so most of the signal is in what the customer wrote.

```
a claim arrives (9 fields, one of them free text)
        │
        ├─► /predict    risk 0.686 · 4.36x normal · "review"
        │               + which groups of information drove it (SHAP)
        │               + how much this score can be trusted for THIS claim
        │
        └─► /explain    customer  → plain language, next steps, never a score
                        adjuster  → the number, the wording behind it, what to verify
```

---

## What it achieves

| | |
|---|---|
| **PR-AUC 0.396** | against a 0.157 base rate — 2.5x better than chance at finding declines |
| ROC-AUC 0.713 · Brier 0.119 | ranking quality and calibration, group-aware 5-fold CV |
| **16x** | same claim, same policy: a *gradual* narrative scores 0.686, a *sudden accident* 0.042 |
| **64 tests** | including a gate that fails if serving ever drifts from training |
| 3.33 GB image | down from 11.2 GB; on Fargate, image size *is* cold-start latency |

The model learned the policy rule from the narrative alone. That contrast is the
demonstration worth looking at first.

**And the limitation that shapes the design:** the headline 0.713 hides laptops at
**0.552** — barely above a coin toss. Feature importance shows the model never splits on
device type at all, so it cannot tell a laptop from a phone. Claims in segments it cannot
rank are **never auto-approved**, whatever the score.

---

## Quickstart

```bash
pip install -r requirements.txt
python train.py                     # ~4 min: builds claim_model.joblib, logs to MLflow
pytest tests -q                     # 64 tests
```

Serve it:

```bash
uvicorn src.api:app --port 8000
```

Then open **http://127.0.0.1:8000/docs** for an interactive page where you can paste a
claim. Startup takes ~26 s — the service scores a throwaway claim before accepting
traffic, so the first real request does not pay for it.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"issueDesc":"het scherm werkt al maanden langzaam, ik heb hem nooit laten vallen",
       "country":"NL","coverage":"ADLD","claimType":"Accidental Damage",
       "policyStatus":"Active","productName":"NL_ADLD_12M_UPFRONT_SMARTPHONE",
       "rrp":1449,"excessFee":59}'
```

In a container:

```bash
docker build -t claim-api .
docker run -d -p 8000:8000 \
  -v "$(pwd)/claim_model.joblib:/app/claim_model.joblib:ro" \
  --env-file .env \
  claim-api
```

The trained model is **mounted, not baked in** — a retrain must not require an
application rebuild. In production it comes from S3 or the model registry at deploy time.

---

## Configuration

Create a `.env` file at the repository root; `src/__init__.py` loads it before anything
reads its settings. Real environment variables always win, so `REVIEW_THRESHOLD=0.1
uvicorn ...` behaves as expected. Containers use injected variables and no file.

| variable | default | what it does |
|---|---|---|
| `OPENROUTER_API_KEY` | — | **required for `/explain` only.** `/predict` works without it |
| `LLM_MODEL` | `openai/gpt-oss-20b:free` | which model writes the explanations |
| `REVIEW_THRESHOLD` | `0.20` | above this risk, a human reviews. A business decision, not a technical one |
| `WEAK_AUC` | `0.62` | below this segment AUC, the model is treated as guessing |
| `MODEL_PATH` | `./claim_model.joblib` | where the trained bundle lives |
| `LOG_LEVEL` | `INFO` | `INFO` emits one `llm_call` line per explanation |
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | point at a hosted tracking server in production |

A free OpenRouter key is capped at **50 requests/day** and has no SLA — fine for a demo,
not for customer traffic. See [ARCHITECTURE.md](ARCHITECTURE.md) §2 for why production
would use Bedrock instead.

---

## The two personas

Both receive **the same facts object**. Only the instructions differ, which is why two
explanations of one claim cannot contradict each other. Instructions live in
[`skills/*/SKILL.md`](skills/), so changing what a customer reads is a reviewed diff
rather than a string buried in Python.

Same claim, a laptop with a gradual-damage narrative:

**Customer** — no score, no jargon, no invented commitments:

> *"Your description suggests the issue may have developed gradually rather than from a
> single accident, which is something we need to look at carefully. The amount you're
> claiming is typical for this type of claim... We'll be in touch soon with the outcome."*

**Adjuster** — the number, and how much to trust it:

> *"Risk score 0.6861 (4.36× normal) is driven mainly by the customer's claim that the
> screen has been slow for months. **The model's reliability for laptops is weak
> (segment_auc 0.552), so the score should be treated with caution.**"*

That `0.552` is **not written in the prompt.** It is measured by `train.py`, stored in the
model bundle, and read at request time — so a retrain updates what the adjuster is told
without anyone editing a prompt. The same figure decides the routing.

Every reply is validated before a reader sees it: schema, no score in customer text, and
no figure the adjuster was not given. A breach returns 502, never a 200.

---

## Where to find what

| brief section | where |
|---|---|
| **1. ML modelling** | [ml.ipynb](ml.ipynb) — the full build, section by section |
| **2. GenAI explanations** | [src/explain.py](src/explain.py) · [skills/](skills/) · [ARCHITECTURE.md](ARCHITECTURE.md) §5 |
| **3. Deployment & MLOps** | [src/api.py](src/api.py) · [Dockerfile](Dockerfile) · [train.py](train.py) · [.github/workflows/ci.yml](.github/workflows/ci.yml) · [ARCHITECTURE.md](ARCHITECTURE.md) §1–5 |
| **4. Evaluation & monitoring** | [ARCHITECTURE.md](ARCHITECTURE.md) §6 |

Reading order if you have ten minutes: this file, then `ARCHITECTURE.md` §6, then
`ml.ipynb` section 12.

### The code

| file | what it holds |
|---|---|
| [src/pipeline.py](src/pipeline.py) | rebuilds training features for one claim, scores it, groups SHAP into four readable buckets, and reports how reliable the score is for that claim |
| [src/explain.py](src/explain.py) | one facts object → two personas; validates every reply before it is served |
| [src/api.py](src/api.py) | `/`, `/health`, `/predict`, `/explain` |
| [train.py](train.py) | training as a command: evaluates per segment, writes the bundle, registers to MLflow |
| [tests/](tests/) | 64 tests, 29 of which need no model and no network |

---

## Testing

```bash
pytest tests -q                       
pytest tests/test_explain.py -q       
```

---

## Honest limits

- **The model ranks; it does not decide.** Nothing here issues a decline.
- **The prototype's LLM is a free tier.** Production would use Bedrock in `eu-central-1`:
  these are EU personal data, and the design says so rather than glossing over it.
