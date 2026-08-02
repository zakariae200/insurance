"""
REST API over the claim model.

Three endpoints:

    GET  /health           is the model loaded and ready?
    POST /predict          claim -> risk score and the factors behind it
    POST /explain          claim -> score plus an explanation for one audience

Run it with:

    uvicorn src.api:app --reload

Then open http://127.0.0.1:8000/docs for an interactive page where you can paste a
claim and try it.

Two design points worth knowing:

* The request model below is the contract. It makes issueDesc REQUIRED, which closes a
  real gap: the pipeline will happily score a claim with no narrative, but since the text
  carries most of the signal that number is close to meaningless. Better a clear 422 than
  a confident wrong answer.
* It also acts as an allowlist. A raw claim record has 35 fields including `status` - the
  real outcome - and anything not declared here is rejected, so the outcome can never
  reach the model or the language model.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.explain import DEFAULT_MODEL, SKILLS, explain
from src.pipeline import get_scorer

# uvicorn configures handlers for its own loggers only, so without this the per-call
# cost and latency lines in explain.py are emitted and then dropped on the floor - the
# logger has nowhere to write. Attaching one to the root logger is what makes them
# reach stdout, which on ECS is what CloudWatch reads.
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)-7s %(name)s %(message)s",
)

# Loading the model takes ~20 seconds (a 90 MB embedding model), so it happens once when
# the server starts rather than on every request.
STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    scorer = get_scorer()

    # Score one throwaway claim before accepting traffic. Both heavy objects are built
    # lazily - the 90 MB embedder and the SHAP explainer - so without this the first
    # real request pays for them: measured at 24 seconds against 0.3 for every request
    # after it. Worse, a missing shap or a corrupt bundle would surface as a 500 on a
    # customer's claim while /health still cheerfully reported "ok". Failing here means
    # failing at startup, where an orchestrator can see it and not route traffic.
    scorer.score({"issueDesc": "warm up", "country": "NL", "coverage": "ADLD",
                  "claimType": "Accidental Damage", "policyStatus": "Active",
                  "productName": "NL_ADLD_12M_UPFRONT_SMARTPHONE",
                  "rrp": 1.0, "excessFee": 0.0})

    STATE["scorer"] = scorer
    yield
    STATE.clear()


app = FastAPI(
    title="Claim Approval API",
    description="Predicts whether an insurance claim will be declined, and explains why.",
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# what a request looks like
# --------------------------------------------------------------------------- #

class Claim(BaseModel):
    """The nine fields the model actually uses. Anything else is rejected."""

    model_config = {"extra": "forbid"}      # reject unknown fields rather than ignore them

    issueDesc: str = Field(
        min_length=10,
        description="What the customer wrote about how the damage happened. Required - "
                    "this is where most of the model's signal comes from.",
        examples=["het scherm werkt al maanden langzaam, ik heb hem nooit laten vallen"],
    )
    country: str = Field(examples=["NL"], description="NL, SE or FI")
    coverage: str = Field(examples=["ADLD"], description="ADLD or ADLD/THEFT")
    claimType: str = Field(examples=["Accidental Damage"],
                           description="Accidental Damage, Liquid Damage or Theft")
    policyStatus: str = Field(examples=["Active"], description="Active, Grace Period or InActive")
    productName: str = Field(examples=["NL_ADLD_12M_UPFRONT_SMARTPHONE"],
                             description="The product code. The device type is parsed from it.")
    rrp: float = Field(gt=0, examples=[1449], description="Device value, in local currency")
    excessFee: float = Field(ge=0, examples=[59], description="Customer excess, in local currency")
    other: str | None = Field(default=None, description="Optional extra note from the customer")


class ExplainRequest(Claim):
    persona: str = Field(default="customer",
                         description=f"Who is reading. One of: {', '.join(SKILLS)}")


# --------------------------------------------------------------------------- #
# endpoints
# --------------------------------------------------------------------------- #

@app.get("/", tags=["service"])
def root() -> dict:
    """Where to go next.

    Without this, opening the base URL returns FastAPI's default 404 body, which
    reads like the service is broken. It is the first thing anyone clicks.
    """
    return {
        "service": "Claim Approval API",
        "docs": "/docs",
        "endpoints": {
            "GET /health": "is the model loaded",
            "POST /predict": "score a claim, with the factors behind it",
            "POST /explain": "score a claim and explain it for customer or adjuster",
        },
    }


@app.get("/health", tags=["service"])
def health() -> dict:
    """Is the service up and the model loaded?"""
    scorer = STATE.get("scorer")
    return {
        "status": "ok" if scorer else "loading",
        "model_trained_on": scorer.bundle["trained_on"] if scorer else None,
        "baseline_decline_rate": round(scorer.base_rate, 4) if scorer else None,
        "llm_configured": bool(os.getenv("OPENROUTER_API_KEY")),
        "llm_model": DEFAULT_MODEL,
    }


@app.post("/predict", tags=["scoring"])
def predict(claim: Claim) -> dict:
    """Score a claim.

    Returns the risk, how it compares to a normal claim, whether it can be auto-approved,
    and which groups of information drove the result.
    """
    return STATE["scorer"].score(claim.model_dump())


@app.post("/explain", tags=["scoring"])
def explain_endpoint(request: ExplainRequest) -> dict:
    """Score a claim and explain it for one audience.

    `customer` gets plain language and next steps, and never sees the score.
    `adjuster` gets the number, the wording that drove it, and what to verify.

    This endpoint calls a language model, so it is slower than /predict - expect
    tens of seconds on the free tier.

    Deliberately `def`, not `async def`. The work underneath is a blocking HTTP call
    with a 90-second timeout; on the event loop it would freeze every other request in
    the process, /health included. That is not theoretical here - the Dockerfile
    healthcheck times out after 5 seconds and gives up after three, so one slow
    explanation would get the task killed mid-request. FastAPI runs a sync endpoint in
    a threadpool, which is exactly what blocking work wants.
    """
    if request.persona not in SKILLS:
        raise HTTPException(422, f"unknown persona '{request.persona}', "
                                 f"expected one of {list(SKILLS)}")
    if not os.getenv("OPENROUTER_API_KEY"):
        raise HTTPException(503, "no OPENROUTER_API_KEY set - /predict still works")

    claim = request.model_dump(exclude={"persona"})
    scored = STATE["scorer"].score(claim)
    explanation = explain(claim, scored, request.persona)

    if "error" in explanation:
        raise HTTPException(502, f"the language model call failed: {explanation['error']}")

    return {"persona": request.persona, "assessment": scored, "explanation": explanation}
