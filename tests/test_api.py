"""
Tests for src/api.py

These cover the contract - what the API accepts, what it refuses, and what it returns.
The two refusal tests matter most, because both close gaps that would otherwise produce
confident nonsense:

  * a claim with no narrative would still score, but the text carries most of the signal
    so that number is close to meaningless
  * a raw claim record contains `status` - the real outcome - and letting it through
    would hand the language model the answer it is meant to be explaining

/explain is not exercised against a live model here. It costs one of 50 daily free-tier
requests and takes ~50 seconds, so tests cover the paths around it instead.

Run with:   python -m pytest tests -v
"""

import os

import pytest
from fastapi.testclient import TestClient

from src.api import app

VALID_CLAIM = {
    "issueDesc": "het scherm werkt al maanden langzaam, ik heb hem nooit laten vallen",
    "country": "NL",
    "coverage": "ADLD",
    "claimType": "Accidental Damage",
    "policyStatus": "Active",
    "productName": "NL_ADLD_12M_UPFRONT_SMARTPHONE",
    "rrp": 1449,
    "excessFee": 59,
}


@pytest.fixture(scope="module")
def client():
    # the context manager triggers the lifespan handler, which loads the model once
    with TestClient(app) as test_client:
        yield test_client


# --------------------------------------------------------------------------- #
# the service is up
# --------------------------------------------------------------------------- #

def test_health_reports_a_loaded_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_trained_on"] == 2880
    assert body["baseline_decline_rate"] == pytest.approx(0.157, abs=0.01)


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #

def test_predict_scores_a_claim(client):
    body = client.post("/predict", json=VALID_CLAIM).json()

    assert 0.0 <= body["risk"] <= 1.0
    assert body["band"] in {"review", "auto-approve"}
    assert len(body["factors"]) == 4
    assert body["narrative"] == VALID_CLAIM["issueDesc"]


def test_gradual_damage_scores_higher_than_a_drop(client):
    """The policy covers sudden accidents, not wear. The model should reflect that."""
    gradual = client.post("/predict", json=VALID_CLAIM).json()
    sudden = client.post("/predict", json={
        **VALID_CLAIM,
        "issueDesc": "ik liep op straat en mijn telefoon viel op de stoep, het scherm is gebarsten",
    }).json()

    assert gradual["risk"] > sudden["risk"] * 2, (
        f"expected the gradual-damage narrative to score much higher: "
        f"gradual={gradual['risk']}, sudden={sudden['risk']}"
    )


# --------------------------------------------------------------------------- #
# what the API refuses - the important half
# --------------------------------------------------------------------------- #

def test_a_claim_with_no_narrative_is_rejected(client):
    """Closes the gap left open in the pipeline: scoring without text is meaningless."""
    claim = {k: v for k, v in VALID_CLAIM.items() if k != "issueDesc"}
    response = client.post("/predict", json=claim)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "issueDesc"]


def test_the_real_outcome_cannot_be_smuggled_in(client):
    """`status` is the answer. If it reached the LLM it would explain a fact it was told."""
    response = client.post("/predict", json={**VALID_CLAIM, "status": "Declined"})

    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "extra_forbidden"


@pytest.mark.parametrize("field,bad_value", [
    ("issueDesc", "too short"),     # min_length=10
    ("rrp", 0),                     # gt=0, and it is a divisor for excess_ratio
    ("excessFee", -5),              # ge=0
])
def test_nonsense_values_are_rejected(client, field, bad_value):
    response = client.post("/predict", json={**VALID_CLAIM, field: bad_value})
    assert response.status_code == 422


def test_unknown_persona_is_rejected(client):
    response = client.post("/explain", json={**VALID_CLAIM, "persona": "lawyer"})
    assert response.status_code == 422


def test_explain_says_so_when_no_llm_is_configured(client, monkeypatch):
    """/predict must keep working even when the language model is unavailable."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    response = client.post("/explain", json={**VALID_CLAIM, "persona": "customer"})
    assert response.status_code == 503
    assert "OPENROUTER_API_KEY" in response.json()["detail"]

    assert client.post("/predict", json=VALID_CLAIM).status_code == 200
