"""
Tests for src/explain.py

These cover the guardrail, not the language model. The skills state their rules in prose;
this module restates them as code, and these tests prove the code actually refuses.

Two of them replay real failures. Running the live model against the skills as first
written produced a customer letter that said the amounts "reduce the likelihood of a
claim being approved" - the exact opposite of the fact it was given - and one that
promised contact "within 5 business days", a commitment nobody had made. Both parsed as
valid JSON and would have been served with a 200. The prompts were fixed; these tests
exist so a future prompt cannot reintroduce either.

No API key and no network is needed: the validator is a pure function.

Run with:   python -m pytest tests/test_explain.py -v
"""

import json
import logging
import os
import time

import openai
import pytest

from src import load_env_file
from src.explain import (
    SKILLS,
    _ask,
    _record,
    explain,
    adjuster_breaches,
    canonical,
    customer_breaches,
    load_skill,
    parse_json,
    validate,
)

# What the model was told. The adjuster may quote any figure in here and nothing else.
FACTS = {
    "country": "NL",
    "device": "LAPTOP",
    "device_value": 1449,
    "excess_fee": 59,
    "risk_score": 0.6861,
    "normal_rate": 0.1573,
    "times_normal": 4.36,
    "routing": "review",
    "model_reliability": {"overall_auc": 0.713, "segment": "LAPTOP",
                          "segment_auc": 0.552, "verdict": "weak"},
    "what_drove_it": [{"name": "cost and excess", "effect": -0.301,
                       "direction": "reduces risk"}],
}

GOOD_CUSTOMER = {
    "summary": "Thank you for telling us what happened to your laptop. From what you "
               "describe, the screen problem seems to have developed gradually rather "
               "than in a single accident, and that is the part we need to look at.",
    "why": ["Your description points to a problem that built up over time.",
            "The amounts involved are unremarkable, which counts in your favour."],
    "next_steps": ["Send us any photographs of the damage that you have.",
                   "We will be in touch once the review is complete."],
}

GOOD_ADJUSTER = {
    "summary": "Risk 0.6861, 4.36x the normal rate, driven by the narrative.",
    "key_signals": ["gradual onset wording increases risk",
                    "cost and excess -0.301 reduces risk"],
    "checks": ["Confirm whether a single event occurred",
               "Verify the policy was active on the damage date"],
    "confidence_note": "Overall AUC 0.713 but LAPTOP sits at 0.552, so weight it lightly.",
}


# --------------------------------------------------------------------------- #
# 1. valid replies pass through untouched
# --------------------------------------------------------------------------- #

def test_a_good_customer_reply_is_accepted():
    assert validate(GOOD_CUSTOMER, "customer", FACTS) == GOOD_CUSTOMER


def test_a_good_adjuster_reply_is_accepted():
    assert validate(GOOD_ADJUSTER, "adjuster", FACTS) == GOOD_ADJUSTER


# --------------------------------------------------------------------------- #
# 2. the schema each skill asks for is now enforced
# --------------------------------------------------------------------------- #

def test_a_missing_section_is_refused():
    """A reply without next_steps is still valid JSON, and still useless to the reader."""
    incomplete = {k: v for k, v in GOOD_CUSTOMER.items() if k != "next_steps"}
    result = validate(incomplete, "customer", FACTS)

    assert "error" in result
    assert "next_steps" in result["error"]
    assert result["rejected"] == incomplete


def test_the_wrong_persona_shape_is_refused():
    """An adjuster note sent to the customer schema must not slip through."""
    result = validate(GOOD_ADJUSTER, "customer", FACTS)
    assert "error" in result


def test_extra_invented_sections_are_refused():
    result = validate({**GOOD_CUSTOMER, "decision": "declined"}, "customer", FACTS)
    assert "error" in result


# --------------------------------------------------------------------------- #
# 3. the customer must never see the score - replay of a real failure
# --------------------------------------------------------------------------- #

def test_a_leaked_score_never_reaches_the_customer():
    leaked = {**GOOD_CUSTOMER,
              "summary": GOOD_CUSTOMER["summary"] + " Our system rated this claim 0.69."}
    result = validate(leaked, "customer", FACTS)

    assert "error" in result
    assert "score-shaped" in result["error"]


def test_a_leaked_percentage_never_reaches_the_customer():
    leaked = {**GOOD_CUSTOMER,
              "summary": GOOD_CUSTOMER["summary"] + " This claim is 69% likely to fail."}
    assert "error" in validate(leaked, "customer", FACTS)


@pytest.mark.parametrize("word", ["score", "model", "probability", "algorithm"])
def test_internal_vocabulary_never_reaches_the_customer(word):
    leaked = {**GOOD_CUSTOMER,
              "summary": GOOD_CUSTOMER["summary"] + f" Our {word} looked at this."}
    assert "error" in validate(leaked, "customer", FACTS)


def test_an_invented_timeline_is_refused():
    """Measured failure: the model promised contact "within 5 business days".

    Nothing in the facts mentions a timeline, so that is a commitment invented on the
    insurer's behalf.
    """
    invented = {**GOOD_CUSTOMER,
                "next_steps": ["We will contact you within 5 business days.",
                               "Send us any photographs you have."]}
    result = validate(invented, "customer", FACTS)

    assert "error" in result
    assert "timeline" in result["error"]


# --------------------------------------------------------------------------- #
# 4. the adjuster may quote figures, but only the ones it was given
# --------------------------------------------------------------------------- #

def test_an_invented_auc_is_refused():
    """The one number that would make a human trust the model more than they should."""
    invented = {**GOOD_ADJUSTER,
                "confidence_note": "The model reaches AUC 0.94 on laptops, so this is solid."}
    result = validate(invented, "adjuster", FACTS)

    assert "error" in result
    assert "absent from the facts" in result["error"]


def test_rounding_a_real_figure_is_allowed():
    """0.71 for a measured 0.713 is honest shorthand, not an invention."""
    rounded = {**GOOD_ADJUSTER,
               "confidence_note": "Overall AUC 0.71, LAPTOP 0.55 - weight it lightly."}
    assert validate(rounded, "adjuster", FACTS) == rounded


def test_a_thousands_separator_is_not_an_invented_number():
    """Replay of a live false positive: the facts said 1449, the model wrote "1,449".

    The guardrail rejected a correct note over a comma. A guardrail that blocks good
    answers gets switched off, which is worse than not having one.
    """
    assert not adjuster_breaches("device value 1,449 EUR", FACTS)
    assert not adjuster_breaches("device value 1449 EUR", FACTS)
    assert adjuster_breaches("device value 9,999 EUR", FACTS)


@pytest.mark.parametrize("written,expected", [
    ("1,449", "1449"),      # thousands separator
    ("1449", "1449"),
    ("0,71", "0.71"),       # decimal comma, as written in NL/SE/FI
    ("0.71", "0.71"),
])
def test_numbers_are_compared_in_one_spelling(written, expected):
    assert canonical(written) == expected


def test_the_adjuster_is_allowed_to_quote_the_score():
    """The opposite rule to the customer: this reader can interpret the number."""
    assert not adjuster_breaches("risk 0.6861, 4.36x normal", FACTS)
    assert customer_breaches("risk 0.6861, 4.36x normal")


# --------------------------------------------------------------------------- #
# 5. the plumbing around the model
# --------------------------------------------------------------------------- #

def test_dead_factors_are_not_sent_to_the_model(monkeypatch):
    """"type of device" contributes exactly 0 on the current model - the tree never
    splits on it. Sending a reader a factor that says "no real effect" invites a
    sentence about nothing; measured, an effect of +0.0004 produced "some details of
    your cover need confirming" in a customer letter.

    /predict still returns all four groups. Only the language model is spared them.
    """
    sent = {}

    class Spy:
        def create(self, **kwargs):
            sent.update(json.loads(kwargs["messages"][1]["content"]))
            raise RuntimeError("stop before the network")

    monkeypatch.setattr(openai, "OpenAI",
                        lambda **kw: type("C", (), {"chat": type("H", (), {"completions": Spy()})()})())
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")

    scored = {"narrative": "x", "risk": 0.1, "baseline_risk": 0.15, "times_baseline": 0.7,
              "band": "auto-approve", "reliability": {"verdict": "ok"},
              "factors": [{"name": "what the customer described", "effect": 1.2,
                           "direction": "increases risk"},
                          {"name": "type of device", "effect": 0.0,
                           "direction": "no real effect"}]}
    explain({"productName": "NL_ADLD_12M_UPFRONT_SMARTPHONE"}, scored, "customer")

    names = [f["name"] for f in sent["what_drove_it"]]
    assert names == ["what the customer described"]


def test_skills_load_without_their_frontmatter():
    """The YAML block is metadata for humans; sending it would be paid-for noise."""
    for folder in SKILLS.values():
        body = load_skill(folder)
        assert not body.startswith("---")
        assert body.startswith("# ")


def test_a_fenced_reply_is_still_parsed():
    """Measured: gpt-oss-20b wraps JSON in a markdown fence despite response_format."""
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('  {"a": 1}  ') == {"a": 1}


# --------------------------------------------------------------------------- #
# 6. retries, cost logging and configuration
# --------------------------------------------------------------------------- #

class _Boom:
    """Fails a set number of times, then succeeds - a stand-in for a rate-limited API."""

    def __init__(self, failures: int, error_name: str = "RateLimitError"):
        self.remaining = failures
        self.calls = 0
        self.error = type(error_name, (Exception,), {})

    def create(self, **kwargs):
        self.calls += 1
        if self.remaining:
            self.remaining -= 1
            raise self.error("rate limited")
        return "a reply"


def _client(completions):
    return type("C", (), {"chat": type("Chat", (), {"completions": completions})()})()


def test_a_rate_limit_is_retried(monkeypatch):
    """The free tier returns 429 above 20 requests a minute; a short pause clears it."""
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    api = _Boom(failures=2)

    assert _ask(_client(api), "m", "customer", FACTS) == "a reply"
    assert api.calls == 3, "expected two failures then a success"


def test_retries_give_up_rather_than_loop_forever(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    api = _Boom(failures=99)

    with pytest.raises(Exception):
        _ask(_client(api), "m", "customer", FACTS)
    assert api.calls == 3


def test_a_bad_request_is_not_retried(monkeypatch):
    """Retrying a rejected key or a malformed request just burns quota."""
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    api = _Boom(failures=99, error_name="AuthenticationError")

    with pytest.raises(Exception):
        _ask(_client(api), "m", "customer", FACTS)
    assert api.calls == 1, "a permanent failure must fail on the first attempt"


def test_every_call_records_its_cost_and_outcome(caplog):
    """Token count, latency and outcome in one greppable line - the monitoring signal."""
    usage = type("U", (), {"prompt_tokens": 700, "completion_tokens": 180,
                           "total_tokens": 880})()
    with caplog.at_level(logging.INFO, logger="src.explain"):
        _record("adjuster", "openai/gpt-oss-20b:free", "ok", time.perf_counter(), usage)

    line = caplog.text
    assert "total_tokens=880" in line
    assert "outcome=ok" in line
    assert "persona=adjuster" in line
    assert "latency_ms=" in line


def test_a_dotenv_file_never_overrides_a_real_variable(tmp_path, monkeypatch):
    """`REVIEW_THRESHOLD=0.1 uvicorn ...` must beat whatever the file says."""
    env_file = tmp_path / ".env"
    env_file.write_text('FROM_FILE=file-value\nALREADY_SET="file-value"\n')
    monkeypatch.setenv("ALREADY_SET", "real-value")

    load_env_file(env_file)

    assert os.environ["FROM_FILE"] == "file-value"
    assert os.environ["ALREADY_SET"] == "real-value"


def test_a_missing_dotenv_file_is_not_an_error(tmp_path):
    """Containers have no .env - the orchestrator supplies real variables."""
    load_env_file(tmp_path / "does-not-exist")
