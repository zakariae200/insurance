"""
Turn a scored claim into an explanation written for a specific audience.

pipeline.py gives us a risk score and a list of factors. That is not an explanation - a
customer cannot act on "0.79" and an adjuster cannot verify it. This module sends those
facts to a language model along with a skill, and gets back something the reader can use.

Design notes:

* Instructions live in skills/<name>/SKILL.md, so a prompt change is reviewable and
  revertable like any other code change.
* Every persona receives the SAME facts object. Only the skill differs, which means two
  explanations of one claim can never contradict each other.
* The API is asked to enforce JSON (response_format), rather than us hoping the model
  obeys an instruction and then repairing the reply.

    from src.explain import explain

    explain(claim, scored, "customer")
    explain(claim, scored, "adjuster")
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from src.pipeline import device_from_product_code

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SKILL_DIR = PROJECT_ROOT / "skills"

DEFAULT_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b:free")
API_BASE = "https://openrouter.ai/api/v1"

SKILLS = {"customer": "customer-explanation",
          "adjuster": "adjuster-explanation"}

LOG = logging.getLogger(__name__)

# Failures a second attempt can actually fix. A malformed reply or a rejected key is
# not on this list: retrying those burns quota to reproduce the same answer.
RETRYABLE = {"RateLimitError", "APITimeoutError", "APIConnectionError",
             "InternalServerError", "APIError"}


# --------------------------------------------------------------------------- #
# what a valid reply looks like
#
# A skill *asks* for a shape. Asking is not enforcing: a reply missing next_steps, or
# one that leaks the risk score into a customer letter, parses as perfectly good JSON
# and would be served with a 200. Both of those happened during testing, so the rules
# the skills state in prose are restated here as code that can refuse.
# --------------------------------------------------------------------------- #

class CustomerExplanation(BaseModel):
    model_config = {"extra": "forbid"}

    summary: str = Field(min_length=40)
    why: list[str] = Field(min_length=2, max_length=3)
    next_steps: list[str] = Field(min_length=2, max_length=3)


class AdjusterExplanation(BaseModel):
    model_config = {"extra": "forbid"}

    summary: str = Field(min_length=20)
    key_signals: list[str] = Field(min_length=2, max_length=4)
    checks: list[str] = Field(min_length=2, max_length=4)
    confidence_note: str = Field(min_length=10)


SCHEMAS = {"customer": CustomerExplanation, "adjuster": AdjusterExplanation}

# A score looks like a decimal or a percentage. The customer must never see one.
SCORE_SHAPED = re.compile(r"\d+[.,]\d+|\d+\s*%")

# Internal vocabulary. "Our model scored you" is exactly the sentence to prevent.
INTERNAL_WORDS = ("score", "model", "probabilit", "algorithm", "auc", "prediction")

# Measured: the model wrote "we will contact you within 5 business days" when nothing
# in the facts said so. A promise the insurer never made is worse than no promise.
INVENTED_TIMELINE = re.compile(
    r"\d+\s*(?:business\s+|working\s+)?(?:day|week|hour|month)s?\b", re.IGNORECASE)

NUMBER = re.compile(r"\d+(?:[.,]\d{3})*(?:[.,]\d+)?")


def canonical(value: str) -> str:
    """Put a written number into one form so two spellings of it compare equal.

    Measured against the live model: the facts carry a device value of 1449 and the
    reply wrote "1,449". Both are the same number, and a guardrail that rejects a
    correct answer over a thousands separator is worse than no guardrail - people
    switch it off. Grouping separators are dropped; a decimal comma becomes a point.
    """
    if re.fullmatch(r"\d{1,3}(?:[,   ]\d{3})+", value):
        return re.sub(r"[,   ]", "", value)
    return value.replace(",", ".")


def customer_breaches(text: str) -> list[str]:
    """Hard rules from customer-explanation/SKILL.md, as checks rather than requests."""
    problems = []
    if found := SCORE_SHAPED.findall(text):
        problems.append(f"leaked a score-shaped number {sorted(set(found))}")
    if found := [w for w in INTERNAL_WORDS if w in text.lower()]:
        problems.append(f"used internal vocabulary {found}")
    if found := INVENTED_TIMELINE.findall(text):
        problems.append(f"promised a timeline absent from the facts {sorted(set(found))}")
    return problems


def adjuster_breaches(text: str, facts: dict) -> list[str]:
    """The adjuster may quote figures, but only figures it was actually given.

    A rounded quote is fine - writing 0.71 for a measured 0.713 is honest shorthand -
    so a number counts as grounded when it is a prefix of a known one or vice versa.
    Anything else was invented, and an invented AUC is the one number in this system
    that would make a human trust the model more than they should.
    """
    known = {canonical(n) for n in NUMBER.findall(json.dumps(facts, ensure_ascii=False))}
    invented = sorted(
        written for written in set(NUMBER.findall(text))
        if not any(k.startswith(canonical(written)) or canonical(written).startswith(k)
                   for k in known)
    )
    return [f"quoted numbers absent from the facts {invented}"] if invented else []


def validate(reply: dict, persona: str, facts: dict) -> dict:
    """Return the reply, or an error explaining why it cannot be shown to this reader."""
    try:
        checked = SCHEMAS[persona](**reply).model_dump()
    except ValidationError as error:
        summary = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
                            for e in error.errors())
        return {"error": f"reply did not match the {persona} schema - {summary}",
                "persona": persona, "rejected": reply}

    text = json.dumps(checked, ensure_ascii=False)
    breaches = (customer_breaches(text) if persona == "customer"
                else adjuster_breaches(text, facts))
    if breaches:
        return {"error": f"reply broke the {persona} rules - {'; '.join(breaches)}",
                "persona": persona, "rejected": checked}

    return checked


@lru_cache(maxsize=8)
def load_skill(name: str) -> str:
    """Read skills/<name>/SKILL.md and return the body, dropping the YAML frontmatter.

    The frontmatter is metadata for humans and discovery; the model needs the
    instructions underneath it.
    """
    path = SKILL_DIR / name / "SKILL.md"
    if not path.exists():
        raise FileNotFoundError(f"no skill at {path}")

    text = path.read_text(encoding="utf-8")
    body = re.match(r"^---\n.*?\n---\n(.*)$", text, re.DOTALL)
    return (body.group(1) if body else text).strip()


def parse_json(text: str) -> dict:
    """Parse a model reply, tolerating a markdown code fence around it.

    We ask the API to enforce JSON with response_format, but OpenRouter passes that
    through to the upstream provider and free-tier providers do not reliably honour it -
    measured: gpt-oss-20b returns '```json\\n{...}\\n```' even with the flag set. Two
    lines of tolerance is cheaper than losing the reply.
    """
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    return json.loads(cleaned)


def _record(persona: str, model: str, outcome: str, started: float, usage=None) -> None:
    """One line per call: what it cost, how long it took, and whether it was usable.

    Three signals a production system needs, and they all come from the same place:

    * `total_tokens` is the bill. On Bedrock this is the dominant variable cost, so it
      has to be attributable per call rather than discovered on an invoice.
    * `latency_ms` is the user-facing number. /predict answers in 0.1s; this endpoint
      takes tens of seconds, and the gap is the whole reason the two are separate.
    * `outcome` is quality. A rising share of `rejected` means the model started
      breaking the rules the skills set - drift you would otherwise only find by
      reading explanations by hand.
    """
    LOG.info(
        "llm_call persona=%s model=%s outcome=%s latency_ms=%d "
        "prompt_tokens=%s completion_tokens=%s total_tokens=%s",
        persona, model, outcome, (time.perf_counter() - started) * 1000,
        getattr(usage, "prompt_tokens", None),
        getattr(usage, "completion_tokens", None),
        getattr(usage, "total_tokens", None),
    )


def _ask(client, model: str, persona: str, facts: dict, attempts: int = 3):
    """Call the model, retrying only what a retry can fix.

    The free tier returns 429 at 20 requests a minute, which a short backoff clears.
    Anything else is raised immediately - failing fast beats failing slowly.
    """
    for attempt in range(1, attempts + 1):
        try:
            return client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": load_skill(SKILLS[persona])},
                    {"role": "user", "content": json.dumps(facts, ensure_ascii=False)},
                ],
                response_format={"type": "json_object"},
                temperature=0,
                max_tokens=1500,  # reasoning models spend tokens thinking before answering
            )
        except Exception as error:
            if type(error).__name__ not in RETRYABLE or attempt == attempts:
                raise
            pause = 2 ** attempt
            LOG.warning("llm_retry persona=%s attempt=%d/%d error=%s pause_s=%d",
                        persona, attempt, attempts, type(error).__name__, pause)
            time.sleep(pause)


def explain(claim: dict, scored: dict, persona: str, model: str = DEFAULT_MODEL,
            timeout: float = 90.0) -> dict:
    """Write an explanation of this claim for one audience.

    Returns the model's JSON on success, or {"error": ...} if the call failed - the
    caller decides whether to retry or show the reader nothing.
    """
    if persona not in SKILLS:
        raise ValueError(f"unknown persona '{persona}', expected one of {list(SKILLS)}")

    from openai import OpenAI

    facts = {
        "country":        claim.get("country"),
        "cover":          claim.get("coverage"),
        "claim_type":     claim.get("claimType"),
        "policy_status":  claim.get("policyStatus"),
        "product":        claim.get("productName"),
        # Parsed here rather than left for the model to dig out of the product code.
        # The adjuster skill has to know whether this is a laptop, and asking a language
        # model to split "NL_MANDATORY_ADLD_1Y_UPFRONT_WEARABLE_WATCH6" on underscores
        # is a reasoning step that can quietly fail.
        "device":         device_from_product_code(claim.get("productName")),
        "device_value":   claim.get("rrp"),
        "excess_fee":     claim.get("excessFee"),
        "customer_wrote": scored["narrative"],
        "risk_score":     scored["risk"],
        "normal_rate":    scored["baseline_risk"],
        "times_normal":   scored["times_baseline"],
        "routing":        scored["band"],
        # Measured by train.py and carried in the model bundle, so a retrain updates
        # what the adjuster is told without anyone editing a prompt. The alternative -
        # AUC figures written into SKILL.md - is a second copy that silently goes stale.
        "model_reliability": scored.get("reliability"),
        # Only the factors that actually moved the prediction. /predict still returns
        # all four groups, because an engineer reading the raw output wants to see the
        # zeros - "type of device" contributes exactly nothing on the current model,
        # which is itself worth knowing. A reader does not: given a factor, a language
        # model will find something to say about it, and the skills then have to spend
        # instructions asking it not to. Not sending it is cheaper and more reliable
        # than asking twice.
        "what_drove_it": [factor for factor in scored["factors"]
                          if factor["direction"] != "no real effect"],
    }

    client = OpenAI(base_url=API_BASE, api_key=os.environ["OPENROUTER_API_KEY"],
                    timeout=timeout)

    started = time.perf_counter()
    try:
        reply = _ask(client, model, persona, facts)
        parsed = parse_json(reply.choices[0].message.content)

    except Exception as error:
        _record(persona, model, "api_error", started)
        return {"error": f"{type(error).__name__}: {error}", "persona": persona}

    # Only now is it safe to hand this to a reader.
    checked = validate(parsed, persona, facts)
    _record(persona, model, "rejected" if "error" in checked else "ok",
            started, reply.usage)
    return checked
