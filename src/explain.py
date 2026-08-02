"""
Turn a scored claim into an explanation written for a specific audience.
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

RETRYABLE = {"RateLimitError", "APITimeoutError", "APIConnectionError",
             "InternalServerError", "APIError"}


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


INVENTED_TIMELINE = re.compile(
    r"\d+\s*(?:business\s+|working\s+)?(?:day|week|hour|month)s?\b", re.IGNORECASE)

NUMBER = re.compile(r"\d+(?:[.,]\d{3})*(?:[.,]\d+)?")


def canonical(value: str) -> str:
    """Put a written number into one form so two spellings of it compare equal."""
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
    """The adjuster may quote figures, but only figures it was actually given."""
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
    """Read skill.md and return the body, dropping the YAML frontmatter.
    """
    path = SKILL_DIR / name / "SKILL.md"
    if not path.exists():
        raise FileNotFoundError(f"no skill at {path}")

    text = path.read_text(encoding="utf-8")
    body = re.match(r"^---\n.*?\n---\n(.*)$", text, re.DOTALL)
    return (body.group(1) if body else text).strip()


def parse_json(text: str) -> dict:
    """Parse a model reply, tolerating a markdown code fence around it."""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    return json.loads(cleaned)


def record(persona: str, model: str, outcome: str, started: float, usage=None) -> None:
    """One line per call: what it cost, how long it took, and whether it was usable."""
    LOG.info(
        "llm_call persona=%s model=%s outcome=%s latency_ms=%d "
        "prompt_tokens=%s completion_tokens=%s total_tokens=%s",
        persona, model, outcome, (time.perf_counter() - started) * 1000,
        getattr(usage, "prompt_tokens", None),
        getattr(usage, "completion_tokens", None),
        getattr(usage, "total_tokens", None),
    )


def ask(client, model: str, persona: str, facts: dict, attempts: int = 3):
    """Call the model, retrying only what a retry can fix."""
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
    """Write an explanation of this claim for one audience."""
    if persona not in SKILLS:
        raise ValueError(f"unknown persona '{persona}', expected one of {list(SKILLS)}")

    from openai import OpenAI

    facts = {
        "country":        claim.get("country"),
        "cover":          claim.get("coverage"),
        "claim_type":     claim.get("claimType"),
        "policy_status":  claim.get("policyStatus"),
        "product":        claim.get("productName"),
        "device":         device_from_product_code(claim.get("productName")),
        "device_value":   claim.get("rrp"),
        "excess_fee":     claim.get("excessFee"),
        "customer_wrote": scored["narrative"],
        "risk_score":     scored["risk"],
        "normal_rate":    scored["baseline_risk"],
        "times_normal":   scored["times_baseline"],
        "routing":        scored["band"],
        "model_reliability": scored.get("reliability"),
        "what_drove_it": [factor for factor in scored["factors"]
                          if factor["direction"] != "no real effect"],
    }

    client = OpenAI(base_url=API_BASE, api_key=os.environ["OPENROUTER_API_KEY"],
                    timeout=timeout)

    started = time.perf_counter()
    try:
        reply = ask(client, model, persona, facts)
        parsed = parse_json(reply.choices[0].message.content)

    except Exception as error:
        record(persona, model, "api_error", started)
        return {"error": f"{type(error).__name__}: {error}", "persona": persona}

    # Only now is it safe to hand this to a reader.
    checked = validate(parsed, persona, facts)
    record(persona, model, "rejected" if "error" in checked else "ok",
            started, reply.usage)
    return checked
