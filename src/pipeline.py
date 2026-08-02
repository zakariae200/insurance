"""
Score a single insurance claim.

"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "claim_model.joblib"))

REVIEW_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", "0.20"))

WEAK_AUC = float(os.getenv("WEAK_AUC", "0.62"))

FACTOR_GROUPS = {
    "what the customer described": ("letters_", "meaning_"),
    "type of device":              ("device_class",),
    "cost and excess":             ("excessFee_eur", "rrp_eur", "excess_ratio"),
    "policy and market":           ("country", "coverage", "claimType", "policyStatus"),
}

DEVICE_WORDS = {"SMARTPHONE", "SMARTPHONES", "TABLET", "LAPTOP",
                "WEARABLE", "WEARABLES", "EARBUDS"}


# --------------------------------------------------------------------------- #
# cleaning helpers and the pipeline
# --------------------------------------------------------------------------- #

def repair_text(value: Any) -> Any:
    """Undo double-encoded UTF-8 (mojibake): 'vÃƒÂ¤tskeskador' -> 'vätskeskador'."""
    if not isinstance(value, str):
        return value
    fixed = value
    for _ in range(3):
        try:
            candidate = fixed.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            break
        if candidate == fixed:
            break
        fixed = candidate
    return fixed


def as_text(value: Any) -> str:
    """Missing values become an empty string.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return repair_text(str(value))


def clean_narrative(issue_desc: Any, other: Any = None) -> str:
    """Join the two text fields and strip the *** privacy placeholders."""
    joined = f"{as_text(issue_desc)} {as_text(other)}"
    joined = re.sub(r"\*+", " ", joined)
    return re.sub(r"\s+", " ", joined).strip()


def device_from_product_code(product_name: Any) -> str | None:
    """The device type is embedded in the product code, e.g. SE_ADLD_12M_UPFRONT_SMARTPHONE."""
    if not isinstance(product_name, str):
        return None
    for part in product_name.split("_"):
        if part in DEVICE_WORDS:
            return part.replace("WEARABLES", "WEARABLE").replace("SMARTPHONES", "SMARTPHONE")
    return None


@dataclass
class Factor:
    """One human-readable reason behind a prediction."""
    name: str
    effect: float          # positive pushes toward decline, negative toward approval
    direction: str         # "increases risk" | "reduces risk"

    def as_dict(self) -> dict:
        return {"name": self.name, "effect": round(self.effect, 4), "direction": self.direction}


class ClaimScorer:
    """Loads the trained pipeline once and scores claims against it."""

    def __init__(self, model_path: Path | str = MODEL_PATH):
        self.bundle = joblib.load(model_path)
        self.model = self.bundle["model"]
        self.tfidf = self.bundle["tfidf"]
        self.tfidf_svd = self.bundle["tfidf_svd"]
        self.column_order = self.bundle["column_order"]
        self.categories = self.bundle["categories"]
        self.sek_per_eur = self.bundle["sek_per_eur"]
        self.base_rate = self.bundle["decline_rate"]
        self.segment_auc = self.bundle.get("segment_auc", {})
        self._embedder = None
        self._explainer = None

        # Sanity checks
        covered = {column for column in self.column_order
                   for prefixes in FACTOR_GROUPS.values()
                   if any(column.startswith(p) or column == p for p in prefixes)}
        if missing := set(self.column_order) - covered:
            raise ValueError(
                f"FACTOR_GROUPS does not cover {len(missing)} of {len(self.column_order)} "
                f"columns, so their SHAP contributions would be dropped from every "
                f"explanation: {sorted(missing)[:8]}"
            )
        baked = os.getenv("EMBEDDING_MODEL")
        wanted = self.bundle["embedding_model"]
        if baked and baked != wanted:
            raise ValueError(
                f"this image baked in '{baked}' but the model bundle was trained with "
                f"'{wanted}'. Rebuild the image against the current model, or mount a "
                f"bundle that matches."
            )


    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.bundle["embedding_model"], device="cpu")
        return self._embedder

    @property
    def explainer(self):
        if self._explainer is None:
            import shap
            self._explainer = shap.TreeExplainer(self.model)
        return self._explainer

    # -- feature building ----------------------------------------------------

    def build_features(self, claims: list[dict]) -> pd.DataFrame:
        """Turn raw claim dictionaries into the 456 columns the model expects."""
        raw = pd.DataFrame(claims)

        narratives = [clean_narrative(r.get("issueDesc"), r.get("other")) for r in claims]

        # money, converted to one currency so amounts mean the same thing everywhere
        country = raw.get("country", pd.Series([None] * len(raw))).map(repair_text)
        rate = country.map({"SE": self.sek_per_eur}).fillna(1.0)
        excess = pd.to_numeric(raw.get("excessFee"), errors="coerce")
        rrp = pd.to_numeric(raw.get("rrp"), errors="coerce")

        structured = pd.DataFrame({
            "country":       country,
            "coverage":      raw.get("coverage"),
            "device_class":  [device_from_product_code(p) or
                              (str(d).replace("WEARABLES", "WEARABLE").replace("SMARTPHONES", "SMARTPHONE")
                               if pd.notna(d) else None)
                              for p, d in zip(raw.get("productName", [None] * len(raw)),
                                              raw.get("deviceType", [None] * len(raw)))],
            "claimType":     raw.get("claimType"),
            "policyStatus":  raw.get("policyStatus"),
            "excessFee_eur": excess / rate,
            "rrp_eur":       rrp / rate,
            "excess_ratio":  excess / rrp.replace(0, np.nan),
        })

        # categories must use the SAME set as training, or the codes shift meaning
        for column, allowed in self.categories.items():
            structured[column] = pd.Categorical(structured[column], categories=allowed)

        letters = self.tfidf_svd.transform(self.tfidf.transform(narratives))
        meaning = self.embedder.encode(narratives, normalize_embeddings=True).astype(np.float32)

        features = pd.concat([
            structured.reset_index(drop=True),
            pd.DataFrame(letters).add_prefix("letters_"),
            pd.DataFrame(meaning).add_prefix("meaning_"),
        ], axis=1)

        return features[self.column_order]      # order matters to the model

    # -- explanation ---------------------------------------------------------

    def grouped_factors(self, features: pd.DataFrame) -> list[Factor]:
        """Collapse per-column SHAP values into buckets a person can understand."""
        values = self.explainer.shap_values(features)
        if isinstance(values, list):            # older shap returns one array per class
            values = values[1]
        values = np.asarray(values)[0]

        factors = []
        for label, prefixes in FACTOR_GROUPS.items():
            mask = [any(c.startswith(p) or c == p for p in prefixes) for c in features.columns]
            effect = float(values[np.array(mask)].sum())
            if abs(effect) < 0.01:
                direction = "no real effect"
            else:
                direction = "increases risk" if effect > 0 else "reduces risk"
            factors.append(Factor(name=label, effect=effect, direction=direction))
        return sorted(factors, key=lambda f: abs(f.effect), reverse=True)

    # -- how much this particular score can be trusted ------------------------

    def reliability_for(self, claim: dict) -> dict:
        """How much the score for THIS claim deserves to be believed.
        """
        looked_up = {
            "country":      claim.get("country"),
            "device_class": device_from_product_code(claim.get("productName")),
            "claimType":    claim.get("claimType"),
        }
        found = [(auc, str(value))
                 for dimension, value in looked_up.items()
                 if (auc := self.segment_auc.get(dimension, {}).get(str(value))) is not None]

        overall = self.segment_auc.get("overall")
        if not found:
            return {"overall_auc": overall, "segment": None,
                    "segment_auc": None, "verdict": "unknown"}

        weakest_auc, weakest = min(found)
        return {
            "overall_auc": overall,
            "segment":     weakest,
            "segment_auc": weakest_auc,
            "verdict":     "weak" if weakest_auc < WEAK_AUC else "ok",
        }

    # -- public API ----------------------------------------------------------

    def score(self, claim: dict, review_threshold: float | None = None) -> dict:
        """Score one claim and explain why.
        """
        threshold = REVIEW_THRESHOLD if review_threshold is None else review_threshold
        features = self.build_features([claim])
        risk = float(self.model.predict_proba(features)[0, 1])
        reliability = self.reliability_for(claim)

        needs_human = risk >= threshold or reliability["verdict"] == "weak"

        return {
            "risk": round(risk, 4),
            "band": "review" if needs_human else "auto-approve",
            "baseline_risk": round(self.base_rate, 4),
            "times_baseline": round(risk / self.base_rate, 2),
            "reliability": reliability,
            "factors": [f.as_dict() for f in self.grouped_factors(features)],
            "narrative": clean_narrative(claim.get("issueDesc"), claim.get("other")),
        }


@lru_cache(maxsize=1)
def get_scorer() -> ClaimScorer:
    """Shared instance, so the model and embedder load only once per process."""
    return ClaimScorer()
