"""
Tests for src/pipeline.py

The most important test is the first one. The pipeline must reproduce exactly what
ml.ipynb did during training - if it drifts, the model still runs and still returns
plausible numbers, but they are wrong. Nothing crashes. So the only way to catch it
is to compare against known-good outputs.

The rest document how the pipeline behaves on awkward input: extra fields, missing
fields, English text. Some of those behaviours are deliberate; one of them is a gap
that the API layer has to close, and the test says so.

Run with:   python -m pytest tests -v
"""

import numpy as np
import pandas as pd
import pytest

from src.pipeline import (
    FACTOR_GROUPS,
    REVIEW_THRESHOLD,
    WEAK_AUC,
    ClaimScorer,
    as_text,
    clean_narrative,
    device_from_product_code,
    get_scorer,
    repair_text,
)

DATA = "claim_use_case_dataset.xlsx"


@pytest.fixture(scope="session")
def scorer():
    return get_scorer()


@pytest.fixture(scope="session")
def real_claims():
    return pd.read_excel(DATA, sheet_name="Sheet1").head(5).to_dict("records")


# --------------------------------------------------------------------------- #
# 1. the pipeline must reproduce training exactly
# --------------------------------------------------------------------------- #

def test_predictions_match_training(scorer, real_claims):
    """The whole point of this module: same claim in, same number out.

    The reference comes from the model bundle, written by train.py from the features it
    built during training. Comparing against numbers written into this file instead
    looked equivalent and was not: because CI retrains before testing, hardcoded values
    quietly asserted that training reproduces bit-for-bit on any machine.

    It does not, and the margin is not small. Perturbing the embeddings by 1e-7 - the
    order of a float32 rounding difference between MKL and OpenBLAS - moves one of these
    predictions from 0.10 to 0.05, because a tree split is a threshold and a value that
    drifts across one flips a leaf. The CI failure was floating-point arithmetic, not
    drift.

    Reading the reference from the bundle removes the platform from the comparison and
    leaves the question worth asking: does pipeline.py rebuild what train.py built? The
    tolerance is 1e-4 rather than the old 1e-3, because two code paths on one machine
    have no excuse to differ.
    """
    golden = scorer.bundle.get("golden_predictions")
    assert golden, ("this bundle predates golden_predictions - rerun train.py, which "
                    "records what the serving side has to reproduce")

    risks = scorer.model.predict_proba(scorer.build_features(real_claims))[:, 1]
    assert np.allclose(risks, golden, atol=1e-4), (
        f"pipeline.py no longer rebuilds the features train.py trained on\n"
        f"  training produced {np.round(golden, 5).tolist()}\n"
        f"  serving produced  {risks.round(5).tolist()}"
    )


def test_feature_count_and_order(scorer, real_claims):
    features = scorer.build_features(real_claims)
    assert features.shape[1] == 456
    assert list(features.columns) == scorer.column_order


# --------------------------------------------------------------------------- #
# 2. the NaN bug - a regression test
# --------------------------------------------------------------------------- #

def test_missing_note_does_not_become_the_word_nan():
    """`value or ""` returns NaN because NaN is truthy in Python.

    That silently glued the string "nan" onto the 78% of narratives with no
    supplementary note, and shifted predictions without any error.
    """
    assert as_text(np.nan) == ""
    assert as_text(None) == ""
    assert "nan" not in clean_narrative("telefoon gevallen", np.nan)


def test_narrative_matches_training_recipe():
    """Same joining and cleaning rules as ml.ipynb."""
    assert clean_narrative("*** viel ***", None) == "viel"
    assert clean_narrative("scherm kapot", "extra note") == "scherm kapot extra note"
    assert clean_narrative("  spaced   out  ", None) == "spaced out"


# --------------------------------------------------------------------------- #
# 3. the small helpers
# --------------------------------------------------------------------------- #

def test_repairs_broken_characters():
    assert repair_text("vÃ¤tskeskador") == "vätskeskador"
    assert repair_text("already fine") == "already fine"
    assert repair_text(None) is None


@pytest.mark.parametrize("code,expected", [
    ("SE_ADLD_12M_UPFRONT_SMARTPHONE", "SMARTPHONE"),
    ("NL_MANDATORY_ADLD_1Y_UPFRONT_WEARABLE_WATCH6", "WEARABLE"),
    ("NL_ADLD_12M_UPFRONT_SMARTPHONES", "SMARTPHONE"),   # spelling normalised
    ("SOMETHING_UNRECOGNISED", None),
    (None, None),
])
def test_device_parsed_from_product_code(code, expected):
    assert device_from_product_code(code) == expected


# --------------------------------------------------------------------------- #
# 4. awkward input
# --------------------------------------------------------------------------- #

def test_extra_fields_are_ignored(scorer, real_claims):
    """Callers may send their whole record. Anything the model does not use is dropped."""
    claim = dict(real_claims[0])
    claim.update({"retailerName": "SOME SHOP", "invented_field": 12345})

    with_extras = scorer.model.predict_proba(scorer.build_features([claim]))[0, 1]
    without = scorer.model.predict_proba(scorer.build_features([real_claims[0]]))[0, 1]
    assert with_extras == pytest.approx(without)


def test_text_without_privacy_stars_is_fine(scorer):
    """The *** placeholders carry no signal - removing them changes almost nothing."""
    base = {"country": "NL", "coverage": "ADLD", "claimType": "Accidental Damage",
            "policyStatus": "Active", "productName": "NL_ADLD_12M_UPFRONT_SMARTPHONE",
            "excessFee": 59, "rrp": 1449}

    starred = scorer.score({**base, "issueDesc": "*** telefoon is *** gevallen"})
    plain = scorer.score({**base, "issueDesc": "telefoon is gevallen"})
    assert starred["narrative"] == "telefoon is gevallen"
    assert starred["risk"] == pytest.approx(plain["risk"])


def test_english_text_still_scores(scorer):
    """The embedding model covers English, so a claim still scores.

    It leans on the embeddings though - the TF-IDF vocabulary was built from
    Dutch, Swedish and Finnish, so English produces mostly-empty letter columns.
    """
    result = scorer.score({
        "country": "NL", "coverage": "ADLD", "claimType": "Accidental Damage",
        "policyStatus": "Active", "productName": "NL_ADLD_12M_UPFRONT_SMARTPHONE",
        "excessFee": 59, "rrp": 1449,
        "issueDesc": "I dropped my phone on the pavement and the screen cracked",
    })
    assert 0.0 <= result["risk"] <= 1.0


def test_pipeline_stays_permissive_about_a_missing_narrative(scorer):
    """By design the pipeline scores whatever it is given; the API decides what is valid.

    A claim with no narrative still produces a number here - and that number is close to
    meaningless, because the text carries most of the signal. Rejecting it is the API's
    job, not the pipeline's: see tests/test_api.py::test_a_claim_with_no_narrative_is_rejected.

    Keeping the split means the pipeline stays reusable for batch scoring and backfills,
    where the caller has already validated its own data.
    """
    result = scorer.score({"country": "NL", "coverage": "ADLD",
                           "claimType": "Accidental Damage", "policyStatus": "Active",
                           "productName": "NL_ADLD_12M_UPFRONT_SMARTPHONE",
                           "excessFee": 59, "rrp": 1449})
    assert 0.0 <= result["risk"] <= 1.0
    assert result["narrative"] == ""


# --------------------------------------------------------------------------- #
# 5. the output contract the API and the LLM depend on
# --------------------------------------------------------------------------- #

def test_score_returns_the_expected_shape(scorer, real_claims):
    result = scorer.score(real_claims[0])

    assert set(result) == {"risk", "band", "baseline_risk", "times_baseline",
                           "reliability", "factors", "narrative"}
    assert 0.0 <= result["risk"] <= 1.0
    assert result["band"] in {"review", "auto-approve"}
    assert len(result["factors"]) == 4

    for factor in result["factors"]:
        assert set(factor) == {"name", "effect", "direction"}
        assert factor["direction"] in {"increases risk", "reduces risk", "no real effect"}

    # biggest effect first, so the LLM can quote the top reasons
    sizes = [abs(f["effect"]) for f in result["factors"]]
    assert sizes == sorted(sizes, reverse=True)


def test_band_follows_the_threshold(scorer, real_claims):
    low = scorer.score(real_claims[1], review_threshold=0.30)     # risk ~0.008
    assert low["band"] == "auto-approve"

    same_claim_strict = scorer.score(real_claims[1], review_threshold=0.001)
    assert same_claim_strict["band"] == "review"


def test_scorer_is_loaded_only_once():
    assert get_scorer() is get_scorer()


# --------------------------------------------------------------------------- #
# 6. reliability - the score is not equally trustworthy for every claim
# --------------------------------------------------------------------------- #

STRONG = {"country": "NL", "coverage": "ADLD", "claimType": "Accidental Damage",
          "policyStatus": "Active", "productName": "NL_ADLD_12M_UPFRONT_SMARTPHONE",
          "excessFee": 59, "rrp": 1449,
          "issueDesc": "ik liep op straat en mijn telefoon viel op de stoep"}


def test_reliability_comes_from_the_bundle_not_from_code(scorer):
    """The figures are measured by train.py and travel inside claim_model.joblib.

    If they were hardcoded anywhere - in this module or in a SKILL.md - a retrain would
    leave a stale copy behind, and an adjuster would be told the model is better or worse
    at this kind of claim than it actually is.
    """
    assert scorer.segment_auc, "the bundle carries no segment_auc - retrain with train.py"
    assert 0.5 <= scorer.segment_auc["overall"] <= 1.0


def test_a_strong_segment_is_reported_as_ok(scorer):
    reliability = scorer.reliability_for(STRONG)
    assert reliability["verdict"] == "ok"
    assert reliability["segment_auc"] >= WEAK_AUC


def test_the_weakest_dimension_wins(scorer):
    """A claim is only as reliable as its worst segment, not the average of them.

    Everything here is a strong segment except the device, so the laptop must be what
    gets reported - otherwise a weak case hides behind two healthy ones.
    """
    laptop = dict(STRONG, productName="NL_ADLD_24M_UPFRONT_LAPTOP")
    reliability = scorer.reliability_for(laptop)

    assert reliability["segment"] == "LAPTOP"
    assert reliability["verdict"] == "weak"
    assert reliability["segment_auc"] < scorer.segment_auc["overall"]


def test_a_weak_segment_is_never_auto_approved(scorer):
    """ml.ipynb section 12: "the weak groups should go to a human, regardless of what
    the model says". A low score on a segment the model cannot rank is not evidence."""
    laptop = dict(STRONG, productName="NL_ADLD_24M_UPFRONT_LAPTOP")
    result = scorer.score(laptop)

    assert result["risk"] < REVIEW_THRESHOLD, "expected a low score for this narrative"
    assert result["band"] == "review", "a segment at chance level must reach a human"
    assert result["reliability"]["verdict"] == "weak"


def test_the_same_claim_on_a_strong_segment_is_auto_approved(scorer):
    """The control for the test above: identical text, only the device differs."""
    result = scorer.score(STRONG)

    assert result["risk"] < REVIEW_THRESHOLD
    assert result["band"] == "auto-approve"


def test_every_column_belongs_to_a_factor_group(scorer):
    """A prefix typo in FACTOR_GROUPS would drop a whole category of reasons silently.

    The group would match nothing, sum to zero, and be reported as "no real effect" -
    indistinguishable from a factor that genuinely did not matter. ClaimScorer refuses
    to load rather than explain claims with a blind spot in it.
    """
    covered = {column for column in scorer.column_order
               for prefixes in FACTOR_GROUPS.values()
               if any(column.startswith(p) or column == p for p in prefixes)}
    assert covered == set(scorer.column_order)


def test_a_typo_in_the_factor_groups_refuses_to_load(monkeypatch):
    """The check has to fail loudly, otherwise it is not a check."""
    monkeypatch.setitem(FACTOR_GROUPS, "what the customer described", ("letters_",))

    with pytest.raises(ValueError, match="does not cover"):
        ClaimScorer()


def test_an_unknown_segment_does_not_crash(scorer):
    """A country the model never saw has no measured AUC. Say so rather than guess."""
    reliability = scorer.reliability_for(dict(STRONG, country="DE",
                                              productName="DE_ADLD_12M_UPFRONT_DESKTOP",
                                              claimType="Something New"))
    assert reliability["verdict"] == "unknown"
    assert reliability["segment"] is None
