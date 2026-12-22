import pytest
from pydantic import ValidationError

from pii_mask.config import Settings
from pii_mask.schemas import MaskPreferences, MaskRequest, PIICategory


def test_canonical_categories_match_spec():
    assert [c.value for c in PIICategory] == [
        "PERSON",
        "EMAIL",
        "PHONE",
        "NATIONAL_ID",
        "CREDIT_CARD",
        "ADDRESS",
        "IP_ADDRESS",
    ]


def test_automated_mode_rejects_non_empty_allow_categories():
    with pytest.raises(ValidationError):
        MaskRequest(
            transcript="Hello Budi",
            mode="automated",
            preferences=MaskPreferences(allow_categories=[PIICategory.PERSON]),
        )


def test_preferences_mode_defaults_missing_preferences_to_empty():
    req = MaskRequest(transcript="Hello Budi", mode="preferences")
    assert req.effective_allow_categories() == set()


def test_transcript_length_limit_enforced():
    with pytest.raises(ValidationError):
        MaskRequest(transcript="a" * 10_001)


def test_settings_defaults():
    s = Settings()
    assert s.decider_model_id == "SupersonicLabs/Julia-1"
    assert s.ner_model_id == "onnx-community/multilang-pii-ner-ONNX"
    assert s.julia_mask_threshold == 0.5
    assert s.max_julia_candidates == 8
