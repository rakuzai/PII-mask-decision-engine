from pii_mask.extractors.merger import merge_spans
from pii_mask.masker import mask_transcript
from pii_mask.schemas import CandidateSpan, MaskDecision, PIICategory


def test_merge_spans_prefers_regex_then_confidence_then_length():
    spans = [
        CandidateSpan(10, 25, PIICategory.EMAIL, "ner", 0.99),
        CandidateSpan(10, 25, PIICategory.EMAIL, "regex", 1.0),
        CandidateSpan(30, 34, PIICategory.PERSON, "ner", 0.80),
        CandidateSpan(30, 42, PIICategory.PERSON, "ner", 0.92),
    ]
    merged = merge_spans(spans)
    assert merged == [
        CandidateSpan(10, 25, PIICategory.EMAIL, "regex", 1.0),
        CandidateSpan(30, 42, PIICategory.PERSON, "ner", 0.92),
    ]


def test_mask_transcript_masks_only_mask_actions_right_to_left():
    text = "Halo Budi, email budi@mail.com."
    decisions = [
        MaskDecision(
            category=PIICategory.PERSON,
            action="allow",
            extractor="ner",
            decider="preference",
            confidence=0.9,
            decision_probability=None,
            span=(5, 9),
        ),
        MaskDecision(
            category=PIICategory.EMAIL,
            action="mask",
            extractor="regex",
            decider="policy",
            confidence=1.0,
            decision_probability=None,
            span=(17, 30),
        ),
    ]
    assert mask_transcript(text, decisions) == "Halo Budi, email [EMAIL]."


def test_mask_transcript_preserves_unicode_and_newlines():
    text = "Halo 👋 Budi Santoso!\r\nHubungi saya di +6281234567890 ya 🙏"
    name_start = text.index("Budi Santoso")
    phone_start = text.index("+6281234567890")
    decisions = [
        MaskDecision(
            category=PIICategory.PERSON,
            action="mask",
            extractor="ner",
            decider="julia-1",
            confidence=0.88,
            decision_probability=0.93,
            span=(name_start, name_start + len("Budi Santoso")),
        ),
        MaskDecision(
            category=PIICategory.PHONE,
            action="mask",
            extractor="regex",
            decider="policy",
            confidence=1.0,
            decision_probability=None,
            span=(phone_start, phone_start + len("+6281234567890")),
        ),
    ]
    assert mask_transcript(text, decisions) == "Halo 👋 [PERSON]!\r\nHubungi saya di [PHONE] ya 🙏"
