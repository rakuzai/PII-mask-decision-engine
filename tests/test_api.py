import pytest
from fastapi.testclient import TestClient

from pii_mask.api import create_app
from pii_mask.config import Settings
from pii_mask.deciders.julia_decider import JuliaDecisionEngine
from pii_mask.deciders.policy_engine import DecisionPolicyEngine
from pii_mask.extractors.onnx_ner_extractor import OnnxNerSpanExtractor
from pii_mask.extractors.regex_extractor import RegexSpanExtractor
from pii_mask.pipeline import MaskingPipeline
from pii_mask.schemas import CandidateSpan, PIICategory


_TRANSCRIPT = "Halo, nama saya Budi Santoso, email budi@example.com, NIK 3271011508950001."
_PII = ("Budi Santoso", "budi@example.com", "3271011508950001")


class _StubNerExtractor:
    def extract(self, text: str) -> list[CandidateSpan]:
        name = "Budi Santoso"
        start = text.find(name)
        if start >= 0:
            return [CandidateSpan(start, start + len(name), PIICategory.PERSON, "ner", 0.91)]
        return []


class _StubDecider:
    def decide_mask(
        self, transcript: str, candidates: list[CandidateSpan]
    ) -> list[tuple[bool, float]]:
        return [(True, 0.94) for _ in candidates]


def _make_client() -> TestClient:
    pipeline = MaskingPipeline(
        extractors=[RegexSpanExtractor(), _StubNerExtractor()],
        policy_engine=DecisionPolicyEngine(_StubDecider()),
    )
    return TestClient(create_app(pipeline=pipeline))


def test_health_and_categories_endpoints():
    client = _make_client()
    health = client.get("/v1/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "models_loaded": True,
        "decider_model": Settings().decider_model_id,
        "ner_model": Settings().ner_model_id,
    }

    response = client.get("/v1/categories")
    assert response.status_code == 200
    categories = response.json()["categories"]
    assert len(categories) == 7
    assert {item["category"] for item in categories} == {category.value for category in PIICategory}
    assert all(item["description"].strip() for item in categories)


def test_mask_automated_and_preferences_modes():
    client = _make_client()

    automated = client.post("/v1/mask", json={"transcript": _TRANSCRIPT, "mode": "automated"})
    assert automated.status_code == 200
    body = automated.json()
    assert body["masked_transcript"] == "Halo, nama saya [PERSON], email [EMAIL], NIK [NATIONAL_ID]."
    assert body["mode"] == "automated"
    assert body["latency_ms"] >= 0

    preferences = client.post(
        "/v1/mask",
        json={
            "transcript": _TRANSCRIPT,
            "mode": "preferences",
            "preferences": {"allow_categories": ["PERSON"]},
        },
    )
    assert preferences.status_code == 200
    assert preferences.json()["masked_transcript"] == (
        "Halo, nama saya Budi Santoso, email [EMAIL], NIK [NATIONAL_ID]."
    )
    assert preferences.json()["mode"] == "preferences"


def test_mask_empty_transcript_and_422_validation():
    client = _make_client()
    for transcript in ("", "   \t\n"):
        response = client.post("/v1/mask", json={"transcript": transcript})
        assert response.status_code == 200
        assert response.json()["masked_transcript"] == transcript
        assert response.json()["decisions"] == []

    invalid = client.post(
        "/v1/mask",
        json={
            "transcript": _TRANSCRIPT,
            "mode": "automated",
            "preferences": {"allow_categories": ["PERSON"]},
        },
    )
    assert invalid.status_code == 422
    assert invalid.json()["detail"]
    assert all(secret not in invalid.text for secret in _PII)

    invalid_transcript = client.post("/v1/mask", json={"transcript": list(_PII)})
    assert invalid_transcript.status_code == 422
    assert all(secret not in invalid_transcript.text for secret in _PII)


def test_api_decisions_never_leak_raw_pii_text(caplog: pytest.LogCaptureFixture):
    client = _make_client()
    with caplog.at_level("DEBUG"):
        response = client.post("/v1/mask", json={"transcript": _TRANSCRIPT})
    assert response.status_code == 200
    decisions = response.json()["decisions"]
    assert len(decisions) == len(_PII)
    for decision, secret in zip(decisions, _PII, strict=True):
        start, end = decision["span"]
        assert _TRANSCRIPT[start:end] == secret
        assert secret not in str(decisions)
        assert secret not in caplog.text


def test_model_loaders_run_once_at_startup(monkeypatch: pytest.MonkeyPatch):
    settings = Settings(
        ner_model_id="test/ner",
        decider_model_id="test/decider",
        onnx_intra_op_threads=2,
        julia_mask_threshold=0.7,
        max_julia_candidates=0,
    )
    loads = []

    def load_ner(model_id, *, intra_op_threads):
        loads.append((model_id, intra_op_threads))
        return _StubNerExtractor()

    def load_decider(model_id, *, mask_threshold):
        loads.append((model_id, mask_threshold))
        return _StubDecider()

    monkeypatch.setattr(OnnxNerSpanExtractor, "from_pretrained", load_ner)
    monkeypatch.setattr(JuliaDecisionEngine, "from_pretrained", load_decider)

    app = create_app(settings=settings)
    assert not loads
    assert app.state.models_loaded is False

    with TestClient(app) as client:
        health = client.get("/v1/health")
        assert health.json() == {
            "status": "ok",
            "models_loaded": True,
            "decider_model": "test/decider",
            "ner_model": "test/ner",
        }
        response = client.post("/v1/mask", json={"transcript": _TRANSCRIPT})
        assert response.status_code == 200
        assert response.json()["decisions"][0]["decider"] == "policy"
        assert loads == [("test/ner", 2), ("test/decider", 0.7)]


def test_mask_inference_errors_keep_transcript_private(caplog: pytest.LogCaptureFixture):
    class FailingExtractor:
        def extract(self, text: str) -> list[CandidateSpan]:
            raise ValueError(text)

    pipeline = MaskingPipeline([FailingExtractor()], DecisionPolicyEngine(_StubDecider()))
    client = TestClient(create_app(pipeline=pipeline))
    response = client.post("/v1/mask", json={"transcript": _TRANSCRIPT})

    assert response.status_code == 500
    assert all(secret not in response.text and secret not in caplog.text for secret in _PII)
