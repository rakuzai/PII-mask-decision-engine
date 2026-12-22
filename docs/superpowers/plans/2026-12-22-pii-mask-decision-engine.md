# PII Masking API with System 1 Decision Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a self-deployed, CPU-only (<200ms) FastAPI service that masks free-text PII from English and Indonesian transcripts using a 2-stage pipeline: EN/ID Regex + Quantized Multilingual ONNX NER for candidate spans, and `SupersonicLabs/Julia-1` as the System 1 decision engine supporting `automated` and `preferences` modes.

**Architecture:** Incoming transcripts pass through Stage 1 (deterministic EN/ID regex validators + `onnx-community/multilang-pii-ner-ONNX` INT8 NER, merged with regex precedence), then Stage 2 (`DecisionPolicyEngine`: preference allow-list gate, deterministic structured-PII safety policy, and batched `SupersonicLabs/Julia-1` `noul` System 1 evaluation capped at 8 unique candidates), and finally Stage 3 (right-to-left `[CATEGORY]` span masking). Both the span extractor and decision engine sit behind Python `Protocol` interfaces so models can be swapped or stubbed for offline unit tests.

**Tech Stack:** Python 3.12+, `uv`, FastAPI, Uvicorn, Pydantic v2, `onnxruntime`, `transformers` / `tokenizers`, `huggingface-hub`, `SupersonicLabs/Julia-1`, `pytest`, `httpx`.

**Spec:** [2026-12-22-pii-mask-decision-engine-design.md](file:///home/agung/Documents/PII-mask-decision-engine/docs/superpowers/specs/2026-12-22-pii-mask-decision-engine-design.md)

## Global Constraints

- Python 3.12+, dependency management with `uv`, FastAPI + Uvicorn.
- CPU-only execution; target `< 200ms` per typical transcript turn (up to ~500 chars) once models are warmed up.
- No GLiNER; use `SupersonicLabs/Julia-1` (System 1 decision engine) and `onnx-community/multilang-pii-ner-ONNX` (`model_quantized.onnx`, INT8) plus EN/ID regex validators.
- Bilingual support: English, Indonesian, and mixed EN/ID transcripts.
- Canonical PII categories (7): `PERSON`, `EMAIL`, `PHONE`, `NATIONAL_ID`, `CREDIT_CARD`, `ADDRESS`, `IP_ADDRESS`, masked as `[{CATEGORY}]`.
- Two modes: `automated` and `preferences` (`allow_categories`). Non-empty `preferences.allow_categories` with `mode == "automated"` must return HTTP 422.
- Never leak raw PII substrings in `decisions` JSON or server logs; return `[start, end]` character offsets only.
- Never call external inference APIs at runtime (100% local once model weights are cached).
- Never rewrite or alter characters outside masked spans; never fail open on high-certainty structured regex secrets unless allowed by `preferences`.
- Unit and API tests (`pytest`) must run fast and completely offline without downloading model weights.

## Review Focus

- **Unicode / multi-byte character offset drift:** Transcripts with emoji, accented characters, or `\r\n` newlines must mask exact `[start, end]` slices without shifting offsets or corrupting surrounding text (pinned in Task 3).
- **False-positive structured numbers:** Invalid Luhn 16-digit numbers, out-of-range IPv4 octets (`999.1.2.3`), and random 16-digit IDs that fail NIK province/date plausibility must not be flagged as PII (pinned in Task 2).
- **Duplicate case-variant mentions:** Repeated mentions like `"Budi Santoso"` and `"budi santoso"` must consume only 1 `Julia-1` slot and receive identical decisions across all occurrences (pinned in Task 5).
- **Over-cap unstructured candidates (>8 unique entities):** Transcripts with >8 unique unstructured candidates must send the first 8 to `Julia-1` and safely default candidates 9+ to `action="mask"` (`decider="policy"`) (pinned in Task 5).
- **Raw PII leakage in API responses:** Neither `decisions` entries nor `422` validation errors may echo raw PII substrings from the transcript (pinned in Task 6).

---

## File Structure

```text
pyproject.toml
.gitignore
README.md
src/pii_mask/
├── __init__.py
├── config.py                     # Settings from env vars (model IDs, threshold, cap, ONNX threads)
├── schemas.py                    # PIICategory, MaskMode, MaskPreferences, MaskRequest/Response, CandidateSpan
├── protocols.py                  # SpanExtractor & DecisionEngine protocols
├── extractors/
│   ├── __init__.py
│   ├── regex_extractor.py        # EN/ID regex + Luhn/NIK/IPv4 validators
│   ├── onnx_ner_extractor.py     # multilang-pii-ner-ONNX INT8 + chunking + id2label mapping
│   └── merger.py                 # Overlap resolution (regex > NER, confidence, length)
├── deciders/
│   ├── __init__.py
│   ├── julia_decider.py          # SupersonicLabs/Julia-1 noul wrapper
│   └── policy_engine.py          # Preference gate + structured safety policy + dedup/cap(8) + System 1
├── masker.py                     # Right-to-left [CATEGORY] span replacer
├── pipeline.py                   # End-to-end MaskingPipeline + latency_ms
└── api.py                        # FastAPI app, lifespan warmup, /v1/mask, /v1/categories, /v1/health
tests/
├── test_schemas.py
├── test_regex_extractor.py
├── test_merger_and_masker.py
├── test_onnx_ner_extractor.py
├── test_policy_and_julia.py
└── test_api.py
scripts/
└── benchmark.py                  # Real-model CPU benchmark (EN/ID/mixed, p50/p95 vs 200ms)
```

---

### Task 1: Project Scaffolding, Config, Schemas & Swappable Protocols

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/pii_mask/__init__.py`
- Create: `src/pii_mask/config.py`
- Create: `src/pii_mask/schemas.py`
- Create: `src/pii_mask/protocols.py`
- Test: `tests/test_schemas.py`

**Interfaces:**
- Consumes: none
- Produces:
  - `Settings` dataclass/BaseSettings in `src/pii_mask/config.py` with defaults: `ner_model_id="onnx-community/multilang-pii-ner-ONNX"`, `decider_model_id="SupersonicLabs/Julia-1"`, `julia_mask_threshold=0.5`, `max_julia_candidates=8`, `onnx_intra_op_threads=0` (0 = auto physical cores), `max_transcript_chars=10_000`.
  - `PIICategory(str, Enum)`: `PERSON`, `EMAIL`, `PHONE`, `NATIONAL_ID`, `CREDIT_CARD`, `ADDRESS`, `IP_ADDRESS`.
  - `MaskMode = Literal["automated", "preferences"]`, `MaskAction = Literal["mask", "allow"]`, `ExtractorSource = Literal["regex", "ner"]`, `DeciderSource = Literal["julia-1", "policy", "preference"]`.
  - `CandidateSpan(start: int, end: int, category: PIICategory, extractor: ExtractorSource, confidence: float)` (frozen dataclass).
  - `MaskPreferences(allow_categories: list[PIICategory] = [])`.
  - `MaskRequest(transcript: str, mode: MaskMode = "automated", preferences: MaskPreferences | None = None)`.
  - `MaskDecision(category: PIICategory, action: MaskAction, extractor: ExtractorSource, decider: DeciderSource, confidence: float, decision_probability: float | None, span: tuple[int, int])`.
  - `MaskResponse(masked_transcript: str, mode: MaskMode, decisions: list[MaskDecision], latency_ms: float)`.
  - `SpanExtractor` protocol: `def extract(self, text: str) -> list[CandidateSpan]: ...`
  - `DecisionEngine` protocol: `def decide_mask(self, transcript: str, candidates: list[CandidateSpan]) -> list[tuple[bool, float]]: ...` (returns `(should_mask, probability_of_chosen_action)` aligned with `candidates`).

- [ ] **Step 1: Initialize `pyproject.toml`, `.gitignore`, and write the failing schema tests**

Create `pyproject.toml` using `hatchling` with `src/pii_mask` layout, Python `>=3.12`, core runtime deps (`fastapi`, `uvicorn[standard]`, `pydantic>=2`, `onnxruntime`, `transformers`, `tokenizers`, `huggingface-hub`, `numpy`), and dev deps (`pytest`, `httpx`). Create `.gitignore` for `.venv/`, `__pycache__/`, `.pytest_cache/`, `.models/`.

Create `tests/test_schemas.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv sync --extra dev && uv run pytest tests/test_schemas.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'pii_mask'`

- [ ] **Step 3: Implement `config.py`, `schemas.py`, `protocols.py`, and `__init__.py`**

Implement `Settings` (reading optional `PII_*` env vars with the exact defaults in Interfaces), all Pydantic models and `CandidateSpan` in `src/pii_mask/schemas.py` (including `@model_validator(mode="after")` rejecting non-empty `preferences.allow_categories` when `mode == "automated"` and `effective_allow_categories() -> set[PIICategory]`), and `SpanExtractor` / `DecisionEngine` `typing.Protocol` classes in `src/pii_mask/protocols.py`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_schemas.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml .gitignore src/pii_mask/__init__.py src/pii_mask/config.py src/pii_mask/schemas.py src/pii_mask/protocols.py tests/test_schemas.py
git commit -m "feat: scaffold project, config, schemas, and swappable protocols"
```

---

### Task 2: Deterministic English + Indonesian Regex Extractor

**Files:**
- Create: `src/pii_mask/extractors/__init__.py`
- Create: `src/pii_mask/extractors/regex_extractor.py`
- Test: `tests/test_regex_extractor.py`

**Interfaces:**
- Consumes: `PIICategory`, `CandidateSpan` from `pii_mask.schemas`; implements `SpanExtractor` from `pii_mask.protocols`.
- Produces: `RegexSpanExtractor` class in `src/pii_mask/extractors/regex_extractor.py` with `extract(self, text: str) -> list[CandidateSpan]` (all spans have `extractor="regex"`, `confidence=1.0`).

- [ ] **Step 1: Write the failing regex extractor tests (including Review Focus invalid-number cases)**

Create `tests/test_regex_extractor.py`:

```python
from pii_mask.extractors.regex_extractor import RegexSpanExtractor
from pii_mask.schemas import PIICategory


def test_regex_detects_en_and_id_structured_pii():
    ext = RegexSpanExtractor()
    text = (
        "Email budi.santoso@mail.co.id, HP +62 812-3456-7890 atau 081398765432, "
        "NIK 3271011508950001, NPWP 12.345.678.9-012.345, SSN 123-45-6789, "
        "CC 4532-0151-1283-0366, IP 192.168.1.42."
    )
    spans = ext.extract(text)
    found = {(s.category, text[s.start:s.end]) for s in spans}

    assert (PIICategory.EMAIL, "budi.santoso@mail.co.id") in found
    assert (PIICategory.PHONE, "+62 812-3456-7890") in found
    assert (PIICategory.PHONE, "081398765432") in found
    assert (PIICategory.NATIONAL_ID, "3271011508950001") in found
    assert (PIICategory.NATIONAL_ID, "12.345.678.9-012.345") in found
    assert (PIICategory.NATIONAL_ID, "123-45-6789") in found
    assert (PIICategory.CREDIT_CARD, "4532-0151-1283-0366") in found
    assert (PIICategory.IP_ADDRESS, "192.168.1.42") in found
    assert all(s.extractor == "regex" and s.confidence == 1.0 for s in spans)


def test_regex_rejects_invalid_luhn_ipv4_and_non_nik_numbers():
    ext = RegexSpanExtractor()
    text = (
        "Invalid CC 4532-0151-1283-0367, bad IP 999.168.1.1, "
        "order ID 0000999999999999, timestamp 1700000000123456."
    )
    spans = ext.extract(text)
    assert spans == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_regex_extractor.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'pii_mask.extractors'`

- [ ] **Step 3: Implement `RegexSpanExtractor` in `src/pii_mask/extractors/regex_extractor.py`**

Implement pre-compiled regex patterns and validators:
- `EMAIL`: standard RFC-like local@domain.tld pattern.
- `PHONE`: Indonesian (`+62`/`62`/`08` with 8–13 digits and optional spaces/dashes) and international E.164 (`+` followed by 8–15 digits with separators).
- `CREDIT_CARD`: 13–19 digits (with optional spaces/dashes) passing Luhn checksum.
- `NATIONAL_ID`:
  - Indonesian `NIK`: 16 consecutive digits where province code `digits[0:2]` is in `11..94`, day `digits[6:8]` is `1..31` (or `41..71` for female), month `digits[8:10]` is `1..12`.
  - Indonesian `NPWP`: formatted `XX.XXX.XXX.X-XXX.XXX`.
  - US `SSN`: `XXX-XX-XXXX` (excluding `000`/`666`/`9xx` area numbers).
- `IP_ADDRESS`: dotted-quad IPv4 where every octet is `0..255`.
Skip candidates already covered by a higher-priority structured match (e.g., a 16-digit Luhn credit card should not also emit as `NIK`).

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_regex_extractor.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/pii_mask/extractors/__init__.py src/pii_mask/extractors/regex_extractor.py tests/test_regex_extractor.py
git commit -m "feat: add deterministic EN/ID regex PII extractor with validators"
```

---

### Task 3: Span Merger & Right-to-Left Span Masker

**Files:**
- Create: `src/pii_mask/extractors/merger.py`
- Create: `src/pii_mask/masker.py`
- Test: `tests/test_merger_and_masker.py`

**Interfaces:**
- Consumes: `CandidateSpan`, `MaskDecision`, `PIICategory` from `pii_mask.schemas`.
- Produces:
  - `merge_spans(spans: list[CandidateSpan]) -> list[CandidateSpan]` in `src/pii_mask/extractors/merger.py`
  - `mask_transcript(transcript: str, decisions: list[MaskDecision]) -> str` in `src/pii_mask/masker.py`

- [ ] **Step 1: Write the failing merger and masker tests (including Review Focus Unicode/newline test)**

Create `tests/test_merger_and_masker.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_merger_and_masker.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `merge_spans` and `mask_transcript`**

- In `src/pii_mask/extractors/merger.py`: sort candidates by priority key `(extractor != "regex", -confidence, -(end - start), start)`, greedily accept non-overlapping spans (`a.start < b.end and b.start < a.end`), then return accepted spans sorted ascending by `start`.
- In `src/pii_mask/masker.py`: filter decisions with `action == "mask"`, sort descending by `span[0]`, and replace `transcript[start:end]` with `f"[{decision.category.value}]"`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_merger_and_masker.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/pii_mask/extractors/merger.py src/pii_mask/masker.py tests/test_merger_and_masker.py
git commit -m "feat: add span overlap merger and right-to-left masker"
```

---

### Task 4: Quantized Multilingual ONNX NER Extractor

**Files:**
- Create: `src/pii_mask/extractors/onnx_ner_extractor.py`
- Test: `tests/test_onnx_ner_extractor.py`

**Interfaces:**
- Consumes: `CandidateSpan`, `PIICategory` from `pii_mask.schemas`; `Settings` from `pii_mask.config`; implements `SpanExtractor` from `pii_mask.protocols`.
- Produces:
  - `map_raw_label_to_category(raw_label: str) -> PIICategory | None`
  - `OnnxNerSpanExtractor` with `from_pretrained(cls, model_id: str, intra_op_threads: int = 0) -> "OnnxNerSpanExtractor"` and `extract(self, text: str) -> list[CandidateSpan]`. Accepts injected `session`, `tokenizer`, `id2label` in `__init__` for offline unit testing.

- [ ] **Step 1: Write the failing ONNX NER extractor tests**

Create `tests/test_onnx_ner_extractor.py`:

```python
import numpy as np

from pii_mask.extractors.onnx_ner_extractor import (
    OnnxNerSpanExtractor,
    map_raw_label_to_category,
)
from pii_mask.schemas import PIICategory


class _FakeEncoding:
    def __init__(self, ids, attention_mask, offsets):
        self.ids = ids
        self.attention_mask = attention_mask
        self.offsets = offsets


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True):
        # Tokenize on spaces with exact character offsets
        ids, mask, offsets = [0], [1], [(0, 0)]
        pos = 0
        for word in text.split(" "):
            start = text.index(word, pos)
            end = start + len(word)
            ids.append(1)
            mask.append(1)
            offsets.append((start, end))
            pos = end
        ids.append(2)
        mask.append(1)
        offsets.append((0, 0))
        return _FakeEncoding(ids, mask, offsets)


class _FakeSession:
    def __init__(self, logits: np.ndarray):
        self._logits = logits

    def run(self, output_names, inputs):
        return [self._logits]


def test_raw_label_mapping_covers_ai4privacy_and_standard_tags():
    assert map_raw_label_to_category("B-GIVENNAME") == PIICategory.PERSON
    assert map_raw_label_to_category("I-SURNAME") == PIICategory.PERSON
    assert map_raw_label_to_category("B-PER") == PIICategory.PERSON
    assert map_raw_label_to_category("B-STREET") == PIICategory.ADDRESS
    assert map_raw_label_to_category("B-CITY") == PIICategory.ADDRESS
    assert map_raw_label_to_category("B-EMAIL") == PIICategory.EMAIL
    assert map_raw_label_to_category("B-TELEPHONENUM") == PIICategory.PHONE
    assert map_raw_label_to_category("B-IDCARDNUM") == PIICategory.NATIONAL_ID
    assert map_raw_label_to_category("O") is None


def test_onnx_ner_extractor_aggregates_bio_spans_with_character_offsets():
    # Tokens: [CLS], "Halo", "Budi", "Santoso", [SEP]
    id2label = {0: "O", 1: "B-GIVENNAME", 2: "I-SURNAME"}
    logits = np.array(
        [[
            [10.0, 0.0, 0.0],  # [CLS]
            [10.0, 0.0, 0.0],  # Halo -> O
            [0.0, 10.0, 0.0],  # Budi -> B-GIVENNAME
            [0.0, 0.0, 10.0],  # Santoso -> I-SURNAME
            [10.0, 0.0, 0.0],  # [SEP]
        ]],
        dtype=np.float32,
    )
    extractor = OnnxNerSpanExtractor(
        session=_FakeSession(logits),
        tokenizer=_FakeTokenizer(),
        id2label=id2label,
        min_confidence=0.5,
    )
    text = "Halo Budi Santoso"
    spans = extractor.extract(text)
    assert len(spans) == 1
    assert spans[0].category == PIICategory.PERSON
    assert text[spans[0].start:spans[0].end] == "Budi Santoso"
    assert spans[0].extractor == "ner"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_onnx_ner_extractor.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `OnnxNerSpanExtractor` in `src/pii_mask/extractors/onnx_ner_extractor.py`**

Implement:
- `map_raw_label_to_category(raw_label: str) -> PIICategory | None`: strip `B-`/`I-` prefix, uppercase, map AI4Privacy + CoNLL tags (`GIVENNAME`, `SURNAME`, `FIRSTNAME`, `LASTNAME`, `NAME`, `PER`, `PERSON` -> `PERSON`; `STREET`, `BUILDINGNUM`, `CITY`, `ZIPCODE`, `ADDRESS`, `LOC`, `LOCATION` -> `ADDRESS`; `EMAIL` -> `EMAIL`; `TELEPHONENUM`, `PHONE`, `PHONENUMBER` -> `PHONE`; `IDCARDNUM`, `SOCIALNUM`, `TAXNUM`, `DRIVERLICENSENUM`, `PASSPORTNUM`, `SSN` -> `NATIONAL_ID`; `CREDITCARDNUMBER`, `CREDITCARD` -> `CREDIT_CARD`; `IP`, `IPV4`, `IPADDRESS` -> `IP_ADDRESS`).
- Softmax over logits, BIO aggregation merging adjacent same-canonical-category tokens separated by at most 1 whitespace character (e.g., `B-GIVENNAME` + `I-SURNAME` -> one `PERSON` span) with mean token probability as `confidence`.
- Character-chunked windowing (e.g. 1,500 chars with 150-char overlap) when tokenized length exceeds `max_length=512`, remapping chunk offsets back to the original transcript.
- `from_pretrained`: downloads `onnx/model_quantized.onnx`, `config.json`, `tokenizer.json` via `huggingface_hub.hf_hub_download`, configures `ort.SessionOptions()` with `ORT_ENABLE_ALL` and `intra_op_num_threads = physical_cores` (when `intra_op_threads == 0`), and loads `CPUExecutionProvider`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_onnx_ner_extractor.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/pii_mask/extractors/onnx_ner_extractor.py tests/test_onnx_ner_extractor.py
git commit -m "feat: add quantized multilingual ONNX NER span extractor"
```

---

### Task 5: `SupersonicLabs/Julia-1` Adapter & Decision Policy Engine

**Files:**
- Create: `src/pii_mask/deciders/__init__.py`
- Create: `src/pii_mask/deciders/julia_decider.py`
- Create: `src/pii_mask/deciders/policy_engine.py`
- Test: `tests/test_policy_and_julia.py`

**Interfaces:**
- Consumes: `CandidateSpan`, `MaskDecision`, `MaskMode`, `PIICategory` from `pii_mask.schemas`; `DecisionEngine` from `pii_mask.protocols`.
- Produces:
  - `JuliaDecisionEngine` in `src/pii_mask/deciders/julia_decider.py` implementing `DecisionEngine`: `decide_mask(self, transcript: str, candidates: list[CandidateSpan]) -> list[tuple[bool, float]]` using batched `engine.predict(...)` with `type="noul"` and options `["Keep unmasked (public or non-sensitive mention)", "Mask as personal PII"]`.
  - `DecisionPolicyEngine` in `src/pii_mask/deciders/policy_engine.py`: `evaluate(self, transcript: str, candidates: list[CandidateSpan], mode: MaskMode, allow_categories: set[PIICategory]) -> list[MaskDecision]`.

- [ ] **Step 1: Write the failing policy & Julia-1 tests (including Review Focus dedup & cap-8 cases)**

Create `tests/test_policy_and_julia.py`:

```python
from pii_mask.deciders.julia_decider import JuliaDecisionEngine
from pii_mask.deciders.policy_engine import DecisionPolicyEngine
from pii_mask.schemas import CandidateSpan, PIICategory


class _FakeJuliaBackend:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def predict(self, rows):
        self.calls.append(rows)
        return self.responses[: len(rows)]


class _CountingDecider:
    def __init__(self, should_mask: bool = True, prob: float = 0.91):
        self.should_mask = should_mask
        self.prob = prob
        self.batches = []

    def decide_mask(self, transcript: str, candidates: list[CandidateSpan]):
        self.batches.append(list(candidates))
        return [(self.should_mask, self.prob) for _ in candidates]


def test_julia_decider_formats_noul_batch_and_applies_threshold():
    backend = _FakeJuliaBackend(
        [
            {"index": 1, "probabilities": [0.12, 0.88]},
            {"index": 0, "probabilities": [0.76, 0.24]},
        ]
    )
    decider = JuliaDecisionEngine(engine=backend, mask_threshold=0.5)
    transcript = "Halo Budi, saya di Jakarta."
    cands = [
        CandidateSpan(5, 9, PIICategory.PERSON, "ner", 0.95),
        CandidateSpan(19, 26, PIICategory.ADDRESS, "ner", 0.80),
    ]
    results = decider.decide_mask(transcript, cands)
    assert results == [(True, 0.88), (False, 0.76)]
    assert len(backend.calls) == 1
    assert len(backend.calls[0]) == 2
    assert backend.calls[0][0]["type"] == "noul"


def test_policy_skips_julia_for_regex_and_preferences():
    decider = _CountingDecider()
    policy = DecisionPolicyEngine(decider=decider, max_julia_candidates=8)
    transcript = "Halo Budi, email budi@mail.com"
    cands = [
        CandidateSpan(5, 9, PIICategory.PERSON, "ner", 0.9),
        CandidateSpan(17, 30, PIICategory.EMAIL, "regex", 1.0),
    ]
    decisions = policy.evaluate(
        transcript, cands, mode="preferences", allow_categories={PIICategory.PERSON}
    )
    assert decider.batches == []
    assert [d.action for d in decisions] == ["allow", "mask"]
    assert [d.decider for d in decisions] == ["preference", "policy"]


def test_policy_deduplicates_case_variants_and_fans_out_decisions():
    decider = _CountingDecider(should_mask=True, prob=0.89)
    policy = DecisionPolicyEngine(decider=decider, max_julia_candidates=8)
    transcript = "Budi Santoso called; budi santoso confirmed."
    cands = [
        CandidateSpan(0, 12, PIICategory.PERSON, "ner", 0.95),
        CandidateSpan(21, 33, PIICategory.PERSON, "ner", 0.91),
    ]
    decisions = policy.evaluate(transcript, cands, mode="automated", allow_categories=set())
    assert len(decider.batches) == 1
    assert len(decider.batches[0]) == 1
    assert all(d.action == "mask" and d.decider == "julia-1" and d.decision_probability == 0.89 for d in decisions)


def test_policy_caps_julia_batch_at_8_and_defaults_excess_to_mask():
    decider = _CountingDecider(should_mask=False, prob=0.82)
    policy = DecisionPolicyEngine(decider=decider, max_julia_candidates=8)
    names = [f"User{i}" for i in range(10)]
    transcript = " ".join(names)
    cands = []
    pos = 0
    for name in names:
        cands.append(CandidateSpan(pos, pos + len(name), PIICategory.PERSON, "ner", 0.9))
        pos += len(name) + 1

    decisions = policy.evaluate(transcript, cands, mode="automated", allow_categories=set())
    assert len(decider.batches) == 1
    assert len(decider.batches[0]) == 8
    assert sum(1 for d in decisions if d.decider == "julia-1") == 8
    assert all(d.action == "mask" and d.decider == "policy" and d.decision_probability is None for d in decisions[8:])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_policy_and_julia.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `JuliaDecisionEngine` and `DecisionPolicyEngine`**

- In `src/pii_mask/deciders/julia_decider.py`:
  - `JuliaDecisionEngine(engine, mask_threshold: float = 0.5)` plus `from_pretrained(cls, model_id: str = "SupersonicLabs/Julia-1", mask_threshold: float = 0.5)` that downloads/loads `SupersonicLabs/Julia-1` on CPU.
  - `decide_mask`: if `candidates` is empty return `[]`; build one `noul` row per candidate with `state=transcript`, `question=f"Is the {c.category.value} mention '{transcript[c.start:c.end]}' personal sensitive PII that should be masked?"`, `options=["Keep unmasked (public or non-sensitive mention)", "Mask as personal PII"]`, `type="noul"`. Call `self._engine.predict(rows)` once. For each result, `mask_prob = float(r["probabilities"][1])`; if `mask_prob >= self._mask_threshold`, return `(True, mask_prob)`, else return `(False, float(r["probabilities"][0]))`.
- In `src/pii_mask/deciders/policy_engine.py`:
  - `DecisionPolicyEngine(decider: DecisionEngine, max_julia_candidates: int = 8)`.
  - `evaluate`:
    1. If `mode == "preferences"` and `c.category in allow_categories`: `MaskDecision(..., action="allow", decider="preference", decision_probability=None)`.
    2. Else if `c.extractor == "regex"`: `MaskDecision(..., action="mask", decider="policy", decision_probability=None)`.
    3. Else group remaining candidates by `(transcript[c.start:c.end].strip().lower(), c.category)` preserving first-seen order. Send the first `max_julia_candidates` representative spans to `self._decider.decide_mask(...)` in a single batch (skip if empty) and fan the decision back to all occurrences in each group. Any groups beyond `max_julia_candidates` get `action="mask", decider="policy", decision_probability=None`.
    4. Return all `MaskDecision` objects sorted ascending by `span[0]`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_policy_and_julia.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/pii_mask/deciders/__init__.py src/pii_mask/deciders/julia_decider.py src/pii_mask/deciders/policy_engine.py tests/test_policy_and_julia.py
git commit -m "feat: add Julia-1 System 1 adapter and decision policy engine"
```

---

### Task 6: End-to-End Pipeline & FastAPI Service

**Files:**
- Create: `src/pii_mask/pipeline.py`
- Create: `src/pii_mask/api.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `Settings`, `MaskRequest`, `MaskResponse`, `MaskDecision`, `PIICategory`, `SpanExtractor`, `DecisionEngine`, `merge_spans`, `DecisionPolicyEngine`, `mask_transcript`.
- Produces:
  - `MaskingPipeline(extractors: list[SpanExtractor], policy_engine: DecisionPolicyEngine)` with `run(self, request: MaskRequest) -> MaskResponse`.
  - `create_app(pipeline: MaskingPipeline | None = None, settings: Settings | None = None) -> FastAPI` and module-level `app = create_app()` in `src/pii_mask/api.py`.

- [ ] **Step 1: Write the failing API & pipeline tests (including Review Focus PII-leakage check)**

Create `tests/test_api.py`:

```python
from fastapi.testclient import TestClient

from pii_mask.api import create_app
from pii_mask.deciders.policy_engine import DecisionPolicyEngine
from pii_mask.extractors.regex_extractor import RegexSpanExtractor
from pii_mask.pipeline import MaskingPipeline
from pii_mask.schemas import CandidateSpan, PIICategory


class _StubNerExtractor:
    def extract(self, text: str) -> list[CandidateSpan]:
        if "Budi Santoso" in text:
            idx = text.index("Budi Santoso")
            return [CandidateSpan(idx, idx + 12, PIICategory.PERSON, "ner", 0.91)]
        return []


class _StubDecider:
    def decide_mask(self, transcript: str, candidates: list[CandidateSpan]):
        return [(True, 0.94) for _ in candidates]


def _make_client() -> TestClient:
    pipeline = MaskingPipeline(
        extractors=[RegexSpanExtractor(), _StubNerExtractor()],
        policy_engine=DecisionPolicyEngine(_StubDecider(), max_julia_candidates=8),
    )
    return TestClient(create_app(pipeline=pipeline))


def test_health_and_categories_endpoints():
    client = _make_client()
    health = client.get("/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["models_loaded"] is True

    cats = client.get("/v1/categories")
    assert cats.status_code == 200
    names = [c["category"] for c in cats.json()["categories"]]
    assert "NATIONAL_ID" in names and len(names) == 7


def test_mask_automated_and_preferences_modes():
    client = _make_client()
    transcript = "Halo, nama saya Budi Santoso, email budi@mail.com, NIK 3271011508950001."

    r_auto = client.post("/v1/mask", json={"transcript": transcript, "mode": "automated"})
    assert r_auto.status_code == 200
    body_auto = r_auto.json()
    assert body_auto["masked_transcript"] == "Halo, nama saya [PERSON], email [EMAIL], NIK [NATIONAL_ID]."
    assert body_auto["latency_ms"] >= 0

    r_pref = client.post(
        "/v1/mask",
        json={
            "transcript": transcript,
            "mode": "preferences",
            "preferences": {"allow_categories": ["PERSON"]},
        },
    )
    assert r_pref.status_code == 200
    body_pref = r_pref.json()
    assert body_pref["masked_transcript"] == "Halo, nama saya Budi Santoso, email [EMAIL], NIK [NATIONAL_ID]."


def test_mask_empty_transcript_and_422_validation():
    client = _make_client()
    r_empty = client.post("/v1/mask", json={"transcript": "   "})
    assert r_empty.status_code == 200
    assert r_empty.json()["masked_transcript"] == "   "
    assert r_empty.json()["decisions"] == []

    r_bad = client.post(
        "/v1/mask",
        json={
            "transcript": "Halo Budi",
            "mode": "automated",
            "preferences": {"allow_categories": ["PERSON"]},
        },
    )
    assert r_bad.status_code == 422


def test_api_decisions_never_leak_raw_pii_text():
    client = _make_client()
    transcript = "Halo, nama saya Budi Santoso, email budi@mail.com, NIK 3271011508950001."
    resp = client.post("/v1/mask", json={"transcript": transcript, "mode": "automated"})
    decisions_str = str(resp.json()["decisions"])
    for secret in ("Budi Santoso", "budi@mail.com", "3271011508950001"):
        assert secret not in decisions_str
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `MaskingPipeline` and FastAPI `create_app`**

- In `src/pii_mask/pipeline.py`: `MaskingPipeline.run(request: MaskRequest) -> MaskResponse` starts `time.perf_counter()`, short-circuits empty/whitespace transcripts, runs all extractors, calls `merge_spans`, calls `policy_engine.evaluate`, calls `mask_transcript`, and returns `MaskResponse` with `latency_ms = round((perf_counter() - t0) * 1000, 2)`.
- In `src/pii_mask/api.py`: `create_app(pipeline=None, settings=None)`:
  - When `pipeline is None`, uses FastAPI `lifespan` to load `RegexSpanExtractor`, `OnnxNerSpanExtractor.from_pretrained(...)`, and `JuliaDecisionEngine.from_pretrained(...)` once at startup and attach the pipeline to `app.state`.
  - When `pipeline` is injected (tests), marks `app.state.models_loaded = True` immediately without loading model weights.
  - Exposes `POST /v1/mask`, `GET /v1/categories`, and `GET /v1/health` matching the exact schemas in the spec. Never log raw `request.transcript`.

- [ ] **Step 4: Run full test suite to verify all tests pass**

Run: `uv run pytest -v`
Expected: PASS (all unit & API tests green, offline, in <2s)

- [ ] **Step 5: Commit**

```bash
git add src/pii_mask/pipeline.py src/pii_mask/api.py tests/test_api.py
git commit -m "feat: add masking pipeline and FastAPI HTTP endpoints"
```

---

### Task 7: Real-Model CPU Benchmark Script & README

**Files:**
- Create: `scripts/benchmark.py`
- Create: `README.md`

**Interfaces:**
- Consumes: `Settings`, `MaskRequest`, `MaskPreferences`, `PIICategory`, `MaskingPipeline`, `RegexSpanExtractor`, `OnnxNerSpanExtractor`, `JuliaDecisionEngine`, `DecisionPolicyEngine`.
- Produces: runnable CLI `uv run python scripts/benchmark.py` and project `README.md`.

- [ ] **Step 1: Create `scripts/benchmark.py`**

Build a clean CLI script that:
1. Loads the real `RegexSpanExtractor`, `OnnxNerSpanExtractor.from_pretrained(...)`, and `JuliaDecisionEngine.from_pretrained(...)` on CPU and runs 1 warmup call.
2. Runs representative English, Indonesian, and mixed EN/ID transcripts in both `automated` and `preferences` modes (e.g., 20 iterations).
3. Prints masked outputs, decision summaries (without raw PII), and `p50` / `p95` `latency_ms` with a clear PASS/WARN indicator against the `< 200ms` CPU target.

- [ ] **Step 2: Verify `scripts/benchmark.py` imports cleanly**

Run: `uv run python -m py_compile scripts/benchmark.py`
Expected: Exit code 0

- [ ] **Step 3: Create `README.md`**

Document:
- Architecture overview (2-stage Span Extractor + `SupersonicLabs/Julia-1` System 1 Decision Engine).
- Setup & running locally on CPU (`uv sync`, `uv run uvicorn pii_mask.api:app --host 0.0.0.0 --port 8000`).
- `curl` examples for `automated` mode, `preferences` mode, `/v1/categories`, and `/v1/health`.
- Running offline tests (`uv run pytest`) and the real-model CPU benchmark (`uv run python scripts/benchmark.py`).
- Environment variables (`PII_NER_MODEL_ID`, `PII_DECIDER_MODEL_ID`, `PII_JULIA_MASK_THRESHOLD`, `PII_MAX_JULIA_CANDIDATES`, `PII_ONNX_INTRA_OP_THREADS`).

- [ ] **Step 4: Run full test suite as final verification**

Run: `uv run pytest -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scripts/benchmark.py README.md
git commit -m "docs: add real-model CPU benchmark script and README"
```
