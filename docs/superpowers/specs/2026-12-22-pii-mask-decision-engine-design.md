# PII Masking API with System 1 Decision Engine — Design Document

**Date:** 2026-12-22
**Status:** Draft (pending review)

## 1. Intent & Why

This is an experimental, self-deployed AI API that masks free-text Personally Identifiable Information (PII) from English and Indonesian text transcripts, returning a PII-free transcript in under **200ms on CPU-only hardware**.

The project has two equal goals:
1. Build a genuinely usable, self-deployed, low-latency PII-masking API with two operating modes (`automated` and `preferences`).
2. Serve as a hands-on learning vehicle for **System 1 AI decision models** — specifically **`SupersonicLabs/Julia-1`** — showing how a fast, non-autoregressive, typed-decision model makes calibrated `mask` vs. `allow` decisions in milliseconds without slow generative reasoning (System 2).

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Self-deployed, CPU-only HTTP API** (`POST /v1/mask`, `GET /v1/categories`, `GET /v1/health`) with no GPU requirement and no external API calls at runtime.
- **Bilingual support:** English, Indonesian, and mixed/code-switched English–Indonesian transcripts.
- **Two masking modes:**
  - `automated`: detects PII candidates and uses the System 1 decision engine (`Julia-1`) + structured safety policy to decide what to mask.
  - `preferences`: lets callers specify `allow_categories` so chosen PII categories pass through unmasked while all other categories are still evaluated and masked.
- **Ultra-low latency:** `< 200ms` per typical transcript turn (up to ~500 characters) on CPU once models are loaded at startup.
- **Inspectable System 1 decisions:** every response includes structured decision metadata (category, action, extractor, decider, probabilities, character spans) and `latency_ms` so the user can observe and benchmark System 1 behavior.
- **Swappable model interfaces:** clean Python protocols for both the span extractor and the System 1 decision engine so other models (e.g., `indopii-mini`, `Laya`, `pplx-decider-flash`) can be plugged in for side-by-side experiments.

### Non-Goals
- Reversible masking / PII vault / deterministic pseudonymization (masking is one-way `[CATEGORY]` replacement).
- Authentication, authorization, rate limiting, or persistent database storage.
- GPU inference optimization or cloud LLM integration.
- Model training or fine-tuning.
- Frontend UI.

### Anti-Goals
- **Never leak raw PII** in the `decisions` metadata or server logs (return character offsets `[start, end]`, never the matched substring).
- **Never call external APIs** during inference (models are downloaded/cached once and loaded locally).
- **Never rewrite or alter non-PII text** outside masked character spans.
- **Never fail open on high-certainty structured secrets** (e.g., valid Luhn credit cards, emails, NIK/NPWP) unless explicitly allowed by caller `preferences`.

## 3. Constraints

- **Language & Runtime:** Python 3.12+, dependency management with `uv`, web framework FastAPI + Uvicorn.
- **Hardware:** CPU-only execution.
- **Latency Target:** `< 200ms` per request on CPU for typical transcripts (warmed-up service).
- **Models (no GLiNER):**
  - System 1 Decision Engine: **`SupersonicLabs/Julia-1`** (~144M parameters, `mmBERT-small` backbone, ~50ms/decision on CPU, <1GB RAM, supports English & Indonesian).
  - Unstructured Span Extractor: **`onnx-community/multilang-pii-ner-ONNX`** (`model_quantized.onnx`, INT8 XLM-RoBERTa-base fine-tuned on `ai4privacy/open-pii-masking-500k`, ~30–80ms on CPU).
  - Structured Span Extractor: deterministic English + Indonesian regex & checksum validators (<1ms).
- **Canonical PII Categories (7):** `PERSON`, `EMAIL`, `PHONE`, `NATIONAL_ID`, `CREDIT_CARD`, `ADDRESS`, `IP_ADDRESS`.
- **Masking Format:** `[CATEGORY]` placeholders (e.g., `[PERSON]`, `[EMAIL]`, `[PHONE]`, `[NATIONAL_ID]`, `[CREDIT_CARD]`, `[ADDRESS]`, `[IP_ADDRESS]`).

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **A. GLiNER / GLiNER2-PII (ONNX) + Regex** | Zero-shot dynamic PII span encoder with dynamic label filtering | Strong dynamic labeling, but user explicitly opted out of GLiNER and wants to learn a System 1 decision model | Rejected |
| **B. `pplx-decider-flash-v1.3` (4B) / `Laya` (421M) / `CLM` (8B)** | Larger System 1 decision models | Exceed `< 200ms` on CPU (`Laya` ~310ms, 4B/8B models 500ms–2s+ or GPU-only) | Rejected |
| **C. 2-Stage Pipeline: EN/ID Regex + Quantized Multilingual ONNX NER + `SupersonicLabs/Julia-1`** | Fast candidate span extraction (~30–80ms) followed by `Julia-1` System 1 `noul` decision evaluation (~50ms) on CPU | Hits ~80–130ms total on CPU (<200ms), supports EN+ID, avoids GLiNER, and makes `Julia-1` the centerpiece for learning System 1 decision models | **Selected** |

## 5. Architecture & Data Flow

`SupersonicLabs/Julia-1` is a typed-decision model (`choice`, `score`, `noul`), not a character-span extractor. The system therefore separates **finding candidate spans** from **deciding whether to mask them**:

```text
POST /v1/mask (transcript, mode, preferences)
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│ Stage 1: Candidate Span Extraction                        │
│  ├─ Deterministic EN/ID Regex + Validators (<1ms)         │
│  │    EMAIL, PHONE (+62/08/intl), NATIONAL_ID (NIK/NPWP/  │
│  │    SSN), CREDIT_CARD (Luhn), IP_ADDRESS (IPv4)         │
│  └─ Multilingual ONNX NER (~30–80ms on CPU)               │
│       onnx-community/multilang-pii-ner-ONNX (INT8)        │
│       mapped into canonical categories (PERSON, ADDRESS,  │
│       plus any structured tags missed by regex)           │
│  └─ Span Merger: deduplicate overlaps (regex > NER,       │
│       then higher confidence / longer span)               │
└─────────────────────────┬─────────────────────────────────┘
                          ▼
┌───────────────────────────────────────────────────────────┐
│ Stage 2: Decision Engine                                  │
│  1. Preference Gate (if mode == "preferences"):           │
│     candidate.category in allow_categories                │
│     → action="allow", decider="preference"                │
│  2. Structured Safety Policy (remaining regex spans):     │
│     → action="mask", decider="policy" (never fail open)   │
│  3. System 1 Model — SupersonicLabs/Julia-1 (~50ms):      │
│     Remaining unstructured NER candidates (PERSON,        │
│     ADDRESS, etc.) deduplicated by (text, category) and   │
│     evaluated in one batched `predict()` call with        │
│     `type="noul"` ("Keep unmasked" vs "Mask as PII").     │
│     mask_prob >= threshold (default 0.5) → action="mask"  │
│     else → action="allow"                                 │
└─────────────────────────┬─────────────────────────────────┘
                          ▼
┌───────────────────────────────────────────────────────────┐
│ Stage 3: Span Masker (<1ms)                               │
│  Replace all action="mask" spans right-to-left with       │
│  `[{CATEGORY}]` — leaving all other characters untouched. │
└─────────────────────────┬─────────────────────────────────┘
                          ▼
Response JSON (masked_transcript, mode, decisions, latency_ms)
```

### Latency & Safety Guardrails
- **Model Warmup:** Both `multilang-pii-ner-ONNX` and `Julia-1` are loaded once during FastAPI startup lifespan (not per request).
- **Skip-When-Empty:** If Stage 1 finds no unstructured candidates needing System 1 evaluation (e.g., clean text or regex-only PII), Stage 2 skips the `Julia-1` call completely.
- **Deduplication & Batch Cap:** Repeated mentions of the same `(normalized_text, category)` in a transcript are evaluated once by `Julia-1` and fanned back to all matching spans. At most **8** unique candidates per request are sent to `Julia-1` to protect the `< 200ms` budget; any excess unstructured candidates default safely to `action="mask"` (`decider="policy"`).
- **Long Transcript Chunking:** Inputs exceeding the ONNX NER model's max token length (512 tokens) are split into overlapping character/token windows and merged back to original transcript offsets.

## 6. API Contract

### `POST /v1/mask`

**Request Body:**
```json
{
  "transcript": "Halo, nama saya Budi Santoso, email budi@mail.com, NIK 3271012345670001.",
  "mode": "preferences",
  "preferences": {
    "allow_categories": ["PERSON"]
  }
}
```
- `transcript` (`str`, required): `0` to `10,000` characters. Empty or whitespace-only transcripts return `masked_transcript` unchanged with `decisions: []`.
- `mode` (`"automated" | "preferences"`, default `"automated"`).
- `preferences` (`object | null`, optional):
  - `allow_categories`: list of valid canonical `PIICategory` values (default `[]`).
  - **Validation rule:** If `mode == "automated"` and `preferences.allow_categories` is non-empty, return **HTTP 422** (fail loudly rather than silently ignoring caller preferences).
  - If `mode == "preferences"` and `preferences` is `null` or omitted, treat `allow_categories` as `[]`.

**Response Body (`200 OK`):**
```json
{
  "masked_transcript": "Halo, nama saya Budi Santoso, email [EMAIL], NIK [NATIONAL_ID].",
  "mode": "preferences",
  "decisions": [
    {
      "category": "PERSON",
      "action": "allow",
      "extractor": "ner",
      "decider": "preference",
      "confidence": 0.91,
      "decision_probability": null,
      "span": [16, 28]
    },
    {
      "category": "EMAIL",
      "action": "mask",
      "extractor": "regex",
      "decider": "policy",
      "confidence": 1.0,
      "decision_probability": null,
      "span": [36, 49]
    },
    {
      "category": "NATIONAL_ID",
      "action": "mask",
      "extractor": "regex",
      "decider": "policy",
      "confidence": 1.0,
      "decision_probability": null,
      "span": [55, 71]
    }
  ],
  "latency_ms": 68.4
}
```
- `decisions` is sorted ascending by `span[0]`.
- `span` is `[start, end]` character offsets in the **original** `transcript` (Python slice semantics: `transcript[start:end]`).
- `decision_probability` is the `Julia-1` probability for the selected `action` when `decider == "julia-1"`, otherwise `null`.

### `GET /v1/categories`
Returns the list of supported canonical PII categories and short descriptions.

### `GET /v1/health`
Returns service readiness and loaded model identifiers:
```json
{
  "status": "ok",
  "models_loaded": true,
  "decider_model": "SupersonicLabs/Julia-1",
  "ner_model": "onnx-community/multilang-pii-ner-ONNX"
}
```

## 7. Testing & Verification Strategy

- **Unit & API tests (`pytest`):** Must run fast and offline using fake/stub implementations of the `SpanExtractor` and `DecisionEngine` protocols — no model weights downloaded during unit test runs. Covers regex EN/ID formats (NIK, NPWP, `+62`/`08` phones, Luhn credit cards, SSN, email, IPv4), span merging, both modes (`automated` and `preferences`), validation errors (422), PII-leakage checks (no raw PII in `decisions`), and right-to-left masking correctness.
- **Real-model CPU benchmark script (`scripts/benchmark.py`):** Loads real `SupersonicLabs/Julia-1` and `onnx-community/multilang-pii-ner-ONNX` models on CPU, runs sample English, Indonesian, and mixed transcripts in both modes, and prints masked output, decisions, and p50/p95 `latency_ms` against the `< 200ms` target.

## 8. What's Left to the Builder

- Exact Python package/module layout under `src/` and configuration via environment variables (model paths/IDs, `JULIA_MASK_THRESHOLD`, `MAX_JULIA_CANDIDATES`, ONNX CPU thread count).
- Exact regex pattern implementations (must cover EN + ID formats and pass unit tests without catastrophic backtracking).
- Exact `id2label` mapping table from `onnx-community/multilang-pii-ner-ONNX`'s `config.json` into the 7 canonical categories (unmapped/non-PII labels ignored).
- Exact `Julia-1` question prompt wording for the `noul` evaluation and runtime wrapper details (`SupersonicLabs/Julia-1` Python package vs. local loader).
- Optional `Dockerfile` for self-deployed CPU container execution.
