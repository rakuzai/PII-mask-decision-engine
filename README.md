# PII Mask Decision Engine

A CPU-only FastAPI service for masking personally identifiable information in English, Indonesian, and mixed-language transcripts. The service returns the masked text, decisions with character offsets, and pipeline latency in milliseconds.

## Architecture

1. **Span extraction.** English and Indonesian regex rules validate structured identifiers. The INT8 `onnx-community/multilang-pii-ner-ONNX` model finds candidate spans such as names and addresses. Regex spans take precedence when candidates overlap.
2. **Masking decisions.** In `preferences` mode, categories in `allow_categories` remain visible. The policy masks remaining regex matches and sends a batch of unique model candidates to the `SupersonicLabs/Julia-1` System 1 decision engine. Candidates beyond the batch limit are masked by policy.

The pipeline replaces each masked span with `[CATEGORY]` and keeps surrounding text intact. Decisions include the category, action, source, and `[start, end]` offsets into the original transcript. The API loads both models at startup and runs inference locally.

## Run on CPU

Install Python 3.12 or later and `uv`. Sync the project, including the test dependencies, and install CPU PyTorch for `Julia-1`.

```sh
uv sync --extra dev
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv run uvicorn pii_mask.api:app --host 0.0.0.0 --port 8000
```

The first server or benchmark run downloads the model weights to the Hugging Face cache. Once both models are cached, set `HF_HUB_OFFLINE=1` to start with cached artifacts.

## Use the API

Use `automated` mode to apply the model and policy to all detected categories. This is the default mode.

```sh
curl -X POST http://localhost:8000/v1/mask \
  -H 'Content-Type: application/json' \
  -d '{"transcript":"Halo, nama saya Budi Contoh. Email budi@example.com.","mode":"automated"}'
```

Use `preferences` mode to allow specific categories. This example allows `PERSON` and still masks the email. Sending a non-empty `allow_categories` list in `automated` mode returns HTTP 422.

```sh
curl -X POST http://localhost:8000/v1/mask \
  -H 'Content-Type: application/json' \
  -d '{"transcript":"Halo, nama saya Budi Contoh. Email budi@example.com.","mode":"preferences","preferences":{"allow_categories":["PERSON"]}}'
```

List the seven supported categories and check model readiness.

```sh
curl http://localhost:8000/v1/categories
curl http://localhost:8000/v1/health
```

## Offline tests

After `uv sync --extra dev`, run the test suite. The tests use model stubs and require no model weights.

```sh
uv run pytest -v
```

## CPU benchmark

With CPU PyTorch installed, run the benchmark with the same model settings as the service.

```sh
uv run python scripts/benchmark.py
```

The benchmark runs one warmup and measures 20 calls for each language and mode combination. It prints masked output and decision metadata for each combination, plus per-combination and overall p50 and p95 pipeline latency. A p95 below 200 ms passes the CPU latency target.

## Configuration

Set these environment variables before starting the service or benchmark.

| Variable | Default | Purpose |
| --- | --- | --- |
| `PII_NER_MODEL_ID` | `onnx-community/multilang-pii-ner-ONNX` | Hugging Face ID for the ONNX NER model. |
| `PII_DECIDER_MODEL_ID` | `SupersonicLabs/Julia-1` | Hugging Face ID for the System 1 model. |
| `PII_JULIA_MASK_THRESHOLD` | `0.5` | Minimum Julia-1 mask probability that produces a mask decision. |
| `PII_MAX_JULIA_CANDIDATES` | `8` | Maximum number of unique candidates sent to Julia-1 per transcript. |
| `PII_ONNX_INTRA_OP_THREADS` | `0` | ONNX Runtime intra-op thread count. Zero uses the runtime default. |
| `PII_MAX_TRANSCRIPT_CHARS` | `10000` | Maximum transcript length in characters. |
