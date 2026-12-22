import json
from statistics import median, quantiles

from pii_mask.config import Settings
from pii_mask.pipeline import load_pipeline
from pii_mask.schemas import MaskPreferences, MaskRequest, PIICategory


ITERATIONS = 20
TARGET_MS = 200
TRANSCRIPTS = {
    "EN": "My name is Alex Example. Email alex@example.com or call +1 (202) 555-0147.",
    "ID": "Halo, nama saya Budi Contoh. Email saya budi@example.com. NIK 3271011508950001.",
    "EN/ID": "Please contact Sari Contoh at sari@example.com, atau telepon +62 812 3456 7890.",
}


def print_latency(label: str, latencies: list[float]) -> None:
    p50 = median(latencies)
    p95 = quantiles(latencies, n=100, method="inclusive")[94]
    status = "PASS" if p95 < TARGET_MS else "WARN"
    print(f"{label} | p50={p50:.2f} ms | p95={p95:.2f} ms | {status} (p95 < {TARGET_MS} ms)")


def main() -> None:
    pipeline = load_pipeline(Settings())
    pipeline.run(MaskRequest(transcript=TRANSCRIPTS["EN"]))

    preferences = MaskPreferences(allow_categories=[PIICategory.PERSON])
    all_latencies = []
    for language, transcript in TRANSCRIPTS.items():
        requests = (
            MaskRequest(transcript=transcript, mode="automated"),
            MaskRequest(transcript=transcript, mode="preferences", preferences=preferences),
        )
        for request in requests:
            responses = [pipeline.run(request) for _ in range(ITERATIONS)]
            latencies = [response.latency_ms for response in responses]
            all_latencies.extend(latencies)
            sample = responses[-1]
            print_latency(f"{language} {request.mode}", latencies)
            print(f"  Masked output: {sample.masked_transcript}")
            summary = [decision.model_dump(mode="json") for decision in sample.decisions]
            print(f"  Decisions: {json.dumps(summary)}")

    print_latency(f"Overall ({len(all_latencies)} runs)", all_latencies)


if __name__ == "__main__":
    main()
