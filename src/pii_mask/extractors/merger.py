from pii_mask.schemas import CandidateSpan


def merge_spans(spans: list[CandidateSpan]) -> list[CandidateSpan]:
    """Keep the highest-priority non-overlapping spans in transcript order."""
    ranked_spans = sorted(
        spans,
        key=lambda span: (
            span.extractor != "regex",
            -span.confidence,
            -(span.end - span.start),
            span.start,
        ),
    )
    accepted: list[CandidateSpan] = []
    for span in ranked_spans:
        if not any(span.start < other.end and other.start < span.end for other in accepted):
            accepted.append(span)

    return sorted(accepted, key=lambda span: span.start)
