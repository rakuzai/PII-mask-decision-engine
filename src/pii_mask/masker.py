from pii_mask.schemas import MaskDecision


def mask_transcript(transcript: str, decisions: list[MaskDecision]) -> str:
    """Apply masks from right to left to preserve the original span offsets."""
    masks = sorted(
        (decision for decision in decisions if decision.action == "mask"),
        key=lambda decision: decision.span[0],
        reverse=True,
    )
    for decision in masks:
        start, end = decision.span
        transcript = transcript[:start] + f"[{decision.category.value}]" + transcript[end:]

    return transcript
