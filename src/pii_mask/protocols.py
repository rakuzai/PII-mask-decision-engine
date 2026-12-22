from typing import Protocol

from pii_mask.schemas import CandidateSpan


class SpanExtractor(Protocol):
    def extract(self, text: str) -> list[CandidateSpan]: ...


class DecisionEngine(Protocol):
    def decide_mask(
        self, transcript: str, candidates: list[CandidateSpan]
    ) -> list[tuple[bool, float]]:
        """Return (should_mask, probability_of_chosen_action) pairs in candidate order."""
        ...
