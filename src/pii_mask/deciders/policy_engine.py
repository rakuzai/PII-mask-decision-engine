from pii_mask.protocols import DecisionEngine
from pii_mask.schemas import (
    CandidateSpan,
    DeciderSource,
    MaskAction,
    MaskDecision,
    MaskMode,
    PIICategory,
)


def _decision(
    candidate: CandidateSpan,
    action: MaskAction,
    decider: DeciderSource,
    probability: float | None = None,
) -> MaskDecision:
    return MaskDecision(
        category=candidate.category,
        action=action,
        extractor=candidate.extractor,
        decider=decider,
        confidence=candidate.confidence,
        decision_probability=probability,
        span=(candidate.start, candidate.end),
    )


class DecisionPolicyEngine:
    def __init__(self, decider: DecisionEngine, max_julia_candidates: int = 8):
        self._decider = decider
        self._max_julia_candidates = max(0, max_julia_candidates)

    def evaluate(
        self,
        transcript: str,
        candidates: list[CandidateSpan],
        mode: MaskMode,
        allow_categories: set[PIICategory],
    ) -> list[MaskDecision]:
        decisions: list[MaskDecision] = []
        groups: dict[tuple[str, PIICategory], list[CandidateSpan]] = {}
        for candidate in candidates:
            if mode == "preferences" and candidate.category in allow_categories:
                decisions.append(_decision(candidate, "allow", "preference"))
            elif candidate.extractor == "regex":
                decisions.append(_decision(candidate, "mask", "policy"))
            else:
                mention = transcript[candidate.start:candidate.end].strip().lower()
                groups.setdefault((mention, candidate.category), []).append(candidate)

        grouped_candidates = list(groups.values())
        cap = self._max_julia_candidates
        model_groups = grouped_candidates[:cap]
        if model_groups:
            model_results = self._decider.decide_mask(
                transcript, [group[0] for group in model_groups]
            )
            for group, (should_mask, probability) in zip(
                model_groups, model_results, strict=True
            ):
                action: MaskAction = "mask" if should_mask else "allow"
                decisions.extend(
                    _decision(candidate, action, "julia-1", probability) for candidate in group
                )

        for group in grouped_candidates[cap:]:
            decisions.extend(_decision(candidate, "mask", "policy") for candidate in group)

        return sorted(decisions, key=lambda decision: decision.span[0])
