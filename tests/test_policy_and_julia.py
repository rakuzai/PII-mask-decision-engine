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
