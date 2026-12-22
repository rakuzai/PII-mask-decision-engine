import time

from pii_mask.config import Settings
from pii_mask.deciders.julia_decider import JuliaDecisionEngine
from pii_mask.deciders.policy_engine import DecisionPolicyEngine
from pii_mask.extractors.merger import merge_spans
from pii_mask.extractors.onnx_ner_extractor import OnnxNerSpanExtractor
from pii_mask.extractors.regex_extractor import RegexSpanExtractor
from pii_mask.masker import mask_transcript
from pii_mask.protocols import SpanExtractor
from pii_mask.schemas import MaskRequest, MaskResponse


class MaskingPipeline:
    def __init__(
        self, extractors: list[SpanExtractor], policy_engine: DecisionPolicyEngine
    ):
        self._extractors = extractors
        self._policy_engine = policy_engine

    def run(self, request: MaskRequest) -> MaskResponse:
        t0 = time.perf_counter()
        transcript = request.transcript
        decisions = []
        if transcript.strip():
            candidates = [
                span for extractor in self._extractors for span in extractor.extract(transcript)
            ]
            merged = merge_spans(candidates)
            decisions = self._policy_engine.evaluate(
                transcript, merged, request.mode, request.effective_allow_categories()
            )
            transcript = mask_transcript(transcript, decisions)

        return MaskResponse(
            masked_transcript=transcript,
            mode=request.mode,
            decisions=decisions,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )


def load_pipeline(settings: Settings) -> MaskingPipeline:
    regex = RegexSpanExtractor()
    ner = OnnxNerSpanExtractor.from_pretrained(
        settings.ner_model_id, intra_op_threads=settings.onnx_intra_op_threads
    )
    decider = JuliaDecisionEngine.from_pretrained(
        settings.decider_model_id, mask_threshold=settings.julia_mask_threshold
    )
    return MaskingPipeline(
        [regex, ner], DecisionPolicyEngine(decider, max_julia_candidates=settings.max_julia_candidates)
    )
