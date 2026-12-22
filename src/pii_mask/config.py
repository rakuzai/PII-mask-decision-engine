from dataclasses import dataclass, field
from os import getenv


@dataclass
class Settings:
    ner_model_id: str = field(
        default_factory=lambda: getenv(
            "PII_NER_MODEL_ID", "onnx-community/multilang-pii-ner-ONNX"
        )
    )
    decider_model_id: str = field(
        default_factory=lambda: getenv("PII_DECIDER_MODEL_ID", "SupersonicLabs/Julia-1")
    )
    julia_mask_threshold: float = field(
        default_factory=lambda: float(getenv("PII_JULIA_MASK_THRESHOLD", "0.5"))
    )
    max_julia_candidates: int = field(
        default_factory=lambda: int(getenv("PII_MAX_JULIA_CANDIDATES", "8"))
    )
    onnx_intra_op_threads: int = field(
        default_factory=lambda: int(getenv("PII_ONNX_INTRA_OP_THREADS", "0"))
    )
    max_transcript_chars: int = field(
        default_factory=lambda: int(getenv("PII_MAX_TRANSCRIPT_CHARS", "10000"))
    )
