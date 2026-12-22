from dataclasses import dataclass
from enum import Enum
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from pii_mask.config import Settings


class PIICategory(str, Enum):
    PERSON = "PERSON"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    NATIONAL_ID = "NATIONAL_ID"
    CREDIT_CARD = "CREDIT_CARD"
    ADDRESS = "ADDRESS"
    IP_ADDRESS = "IP_ADDRESS"


MaskMode = Literal["automated", "preferences"]
MaskAction = Literal["mask", "allow"]
ExtractorSource = Literal["regex", "ner"]
DeciderSource = Literal["julia-1", "policy", "preference"]


@dataclass(frozen=True)
class CandidateSpan:
    start: int
    end: int
    category: PIICategory
    extractor: ExtractorSource
    confidence: float


class MaskPreferences(BaseModel):
    allow_categories: list[PIICategory] = Field(default_factory=list)


class MaskRequest(BaseModel):
    transcript: str = Field(max_length=Settings().max_transcript_chars)
    mode: MaskMode = "automated"
    preferences: MaskPreferences | None = None

    @model_validator(mode="after")
    def validate_preferences(self) -> Self:
        if (
            self.mode == "automated"
            and self.preferences is not None
            and self.preferences.allow_categories
        ):
            raise ValueError("allow_categories requires preferences mode")
        return self

    def effective_allow_categories(self) -> set[PIICategory]:
        if self.mode == "preferences" and self.preferences is not None:
            return set(self.preferences.allow_categories)
        return set()


class MaskDecision(BaseModel):
    category: PIICategory
    action: MaskAction
    extractor: ExtractorSource
    decider: DeciderSource
    confidence: float
    decision_probability: float | None
    span: tuple[int, int]


class MaskResponse(BaseModel):
    masked_transcript: str
    mode: MaskMode
    decisions: list[MaskDecision]
    latency_ms: float
