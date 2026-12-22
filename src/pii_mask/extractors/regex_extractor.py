import re
from collections.abc import Callable

from pii_mask.protocols import SpanExtractor
from pii_mask.schemas import CandidateSpan, PIICategory


_EMAIL_ATOM = r"A-Za-z0-9!#$%&'*+/=?^_`{|}~-"
_DOMAIN_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
_EMAIL = re.compile(
    rf"(?<![\w.@{_EMAIL_ATOM}])[{_EMAIL_ATOM}]+(?:\.[{_EMAIL_ATOM}]+)*"
    rf"@(?:{_DOMAIN_LABEL}\.)+[A-Za-z]{{2,63}}(?![\w@-]|\.[\w-])"
)

# A hyphen joins digit groups. A space also joins short groups, but can
# separate complete numbers in a transcript (the shortest has eight digits).
_DIGIT_STEP = r"[ -]?[0-9]"
_NUMBER_END = r"(?!\w|-[0-9]| [0-9]{1,7}(?![0-9]))"
_PHONE = re.compile(
    rf"(?<![\w+])(?<![0-9]-)(?:\+[1-9](?:{_DIGIT_STEP}){{7,14}}"
    rf"|(?:62|08)(?:{_DIGIT_STEP}){{6,11}}){_NUMBER_END}"
)
_CREDIT_CARD = re.compile(
    rf"(?<![\w+])(?<![0-9]-)(?:(?<![0-9] )|(?<=[0-9]{{8}} ))"
    rf"[0-9](?:{_DIGIT_STEP}){{12,18}}{_NUMBER_END}"
)
# A labeled, contemporary Unix timestamp in microseconds can pass Luhn.
_EPOCH_TIMESTAMP = re.compile(
    r"\btimestamp(?:[ \t]+|[ \t]*[:=][ \t]*)(1[0-9]{15})(?!\w)",
    re.IGNORECASE,
)

_NIK = re.compile(r"(?<!\w)[0-9]{16}(?!\w)")
_NPWP = re.compile(
    r"(?<![\w.])[0-9]{2}(?:\.[0-9]{3}){2}\.[0-9]-[0-9]{3}\.[0-9]{3}(?!\w|\.[0-9])"
)
_SSN = re.compile(r"(?<!\w)(?!000|666|9)[0-9]{3}-[0-9]{2}-[0-9]{4}(?!\w)")
_IPV4 = re.compile(r"(?<![\w.])[0-9]{1,3}(?:\.[0-9]{1,3}){3}(?!\w|\.[\w-])")


def _passes_luhn(value: str) -> bool:
    digits = value.replace(" ", "").replace("-", "")
    total = 0
    for position, character in enumerate(reversed(digits)):
        digit = int(character)
        if position % 2:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _valid_nik(digits: str) -> bool:
    province = int(digits[:2])
    day = int(digits[6:8])
    month = int(digits[8:10])
    valid_day = 1 <= day <= 31 or 41 <= day <= 71
    return 11 <= province <= 94 and valid_day and 1 <= month <= 12


def _valid_ipv4(value: str) -> bool:
    return all(int(octet) <= 255 for octet in value.split("."))


# Longer spans take precedence. For equal lengths, use the rule order so
# a Luhn-valid NIK-shaped number is classified as a credit card.
_RULES: tuple[
    tuple[PIICategory, re.Pattern[str], Callable[[str], bool] | None], ...
] = (
    (PIICategory.EMAIL, _EMAIL, None),
    (PIICategory.CREDIT_CARD, _CREDIT_CARD, _passes_luhn),
    (PIICategory.NATIONAL_ID, _NIK, _valid_nik),
    (PIICategory.NATIONAL_ID, _NPWP, None),
    (PIICategory.NATIONAL_ID, _SSN, None),
    (PIICategory.IP_ADDRESS, _IPV4, _valid_ipv4),
    (PIICategory.PHONE, _PHONE, None),
)


class RegexSpanExtractor(SpanExtractor):
    """Detect structured PII with deterministic English and Indonesian rules."""

    def extract(self, text: str) -> list[CandidateSpan]:
        timestamps = {match.span(1) for match in _EPOCH_TIMESTAMP.finditer(text)}
        candidates: list[CandidateSpan] = []
        for category, pattern, validate in _RULES:
            for match in pattern.finditer(text):
                start, end = match.span()
                if category == PIICategory.CREDIT_CARD and (start, end) in timestamps:
                    continue
                if validate is not None and not validate(match[0]):
                    continue
                candidates.append(
                    CandidateSpan(
                        start=start,
                        end=end,
                        category=category,
                        extractor="regex",
                        confidence=1.0,
                    )
                )

        accepted: list[CandidateSpan] = []
        for candidate in sorted(
            candidates, key=lambda span: span.end - span.start, reverse=True
        ):
            if not any(
                candidate.start < span.end and span.start < candidate.end
                for span in accepted
            ):
                accepted.append(candidate)

        return sorted(accepted, key=lambda span: span.start)
