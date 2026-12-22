from pii_mask.extractors.regex_extractor import RegexSpanExtractor
from pii_mask.schemas import PIICategory


def test_regex_detects_en_and_id_structured_pii():
    ext = RegexSpanExtractor()
    text = (
        "Email budi.santoso@mail.co.id, HP +62 812-3456-7890 atau 081398765432, "
        "NIK 3271011508950001, NPWP 12.345.678.9-012.345, SSN 123-45-6789, "
        "CC 4532-0151-1283-0366, IP 192.168.1.42."
    )
    spans = ext.extract(text)
    found = {(s.category, text[s.start:s.end]) for s in spans}

    assert (PIICategory.EMAIL, "budi.santoso@mail.co.id") in found
    assert (PIICategory.PHONE, "+62 812-3456-7890") in found
    assert (PIICategory.PHONE, "081398765432") in found
    assert (PIICategory.NATIONAL_ID, "3271011508950001") in found
    assert (PIICategory.NATIONAL_ID, "12.345.678.9-012.345") in found
    assert (PIICategory.NATIONAL_ID, "123-45-6789") in found
    assert (PIICategory.CREDIT_CARD, "4532-0151-1283-0366") in found
    assert (PIICategory.IP_ADDRESS, "192.168.1.42") in found
    assert all(s.extractor == "regex" and s.confidence == 1.0 for s in spans)


def test_regex_rejects_invalid_luhn_ipv4_and_non_nik_numbers():
    ext = RegexSpanExtractor()
    text = (
        "Invalid CC 4532-0151-1283-0367, bad IP 999.168.1.1, "
        "order ID 0000999999999999, timestamp 1700000000123456."
    )
    spans = ext.extract(text)
    assert spans == []
