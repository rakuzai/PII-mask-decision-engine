import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from pii_mask.extractors.onnx_ner_extractor import (
    OnnxNerSpanExtractor,
    map_raw_label_to_category,
)
from pii_mask.schemas import PIICategory


class _FakeEncoding:
    def __init__(self, ids, attention_mask, offsets):
        self.ids = ids
        self.attention_mask = attention_mask
        self.offsets = offsets


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True):
        # Tokenize on spaces with exact character offsets
        ids, mask, offsets = [0], [1], [(0, 0)]
        pos = 0
        for word in text.split(" "):
            start = text.index(word, pos)
            end = start + len(word)
            ids.append(1)
            mask.append(1)
            offsets.append((start, end))
            pos = end
        ids.append(2)
        mask.append(1)
        offsets.append((0, 0))
        return _FakeEncoding(ids, mask, offsets)


class _FakeSession:
    def __init__(self, logits: np.ndarray):
        self._logits = logits

    def run(self, output_names, inputs):
        return [self._logits]


def test_raw_label_mapping_covers_ai4privacy_and_standard_tags():
    assert map_raw_label_to_category("B-GIVENNAME") == PIICategory.PERSON
    assert map_raw_label_to_category("I-SURNAME") == PIICategory.PERSON
    assert map_raw_label_to_category("B-PER") == PIICategory.PERSON
    assert map_raw_label_to_category("B-STREET") == PIICategory.ADDRESS
    assert map_raw_label_to_category("B-CITY") == PIICategory.ADDRESS
    assert map_raw_label_to_category("B-EMAIL") == PIICategory.EMAIL
    assert map_raw_label_to_category("B-TELEPHONENUM") == PIICategory.PHONE
    assert map_raw_label_to_category("B-IDCARDNUM") == PIICategory.NATIONAL_ID
    assert map_raw_label_to_category("O") is None


def test_onnx_ner_extractor_aggregates_bio_spans_with_character_offsets():
    # Tokens: [CLS], "Halo", "Budi", "Santoso", [SEP]
    id2label = {0: "O", 1: "B-GIVENNAME", 2: "I-SURNAME"}
    logits = np.array(
        [[
            [10.0, 0.0, 0.0],  # [CLS]
            [10.0, 0.0, 0.0],  # Halo -> O
            [0.0, 10.0, 0.0],  # Budi -> B-GIVENNAME
            [0.0, 0.0, 10.0],  # Santoso -> I-SURNAME
            [10.0, 0.0, 0.0],  # [SEP]
        ]],
        dtype=np.float32,
    )
    extractor = OnnxNerSpanExtractor(
        session=_FakeSession(logits),
        tokenizer=_FakeTokenizer(),
        id2label=id2label,
        min_confidence=0.5,
    )
    text = "Halo Budi Santoso"
    spans = extractor.extract(text)
    assert len(spans) == 1
    assert spans[0].category == PIICategory.PERSON
    assert text[spans[0].start:spans[0].end] == "Budi Santoso"
    assert spans[0].extractor == "ner"


def test_onnx_ner_extractor_remaps_offsets_and_deduplicates_overlapping_windows():
    tokenizer = Tokenizer(WordLevel({"pad": 0, "Budi": 1, "Santoso": 2}, unk_token="pad"))
    tokenizer.pre_tokenizer = WhitespaceSplit()

    class _WindowSession:
        def run(self, output_names, inputs):
            input_ids = inputs["input_ids"]
            assert input_ids.shape[1] <= 256
            labels = (input_ids != 0).astype(np.int64)
            logits = np.eye(2, dtype=np.float32)[labels] * 10.0
            return [logits]

    extractor = OnnxNerSpanExtractor(
        session=_WindowSession(),
        tokenizer=tokenizer,
        id2label={0: "O", 1: "B-PER"},
        max_length=256,
    )
    text = "pad " * 225 + "Budi " + "pad " * 50 + "Santoso " + "pad " * 190

    spans = extractor.extract(text)

    assert [(span.start, span.end, text[span.start:span.end]) for span in spans] == [
        (900, 904, "Budi"),
        (1105, 1112, "Santoso"),
    ]
