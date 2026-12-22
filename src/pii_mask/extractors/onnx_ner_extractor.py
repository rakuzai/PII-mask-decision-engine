import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Encoding, Tokenizer

from pii_mask.protocols import SpanExtractor
from pii_mask.schemas import CandidateSpan, PIICategory


_LABEL_CATEGORIES = {
    "GIVENNAME": PIICategory.PERSON,
    "SURNAME": PIICategory.PERSON,
    "FIRSTNAME": PIICategory.PERSON,
    "LASTNAME": PIICategory.PERSON,
    "NAME": PIICategory.PERSON,
    "PER": PIICategory.PERSON,
    "PERSON": PIICategory.PERSON,
    "STREET": PIICategory.ADDRESS,
    "BUILDINGNUM": PIICategory.ADDRESS,
    "CITY": PIICategory.ADDRESS,
    "ZIPCODE": PIICategory.ADDRESS,
    "ADDRESS": PIICategory.ADDRESS,
    "LOC": PIICategory.ADDRESS,
    "LOCATION": PIICategory.ADDRESS,
    "EMAIL": PIICategory.EMAIL,
    "TELEPHONENUM": PIICategory.PHONE,
    "PHONE": PIICategory.PHONE,
    "PHONENUMBER": PIICategory.PHONE,
    "IDCARDNUM": PIICategory.NATIONAL_ID,
    "SOCIALNUM": PIICategory.NATIONAL_ID,
    "TAXNUM": PIICategory.NATIONAL_ID,
    "DRIVERLICENSENUM": PIICategory.NATIONAL_ID,
    "PASSPORTNUM": PIICategory.NATIONAL_ID,
    "SSN": PIICategory.NATIONAL_ID,
    "CREDITCARDNUMBER": PIICategory.CREDIT_CARD,
    "CREDITCARD": PIICategory.CREDIT_CARD,
    "IP": PIICategory.IP_ADDRESS,
    "IPV4": PIICategory.IP_ADDRESS,
    "IPADDRESS": PIICategory.IP_ADDRESS,
}
_WINDOW_CHARS = 1500
_OVERLAP_CHARS = 150


def map_raw_label_to_category(raw_label: str) -> PIICategory | None:
    label = raw_label.upper()
    if label.startswith(("B-", "I-")):
        label = label[2:]
    return _LABEL_CATEGORIES.get(label)


class OnnxNerSpanExtractor(SpanExtractor):
    def __init__(
        self,
        session,
        tokenizer,
        id2label: dict[int, str],
        min_confidence: float = 0.5,
        max_length: int = 512,
    ):
        if max_length < 1:
            raise ValueError("max_length must be positive")
        self._session = session
        self._tokenizer = tokenizer
        self._categories = {
            label_id: map_raw_label_to_category(label)
            for label_id, label in id2label.items()
        }
        self._min_confidence = min_confidence
        self._max_length = max_length
        get_inputs = getattr(session, "get_inputs", None)
        self._uses_token_type_ids = get_inputs is not None and any(
            model_input.name == "token_type_ids" for model_input in get_inputs()
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "onnx-community/multilang-pii-ner-ONNX",
        intra_op_threads: int = 0,
        min_confidence: float = 0.5,
    ) -> "OnnxNerSpanExtractor":
        model_path = hf_hub_download(model_id, "onnx/model_quantized.onnx")
        config_path = hf_hub_download(model_id, "config.json")
        tokenizer_path = hf_hub_download(model_id, "tokenizer.json")
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        id2label = {int(label_id): label for label_id, label in config["id2label"].items()}

        tokenizer = Tokenizer.from_file(tokenizer_path)
        tokenizer.no_truncation()
        tokenizer.no_padding()

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # ONNX Runtime uses one intra-op thread per physical core when set to 0.
        options.intra_op_num_threads = intra_op_threads
        session = ort.InferenceSession(
            model_path, sess_options=options, providers=["CPUExecutionProvider"]
        )
        return cls(session, tokenizer, id2label, min_confidence=min_confidence)

    def extract(self, text: str) -> list[CandidateSpan]:
        if not text.strip():
            return []

        encoding = self._tokenizer.encode(text, add_special_tokens=True)
        offsets = encoding.offsets
        if not any(start < end for start, end in offsets):
            return []
        label_ids, probabilities = self._predict(encoding)
        spans = []
        category = None
        start = end = 0
        scores: list[float] = []

        def finish_span() -> None:
            if category is None:
                return
            confidence = sum(scores) / len(scores)
            if confidence >= self._min_confidence:
                spans.append(CandidateSpan(start, end, category, "ner", confidence))

        for (token_start, token_end), label_id, probability in zip(
            offsets, label_ids, probabilities, strict=True
        ):
            if token_start >= token_end or text[token_start:token_end].isspace():
                continue
            token_category = self._categories.get(int(label_id))
            if token_category is not None and token_category == category:
                gap = text[end:token_start]
                if not gap or (len(gap) == 1 and gap.isspace()):
                    end = max(end, token_end)
                    scores.append(float(probability))
                    continue

            finish_span()
            category = token_category
            start, end = token_start, token_end
            scores = [float(probability)]

        finish_span()
        return spans

    def _predict(self, encoding: Encoding) -> tuple[np.ndarray, np.ndarray]:
        inputs = {
            "input_ids": np.asarray([encoding.ids], dtype=np.int64),
            "attention_mask": np.asarray([encoding.attention_mask], dtype=np.int64),
        }
        if self._uses_token_type_ids:
            inputs["token_type_ids"] = np.asarray([encoding.type_ids], dtype=np.int64)

        offsets = encoding.offsets
        if len(offsets) <= self._max_length:
            return self._run(inputs)

        first = next(index for index, (start, end) in enumerate(offsets) if start < end)
        stop = next(
            index + 1
            for index in range(len(offsets) - 1, -1, -1)
            if offsets[index][0] < offsets[index][1]
        )
        prefix = list(range(first))
        suffix = list(range(stop, len(offsets)))
        capacity = self._max_length - len(prefix) - len(suffix)
        if capacity < 1:
            raise ValueError("max_length must leave room for content and special tokens")

        labels = np.zeros(len(offsets), dtype=np.int64)
        probabilities = np.zeros(len(offsets), dtype=np.float32)
        best_context = [-1] * len(offsets)
        for window in self._windows(offsets, first, stop, capacity):
            indices = [*prefix, *window, *suffix]
            window_labels, window_probs = self._run(
                {name: values[:, indices] for name, values in inputs.items()}
            )
            # Original token indices carry the transcript offsets across windows.
            # Where windows overlap, keep the prediction farther from a cut.
            for local_index, index in enumerate(window, start=len(prefix)):
                left = index - window.start if window.start > first else capacity
                right = window.stop - index - 1 if window.stop < stop else capacity
                context = min(left, right)
                if context > best_context[index]:
                    best_context[index] = context
                    labels[index] = window_labels[local_index]
                    probabilities[index] = window_probs[local_index]
        return labels, probabilities

    @staticmethod
    def _windows(
        offsets: list[tuple[int, int]], first: int, stop: int, capacity: int
    ) -> Iterator[range]:
        start = first
        while start < stop:
            char_limit = offsets[start][0] + _WINDOW_CHARS
            end = start + 1
            while end < min(stop, start + capacity) and offsets[end][1] <= char_limit:
                end += 1
            yield range(start, end)
            if end == stop:
                break

            char_floor = offsets[end - 1][1] - _OVERLAP_CHARS
            start = end - (end - start) // 2
            while start < end and offsets[start][0] < char_floor:
                start += 1

    def _run(self, inputs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        logits = np.asarray(self._session.run(None, inputs)[0][0], dtype=np.float32)
        exponentials = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probabilities = exponentials / exponentials.sum(axis=-1, keepdims=True)
        label_ids = probabilities.argmax(axis=-1)
        return label_ids, probabilities[np.arange(len(label_ids)), label_ids]
