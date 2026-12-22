import sys
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from uuid import uuid4

from pii_mask.protocols import DecisionEngine
from pii_mask.schemas import CandidateSpan


class JuliaDecisionEngine(DecisionEngine):
    def __init__(self, engine, mask_threshold: float = 0.5):
        self._engine = engine
        self._mask_threshold = mask_threshold

    @classmethod
    def from_pretrained(
        cls, model_id: str = "SupersonicLabs/Julia-1", mask_threshold: float = 0.5
    ) -> "JuliaDecisionEngine":
        """Load the downloaded Julia runtime and checkpoint on CPU using PyTorch."""
        from huggingface_hub import snapshot_download

        checkpoint = Path(snapshot_download(model_id))
        package_path = checkpoint / "julia" / "__init__.py"
        # Give the downloaded package its own namespace for relative imports.
        spec = spec_from_file_location(f"_pii_mask_julia_{uuid4().hex}", package_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load Julia runtime from {package_path}")
        runtime = module_from_spec(spec)
        sys.modules[spec.name] = runtime
        try:
            spec.loader.exec_module(runtime)
        except Exception:
            sys.modules.pop(spec.name)
            raise

        # The router's optimized path relies on private ModernBERT methods
        # removed in newer Transformers releases.
        inference = import_module(f"{spec.name}.inference")
        engine = inference.TransformerEngine(checkpoint, device="cpu")
        return cls(engine, mask_threshold)

    def decide_mask(
        self, transcript: str, candidates: list[CandidateSpan]
    ) -> list[tuple[bool, float]]:
        if not candidates:
            return []

        rows = [
            {
                "state": transcript,
                "question": (
                    f"Is the {candidate.category.value} mention "
                    f"'{transcript[candidate.start:candidate.end]}' "
                    "personal sensitive PII that should be masked?"
                ),
                "options": [
                    "Keep unmasked (public or non-sensitive mention)",
                    "Mask as personal PII",
                ],
                "type": "noul",
            }
            for candidate in candidates
        ]
        decisions = []
        for result in self._engine.predict(rows):
            probabilities = result["probabilities"]
            mask_prob = float(probabilities[1])
            if mask_prob >= self._mask_threshold:
                decisions.append((True, mask_prob))
            else:
                decisions.append((False, float(probabilities[0])))
        return decisions
