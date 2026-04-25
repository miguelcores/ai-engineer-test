from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence


@dataclass
class SemanticMatch:
    index: int
    text: str
    score: float


class SemanticMatcher:
    def __init__(self, model_name: str, threshold: float = 0.35) -> None:
        self.model_name = model_name
        self.threshold = threshold
        self._enabled = False
        self._model = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            self._enabled = True
        except Exception:
            self._enabled = False
            self._model = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    @classmethod
    def from_env(cls) -> "SemanticMatcher":
        enabled = os.getenv("KID_SEMANTIC_ENABLED", "1").strip().lower()
        if enabled in {"0", "false", "no", "off"}:
            return cls_disabled()

        model_name = os.getenv("KID_SEMANTIC_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        threshold_raw = os.getenv("KID_SEMANTIC_THRESHOLD", "0.35")
        try:
            threshold = float(threshold_raw)
        except ValueError:
            threshold = 0.35

        return cls(model_name=model_name, threshold=threshold)

    def query(self, lines: Sequence[str], queries: Sequence[str], top_k: int = 3) -> list[SemanticMatch]:
        if not self.enabled or not lines or not queries:
            return []

        try:
            from sentence_transformers import util

            line_embeddings = self._model.encode(list(lines), convert_to_tensor=True, normalize_embeddings=True)
            query_embeddings = self._model.encode(list(queries), convert_to_tensor=True, normalize_embeddings=True)

            max_scores = None
            for query_embedding in query_embeddings:
                scores = util.cos_sim(query_embedding, line_embeddings)[0]
                max_scores = scores if max_scores is None else max_scores.maximum(scores)

            ranked = sorted(
                ((idx, float(score)) for idx, score in enumerate(max_scores)),
                key=lambda item: item[1],
                reverse=True,
            )

            output: list[SemanticMatch] = []
            for idx, score in ranked:
                if len(output) >= top_k:
                    break
                if score < self.threshold:
                    continue
                output.append(SemanticMatch(index=idx, text=lines[idx], score=score))

            return output
        except Exception:
            return []


class _DisabledSemanticMatcher(SemanticMatcher):
    def __init__(self) -> None:
        self.model_name = "disabled"
        self.threshold = 1.0
        self._enabled = False
        self._model = None

    def query(self, lines: Sequence[str], queries: Sequence[str], top_k: int = 3) -> list[SemanticMatch]:
        return []


def cls_disabled() -> SemanticMatcher:
    return _DisabledSemanticMatcher()
