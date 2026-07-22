from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class DistanceStrategy(Protocol):
    def calculate(self, query: np.ndarray, references: Sequence[np.ndarray]) -> float: ...


@dataclass(frozen=True)
class VerificationResult:
    decision: str
    raw_distance: float
    similarity_score: float
    distances: tuple[float, ...]
    reference_count: int


class MeanTopKDistanceStrategy:
    def __init__(self, k: int = 3) -> None:
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k

    def distances(self, query: np.ndarray, references: Sequence[np.ndarray]) -> np.ndarray:
        if not references:
            raise ValueError("At least one active reference is required.")
        return np.asarray(
            [np.linalg.norm(query - reference) for reference in references], dtype=float
        )

    def calculate(self, query: np.ndarray, references: Sequence[np.ndarray]) -> float:
        distances = np.sort(self.distances(query, references))
        return float(distances[: min(self.k, len(distances))].mean())

    def verify(
        self, query: np.ndarray, references: Sequence[np.ndarray], accept: float, reject: float
    ) -> VerificationResult:
        if accept >= reject:
            raise ValueError("accept threshold must be below reject threshold")
        all_distances = self.distances(query, references)
        raw = float(np.sort(all_distances)[: min(self.k, len(all_distances))].mean())
        decision = (
            "likely_match" if raw <= accept else "no_match" if raw > reject else "review_required"
        )
        return VerificationResult(
            decision,
            raw,
            1.0 / (1.0 + max(raw, 0.0)),
            tuple(map(float, all_distances)),
            len(references),
        )
