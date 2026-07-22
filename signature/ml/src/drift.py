from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class DriftReport:
    status: str
    sample_size: int
    metrics: dict[str, float]


class DriftDetector(Protocol):
    def compare(self, reference_data: dict, current_data: dict) -> DriftReport: ...


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    if expected.size == 0 or actual.size == 0:
        return 0.0
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if edges.size < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    expected_share = np.histogram(expected, edges)[0] / expected.size
    actual_share = np.histogram(actual, edges)[0] / actual.size
    expected_share = np.clip(expected_share, 1e-6, None)
    actual_share = np.clip(actual_share, 1e-6, None)
    return float(np.sum((actual_share - expected_share) * np.log(actual_share / expected_share)))


class StatisticalDriftDetector:
    def compare(self, reference_data: dict, current_data: dict) -> DriftReport:
        sample_size = min((len(values) for values in current_data.values()), default=0)
        # Missing baseline evidence is never equivalent to evidence of stability.
        if sample_size < 50 or not reference_data:
            return DriftReport("insufficient_data", sample_size, {})
        metrics = {
            key: population_stability_index(np.asarray(reference_data[key]), np.asarray(values))
            for key, values in current_data.items()
            if key in reference_data and len(reference_data[key]) > 0
        }
        if not metrics:
            return DriftReport("insufficient_data", sample_size, {})
        maximum = max(metrics.values())
        if maximum >= 0.25:
            status = "significant_drift"
        elif maximum >= 0.10:
            status = "warning"
        else:
            status = "stable"
        return DriftReport(status, sample_size, metrics)
