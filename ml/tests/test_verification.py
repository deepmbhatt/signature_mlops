import numpy as np

from signature_mlops.ml.src.verification import MeanTopKDistanceStrategy


def test_mean_nearest_three_and_decision() -> None:
    query = np.zeros(2)
    references = [np.array([value, 0.0]) for value in (0.1, 0.2, 0.3, 1.5)]
    result = MeanTopKDistanceStrategy(3).verify(query, references, 0.25, 0.5)
    assert result.raw_distance == np.mean([0.1, 0.2, 0.3])
    assert result.decision == "likely_match"


def test_uses_available_references() -> None:
    assert MeanTopKDistanceStrategy(3).calculate(np.zeros(1), [np.ones(1)]) == 1.0
