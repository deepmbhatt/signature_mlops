import numpy as np
import pytest

from signature_mlops.ml.src.evaluate import assert_writer_disjoint, calibrate_thresholds


def test_calibration_produces_review_band() -> None:
    genuine = np.linspace(0.1, 0.7, 100)
    forged = np.linspace(0.8, 1.5, 100)
    thresholds = calibrate_thresholds(genuine, forged)
    assert thresholds["accept_threshold"] < thresholds["reject_threshold"]


def test_writer_leakage_fails() -> None:
    with pytest.raises(ValueError, match="leakage"):
        assert_writer_disjoint({"A", "B"}, {"B", "C"}, {"D"})
