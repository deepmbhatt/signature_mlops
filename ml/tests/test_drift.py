from signature_mlops.ml.src.drift import StatisticalDriftDetector


def test_missing_baseline_never_reports_stable() -> None:
    report = StatisticalDriftDetector().compare({}, {"ink_ratio": [0.1] * 100})
    assert report.status == "insufficient_data"
