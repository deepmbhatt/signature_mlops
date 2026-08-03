import hashlib
import json
from pathlib import Path

import pytest
from signature_mlops.ml.src.release_v2 import build_shadow_release


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metrics(*, far: float = 0.005, balanced_accuracy: float = 0.90) -> dict:
    return {
        "sample_count": 100,
        "decisive_count": 90,
        "accuracy": 0.90,
        "balanced_accuracy": balanced_accuracy,
        "mcc": 0.80,
        "far": far,
        "frr": 0.04,
        "eer": 0.05,
        "roc_auc": 0.95,
        "review_rate": 0.10,
        "false_accepts": 1,
        "false_rejects": 2,
        "average_inference_time_ms": 3.0,
    }


def _write_inputs(tmp_path: Path, *, dataset_b_far: float = 0.005) -> tuple[Path, Path, Path, Path]:
    v1_checkpoint = tmp_path / "v1.pt"
    v2_checkpoint = tmp_path / "v2.pt"
    v1_checkpoint.write_bytes(b"model-v1")
    v2_checkpoint.write_bytes(b"model-v2")

    candidate = tmp_path / "candidate.json"
    candidate.write_text(
        json.dumps(
            {
                "model_version": "2.0.0",
                "checkpoint": str(v2_checkpoint),
                "checkpoint_sha256": _sha256(v2_checkpoint),
                "release_status": "candidate_requires_four_way_evaluation",
            }
        ),
        encoding="utf-8",
    )
    rollback = tmp_path / "rollback.json"
    rollback.write_text(
        json.dumps(
            {
                "model_version": "1.0.0",
                "checkpoint": str(v1_checkpoint),
                "checkpoint_sha256": _sha256(v1_checkpoint),
            }
        ),
        encoding="utf-8",
    )

    def report(name: str, v2_far: float) -> dict:
        return {
            "config": {"dataset": {"name": name}},
            "four_way": {
                "1.0.0+global": _metrics(balanced_accuracy=0.88),
                "1.0.0+adaptive": _metrics(balanced_accuracy=0.89),
                "2.0.0+global": _metrics(),
                "2.0.0+adaptive": _metrics(far=v2_far, balanced_accuracy=0.90),
            },
        }

    dataset_a = tmp_path / "dataset-a.json"
    dataset_b = tmp_path / "dataset-b.json"
    dataset_a.write_text(json.dumps(report("dataset-a", 0.005)), encoding="utf-8")
    dataset_b.write_text(
        json.dumps(report("dataset-b-external", dataset_b_far)),
        encoding="utf-8",
    )
    return candidate, dataset_a, dataset_b, rollback


def test_shadow_release_requires_both_evaluations_and_rollback(tmp_path: Path) -> None:
    candidate, dataset_a, dataset_b, rollback = _write_inputs(tmp_path)

    release = build_shadow_release(
        candidate_manifest_path=candidate,
        dataset_a_report_path=dataset_a,
        dataset_b_report_path=dataset_b,
        rollback_manifest_path=rollback,
        maximum_far=0.01,
        maximum_review_rate=0.50,
        balanced_accuracy_tolerance=0.02,
    )

    assert release["release_status"] == "approved_for_shadow_reembedding"
    assert release["rollback"]["model_version"] == "1.0.0"
    assert set(release["release_gate"]["checks"]) == {"dataset_a", "dataset_b_external"}


def test_shadow_release_rejects_external_far_regression(tmp_path: Path) -> None:
    candidate, dataset_a, dataset_b, rollback = _write_inputs(tmp_path, dataset_b_far=0.02)

    with pytest.raises(ValueError, match="dataset_b_external"):
        build_shadow_release(
            candidate_manifest_path=candidate,
            dataset_a_report_path=dataset_a,
            dataset_b_report_path=dataset_b,
            rollback_manifest_path=rollback,
            maximum_far=0.01,
            maximum_review_rate=0.50,
            balanced_accuracy_tolerance=0.02,
        )
