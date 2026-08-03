from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

REQUIRED_METRICS = {
    "accuracy",
    "balanced_accuracy",
    "mcc",
    "far",
    "frr",
    "eer",
    "roc_auc",
    "review_rate",
    "false_accepts",
    "false_rejects",
    "average_inference_time_ms",
}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_metrics(report: dict[str, Any], model_version: str) -> dict[str, dict[str, Any]]:
    expected = {
        "1.0.0+global",
        "1.0.0+adaptive",
        f"{model_version}+global",
        f"{model_version}+adaptive",
    }
    four_way = report.get("four_way")
    if not isinstance(four_way, dict) or set(four_way) != expected:
        raise ValueError(
            "Evaluation must contain exactly the four configurations: "
            + ", ".join(sorted(expected))
        )
    for configuration, metrics in four_way.items():
        missing = REQUIRED_METRICS - set(metrics)
        if missing:
            raise ValueError(f"{configuration} is missing metrics: {', '.join(sorted(missing))}")
        for name in REQUIRED_METRICS - {"false_accepts", "false_rejects"}:
            value = metrics[name]
            if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{configuration}.{name} must be a finite number")
    return four_way


def build_shadow_release(
    *,
    candidate_manifest_path: Path,
    dataset_a_report_path: Path,
    dataset_b_report_path: Path,
    rollback_manifest_path: Path,
    maximum_far: float,
    maximum_review_rate: float,
    balanced_accuracy_tolerance: float,
) -> dict[str, Any]:
    candidate = _read_json(candidate_manifest_path)
    dataset_a = _read_json(dataset_a_report_path)
    dataset_b = _read_json(dataset_b_report_path)
    rollback = _read_json(rollback_manifest_path)

    model_version = str(candidate.get("model_version", ""))
    if not model_version or model_version == "1.0.0":
        raise ValueError("Candidate manifest must identify a non-V1 model version")
    if candidate.get("release_status") != "candidate_requires_four_way_evaluation":
        raise ValueError("Candidate is not in the expected pre-evaluation release state")

    checkpoint = Path(str(candidate.get("checkpoint", ""))).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Candidate checkpoint does not exist: {checkpoint}")
    actual_checkpoint_hash = _sha256(checkpoint)
    if actual_checkpoint_hash != candidate.get("checkpoint_sha256"):
        raise ValueError("Candidate checkpoint checksum does not match its manifest")

    if rollback.get("model_version") != "1.0.0":
        raise ValueError("Rollback manifest must identify Model V1")
    rollback_checkpoint = Path(str(rollback.get("checkpoint", ""))).expanduser().resolve()
    if not rollback_checkpoint.is_file():
        raise FileNotFoundError(f"Rollback checkpoint does not exist: {rollback_checkpoint}")
    if _sha256(rollback_checkpoint) != rollback.get("checkpoint_sha256"):
        raise ValueError("Rollback checkpoint checksum does not match its manifest")

    dataset_a_name = str(dataset_a.get("config", {}).get("dataset", {}).get("name", ""))
    dataset_b_name = str(dataset_b.get("config", {}).get("dataset", {}).get("name", ""))
    if dataset_a_name != "dataset-a":
        raise ValueError("The internal evaluation must identify dataset-a")
    if not dataset_b_name.startswith("dataset-b"):
        raise ValueError("The external evaluation must identify dataset-b")

    reports = {
        "dataset_a": (
            dataset_a_report_path,
            dataset_a,
            _finite_metrics(dataset_a, model_version),
        ),
        "dataset_b_external": (
            dataset_b_report_path,
            dataset_b,
            _finite_metrics(dataset_b, model_version),
        ),
    }
    checks: dict[str, Any] = {}
    for name, (path, report, metrics) in reports.items():
        baseline = metrics["1.0.0+global"]
        candidate_metrics = metrics[f"{model_version}+adaptive"]
        far_pass = candidate_metrics["far"] <= maximum_far
        review_pass = candidate_metrics["review_rate"] <= maximum_review_rate
        accuracy_pass = (
            candidate_metrics["balanced_accuracy"]
            >= baseline["balanced_accuracy"] - balanced_accuracy_tolerance
        )
        checks[name] = {
            "report": str(path.resolve()),
            "report_sha256": _sha256(path),
            "evaluation_dataset": report["config"]["dataset"]["name"],
            "v1_global": baseline,
            "v2_adaptive": candidate_metrics,
            "far_pass": far_pass,
            "review_rate_pass": review_pass,
            "balanced_accuracy_pass": accuracy_pass,
        }
        if not all((far_pass, review_pass, accuracy_pass)):
            raise ValueError(f"{name} failed one or more shadow-release safety gates")

    return {
        **candidate,
        "release_status": "approved_for_shadow_reembedding",
        "release_gate": {
            "maximum_far": maximum_far,
            "maximum_review_rate": maximum_review_rate,
            "balanced_accuracy_tolerance": balanced_accuracy_tolerance,
            "checks": checks,
        },
        "rollback": {
            "model_version": rollback["model_version"],
            "manifest": str(rollback_manifest_path.resolve()),
            "manifest_sha256": _sha256(rollback_manifest_path),
            "checkpoint": str(rollback_checkpoint),
            "checkpoint_sha256": rollback["checkpoint_sha256"],
        },
        "activation_constraints": [
            "re-embed approved active references under the V2 model version",
            "recalculate every eligible verification profile under V2",
            "keep adaptive decisions in shadow mode",
            "do not mix V1 and V2 reference embeddings",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate Model V2 for shadow re-embedding")
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--dataset-a-report", type=Path, required=True)
    parser.add_argument("--dataset-b-report", type=Path, required=True)
    parser.add_argument(
        "--rollback-manifest",
        type=Path,
        default=Path("ml/artifacts/model_manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ml/artifacts/model_v2_shadow_release.json"),
    )
    parser.add_argument("--maximum-far", type=float, default=0.01)
    parser.add_argument("--maximum-review-rate", type=float, default=0.50)
    parser.add_argument("--balanced-accuracy-tolerance", type=float, default=0.02)
    args = parser.parse_args()

    release = build_shadow_release(
        candidate_manifest_path=args.candidate_manifest,
        dataset_a_report_path=args.dataset_a_report,
        dataset_b_report_path=args.dataset_b_report,
        rollback_manifest_path=args.rollback_manifest,
        maximum_far=args.maximum_far,
        maximum_review_rate=args.maximum_review_rate,
        balanced_accuracy_tolerance=args.balanced_accuracy_tolerance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(release, indent=2))


if __name__ == "__main__":
    main()
