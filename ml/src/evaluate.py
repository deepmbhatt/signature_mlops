from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def calibrate_thresholds(
    genuine_distances: np.ndarray,
    forged_distances: np.ndarray,
    target_far: float = 0.01,
    target_frr: float = 0.05,
) -> dict[str, float]:
    """Calibrate an ordered abstention band on writer-disjoint validation trials.

    The lower edge is the smallest threshold meeting the FRR target; it is
    accepted only when it also meets the FAR target. The upper edge is the
    largest threshold meeting the FAR target; it is accepted only when it also
    meets the FRR target. Overlap between them is the manual-review region.
    """
    if genuine_distances.size == 0 or forged_distances.size == 0:
        raise ValueError("Both genuine and forged validation distances are required.")
    candidates = np.unique(np.concatenate([genuine_distances, forged_distances]))
    far = np.asarray([(forged_distances <= value).mean() for value in candidates])
    frr = np.asarray([(genuine_distances > value).mean() for value in candidates])
    lower_candidates = candidates[(frr <= target_frr) & (far <= target_far)]
    upper_candidates = candidates[(far <= target_far) & (frr <= target_frr)]
    if not lower_candidates.size or not upper_candidates.size:
        raise ValueError("Validation data cannot satisfy the configured FAR/FRR targets.")
    accept = float(lower_candidates.min())
    reject = float(upper_candidates.max())
    if accept >= reject:
        raise ValueError("Calibration did not produce an ordered review band.")
    return {
        "accept_threshold": accept,
        "reject_threshold": reject,
        "target_far": target_far,
        "target_frr": target_frr,
    }


def baseline_feature(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "deciles": np.quantile(values, np.linspace(0, 1, 11)).tolist(),
    }


def assert_writer_disjoint(train: set[str], validation: set[str], test: set[str]) -> None:
    if train & validation or train & test or validation & test:
        raise ValueError("Writer leakage detected between dataset splits.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate Phase 1 thresholds from validation CSV data."
    )
    parser.add_argument("csv", type=Path, help="CSV with columns label,distance")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ml/artifacts/thresholds.calibrated.json"),
    )
    args = parser.parse_args()
    data = np.genfromtxt(args.csv, delimiter=",", names=True, dtype=None, encoding="utf-8")
    labels = np.asarray(data["label"])
    distances = np.asarray(data["distance"], dtype=float)
    result = calibrate_thresholds(distances[labels == "genuine"], distances[labels == "forged"])
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote calibrated thresholds to {args.output}")


if __name__ == "__main__":
    main()
