from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .data_v2 import (
    DatasetSplit,
    SignatureRecord,
    load_split,
    load_training_image,
    validate_dataset_files,
)
from .evaluate import calibrate_thresholds
from .model import load_model, seed_everything


@dataclass(frozen=True)
class EvaluationConfig:
    reference_counts: tuple[int | str, ...] = (3, 5, 7, 10, "all")
    repeats: int = 5
    top_k: int = 3
    target_far: float = 0.01
    target_frr: float = 0.05
    shrinkage_c: float = 10.0
    mad_multiplier: float = 3.0
    false_accept_weight: float = 0.7
    minimum_accept_ratio: float = 0.65
    maximum_accept_ratio: float = 1.15
    maximum_reject_ratio: float = 1.15
    seed: int = 42


@dataclass(frozen=True)
class EmbeddedSplit:
    genuine: dict[str, np.ndarray]
    forged: dict[str, np.ndarray]
    inference_ms: dict[str, float]


def _embed_records(
    checkpoint: Path,
    records: tuple[SignatureRecord, ...],
    *,
    batch_size: int,
    image_size: int,
) -> tuple[dict[Path, np.ndarray], dict[str, float]]:
    loaded = load_model(checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = loaded.model.to(device).eval()
    embeddings: dict[Path, np.ndarray] = {}
    timings: dict[str, float] = {}
    for start in range(0, len(records), batch_size):
        batch_records = records[start : start + batch_size]
        images = torch.stack(
            [load_training_image(record.path, image_size) for record in batch_records]
        ).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            values = model.forward_once(images).cpu().numpy().astype(np.float32)
        if device.type == "cuda":
            torch.cuda.synchronize()
        per_image_ms = (time.perf_counter() - started) * 1000 / len(batch_records)
        for record, value in zip(batch_records, values, strict=True):
            embeddings[record.path] = value
            timings[str(record.path)] = per_image_ms
    return embeddings, timings


def embed_split(
    checkpoint: Path,
    split: DatasetSplit,
    *,
    batch_size: int = 32,
    image_size: int = 224,
) -> EmbeddedSplit:
    records = tuple(dict.fromkeys((*split.genuine, *split.forged)))
    by_path, timings = _embed_records(
        checkpoint, records, batch_size=batch_size, image_size=image_size
    )
    genuine: dict[str, list[np.ndarray]] = defaultdict(list)
    forged: dict[str, list[np.ndarray]] = defaultdict(list)
    for record in split.genuine:
        genuine[record.writer_id].append(by_path[record.path])
    for record in split.forged:
        forged[record.writer_id].append(by_path[record.path])
    return EmbeddedSplit(
        genuine={writer: np.stack(values).astype(np.float32) for writer, values in genuine.items()},
        forged={writer: np.stack(values).astype(np.float32) for writer, values in forged.items()},
        inference_ms=timings,
    )


def _aggregate(query: np.ndarray, references: np.ndarray, top_k: int) -> float:
    distances = np.linalg.norm(references - query[None, :], axis=1)
    return float(np.sort(distances)[: min(top_k, len(distances))].mean())


def _pairwise(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            np.linalg.norm(values[left] - values[right])
            for left in range(len(values))
            for right in range(left + 1, len(values))
        ],
        dtype=float,
    )


def _decision(distance: float, accept: float, reject: float) -> str:
    if distance <= accept:
        return "likely_match"
    if distance > reject:
        return "no_match"
    return "review_required"


def _adaptive_thresholds(
    references: np.ndarray,
    impostors: np.ndarray,
    global_accept: float,
    global_reject: float,
    config: EvaluationConfig,
) -> tuple[float, float, float, str]:
    genuine = _pairwise(references)
    median = float(np.median(genuine)) if genuine.size else 0.0
    mad = float(np.median(np.abs(genuine - median))) if genuine.size else 0.0
    robust_boundary = median + config.mad_multiplier * mad
    impostor_distances = np.asarray(
        [
            np.linalg.norm(reference - impostor)
            for reference in references
            for impostor in impostors
        ],
        dtype=float,
    )
    personal = robust_boundary
    if genuine.size and impostor_distances.size:
        candidates = np.unique(np.concatenate((genuine, impostor_distances)))
        costs = [
            config.false_accept_weight * float(np.mean(impostor_distances <= threshold))
            + (1 - config.false_accept_weight) * float(np.mean(genuine > threshold))
            for threshold in candidates
        ]
        objective = float(candidates[int(np.argmin(costs))])
        personal = min(robust_boundary, max(median, objective))

    personal = float(
        np.clip(
            personal,
            global_accept * config.minimum_accept_ratio,
            min(
                global_accept * config.maximum_accept_ratio,
                global_reject - 0.01,
            ),
        )
    )
    count = len(references)
    weight = count / (count + config.shrinkage_c) if count >= 3 else 0.0
    confidence = (
        "fallback" if count < 3 else "high" if count >= 10 else "medium" if count >= 5 else "low"
    )
    accept = weight * personal + (1 - weight) * global_accept
    band_multiplier = {
        "fallback": 1.35,
        "low": 1.25,
        "medium": 1.0,
        "high": 0.75,
    }[confidence]
    personal_reject = personal + (global_reject - global_accept) * band_multiplier
    reject = weight * personal_reject + (1 - weight) * global_reject
    reject = float(
        np.clip(
            reject,
            accept + 0.01,
            global_reject * config.maximum_reject_ratio,
        )
    )
    return float(accept), reject, float(weight), confidence


def raw_trials(
    embedded: EmbeddedSplit,
    *,
    reference_count: int,
    repeats: int,
    top_k: int,
    seed: int,
) -> list[dict[str, Any]]:
    rows = []
    writers = sorted(
        writer
        for writer, values in embedded.genuine.items()
        if len(values) > reference_count and writer in embedded.forged
    )
    if not writers:
        raise ValueError(
            f"No writer has more than {reference_count} genuine samples and forged queries"
        )
    for repeat in range(repeats):
        rng = np.random.default_rng(seed + repeat * 10_000 + reference_count)
        for writer in writers:
            genuine = embedded.genuine[writer]
            indices = rng.permutation(len(genuine))
            references = genuine[indices[:reference_count]]
            held_out = genuine[indices[reference_count:]]
            for query in held_out:
                rows.append(
                    {
                        "writer_id": writer,
                        "repeat": repeat,
                        "reference_count": reference_count,
                        "label": "genuine",
                        "raw_distance": _aggregate(query, references, top_k),
                    }
                )
            for query in embedded.forged[writer]:
                rows.append(
                    {
                        "writer_id": writer,
                        "repeat": repeat,
                        "reference_count": reference_count,
                        "label": "forged",
                        "raw_distance": _aggregate(query, references, top_k),
                    }
                )
    return rows


def evaluation_trials(
    model_version: str,
    embedded: EmbeddedSplit,
    *,
    global_accept: float,
    global_reject: float,
    config: EvaluationConfig,
) -> list[dict[str, Any]]:
    rows = []
    for reference_plan in config.reference_counts:
        is_all = str(reference_plan).lower() == "all"
        if is_all:
            writers = sorted(
                writer
                for writer, values in embedded.genuine.items()
                if len(values) > 1 and writer in embedded.forged
            )
            seed_offset = 1_000
        else:
            reference_count = int(reference_plan)
            if reference_count < 1:
                raise ValueError("reference counts must be positive or 'all'")
            writers = sorted(
                writer
                for writer, values in embedded.genuine.items()
                if len(values) > reference_count and writer in embedded.forged
            )
            seed_offset = reference_count
        if len(writers) < 2:
            continue
        for repeat in range(config.repeats):
            rng = np.random.default_rng(config.seed + repeat * 10_000 + seed_offset)
            enrollments = {}
            held_out = {}
            for writer in writers:
                values = embedded.genuine[writer]
                indices = rng.permutation(len(values))
                reference_count = len(values) - 1 if is_all else int(reference_plan)
                enrollments[writer] = values[indices[:reference_count]]
                held_out[writer] = values[indices[reference_count:]]
            for writer in writers:
                impostors = np.concatenate(
                    [enrollment for other, enrollment in enrollments.items() if other != writer],
                    axis=0,
                )
                adaptive_accept, adaptive_reject, weight, confidence = _adaptive_thresholds(
                    enrollments[writer],
                    impostors,
                    global_accept,
                    global_reject,
                    config,
                )
                queries = [("genuine", query) for query in held_out[writer]] + [
                    ("forged", query) for query in embedded.forged[writer]
                ]
                for label, query in queries:
                    raw = _aggregate(query, enrollments[writer], config.top_k)
                    genuine_pair = _pairwise(enrollments[writer])
                    centre = float(np.median(genuine_pair)) if genuine_pair.size else 0.0
                    mad = (
                        float(np.median(np.abs(genuine_pair - centre)))
                        if genuine_pair.size
                        else 0.0
                    )
                    rows.append(
                        {
                            "model_version": model_version,
                            "writer_id": writer,
                            "repeat": repeat,
                            "reference_count": len(enrollments[writer]),
                            "reference_plan": "all_available_minus_one"
                            if is_all
                            else str(reference_plan),
                            "label": label,
                            "raw_distance": raw,
                            "normalized_distance": (raw - centre) / (mad + 1e-8),
                            "global_accept": global_accept,
                            "global_reject": global_reject,
                            "adaptive_accept": adaptive_accept,
                            "adaptive_reject": adaptive_reject,
                            "personalization_weight": weight,
                            "profile_confidence": confidence,
                            "inference_time_ms": (
                                float(np.mean(list(embedded.inference_ms.values())))
                                if embedded.inference_ms
                                else None
                            ),
                            "global_decision": _decision(raw, global_accept, global_reject),
                            "adaptive_decision": _decision(raw, adaptive_accept, adaptive_reject),
                        }
                    )
    if not rows:
        raise ValueError("No eligible writers for the configured reference counts")
    return rows


def _eer(labels: np.ndarray, distances: np.ndarray) -> float:
    candidates = np.unique(distances)
    fars = np.asarray([np.mean(distances[labels == "forged"] <= value) for value in candidates])
    frrs = np.asarray([np.mean(distances[labels == "genuine"] > value) for value in candidates])
    index = int(np.argmin(np.abs(fars - frrs)))
    return float((fars[index] + frrs[index]) / 2)


def _roc_auc(labels: np.ndarray, distances: np.ndarray) -> float:
    genuine = distances[labels == "genuine"]
    forged = distances[labels == "forged"]
    if not genuine.size or not forged.size:
        raise ValueError("ROC AUC requires genuine and forged samples")
    comparisons = genuine[:, None] - forged[None, :]
    return float((np.sum(comparisons < 0) + 0.5 * np.sum(comparisons == 0)) / comparisons.size)


def decision_metrics(rows: list[dict[str, Any]], decision_key: str) -> dict[str, Any]:
    labels = np.asarray([row["label"] for row in rows])
    decisions = np.asarray([row[decision_key] for row in rows])
    score_key = "normalized_distance" if decision_key == "adaptive_decision" else "raw_distance"
    distances = np.asarray([row[score_key] for row in rows], dtype=float)
    decisive = decisions != "review_required"
    actual = labels[decisive] == "genuine"
    predicted = decisions[decisive] == "likely_match"
    tp = int(np.sum(predicted & actual))
    tn = int(np.sum(~predicted & ~actual))
    fp = int(np.sum(predicted & ~actual))
    fn = int(np.sum(~predicted & actual))
    genuine_count = int(np.sum(labels == "genuine"))
    forged_count = int(np.sum(labels == "forged"))
    tpr = tp / (tp + fn) if tp + fn else None
    tnr = tn / (tn + fp) if tn + fp else None
    mcc_denominator = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return {
        "sample_count": int(len(rows)),
        "decisive_count": int(np.sum(decisive)),
        "accuracy": float(np.mean(predicted == actual)) if actual.size else None,
        "balanced_accuracy": ((tpr + tnr) / 2 if tpr is not None and tnr is not None else None),
        "mcc": (tp * tn - fp * fn) / mcc_denominator if mcc_denominator else None,
        "far": fp / forged_count if forged_count else None,
        "frr": fn / genuine_count if genuine_count else None,
        "score_type": score_key,
        "eer": _eer(labels, distances),
        "roc_auc": _roc_auc(labels, distances),
        "review_rate": float(np.mean(~decisive)),
        "average_inference_time_ms": (
            float(
                np.mean(
                    [
                        row["inference_time_ms"]
                        for row in rows
                        if row["inference_time_ms"] is not None
                    ]
                )
            )
            if any(row["inference_time_ms"] is not None for row in rows)
            else None
        ),
        "false_accepts": fp,
        "false_rejects": fn,
    }


def summarize_four_way(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summary = {}
    models = sorted({row["model_version"] for row in rows})
    for model in models:
        model_rows = [row for row in rows if row["model_version"] == model]
        summary[f"{model}+global"] = decision_metrics(model_rows, "global_decision")
        summary[f"{model}+adaptive"] = decision_metrics(model_rows, "adaptive_decision")
    return summary


def grouped_four_way(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    return {
        str(value): summarize_four_way([row for row in rows if row[field] == value])
        for value in sorted({row[field] for row in rows}, key=str)
    }


def disagreement_matrices(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    result = {}
    for model in sorted({row["model_version"] for row in rows}):
        matrix: dict[str, int] = defaultdict(int)
        for row in rows:
            if row["model_version"] == model:
                key = f"{row['global_decision']}->{row['adaptive_decision']}"
                matrix[key] += 1
        result[model] = dict(sorted(matrix.items()))
    return result


def _load_evaluation_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage-safe four-way V1/V2 threshold evaluation")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("ml/configs/evaluation_v2.yaml"),
    )
    args = parser.parse_args()
    raw = _load_evaluation_config(args.config)
    eval_config = EvaluationConfig(**raw.get("evaluation", {}))
    dataset_root = Path(raw["dataset"]["root"]).resolve()
    validation = load_split(
        Path(raw["dataset"]["validation_genuine_csv"]),
        Path(raw["dataset"]["validation_forged_csv"]),
        dataset_root,
    )
    test = load_split(
        Path(raw["dataset"]["test_genuine_csv"]),
        Path(raw["dataset"]["test_forged_csv"]),
        dataset_root,
    )
    overlap = validation.writers & test.writers
    if overlap:
        raise ValueError(
            "Writer leakage detected between calibration and test datasets: "
            + ", ".join(sorted(overlap)[:10])
        )
    validate_dataset_files(validation, test)
    seed_everything(eval_config.seed)
    all_rows = []
    thresholds = {}
    for model in raw["models"]:
        version = str(model["version"])
        checkpoint = Path(model["checkpoint"]).resolve()
        validation_embeddings = embed_split(checkpoint, validation)
        calibration_rows = raw_trials(
            validation_embeddings,
            reference_count=int(raw["calibration"]["reference_count"]),
            repeats=int(raw["calibration"]["repeats"]),
            top_k=eval_config.top_k,
            seed=eval_config.seed,
        )
        labels = np.asarray([row["label"] for row in calibration_rows])
        distances = np.asarray([row["raw_distance"] for row in calibration_rows], dtype=float)
        band = calibrate_thresholds(
            distances[labels == "genuine"],
            distances[labels == "forged"],
            eval_config.target_far,
            eval_config.target_frr,
        )
        thresholds[version] = band
        test_embeddings = embed_split(checkpoint, test)
        all_rows.extend(
            evaluation_trials(
                version,
                test_embeddings,
                global_accept=band["accept_threshold"],
                global_reject=band["reject_threshold"],
                config=eval_config,
            )
        )

    output = Path(raw["outputs"]["summary"])
    trials_output = Path(raw["outputs"]["trials"])
    output.parent.mkdir(parents=True, exist_ok=True)
    trials_output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "thresholds": thresholds,
        "config": raw,
        "four_way": summarize_four_way(all_rows),
        "by_reference_plan": grouped_four_way(all_rows, "reference_plan"),
        "by_profile_confidence": grouped_four_way(all_rows, "profile_confidence"),
        "by_writer": grouped_four_way(all_rows, "writer_id"),
        "global_adaptive_disagreement": disagreement_matrices(all_rows),
    }
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    columns = sorted({key for row in all_rows for key in row})
    with trials_output.open("w", encoding="utf-8") as handle:
        handle.write(",".join(columns) + "\n")
        for row in all_rows:
            handle.write(",".join(str(row.get(column, "")) for column in columns) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
