from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

import numpy as np

from backend.app.domain.adaptive import (
    ProfileReferenceSample,
    ThresholdDecision,
    VerificationProfile,
)
from backend.app.domain.models import Decision, SignatureSample
from backend.app.domain.ports import ProfileCalibrator, SignatureRepository


@dataclass(frozen=True)
class AdaptiveThresholdConfig:
    global_accept: float
    global_reject: float
    model_version: str
    minimum_references: int = 3
    shrinkage_c: float = 10.0
    mad_multiplier: float = 3.0
    false_accept_weight: float = 0.7
    minimum_accept_ratio: float = 0.65
    maximum_accept_ratio: float = 1.15
    maximum_reject_ratio: float = 1.15


def _decision(score: float, accept: float, reject: float) -> Decision:
    if score <= accept:
        return Decision.LIKELY_MATCH
    if score > reject:
        return Decision.NO_MATCH
    return Decision.REVIEW_REQUIRED


class GlobalThresholdStrategy:
    def __init__(self, accept: float, reject: float) -> None:
        if accept >= reject:
            raise ValueError("accept threshold must be below reject threshold")
        self.accept = accept
        self.reject = reject

    def resolve(self, profile: VerificationProfile | None, score: float) -> ThresholdDecision:
        return ThresholdDecision(
            decision=_decision(score, self.accept, self.reject),
            accept_threshold=self.accept,
            reject_threshold=self.reject,
            threshold_source="global",
        )


class ShrinkageThresholdStrategy:
    def __init__(self, config: AdaptiveThresholdConfig) -> None:
        self.config = config
        self.global_strategy = GlobalThresholdStrategy(config.global_accept, config.global_reject)

    def resolve(self, profile: VerificationProfile | None, score: float) -> ThresholdDecision:
        if (
            profile is None
            or profile.model_version != self.config.model_version
            or profile.status != "ready"
            or profile.reference_count < self.config.minimum_references
        ):
            fallback = self.global_strategy.resolve(profile, score)
            normalized = (
                (score - profile.genuine_distance_median) / (profile.genuine_distance_mad + 1e-8)
                if profile
                and profile.model_version == self.config.model_version
                and profile.pair_count > 0
                else None
            )
            return fallback.model_copy(
                update={
                    "threshold_source": "global_fallback",
                    "profile_confidence": profile.confidence_level if profile else "missing",
                    "profile_version": profile.profile_version if profile else None,
                    "normalized_distance": normalized,
                }
            )
        normalized = (score - profile.genuine_distance_median) / (
            profile.genuine_distance_mad + 1e-8
        )
        return ThresholdDecision(
            decision=_decision(score, profile.accept_threshold, profile.reject_threshold),
            accept_threshold=profile.accept_threshold,
            reject_threshold=profile.reject_threshold,
            threshold_source="user_adaptive",
            personalization_weight=profile.personalization_weight,
            normalized_distance=float(normalized),
            profile_confidence=profile.confidence_level,
            profile_version=profile.profile_version,
        )


class RobustProfileCalibrator(ProfileCalibrator):
    def __init__(self, config: AdaptiveThresholdConfig) -> None:
        self.config = config

    @staticmethod
    def _pairwise(embeddings: Sequence[np.ndarray]) -> np.ndarray:
        return np.asarray(
            [
                np.linalg.norm(embeddings[left] - embeddings[right])
                for left in range(len(embeddings))
                for right in range(left + 1, len(embeddings))
            ],
            dtype=float,
        )

    def _personal_candidate(
        self, genuine: np.ndarray, impostor: np.ndarray, median: float, mad: float
    ) -> float:
        robust_boundary = median + self.config.mad_multiplier * mad
        if not impostor.size:
            return robust_boundary
        candidates = np.unique(np.concatenate((genuine, impostor)))
        costs = []
        for threshold in candidates:
            far = float(np.mean(impostor <= threshold))
            frr = float(np.mean(genuine > threshold)) if genuine.size else 0.0
            costs.append(
                self.config.false_accept_weight * far
                + (1.0 - self.config.false_accept_weight) * frr
            )
        objective = float(candidates[int(np.argmin(np.asarray(costs)))])
        return min(robust_boundary, max(median, objective))

    @staticmethod
    def _reference_statuses(
        samples: list[SignatureSample], embeddings: list[np.ndarray]
    ) -> list[ProfileReferenceSample]:
        per_reference = []
        for index, embedding in enumerate(embeddings):
            others = [
                float(np.linalg.norm(embedding - candidate))
                for other_index, candidate in enumerate(embeddings)
                if other_index != index
            ]
            per_reference.append(float(np.median(others)) if others else 0.0)
        centre = float(np.median(per_reference)) if per_reference else 0.0
        mad = float(np.median(np.abs(np.asarray(per_reference) - centre)))
        boundary = centre + 3.0 * max(mad, 1e-8)
        result = []
        for sample, reference_distance in zip(samples, per_reference, strict=True):
            warnings = sample.quality_features.get("warnings") or []
            result.append(
                ProfileReferenceSample(
                    signature_sample_id=sample.id,
                    quality_status="quality_warning" if warnings else "valid",
                    outlier_status=(
                        "statistical_outlier"
                        if len(samples) >= 4 and reference_distance > boundary
                        else "inlier"
                    ),
                )
            )
        return result

    def calibrate(
        self,
        owner_id: UUID,
        person_uuid: UUID,
        genuine_samples: list[SignatureSample],
        impostor_embeddings: list[list[float]],
        previous_version: int = 0,
    ) -> VerificationProfile:
        if not genuine_samples:
            raise ValueError("At least one active reference is required for calibration.")
        if any(sample.model_version != self.config.model_version for sample in genuine_samples):
            raise ValueError("Profile references must use the active model version.")

        embeddings = [np.asarray(sample.embedding, dtype=np.float32) for sample in genuine_samples]
        genuine = self._pairwise(embeddings)
        impostors = [np.asarray(item, dtype=np.float32) for item in impostor_embeddings]
        impostor = np.asarray(
            [
                np.linalg.norm(reference - candidate)
                for reference in embeddings
                for candidate in impostors
            ],
            dtype=float,
        )
        median = float(np.median(genuine)) if genuine.size else 0.0
        mad = float(np.median(np.abs(genuine - median))) if genuine.size else 0.0
        mean = float(np.mean(genuine)) if genuine.size else 0.0
        std = float(np.std(genuine)) if genuine.size else 0.0
        personal = self._personal_candidate(genuine, impostor, median, mad)

        lower = self.config.global_accept * self.config.minimum_accept_ratio
        upper = min(
            self.config.global_accept * self.config.maximum_accept_ratio,
            self.config.global_reject - 0.01,
        )
        personal = float(np.clip(personal, lower, upper))
        reference_count = len(genuine_samples)
        weight = (
            0.0
            if reference_count < self.config.minimum_references
            else reference_count / (reference_count + self.config.shrinkage_c)
        )
        accept = weight * personal + (1.0 - weight) * self.config.global_accept
        confidence = (
            "fallback"
            if reference_count < self.config.minimum_references
            else "high"
            if reference_count >= 10
            else "medium"
            if reference_count >= 5
            else "low"
        )
        band_multiplier = {"fallback": 1.35, "low": 1.25, "medium": 1.0, "high": 0.75}[confidence]
        global_band = self.config.global_reject - self.config.global_accept
        personal_reject = personal + global_band * band_multiplier
        reject = weight * personal_reject + (1.0 - weight) * self.config.global_reject
        reject = float(
            np.clip(
                reject,
                accept + 0.01,
                self.config.global_reject * self.config.maximum_reject_ratio,
            )
        )
        reference_hash = hashlib.sha256(
            "|".join(
                sorted(f"{sample.id}:{sample.content_hash}" for sample in genuine_samples)
            ).encode()
        ).hexdigest()
        maximum_reliable = median + self.config.mad_multiplier * mad
        return VerificationProfile(
            owner_id=owner_id,
            person_uuid=person_uuid,
            model_version=self.config.model_version,
            profile_version=previous_version + 1,
            reference_count=reference_count,
            pair_count=int(genuine.size),
            reference_hash=reference_hash,
            genuine_distance_median=median,
            genuine_distance_mad=mad,
            genuine_distance_mean=mean,
            genuine_distance_std=std,
            maximum_reliable_genuine_distance=float(maximum_reliable),
            reference_centroid=np.mean(embeddings, axis=0).astype(float).tolist(),
            accept_threshold=float(accept),
            reject_threshold=reject,
            personal_threshold=personal,
            global_threshold=self.config.global_accept,
            personalization_weight=float(weight),
            confidence_level=confidence,
            threshold_method=("global_fallback" if weight == 0.0 else "robust_impostor_shrinkage"),
            status="ready" if weight > 0.0 else "insufficient_references",
            impostor_distance_count=int(impostor.size),
            references=self._reference_statuses(genuine_samples, embeddings),
        )


class ProfileCalibrationService:
    def __init__(
        self,
        repository: SignatureRepository,
        calibrator: ProfileCalibrator,
        model_version: str,
    ) -> None:
        self.repository = repository
        self.calibrator = calibrator
        self.model_version = model_version

    def recalculate(self, owner_id: UUID, person_uuid: UUID) -> VerificationProfile:
        if not self.repository.get_person(owner_id, person_uuid):
            raise LookupError("Person was not found.")
        references = [
            sample
            for sample in self.repository.list_signatures(owner_id, person_uuid, active_only=True)
            if sample.model_version == self.model_version
        ]
        if not references:
            raise ValueError("Enroll at least one active reference before recalibration.")
        impostors = [
            sample.embedding
            for person in self.repository.list_persons(owner_id)
            if person.id != person_uuid
            for sample in self.repository.list_signatures(owner_id, person.id, active_only=True)
            if sample.model_version == self.model_version
        ]
        previous = self.repository.get_verification_profile(
            owner_id, person_uuid, self.model_version
        )
        profile = self.calibrator.calibrate(
            owner_id,
            person_uuid,
            references,
            impostors,
            previous.profile_version if previous else 0,
        )
        return self.repository.save_verification_profile(profile)
