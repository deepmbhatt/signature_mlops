from __future__ import annotations

import csv
import hashlib
import io
import time
import zipfile
from collections import Counter
from datetime import UTC, datetime
from uuid import UUID, uuid4

import numpy as np

from backend.app.application.adaptive import ProfileCalibrationService
from backend.app.domain.models import (
    BatchResult,
    Decision,
    Feedback,
    FeedbackCreate,
    FeedbackReviewCreate,
    Person,
    PersonCreate,
    SignatureSample,
    VerificationRecord,
)
from backend.app.domain.ports import ObjectStorage, SignatureRepository, ThresholdStrategy
from ml.src.drift import StatisticalDriftDetector
from ml.src.embedding import EmbeddingProvider
from ml.src.preprocessing import decode_image, processed_png
from ml.src.quality import assess_quality
from ml.src.verification import MeanTopKDistanceStrategy


class NotFoundError(LookupError):
    pass


class ValidationError(ValueError):
    pass


class EnrollmentService:
    def __init__(
        self,
        repository: SignatureRepository,
        storage: ObjectStorage,
        embeddings: EmbeddingProvider,
        profile_service: ProfileCalibrationService | None = None,
    ) -> None:
        self.repository, self.storage, self.embeddings = repository, storage, embeddings
        self.profile_service = profile_service

    def create_person(self, owner_id: UUID, payload: PersonCreate) -> Person:
        return self.repository.create_person(Person(owner_id=owner_id, **payload.model_dump()))

    def enroll(
        self, owner_id: UUID, person_uuid: UUID, content: bytes, content_type: str
    ) -> SignatureSample:
        if not self.repository.get_person(owner_id, person_uuid):
            raise NotFoundError("Person was not found.")
        image = decode_image(content)
        quality = assess_quality(image)
        if quality.status != "valid":
            raise ValidationError(", ".join(quality.reason_codes))
        sample_id = uuid4()
        original = f"{owner_id}/references/{sample_id}/original"
        processed = f"{owner_id}/references/{sample_id}/processed.png"
        self.storage.save(content, original, content_type)
        self.storage.save(processed_png(image), processed, "image/png")
        sample = SignatureSample(
            id=sample_id,
            owner_id=owner_id,
            person_uuid=person_uuid,
            original_path=original,
            processed_path=processed,
            content_hash=hashlib.sha256(content).hexdigest(),
            quality_features=quality.to_dict(),
            embedding=self.embeddings.generate(image).tolist(),
            model_version=self.profile_service.model_version if self.profile_service else "1.0.0",
        )
        saved = self.repository.add_signature(sample)
        if self.profile_service:
            self.profile_service.recalculate(owner_id, person_uuid)
        return saved

    def import_zip(self, owner_id: UUID, content: bytes) -> BatchResult:
        if len(content) > 50 * 1024 * 1024:
            raise ValidationError("ZIP exceeds the 50 MB limit.")
        result = BatchResult(status="processing")
        try:
            archive = zipfile.ZipFile(io.BytesIO(content))
        except zipfile.BadZipFile as exc:
            raise ValidationError("The upload is not a valid ZIP file.") from exc
        members = archive.infolist()
        if len(members) > 500:
            raise ValidationError("ZIP contains more than 500 entries.")
        names = {member.filename for member in members}
        if "manifest.csv" not in names:
            raise ValidationError("manifest.csv is required at the ZIP root.")
        for member in members:
            path = member.filename.replace("\\", "/")
            if path.startswith("/") or ".." in path.split("/") or member.is_dir():
                continue
            if (
                member.file_size
                and member.compress_size
                and member.file_size / member.compress_size > 100
            ):
                raise ValidationError("ZIP compression ratio exceeds the safe limit.")
        people = {person.person_id: person for person in self.repository.list_persons(owner_id)}
        manifest = csv.DictReader(
            io.TextIOWrapper(archive.open("manifest.csv"), encoding="utf-8-sig")
        )
        for line, row in enumerate(manifest, 2):
            try:
                external_id, path = row["person_id"].strip(), row["file_path"].strip()
                if (
                    path not in names
                    or path.startswith("/")
                    or ".." in path.replace("\\", "/").split("/")
                ):
                    raise ValidationError("Referenced image path is missing or unsafe.")
                person = people.get(external_id)
                if not person:
                    raise ValidationError("Person ID does not exist; create the person first.")
                image = archive.read(path)
                if len(image) > 5 * 1024 * 1024:
                    raise ValidationError("Image exceeds the 5 MB limit.")
                content_type = "image/png" if path.lower().endswith(".png") else "image/jpeg"
                self.enroll(owner_id, person.id, image, content_type)
                result.accepted += 1
            except Exception as exc:
                result.rejected += 1
                result.errors.append(
                    {"line": str(line), "file_path": row.get("file_path", ""), "message": str(exc)}
                )
        return result.model_copy(update={"status": "completed"})


class ReferenceReembeddingService:
    """Idempotently create active-model embeddings without altering V1 references."""

    def __init__(
        self,
        repository: SignatureRepository,
        storage: ObjectStorage,
        embeddings: EmbeddingProvider,
        profile_service: ProfileCalibrationService,
    ) -> None:
        self.repository = repository
        self.storage = storage
        self.embeddings = embeddings
        self.profile_service = profile_service

    def run(self, owner_id: UUID) -> dict:
        result: dict = {
            "model_version": self.profile_service.model_version,
            "reference_count": 0,
            "embedded_count": 0,
            "profile_count": 0,
            "failures": [],
        }
        for person in self.repository.list_persons(owner_id):
            active = self.repository.list_signatures(owner_id, person.id, active_only=True)
            result["reference_count"] += len(active)
            for sample in active:
                try:
                    content = self.storage.load(sample.processed_path)
                    image = decode_image(content)
                    embedding = self.embeddings.generate(image).astype(float).tolist()
                    self.repository.save_signature_embedding(
                        owner_id,
                        sample.id,
                        self.profile_service.model_version,
                        embedding,
                    )
                    result["embedded_count"] += 1
                except Exception as exc:
                    result["failures"].append(
                        {
                            "person_id": str(person.id),
                            "signature_id": str(sample.id),
                            "message": str(exc),
                        }
                    )
            versioned = self.repository.list_signature_embeddings(
                owner_id,
                person.id,
                self.profile_service.model_version,
                active_only=True,
            )
            if active and len(versioned) == len(active):
                self.profile_service.recalculate(owner_id, person.id)
                result["profile_count"] += 1
        result["status"] = "completed" if not result["failures"] else "completed_with_errors"
        return result


class VerificationService:
    def __init__(
        self,
        repository: SignatureRepository,
        storage: ObjectStorage,
        embeddings: EmbeddingProvider,
        accept: float,
        reject: float,
        threshold_strategy: ThresholdStrategy | None = None,
        model_version: str = "1.0.0",
        adaptive_shadow_mode: bool = True,
    ) -> None:
        self.repository, self.storage, self.embeddings = repository, storage, embeddings
        self.accept, self.reject = accept, reject
        self.threshold_strategy = threshold_strategy
        self.model_version, self.adaptive_shadow_mode = model_version, adaptive_shadow_mode
        self.distance = MeanTopKDistanceStrategy(3)

    def verify(
        self, owner_id: UUID, person_uuid: UUID, content: bytes, content_type: str
    ) -> VerificationRecord:
        started = time.perf_counter()
        if not self.repository.get_person(owner_id, person_uuid):
            raise NotFoundError("Person was not found.")
        references = self.repository.list_signature_embeddings(
            owner_id, person_uuid, self.model_version, active_only=True
        )
        if not references:
            raise ValidationError(
                f"No active references are embedded for model {self.model_version}."
            )
        verification_id = uuid4()
        original_path = f"{owner_id}/queries/{verification_id}/original"
        processed_path = f"{owner_id}/queries/{verification_id}/processed.png"
        self.storage.save(content, original_path, content_type)
        preprocessing_started = time.perf_counter()
        image = decode_image(content)
        quality = assess_quality(image)
        preprocessing_ms = (time.perf_counter() - preprocessing_started) * 1000
        base = dict(
            id=verification_id,
            owner_id=owner_id,
            person_uuid=person_uuid,
            query_original_path=original_path,
            query_processed_path=None,
            accept_threshold=self.accept,
            reject_threshold=self.reject,
            reference_count=len(references),
            quality_status=quality.status,
            quality_features=quality.to_dict(),
            preprocessing_time_ms=preprocessing_ms,
            model_version=self.model_version,
            model_config_snapshot={"aggregation": "mean_top_k", "top_k": 3},
        )
        if quality.status != "valid":
            record = VerificationRecord(
                decision=Decision.INVALID_INPUT,
                global_threshold_decision=Decision.INVALID_INPUT,
                adaptive_threshold_decision=Decision.INVALID_INPUT,
                total_request_time_ms=(time.perf_counter() - started) * 1000,
                **base,
            )
            return self.repository.add_verification(record)
        self.storage.save(processed_png(image), processed_path, "image/png")
        embedding_started = time.perf_counter()
        query = self.embeddings.generate(image)
        embedding_ms = (time.perf_counter() - embedding_started) * 1000
        comparison_started = time.perf_counter()
        outcome = self.distance.verify(
            query,
            [np.asarray(r.embedding, dtype=np.float32) for r in references],
            self.accept,
            self.reject,
        )
        global_decision = Decision(outcome.decision)
        profile = self.repository.get_verification_profile(
            owner_id, person_uuid, self.model_version
        )
        adaptive = (
            self.threshold_strategy.resolve(profile, outcome.raw_distance)
            if self.threshold_strategy
            else None
        )
        use_adaptive = adaptive is not None and not self.adaptive_shadow_mode
        production_decision = adaptive.decision if use_adaptive else global_decision
        if use_adaptive:
            base.update(
                accept_threshold=adaptive.accept_threshold,
                reject_threshold=adaptive.reject_threshold,
                threshold_source=adaptive.threshold_source,
            )
        elif adaptive is not None:
            base.update(
                threshold_source=(
                    "global_shadow"
                    if adaptive.threshold_source == "user_adaptive"
                    else "global_fallback"
                )
            )
        comparison_ms = (time.perf_counter() - comparison_started) * 1000
        inference_ms = embedding_ms + comparison_ms
        scores = [
            {"signature_id": str(reference.id), "distance": distance}
            for reference, distance in zip(references, outcome.distances, strict=True)
        ]
        record = VerificationRecord(
            decision=production_decision,
            normalized_distance=adaptive.normalized_distance if adaptive else None,
            personalization_weight=adaptive.personalization_weight if adaptive else 0.0,
            profile_confidence=adaptive.profile_confidence if adaptive else "missing",
            profile_version=adaptive.profile_version if adaptive else None,
            profile_reference_count=profile.reference_count if profile else 0,
            global_threshold_decision=global_decision,
            adaptive_threshold_decision=(adaptive.decision if adaptive else global_decision),
            similarity_score=outcome.similarity_score,
            raw_distance=outcome.raw_distance,
            embedding_time_ms=embedding_ms,
            comparison_time_ms=comparison_ms,
            inference_time_ms=inference_ms,
            total_request_time_ms=(time.perf_counter() - started) * 1000,
            query_processed_path=processed_path,
            reference_scores=scores,
            **{k: v for k, v in base.items() if k != "query_processed_path"},
        )
        return self.repository.add_verification(record)


class FeedbackService:
    def __init__(self, repository: SignatureRepository) -> None:
        self.repository = repository

    def submit(self, owner_id: UUID, verification_id: UUID, payload: FeedbackCreate) -> Feedback:
        if not self.repository.get_verification(owner_id, verification_id):
            raise NotFoundError("Verification was not found.")
        return self.repository.add_feedback(
            Feedback(owner_id=owner_id, verification_id=verification_id, **payload.model_dump())
        )

    def review(self, owner_id: UUID, feedback_id: UUID, payload: FeedbackReviewCreate) -> Feedback:
        feedback = next(
            (f for f in self.repository.list_feedback(owner_id) if f.id == feedback_id), None
        )
        if not feedback:
            raise NotFoundError("Feedback was not found.")
        reviewed = feedback.model_copy(
            update={
                "review_status": payload.status,
                "reviewed_label": payload.reviewed_label,
                "review_notes": payload.notes,
                "reviewed_at": datetime.now(UTC),
            }
        )
        return self.repository.review_feedback(owner_id, reviewed)


class DashboardService:
    def __init__(self, repository: SignatureRepository, model_version: str = "1.0.0") -> None:
        self.repository = repository
        self.model_version = model_version

    def summary(self, owner_id: UUID) -> dict:
        people = self.repository.list_persons(owner_id)
        events = self.repository.list_verifications(owner_id)
        feedback = self.repository.list_feedback(owner_id)
        return {
            "total_enrolled_people": len(people),
            "total_reference_signatures": sum(
                len(self.repository.list_signatures(owner_id, p.id, True)) for p in people
            ),
            "total_predictions": len(events),
            "predictions_today": sum(
                event.created_at.date() == datetime.now(UTC).date() for event in events
            ),
            "pending_reviews": sum(item.review_status == "pending" for item in feedback),
            "reviewed_samples": sum(item.review_status == "approved" for item in feedback),
            "current_model_version": self.model_version,
            "current_drift_status": self.drift(owner_id)["status"],
        }

    def performance(self, owner_id: UUID) -> dict:
        events = {event.id: event for event in self.repository.list_verifications(owner_id)}
        approved = [
            item
            for item in self.repository.list_feedback(owner_id)
            if item.review_status == "approved" and item.reviewed_label in {"genuine", "forged"}
        ]
        decisive = [
            (events[item.verification_id], item.reviewed_label)
            for item in approved
            if item.verification_id in events
            and events[item.verification_id].decision in {Decision.LIKELY_MATCH, Decision.NO_MATCH}
        ]
        tp = sum(
            event.decision == Decision.LIKELY_MATCH and label == "genuine"
            for event, label in decisive
        )
        tn = sum(
            event.decision == Decision.NO_MATCH and label == "forged" for event, label in decisive
        )
        fp = sum(
            event.decision == Decision.LIKELY_MATCH and label == "forged"
            for event, label in decisive
        )
        fn = sum(
            event.decision == Decision.NO_MATCH and label == "genuine" for event, label in decisive
        )
        count = len(decisive)
        accuracy = (tp + tn) / count if count else None
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else None
        )
        return {
            "reviewed_sample_count": len(approved),
            "decisive_sample_count": count,
            "coverage": count / len(approved) if approved else None,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        }

    def drift(self, owner_id: UUID) -> dict:
        events = [
            event
            for event in self.repository.list_verifications(owner_id)
            if event.quality_status == "valid"
        ][:100]
        current = {
            key: [
                float(event.quality_features[key])
                for event in events
                if key in event.quality_features
            ]
            for key in ("ink_ratio", "background_brightness", "blur_score", "bbox_coverage")
        }
        report = StatisticalDriftDetector().compare({}, current)
        return {
            "status": report.status,
            "sample_size": report.sample_size,
            "window_size": 100,
            "minimum_window": 50,
            "metrics": report.metrics,
            "last_calculated_at": datetime.now(UTC).isoformat(),
        }

    def history(self, owner_id: UUID) -> dict:
        events = self.repository.list_verifications(owner_id)
        return {
            "decisions": dict(Counter(event.decision.value for event in events)),
            "items": events,
        }

    def adaptive_thresholds(self, owner_id: UUID) -> dict:
        profiles = self.repository.list_verification_profiles(owner_id)
        return {
            "profile_count": len(profiles),
            "ready_count": sum(profile.status == "ready" for profile in profiles),
            "global_threshold": None,
            "items": [
                {
                    "person_uuid": profile.person_uuid,
                    "profile_version": profile.profile_version,
                    "reference_count": profile.reference_count,
                    "accept_threshold": profile.accept_threshold,
                    "reject_threshold": profile.reject_threshold,
                    "personalization_weight": profile.personalization_weight,
                    "confidence_level": profile.confidence_level,
                    "genuine_distance_median": profile.genuine_distance_median,
                    "genuine_distance_mad": profile.genuine_distance_mad,
                    "created_at": profile.created_at,
                }
                for profile in profiles
            ],
        }

    def profile_quality(self, owner_id: UUID) -> dict:
        profiles = self.repository.list_verification_profiles(owner_id)
        return {
            "total": len(profiles),
            "by_confidence": dict(Counter(profile.confidence_level for profile in profiles)),
            "by_status": dict(Counter(profile.status for profile in profiles)),
            "outlier_references": sum(
                reference.outlier_status == "statistical_outlier"
                for profile in profiles
                for reference in profile.references
            ),
            "quality_warnings": sum(
                reference.quality_status == "quality_warning"
                for profile in profiles
                for reference in profile.references
            ),
        }

    @staticmethod
    def _comparison_metrics(pairs: list[tuple[VerificationRecord, str]], field: str) -> dict:
        decisions = [(getattr(event, field) or event.decision, label) for event, label in pairs]
        review_count = sum(decision == Decision.REVIEW_REQUIRED for decision, _ in decisions)
        decisive = [
            (decision, label)
            for decision, label in decisions
            if decision in {Decision.LIKELY_MATCH, Decision.NO_MATCH}
        ]
        tp = sum(
            decision == Decision.LIKELY_MATCH and label == "genuine" for decision, label in decisive
        )
        tn = sum(
            decision == Decision.NO_MATCH and label == "forged" for decision, label in decisive
        )
        fp = sum(
            decision == Decision.LIKELY_MATCH and label == "forged" for decision, label in decisive
        )
        fn = sum(
            decision == Decision.NO_MATCH and label == "genuine" for decision, label in decisive
        )
        total = len(decisive)
        tpr = tp / (tp + fn) if tp + fn else None
        tnr = tn / (tn + fp) if tn + fp else None
        denominator = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
        return {
            "sample_count": len(decisions),
            "decisive_count": total,
            "accuracy": (tp + tn) / total if total else None,
            "balanced_accuracy": ((tpr + tnr) / 2 if tpr is not None and tnr is not None else None),
            "mcc": ((tp * tn - fp * fn) / denominator) if denominator else None,
            "far": fp / (fp + tn) if fp + tn else None,
            "frr": fn / (fn + tp) if fn + tp else None,
            "review_rate": review_count / len(decisions) if decisions else None,
            "false_accepts": fp,
            "false_rejects": fn,
        }

    def threshold_comparison(self, owner_id: UUID) -> dict:
        events = {event.id: event for event in self.repository.list_verifications(owner_id)}
        reviewed = [
            (events[feedback.verification_id], feedback.reviewed_label)
            for feedback in self.repository.list_feedback(owner_id)
            if feedback.review_status == "approved"
            and feedback.reviewed_label in {"genuine", "forged"}
            and feedback.verification_id in events
        ]
        disagreements = sum(
            event.global_threshold_decision is not None
            and event.adaptive_threshold_decision is not None
            and event.global_threshold_decision != event.adaptive_threshold_decision
            for event, _ in reviewed
        )
        return {
            "mode": "shadow",
            "reviewed_sample_count": len(reviewed),
            "disagreement_count": disagreements,
            "disagreement_rate": disagreements / len(reviewed) if reviewed else None,
            "global": self._comparison_metrics(reviewed, "global_threshold_decision"),
            "adaptive": self._comparison_metrics(reviewed, "adaptive_threshold_decision"),
        }
