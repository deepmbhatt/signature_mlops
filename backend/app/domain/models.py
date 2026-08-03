from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    return datetime.now(UTC)


class Decision(StrEnum):
    LIKELY_MATCH = "likely_match"
    REVIEW_REQUIRED = "review_required"
    NO_MATCH = "no_match"
    INVALID_INPUT = "invalid_input"


class PersonCreate(BaseModel):
    person_id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9._-]+$")
    display_name: str = Field(min_length=1, max_length=160)


class Person(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID = Field(default_factory=uuid4)
    owner_id: UUID
    person_id: str
    display_name: str
    created_at: datetime = Field(default_factory=utc_now)
    active_reference_count: int = 0


class SignatureSample(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    owner_id: UUID
    person_uuid: UUID
    original_path: str
    processed_path: str
    content_hash: str
    quality_features: dict[str, Any]
    embedding: list[float]
    model_version: str = "1.0.0"
    is_active: bool = True
    created_at: datetime = Field(default_factory=utc_now)


class VerificationRecord(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    owner_id: UUID
    person_uuid: UUID
    query_original_path: str | None = None
    query_processed_path: str | None = None
    decision: Decision
    similarity_score: float | None = None
    raw_distance: float | None = None
    accept_threshold: float
    reject_threshold: float
    normalized_distance: float | None = None
    profile_version: int | None = None
    threshold_source: str = "global_fallback"
    personalization_weight: float = 0.0
    profile_confidence: str = "fallback"
    profile_reference_count: int = 0
    global_threshold_decision: Decision | None = None
    adaptive_threshold_decision: Decision | None = None
    reference_count: int
    quality_status: str
    quality_features: dict[str, Any]
    preprocessing_time_ms: float = 0
    embedding_time_ms: float = 0
    comparison_time_ms: float = 0
    inference_time_ms: float = 0
    total_request_time_ms: float = 0
    model_version: str = "1.0.0"
    model_config_snapshot: dict[str, Any] = Field(default_factory=dict)
    reference_scores: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class FeedbackCreate(BaseModel):
    correctness: str = Field(pattern=r"^(correct|incorrect|unsure)$")
    actual_label: str = Field(pattern=r"^(genuine|forged|unknown)$")
    notes: str | None = Field(default=None, max_length=2000)


class FeedbackReviewCreate(BaseModel):
    status: str = Field(pattern=r"^(approved|rejected)$")
    reviewed_label: str = Field(pattern=r"^(genuine|forged|unknown)$")
    notes: str | None = Field(default=None, max_length=2000)


class Feedback(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    owner_id: UUID
    verification_id: UUID
    correctness: str
    actual_label: str
    notes: str | None = None
    review_status: str = "pending"
    reviewed_label: str | None = None
    review_notes: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    reviewed_at: datetime | None = None


class BatchResult(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    status: str
    accepted: int = 0
    rejected: int = 0
    errors: list[dict[str, str]] = Field(default_factory=list)
