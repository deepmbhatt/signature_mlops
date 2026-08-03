from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from .models import Decision, utc_now


class ProfileReferenceSample(BaseModel):
    signature_sample_id: UUID
    quality_status: str = "valid"
    outlier_status: str = "inlier"


class VerificationProfile(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    owner_id: UUID
    person_uuid: UUID
    model_version: str
    profile_version: int = 1
    reference_count: int
    pair_count: int
    reference_hash: str
    genuine_distance_median: float
    genuine_distance_mad: float
    genuine_distance_mean: float
    genuine_distance_std: float
    maximum_reliable_genuine_distance: float
    reference_centroid: list[float]
    accept_threshold: float
    reject_threshold: float
    personal_threshold: float
    global_threshold: float
    personalization_weight: float
    confidence_level: str
    threshold_method: str
    status: str
    impostor_distance_count: int = 0
    references: list[ProfileReferenceSample] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class ThresholdDecision(BaseModel):
    decision: Decision
    accept_threshold: float
    reject_threshold: float
    threshold_source: str
    personalization_weight: float = 0.0
    normalized_distance: float | None = None
    profile_confidence: str = "fallback"
    profile_version: int | None = None
