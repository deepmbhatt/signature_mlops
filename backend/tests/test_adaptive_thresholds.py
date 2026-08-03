from uuid import UUID, uuid4

import numpy as np
import pytest

from backend.app.application.adaptive import (
    AdaptiveThresholdConfig,
    ProfileCalibrationService,
    RobustProfileCalibrator,
    ShrinkageThresholdStrategy,
)
from backend.app.domain.models import Decision, Person, SignatureSample
from backend.app.infrastructure.memory import InMemoryRepository

OWNER = UUID("10000000-0000-4000-8000-000000000001")
MODEL_VERSION = "1.0.0"


def config() -> AdaptiveThresholdConfig:
    return AdaptiveThresholdConfig(
        global_accept=0.9,
        global_reject=1.1,
        model_version=MODEL_VERSION,
    )


def sample(person_uuid, value: float, *, owner_id: UUID = OWNER) -> SignatureSample:
    sample_id = uuid4()
    return SignatureSample(
        id=sample_id,
        owner_id=owner_id,
        person_uuid=person_uuid,
        original_path=f"{owner_id}/references/{sample_id}/original",
        processed_path=f"{owner_id}/references/{sample_id}/processed.png",
        content_hash=str(sample_id),
        quality_features={"warnings": []},
        embedding=[value, 0.0],
        model_version=MODEL_VERSION,
    )


def calibrate(values: list[float], impostors: list[float] | None = None):
    person_uuid = uuid4()
    return RobustProfileCalibrator(config()).calibrate(
        OWNER,
        person_uuid,
        [sample(person_uuid, value) for value in values],
        [[value, 0.0] for value in (impostors or [2.0, 2.2, 2.4])],
    )


def test_low_variation_is_stricter_and_high_variation_is_bounded() -> None:
    low = calibrate([0.0, 0.02, 0.04, 0.06, 0.08])
    high = calibrate([0.0, 0.2, 0.4, 0.6, 0.8])

    assert low.accept_threshold < config().global_accept
    assert high.accept_threshold > low.accept_threshold
    assert high.accept_threshold <= config().global_accept * config().maximum_accept_ratio
    assert high.reject_threshold <= config().global_reject * config().maximum_reject_ratio


def test_small_reference_set_uses_global_fallback() -> None:
    profile = calibrate([0.0, 0.1])
    decision = ShrinkageThresholdStrategy(config()).resolve(profile, 0.95)

    assert profile.personalization_weight == 0
    assert profile.status == "insufficient_references"
    assert decision.threshold_source == "global_fallback"
    assert decision.decision == Decision.REVIEW_REQUIRED


def test_wrong_model_version_and_missing_profile_fall_back() -> None:
    profile = calibrate([0.0, 0.1, 0.2])
    profile = profile.model_copy(update={"model_version": "old-model"})
    strategy = ShrinkageThresholdStrategy(config())

    assert strategy.resolve(profile, 0.2).threshold_source == "global_fallback"
    assert strategy.resolve(None, 0.2).profile_confidence == "missing"


def test_identical_references_are_deterministic_and_finite() -> None:
    calibrator = RobustProfileCalibrator(config())
    person_uuid = uuid4()
    references = [sample(person_uuid, 0.0) for _ in range(5)]

    first = calibrator.calibrate(OWNER, person_uuid, references, [[2.0, 0.0]])
    second = calibrator.calibrate(OWNER, person_uuid, references, [[2.0, 0.0]])

    assert first.genuine_distance_mad == 0
    assert np.isfinite(first.accept_threshold)
    assert first.accept_threshold == second.accept_threshold
    assert first.reference_hash == second.reference_hash


def test_outlier_is_flagged_without_exceeding_safe_threshold() -> None:
    profile = calibrate([0.0, 0.02, 0.04, 0.06, 1.8])

    assert any(
        reference.outlier_status == "statistical_outlier" for reference in profile.references
    )
    assert profile.accept_threshold <= config().global_accept * config().maximum_accept_ratio


def test_empty_reference_set_is_controlled_error() -> None:
    with pytest.raises(ValueError, match="At least one active reference"):
        RobustProfileCalibrator(config()).calibrate(OWNER, uuid4(), [], [])


def test_recalculation_versions_profiles_and_excludes_deactivated_references() -> None:
    repository = InMemoryRepository()
    person = repository.create_person(
        Person(owner_id=OWNER, person_id="adaptive", display_name="Adaptive User")
    )
    for value in [0.0, 0.1, 0.2]:
        repository.add_signature(sample(person.id, value))
    service = ProfileCalibrationService(
        repository, RobustProfileCalibrator(config()), MODEL_VERSION
    )

    first = service.recalculate(OWNER, person.id)
    to_deactivate = repository.list_signatures(OWNER, person.id, active_only=True)[0]
    assert repository.deactivate_signature(OWNER, to_deactivate.id)
    second = service.recalculate(OWNER, person.id)

    assert first.profile_version == 1
    assert second.profile_version == 2
    assert second.reference_count == 2
    assert to_deactivate.id not in {
        reference.signature_sample_id for reference in second.references
    }


def test_owner_isolation_prevents_cross_tenant_impostor_access() -> None:
    repository = InMemoryRepository()
    other_owner = UUID("20000000-0000-4000-8000-000000000002")
    own_person = repository.create_person(
        Person(owner_id=OWNER, person_id="own", display_name="Own")
    )
    other_person = repository.create_person(
        Person(owner_id=other_owner, person_id="other", display_name="Other")
    )
    for value in [0.0, 0.1, 0.2]:
        repository.add_signature(sample(own_person.id, value))
        repository.add_signature(sample(other_person.id, value + 0.01, owner_id=other_owner))

    profile = ProfileCalibrationService(
        repository, RobustProfileCalibrator(config()), MODEL_VERSION
    ).recalculate(OWNER, own_person.id)

    assert profile.impostor_distance_count == 0
