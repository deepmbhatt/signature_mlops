from io import BytesIO
from uuid import UUID, uuid4

import pytest
from PIL import Image, ImageDraw

from backend.app.application.adaptive import (
    AdaptiveThresholdConfig,
    ProfileCalibrationService,
    RobustProfileCalibrator,
)
from backend.app.application.services import (
    ReferenceReembeddingService,
    ValidationError,
    VerificationService,
)
from backend.app.domain.models import Person, SignatureSample
from backend.app.infrastructure.memory import InMemoryObjectStorage, InMemoryRepository
from ml.src.embedding import FakeEmbeddingProvider

OWNER = UUID("20000000-0000-4000-8000-000000000001")


def _signature_bytes() -> bytes:
    image = Image.new("L", (240, 100), 255)
    ImageDraw.Draw(image).line((20, 45, 210, 60), fill=0, width=4)
    output = BytesIO()
    image.save(output, "PNG")
    return output.getvalue()


def _setup_reference() -> tuple[InMemoryRepository, InMemoryObjectStorage, Person, SignatureSample]:
    repository = InMemoryRepository()
    storage = InMemoryObjectStorage()
    person = repository.create_person(
        Person(owner_id=OWNER, person_id="P-VERSION", display_name="Version Test")
    )
    sample_id = uuid4()
    sample = repository.add_signature(
        SignatureSample(
            id=sample_id,
            owner_id=OWNER,
            person_uuid=person.id,
            original_path=f"{OWNER}/references/{sample_id}/original",
            processed_path=f"{OWNER}/references/{sample_id}/processed.png",
            content_hash=str(sample_id),
            quality_features={"warnings": []},
            embedding=[1.0, 0.0],
            model_version="1.0.0",
        )
    )
    storage.save(_signature_bytes(), sample.processed_path, "image/png")
    return repository, storage, person, sample


def _v2_profile_service(repository: InMemoryRepository) -> ProfileCalibrationService:
    config = AdaptiveThresholdConfig(
        global_accept=0.9,
        global_reject=1.1,
        model_version="2.0.0",
    )
    return ProfileCalibrationService(
        repository,
        RobustProfileCalibrator(config),
        "2.0.0",
    )


def test_reembedding_preserves_v1_and_creates_v2_profile() -> None:
    repository, storage, person, sample = _setup_reference()

    result = ReferenceReembeddingService(
        repository,
        storage,
        FakeEmbeddingProvider(),
        _v2_profile_service(repository),
    ).run(OWNER)

    assert result["status"] == "completed"
    assert result["embedded_count"] == 1
    assert result["profile_count"] == 1
    assert len(repository.list_signature_embeddings(OWNER, person.id, "1.0.0")) == 1
    v2_references = repository.list_signature_embeddings(OWNER, person.id, "2.0.0")
    assert len(v2_references) == 1
    assert v2_references[0].id == sample.id
    assert repository.get_verification_profile(OWNER, person.id, "2.0.0") is not None


def test_verification_never_falls_back_to_another_model_embedding() -> None:
    repository, storage, person, _ = _setup_reference()

    with pytest.raises(ValidationError, match="model 2.0.0"):
        VerificationService(
            repository,
            storage,
            FakeEmbeddingProvider(),
            accept=0.9,
            reject=1.1,
            model_version="2.0.0",
        ).verify(OWNER, person.id, b"not-used", "image/png")
