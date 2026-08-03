from __future__ import annotations

from threading import RLock
from uuid import UUID

from backend.app.domain.adaptive import VerificationProfile
from backend.app.domain.models import Feedback, Person, SignatureSample, VerificationRecord


class InMemoryRepository:
    def __init__(self) -> None:
        self.people: dict[UUID, Person] = {}
        self.signatures: dict[UUID, SignatureSample] = {}
        self.signature_embeddings: dict[tuple[UUID, str], list[float]] = {}
        self.profiles: dict[tuple[UUID, UUID, str], VerificationProfile] = {}
        self.verifications: dict[UUID, VerificationRecord] = {}
        self.feedback: dict[UUID, Feedback] = {}
        self._lock = RLock()

    def create_person(self, person: Person) -> Person:
        with self._lock:
            if any(
                p.owner_id == person.owner_id and p.person_id == person.person_id
                for p in self.people.values()
            ):
                raise ValueError("A person with this ID already exists.")
            self.people[person.id] = person
            return person

    def list_persons(self, owner_id: UUID) -> list[Person]:
        return [p for p in self.people.values() if p.owner_id == owner_id]

    def get_person(self, owner_id: UUID, person_uuid: UUID) -> Person | None:
        person = self.people.get(person_uuid)
        return person if person and person.owner_id == owner_id else None

    def add_signature(self, sample: SignatureSample) -> SignatureSample:
        with self._lock:
            if any(
                s.owner_id == sample.owner_id and s.content_hash == sample.content_hash
                for s in self.signatures.values()
            ):
                raise ValueError("This signature has already been uploaded.")
            self.signature_embeddings[(sample.id, sample.model_version)] = sample.embedding
            self.signatures[sample.id] = sample
            return sample

    def list_signatures(
        self, owner_id: UUID, person_uuid: UUID, active_only: bool = False
    ) -> list[SignatureSample]:
        return [
            s
            for s in self.signatures.values()
            if s.owner_id == owner_id
            and s.person_uuid == person_uuid
            and (s.is_active or not active_only)
        ]

    def list_signature_embeddings(
        self,
        owner_id: UUID,
        person_uuid: UUID,
        model_version: str,
        active_only: bool = True,
    ) -> list[SignatureSample]:
        result = []
        for sample in self.list_signatures(owner_id, person_uuid, active_only):
            embedding = self.signature_embeddings.get((sample.id, model_version))
            if embedding is not None:
                result.append(
                    sample.model_copy(
                        update={"embedding": embedding, "model_version": model_version}
                    )
                )
        return result

    def save_signature_embedding(
        self,
        owner_id: UUID,
        signature_id: UUID,
        model_version: str,
        embedding: list[float],
    ) -> None:
        sample = self.signatures.get(signature_id)
        if not sample or sample.owner_id != owner_id:
            raise KeyError("Signature was not found.")
        self.signature_embeddings[(signature_id, model_version)] = embedding

    def deactivate_signature(self, owner_id: UUID, signature_id: UUID) -> bool:
        sample = self.signatures.get(signature_id)
        if not sample or sample.owner_id != owner_id:
            return False
        self.signatures[signature_id] = sample.model_copy(update={"is_active": False})
        return True

    def save_verification_profile(self, profile: VerificationProfile) -> VerificationProfile:
        key = (profile.owner_id, profile.person_uuid, profile.model_version)
        self.profiles[key] = profile
        return profile

    def get_verification_profile(
        self, owner_id: UUID, person_uuid: UUID, model_version: str
    ) -> VerificationProfile | None:
        return self.profiles.get((owner_id, person_uuid, model_version))

    def list_verification_profiles(self, owner_id: UUID) -> list[VerificationProfile]:
        return sorted(
            (profile for profile in self.profiles.values() if profile.owner_id == owner_id),
            key=lambda profile: profile.created_at,
            reverse=True,
        )

    def add_verification(self, record: VerificationRecord) -> VerificationRecord:
        self.verifications[record.id] = record
        return record

    def list_verifications(self, owner_id: UUID) -> list[VerificationRecord]:
        return sorted(
            (v for v in self.verifications.values() if v.owner_id == owner_id),
            key=lambda v: v.created_at,
            reverse=True,
        )

    def get_verification(self, owner_id: UUID, verification_id: UUID) -> VerificationRecord | None:
        record = self.verifications.get(verification_id)
        return record if record and record.owner_id == owner_id else None

    def add_feedback(self, feedback: Feedback) -> Feedback:
        self.feedback[feedback.id] = feedback
        return feedback

    def list_feedback(self, owner_id: UUID) -> list[Feedback]:
        return [f for f in self.feedback.values() if f.owner_id == owner_id]

    def review_feedback(self, owner_id: UUID, feedback: Feedback) -> Feedback:
        if feedback.owner_id != owner_id or feedback.id not in self.feedback:
            raise KeyError("Feedback was not found.")
        self.feedback[feedback.id] = feedback
        return feedback


class InMemoryObjectStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def save(self, file: bytes, path: str, content_type: str) -> str:
        self.objects[path] = file
        return path

    def load(self, path: str) -> bytes:
        return self.objects[path]

    def signed_url(self, path: str, expires_in: int = 300) -> str:
        return f"memory://{path}?expires_in={expires_in}"
