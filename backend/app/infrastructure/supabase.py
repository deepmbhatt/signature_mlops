from __future__ import annotations

from uuid import UUID

from storage3 import SyncStorageClient
from supabase import Client, ClientOptions, create_client

from backend.app.domain.adaptive import ProfileReferenceSample, VerificationProfile
from backend.app.domain.models import Feedback, Person, SignatureSample, VerificationRecord


def _json(model):
    return model.model_dump(mode="json")


class SupabaseRepository:
    """Per-request repository; the caller JWT is forwarded so RLS is authoritative."""

    def __init__(self, url: str, anon_key: str, access_token: str) -> None:
        authorization = f"Bearer {access_token}"

        self.client: Client = create_client(
            url,
            anon_key,
            options=ClientOptions(
                auto_refresh_token=False,
                persist_session=False,
                headers={"Authorization": authorization},
            ),
        )

        self.client.postgrest.auth(access_token)

    def create_person(self, person: Person) -> Person:
        row = self.client.table("persons").insert(_json(person)).execute().data[0]
        return Person.model_validate(row)

    def list_persons(self, owner_id: UUID) -> list[Person]:
        rows = (
            self.client.table("persons").select("*").order("created_at", desc=True).execute().data
        )
        people = [Person.model_validate(row) for row in rows]
        for person in people:
            person.active_reference_count = len(self.list_signatures(owner_id, person.id, True))
        return people

    def get_person(self, owner_id: UUID, person_uuid: UUID) -> Person | None:
        rows = (
            self.client.table("persons")
            .select("*")
            .eq("id", str(person_uuid))
            .limit(1)
            .execute()
            .data
        )
        return Person.model_validate(rows[0]) if rows else None

    def add_signature(self, sample: SignatureSample) -> SignatureSample:
        row = self.client.table("signature_samples").insert(_json(sample)).execute().data[0]
        return SignatureSample.model_validate(row)

    def list_signatures(
        self, owner_id: UUID, person_uuid: UUID, active_only: bool = False
    ) -> list[SignatureSample]:
        query = (
            self.client.table("signature_samples").select("*").eq("person_uuid", str(person_uuid))
        )
        if active_only:
            query = query.eq("is_active", True)
        return [SignatureSample.model_validate(row) for row in query.execute().data]

    def list_signature_embeddings(
        self,
        owner_id: UUID,
        person_uuid: UUID,
        model_version: str,
        active_only: bool = True,
    ) -> list[SignatureSample]:
        samples = self.list_signatures(owner_id, person_uuid, active_only)
        if not samples:
            return []
        rows = (
            self.client.table("signature_embeddings")
            .select("signature_id,embedding")
            .eq("model_version", model_version)
            .in_("signature_id", [str(sample.id) for sample in samples])
            .execute()
            .data
        )
        by_signature = {str(row["signature_id"]): row["embedding"] for row in rows}
        return [
            sample.model_copy(
                update={
                    "embedding": by_signature[str(sample.id)],
                    "model_version": model_version,
                }
            )
            for sample in samples
            if str(sample.id) in by_signature
        ]

    def save_signature_embedding(
        self,
        owner_id: UUID,
        signature_id: UUID,
        model_version: str,
        embedding: list[float],
    ) -> None:
        self.client.table("signature_embeddings").upsert(
            {
                "owner_id": str(owner_id),
                "signature_id": str(signature_id),
                "model_version": model_version,
                "embedding": embedding,
            },
            on_conflict="signature_id,model_version",
        ).execute()

    def deactivate_signature(self, owner_id: UUID, signature_id: UUID) -> bool:
        return bool(
            self.client.table("signature_samples")
            .update({"is_active": False})
            .eq("id", str(signature_id))
            .execute()
            .data
        )

    def save_verification_profile(self, profile: VerificationProfile) -> VerificationProfile:
        payload = _json(profile)
        references = payload.pop("references")
        row = self.client.table("verification_profiles").insert(payload).execute().data[0]
        if references:
            self.client.table("profile_reference_samples").insert(
                [
                    {
                        "owner_id": str(profile.owner_id),
                        "profile_id": row["id"],
                        **reference,
                    }
                    for reference in references
                ]
            ).execute()
        row["references"] = references
        return VerificationProfile.model_validate(row)

    def get_verification_profile(
        self, owner_id: UUID, person_uuid: UUID, model_version: str
    ) -> VerificationProfile | None:
        rows = (
            self.client.table("verification_profiles")
            .select("*")
            .eq("person_uuid", str(person_uuid))
            .eq("model_version", model_version)
            .order("profile_version", desc=True)
            .limit(1)
            .execute()
            .data
        )
        if not rows:
            return None
        references = (
            self.client.table("profile_reference_samples")
            .select("signature_sample_id,quality_status,outlier_status")
            .eq("profile_id", rows[0]["id"])
            .execute()
            .data
        )
        rows[0]["references"] = [
            _json(ProfileReferenceSample.model_validate(reference)) for reference in references
        ]
        return VerificationProfile.model_validate(rows[0])

    def list_verification_profiles(self, owner_id: UUID) -> list[VerificationProfile]:
        rows = (
            self.client.table("verification_profiles")
            .select(
                "*,profile_reference_samples(signature_sample_id,quality_status,outlier_status)"
            )
            .order("created_at", desc=True)
            .execute()
            .data
        )
        current: dict[tuple[str, str], VerificationProfile] = {}
        for row in rows:
            key = (row["person_uuid"], row["model_version"])
            if key not in current:
                row["references"] = row.pop("profile_reference_samples", [])
                current[key] = VerificationProfile.model_validate(row)
        return list(current.values())

    def add_verification(self, record: VerificationRecord) -> VerificationRecord:
        row = self.client.table("verification_events").insert(_json(record)).execute().data[0]
        return VerificationRecord.model_validate(row)

    def list_verifications(self, owner_id: UUID) -> list[VerificationRecord]:
        rows = (
            self.client.table("verification_events")
            .select("*")
            .order("created_at", desc=True)
            .limit(500)
            .execute()
            .data
        )
        return [VerificationRecord.model_validate(row) for row in rows]

    def get_verification(self, owner_id: UUID, verification_id: UUID) -> VerificationRecord | None:
        rows = (
            self.client.table("verification_events")
            .select("*")
            .eq("id", str(verification_id))
            .limit(1)
            .execute()
            .data
        )
        return VerificationRecord.model_validate(rows[0]) if rows else None

    def add_feedback(self, feedback: Feedback) -> Feedback:
        row = self.client.table("feedback_submissions").insert(_json(feedback)).execute().data[0]
        return Feedback.model_validate(row)

    def list_feedback(self, owner_id: UUID) -> list[Feedback]:
        rows = (
            self.client.table("feedback_submissions")
            .select("*")
            .order("created_at", desc=True)
            .execute()
            .data
        )
        return [Feedback.model_validate(row) for row in rows]

    def review_feedback(self, owner_id: UUID, feedback: Feedback) -> Feedback:
        update = _json(feedback)
        row = (
            self.client.table("feedback_submissions")
            .update(update)
            .eq("id", str(feedback.id))
            .execute()
            .data[0]
        )
        self.client.table("feedback_reviews").insert(
            {
                "owner_id": str(owner_id),
                "feedback_id": str(feedback.id),
                "status": feedback.review_status,
                "reviewed_label": feedback.reviewed_label,
                "notes": feedback.review_notes,
            }
        ).execute()
        return Feedback.model_validate(row)


class SupabaseObjectStorage:
    def __init__(
        self,
        url: str,
        anon_key: str,
        access_token: str,
        bucket: str = "signatures",
    ) -> None:
        client = SyncStorageClient(
            url=f"{url.rstrip('/')}/storage/v1",
            headers={
                "apikey": anon_key,
                "Authorization": f"Bearer {access_token}",
            },
        )
        self.bucket = client.from_(bucket)

    def save(self, file: bytes, path: str, content_type: str) -> str:
        self.bucket.upload(path, file, {"content-type": content_type, "upsert": "false"})
        return path

    def load(self, path: str) -> bytes:
        return self.bucket.download(path)

    def signed_url(self, path: str, expires_in: int = 300) -> str:
        return self.bucket.create_signed_url(path, expires_in)["signedURL"]
