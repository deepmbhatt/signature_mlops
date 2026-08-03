from __future__ import annotations

from uuid import UUID

from storage3 import SyncStorageClient
from supabase import Client, ClientOptions, create_client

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

    def deactivate_signature(self, owner_id: UUID, signature_id: UUID) -> bool:
        return bool(
            self.client.table("signature_samples")
            .update({"is_active": False})
            .eq("id", str(signature_id))
            .execute()
            .data
        )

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

    def signed_url(self, path: str, expires_in: int = 300) -> str:
        return self.bucket.create_signed_url(path, expires_in)["signedURL"]
