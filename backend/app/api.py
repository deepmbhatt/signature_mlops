from __future__ import annotations

import logging
from uuid import UUID

from fastapi import APIRouter, Depends, File, Header, HTTPException, Query, UploadFile, status

from backend.app.application.services import (
    DashboardService,
    EnrollmentService,
    FeedbackService,
    NotFoundError,
    ValidationError,
    VerificationService,
)
from backend.app.config import Settings, get_settings
from backend.app.dependencies import embedding_provider, repository, storage
from backend.app.domain.models import FeedbackCreate, FeedbackReviewCreate, PersonCreate
from backend.app.domain.ports import ObjectStorage, SignatureRepository
from backend.app.infrastructure.auth import AuthContext, current_user

router = APIRouter()
logger = logging.getLogger(__name__)


def _translate(exc: Exception) -> HTTPException:
    if isinstance(exc, NotFoundError):
        return HTTPException(404, str(exc))
    if isinstance(exc, (ValidationError, ValueError)):
        return HTTPException(422, str(exc))
    logger.exception("Unhandled API request failure", exc_info=exc)
    return HTTPException(500, "The request could not be completed.")


async def _read_image(file: UploadFile, limit: int) -> tuple[bytes, str]:
    if file.content_type not in {"image/png", "image/jpeg"}:
        raise HTTPException(415, "Only PNG and JPEG images are supported.")
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(413, "Image exceeds the 5 MB limit.")
    return content, file.content_type


@router.get("/health")
def health(settings: Settings = Depends(get_settings)) -> dict:
    return {
        "status": "healthy",
        "ready": True,
        "model_version": settings.model_version,
        "environment": settings.environment,
    }


@router.get("/model-info")
def model_info(settings: Settings = Depends(get_settings)) -> dict:
    return {
        "model_version": settings.model_version,
        "architecture": "resnet18_siamese_triplet",
        "embedding_dimension": 128,
        "aggregation": "mean_top_k",
        "top_k": 3,
        "accept_threshold": settings.accept_threshold,
        "reject_threshold": settings.reject_threshold,
    }


@router.post("/persons", status_code=status.HTTP_201_CREATED)
def create_person(
    payload: PersonCreate,
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
    objects: ObjectStorage = Depends(storage),
    embeddings=Depends(embedding_provider),
):
    try:
        return EnrollmentService(repo, objects, embeddings).create_person(auth.user_id, payload)
    except Exception as exc:
        raise _translate(exc) from exc


@router.get("/persons")
def list_persons(
    auth: AuthContext = Depends(current_user), repo: SignatureRepository = Depends(repository)
):
    return {"items": repo.list_persons(auth.user_id)}


@router.get("/persons/{person_id}")
def get_person(
    person_id: UUID,
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
):
    person = repo.get_person(auth.user_id, person_id)
    if not person:
        raise HTTPException(404, "Person was not found.")
    return {"person": person, "signatures": repo.list_signatures(auth.user_id, person_id)}


@router.post("/persons/{person_id}/signatures", status_code=201)
async def upload_signature(
    person_id: UUID,
    file: UploadFile = File(...),
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
    objects: ObjectStorage = Depends(storage),
    embeddings=Depends(embedding_provider),
    settings: Settings = Depends(get_settings),
):
    content, content_type = await _read_image(file, settings.max_image_bytes)
    try:
        return EnrollmentService(repo, objects, embeddings).enroll(
            auth.user_id, person_id, content, content_type
        )
    except Exception as exc:
        raise _translate(exc) from exc


@router.patch("/signatures/{signature_id}")
def deactivate_signature(
    signature_id: UUID,
    active: bool = False,
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
):
    if active:
        raise HTTPException(422, "Reactivation is not supported in Phase 1.")
    if not repo.deactivate_signature(auth.user_id, signature_id):
        raise HTTPException(404, "Signature was not found.")
    return {"id": signature_id, "is_active": False}


@router.post("/enrollment/batches", status_code=202)
async def batch_enrollment(
    file: UploadFile = File(...),
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
    objects: ObjectStorage = Depends(storage),
    embeddings=Depends(embedding_provider),
    settings: Settings = Depends(get_settings),
):
    content = await file.read(settings.max_zip_bytes + 1)
    try:
        return EnrollmentService(repo, objects, embeddings).import_zip(auth.user_id, content)
    except Exception as exc:
        raise _translate(exc) from exc


@router.post("/verifications", status_code=201)
async def verify(
    person_id: UUID,
    file: UploadFile = File(...),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
    objects: ObjectStorage = Depends(storage),
    embeddings=Depends(embedding_provider),
    settings: Settings = Depends(get_settings),
):
    content, content_type = await _read_image(file, settings.max_image_bytes)
    try:
        return VerificationService(
            repo, objects, embeddings, settings.accept_threshold, settings.reject_threshold
        ).verify(auth.user_id, person_id, content, content_type)
    except Exception as exc:
        raise _translate(exc) from exc


@router.get("/verifications")
def verifications(
    limit: int = Query(50, ge=1, le=200),
    decision: str | None = None,
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
):
    items = repo.list_verifications(auth.user_id)
    if decision:
        items = [item for item in items if item.decision.value == decision]
    return {"items": items[:limit], "next_cursor": None}


@router.get("/verifications/{verification_id}")
def verification_detail(
    verification_id: UUID,
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
):
    record = repo.get_verification(auth.user_id, verification_id)
    if not record:
        raise HTTPException(404, "Verification was not found.")
    return record


@router.post("/verifications/{verification_id}/feedback", status_code=201)
def submit_feedback(
    verification_id: UUID,
    payload: FeedbackCreate,
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
):
    try:
        return FeedbackService(repo).submit(auth.user_id, verification_id, payload)
    except Exception as exc:
        raise _translate(exc) from exc


@router.get("/review-queue")
def review_queue(
    auth: AuthContext = Depends(current_user), repo: SignatureRepository = Depends(repository)
):
    return {
        "items": [
            item for item in repo.list_feedback(auth.user_id) if item.review_status == "pending"
        ]
    }


@router.patch("/feedback/{feedback_id}/review")
def review_feedback(
    feedback_id: UUID,
    payload: FeedbackReviewCreate,
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
):
    try:
        return FeedbackService(repo).review(auth.user_id, feedback_id, payload)
    except Exception as exc:
        raise _translate(exc) from exc


@router.get("/dashboard/summary")
def dashboard_summary(
    auth: AuthContext = Depends(current_user), repo: SignatureRepository = Depends(repository)
):
    return DashboardService(repo).summary(auth.user_id)


@router.get("/dashboard/performance")
def dashboard_performance(
    auth: AuthContext = Depends(current_user), repo: SignatureRepository = Depends(repository)
):
    return DashboardService(repo).performance(auth.user_id)


@router.get("/dashboard/drift")
def dashboard_drift(
    auth: AuthContext = Depends(current_user), repo: SignatureRepository = Depends(repository)
):
    return DashboardService(repo).drift(auth.user_id)
