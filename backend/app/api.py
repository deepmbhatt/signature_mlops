from __future__ import annotations

import logging
from uuid import UUID

from fastapi import APIRouter, Depends, File, Header, HTTPException, Query, UploadFile, status

from backend.app.application.adaptive import (
    AdaptiveThresholdConfig,
    ProfileCalibrationService,
    RobustProfileCalibrator,
    ShrinkageThresholdStrategy,
)
from backend.app.application.services import (
    DashboardService,
    EnrollmentService,
    FeedbackService,
    NotFoundError,
    ReferenceReembeddingService,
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


def _adaptive_config(settings: Settings) -> AdaptiveThresholdConfig:
    return AdaptiveThresholdConfig(
        global_accept=settings.accept_threshold,
        global_reject=settings.reject_threshold,
        model_version=settings.model_version,
        minimum_references=settings.adaptive_minimum_references,
        shrinkage_c=settings.adaptive_shrinkage_c,
        mad_multiplier=settings.adaptive_mad_multiplier,
        false_accept_weight=settings.adaptive_false_accept_weight,
        minimum_accept_ratio=settings.adaptive_minimum_accept_ratio,
        maximum_accept_ratio=settings.adaptive_maximum_accept_ratio,
        maximum_reject_ratio=settings.adaptive_maximum_reject_ratio,
    )


def _profile_service(repo: SignatureRepository, settings: Settings) -> ProfileCalibrationService:
    config = _adaptive_config(settings)
    return ProfileCalibrationService(
        repo,
        RobustProfileCalibrator(config),
        settings.model_version,
    )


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
        "architecture": settings.model_architecture,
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


@router.get("/persons/{person_id}/verification-profile")
def verification_profile(
    person_id: UUID,
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
    settings: Settings = Depends(get_settings),
):
    if not repo.get_person(auth.user_id, person_id):
        raise HTTPException(404, "Person was not found.")
    profile = repo.get_verification_profile(auth.user_id, person_id, settings.model_version)
    if not profile:
        raise HTTPException(
            404,
            "No profile exists for the active model. Recalculate after enrolling references.",
        )
    return profile


@router.post("/persons/{person_id}/verification-profile/recalculate")
def recalculate_verification_profile(
    person_id: UUID,
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
    settings: Settings = Depends(get_settings),
):
    try:
        return _profile_service(repo, settings).recalculate(auth.user_id, person_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/persons/{person_id}/variability")
def signature_variability(
    person_id: UUID,
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
    settings: Settings = Depends(get_settings),
):
    if not repo.get_person(auth.user_id, person_id):
        raise HTTPException(404, "Person was not found.")
    profile = repo.get_verification_profile(auth.user_id, person_id, settings.model_version)
    if not profile:
        return {
            "status": "missing",
            "variability_level": "unknown",
            "outlier_count": 0,
            "profile": None,
        }
    global_accept = settings.accept_threshold
    ratio = profile.genuine_distance_median / global_accept if global_accept > 0 else 0.0
    level = "low" if ratio < 0.65 else "high" if ratio > 0.9 else "medium"
    return {
        "status": profile.status,
        "variability_level": level,
        "outlier_count": sum(
            reference.outlier_status == "statistical_outlier" for reference in profile.references
        ),
        "profile": profile,
    }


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
        return EnrollmentService(
            repo, objects, embeddings, _profile_service(repo, settings)
        ).enroll(auth.user_id, person_id, content, content_type)
    except Exception as exc:
        raise _translate(exc) from exc


@router.patch("/signatures/{signature_id}")
def deactivate_signature(
    signature_id: UUID,
    active: bool = False,
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
    settings: Settings = Depends(get_settings),
):
    if active:
        raise HTTPException(422, "Reference reactivation requires a new review.")
    sample = next(
        (
            sample
            for person in repo.list_persons(auth.user_id)
            for sample in repo.list_signatures(auth.user_id, person.id)
            if sample.id == signature_id
        ),
        None,
    )
    if sample is None or not repo.deactivate_signature(auth.user_id, signature_id):
        raise HTTPException(404, "Signature was not found.")
    if repo.list_signatures(auth.user_id, sample.person_uuid, active_only=True):
        _profile_service(repo, settings).recalculate(auth.user_id, sample.person_uuid)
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
        return EnrollmentService(
            repo, objects, embeddings, _profile_service(repo, settings)
        ).import_zip(auth.user_id, content)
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
            repo,
            objects,
            embeddings,
            settings.accept_threshold,
            settings.reject_threshold,
            ShrinkageThresholdStrategy(_adaptive_config(settings))
            if settings.adaptive_threshold_enabled
            else None,
            settings.model_version,
            settings.adaptive_shadow_mode,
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
    pending = [item for item in repo.list_feedback(auth.user_id) if item.review_status == "pending"]
    return {
        "items": [
            {
                **item.model_dump(mode="json"),
                "verification": repo.get_verification(auth.user_id, item.verification_id),
            }
            for item in pending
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
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
    settings: Settings = Depends(get_settings),
):
    return DashboardService(repo, settings.model_version).summary(auth.user_id)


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


@router.get("/dashboard/adaptive-thresholds")
def dashboard_adaptive_thresholds(
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
    settings: Settings = Depends(get_settings),
):
    result = DashboardService(repo).adaptive_thresholds(auth.user_id)
    result["global_threshold"] = settings.accept_threshold
    result["shadow_mode"] = settings.adaptive_shadow_mode
    return result


@router.get("/dashboard/threshold-comparison")
def dashboard_threshold_comparison(
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
    settings: Settings = Depends(get_settings),
):
    result = DashboardService(repo).threshold_comparison(auth.user_id)
    result["mode"] = "shadow" if settings.adaptive_shadow_mode else "adaptive_production"
    return result


@router.get("/dashboard/profile-quality")
def dashboard_profile_quality(
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
):
    return DashboardService(repo).profile_quality(auth.user_id)


@router.post("/models/{model_version}/reembed-references")
def reembed_model_references(
    model_version: str,
    confirm: bool = Query(False),
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
    objects: ObjectStorage = Depends(storage),
    embeddings=Depends(embedding_provider),
    settings: Settings = Depends(get_settings),
):
    if model_version != settings.model_version:
        raise HTTPException(409, "The requested version is not the loaded backend model.")
    if not confirm:
        raise HTTPException(409, "Set confirm=true to start idempotent reference re-embedding.")
    try:
        return ReferenceReembeddingService(
            repo,
            objects,
            embeddings,
            _profile_service(repo, settings),
        ).run(auth.user_id)
    except Exception as exc:
        raise _translate(exc) from exc


@router.get("/models/{model_version}/threshold-evaluation")
def model_threshold_evaluation(
    model_version: str,
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
    settings: Settings = Depends(get_settings),
):
    if model_version != settings.model_version:
        raise HTTPException(404, "No threshold evaluation exists for that model version.")
    comparison = DashboardService(repo).threshold_comparison(auth.user_id)
    return {
        "model_version": model_version,
        "evaluation_dataset": "approved_live_feedback",
        **comparison,
    }


@router.post("/verification-profiles/recalculate-eligible")
def recalculate_eligible_profiles(
    auth: AuthContext = Depends(current_user),
    repo: SignatureRepository = Depends(repository),
    settings: Settings = Depends(get_settings),
):
    service = _profile_service(repo, settings)
    recalculated = []
    skipped = []
    for person in repo.list_persons(auth.user_id):
        if not repo.list_signatures(auth.user_id, person.id, active_only=True):
            skipped.append({"person_uuid": str(person.id), "reason": "no_active_references"})
            continue
        try:
            profile = service.recalculate(auth.user_id, person.id)
            recalculated.append(
                {
                    "person_uuid": str(person.id),
                    "profile_version": profile.profile_version,
                    "status": profile.status,
                }
            )
        except ValueError as exc:
            skipped.append({"person_uuid": str(person.id), "reason": str(exc)})
    return {
        "recalculated_count": len(recalculated),
        "skipped_count": len(skipped),
        "recalculated": recalculated,
        "skipped": skipped,
    }
