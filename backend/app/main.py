from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from signature_mlops.backend.app.api import router
from signature_mlops.backend.app.config import get_settings
from signature_mlops.ml.src.embedding import FakeEmbeddingProvider, PyTorchEmbeddingProvider
from signature_mlops.ml.src.model import load_model, seed_everything

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    seed_everything(42)
    try:
        app.state.embedding_provider = PyTorchEmbeddingProvider(
            load_model(settings.model_path).model
        )
        app.state.model_loaded = True
    except Exception:
        if settings.environment == "production":
            raise
        app.state.embedding_provider = FakeEmbeddingProvider()
        app.state.model_loaded = False
    yield


app = FastAPI(title="Signature Verification API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router, prefix=settings.api_prefix)


@app.middleware("http")
async def request_id(request: Request, call_next):
    value = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    request.state.request_id = value
    response = await call_next(request)
    response.headers["X-Request-ID"] = value
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "code": "validation_error",
            "message": "Request validation failed.",
            "field_errors": exc.errors(),
            "request_id": request.state.request_id,
        },
    )


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "code": "internal_error",
            "message": "An unexpected error occurred.",
            "field_errors": [],
            "request_id": getattr(request.state, "request_id", None),
        },
    )
