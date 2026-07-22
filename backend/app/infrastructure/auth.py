from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

import jwt
from fastapi import Depends, Header, HTTPException, status
from jwt import PyJWKClient

from signature_mlops.backend.app.config import Settings, get_settings

DEV_USER_ID = UUID("00000000-0000-4000-8000-000000000001")


@dataclass(frozen=True)
class AuthContext:
    user_id: UUID
    token: str


def current_user(
    authorization: str | None = Header(default=None), settings: Settings = Depends(get_settings)
) -> AuthContext:
    if settings.dev_auth_bypass and not authorization:
        return AuthContext(DEV_USER_ID, "development-token")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "A valid bearer token is required.")
    token = authorization.removeprefix("Bearer ").strip()
    try:
        key = PyJWKClient(
            f"{settings.supabase_url}/auth/v1/.well-known/jwks.json"
        ).get_signing_key_from_jwt(token)
        payload = jwt.decode(
            token, key.key, algorithms=["RS256", "ES256"], audience=settings.supabase_jwt_audience
        )
        return AuthContext(UUID(payload["sub"]), token)
    except Exception as exc:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "The session is invalid or expired."
        ) from exc
