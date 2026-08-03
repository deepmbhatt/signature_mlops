from fastapi import Depends, Request

from backend.app.config import Settings, get_settings
from backend.app.domain.ports import ObjectStorage, SignatureRepository
from backend.app.infrastructure.auth import AuthContext, current_user
from backend.app.infrastructure.memory import InMemoryObjectStorage, InMemoryRepository
from backend.app.infrastructure.supabase import SupabaseObjectStorage, SupabaseRepository

memory_repository = InMemoryRepository()
memory_storage = InMemoryObjectStorage()


def repository(
    auth: AuthContext = Depends(current_user), settings: Settings = Depends(get_settings)
) -> SignatureRepository:
    if not settings.supabase_url or settings.dev_auth_bypass and auth.token == "development-token":
        return memory_repository
    return SupabaseRepository(settings.supabase_url, settings.supabase_anon_key, auth.token)


def storage(
    auth: AuthContext = Depends(current_user),
    settings: Settings = Depends(get_settings),
    repo: SignatureRepository = Depends(repository),
) -> ObjectStorage:
    if isinstance(repo, SupabaseRepository):
        return SupabaseObjectStorage(
            settings.supabase_url,
            settings.supabase_anon_key,
            auth.token,
        )
    return memory_storage


def embedding_provider(request: Request):
    return request.app.state.embedding_provider
