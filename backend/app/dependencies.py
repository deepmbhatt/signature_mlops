from fastapi import Depends, Request

from signature_mlops.backend.app.config import Settings, get_settings
from signature_mlops.backend.app.domain.ports import ObjectStorage, SignatureRepository
from signature_mlops.backend.app.infrastructure.auth import AuthContext, current_user
from signature_mlops.backend.app.infrastructure.memory import InMemoryObjectStorage, InMemoryRepository
from signature_mlops.backend.app.infrastructure.supabase import SupabaseObjectStorage, SupabaseRepository

memory_repository = InMemoryRepository()
memory_storage = InMemoryObjectStorage()


def repository(
    auth: AuthContext = Depends(current_user), settings: Settings = Depends(get_settings)
) -> SignatureRepository:
    if not settings.supabase_url or settings.dev_auth_bypass and auth.token == "development-token":
        return memory_repository
    return SupabaseRepository(settings.supabase_url, settings.supabase_anon_key, auth.token)


def storage(repo: SignatureRepository = Depends(repository)) -> ObjectStorage:
    if isinstance(repo, SupabaseRepository):
        return SupabaseObjectStorage(repo.client)
    return memory_storage


def embedding_provider(request: Request):
    return request.app.state.embedding_provider
