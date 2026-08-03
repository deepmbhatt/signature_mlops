from backend.app.infrastructure import supabase as supabase_adapter


def test_storage_client_forwards_caller_jwt(monkeypatch) -> None:
    captured: dict = {}

    class FakeBucket:
        def upload(self, path, file, options):
            captured["upload"] = (path, file, options)

    class FakeStorageClient:
        def __init__(self, *, url, headers):
            captured["url"] = url
            captured["headers"] = headers

        def from_(self, bucket):
            captured["bucket"] = bucket
            return FakeBucket()

    monkeypatch.setattr(supabase_adapter, "SyncStorageClient", FakeStorageClient)

    storage = supabase_adapter.SupabaseObjectStorage(
        "https://project.supabase.co/",
        "anon-key",
        "signed-in-user-jwt",
    )
    storage.save(b"image", "user-id/references/sample/original", "image/png")

    assert captured["url"] == "https://project.supabase.co/storage/v1"
    assert captured["headers"] == {
        "apikey": "anon-key",
        "Authorization": "Bearer signed-in-user-jwt",
    }
    assert captured["bucket"] == "signatures"
    assert captured["upload"] == (
        "user-id/references/sample/original",
        b"image",
        {"content-type": "image/png", "upsert": "false"},
    )
