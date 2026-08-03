begin;

insert into public.signature_embeddings (
  owner_id,
  signature_id,
  model_version,
  embedding
)
select
  owner_id,
  id,
  model_version,
  embedding
from public.signature_samples
on conflict (signature_id, model_version) do nothing;

create or replace function public.mirror_signature_embedding()
returns trigger
language plpgsql
set search_path = public
as $$
begin
  insert into public.signature_embeddings (
    owner_id,
    signature_id,
    model_version,
    embedding
  )
  values (
    new.owner_id,
    new.id,
    new.model_version,
    new.embedding
  )
  on conflict (signature_id, model_version)
  do update set embedding = excluded.embedding;
  return new;
end;
$$;

drop trigger if exists mirror_signature_embedding_after_write
  on public.signature_samples;

create trigger mirror_signature_embedding_after_write
after insert or update of embedding, model_version
on public.signature_samples
for each row
execute function public.mirror_signature_embedding();

create index if not exists signature_embeddings_owner_model_idx
  on public.signature_embeddings(owner_id, model_version, signature_id);

commit;
