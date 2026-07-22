begin;

alter table public.verification_events
  drop constraint if exists verification_events_owner_id_idempotency_key_key;

create unique index if not exists verification_events_owner_idempotency_idx
  on public.verification_events(owner_id, idempotency_key)
  where idempotency_key is not null;

commit;

