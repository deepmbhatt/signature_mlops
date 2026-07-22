begin;

create extension if not exists pgcrypto;

create table public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  display_name text,
  created_at timestamptz not null default now()
);

create table public.persons (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade,
  person_id text not null check (person_id ~ '^[A-Za-z0-9._-]+$'),
  display_name text not null,
  active_reference_count integer not null default 0,
  created_at timestamptz not null default now(),
  unique (owner_id, person_id)
);

create table public.upload_batches (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade,
  source_path text not null,
  content_hash text not null,
  status text not null check (status in ('queued','processing','completed','failed')),
  accepted integer not null default 0,
  rejected integer not null default 0,
  errors jsonb not null default '[]',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (owner_id, content_hash)
);

create table public.signature_samples (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade,
  person_uuid uuid not null references public.persons(id) on delete cascade,
  original_path text not null,
  processed_path text not null,
  content_hash text not null,
  quality_features jsonb not null,
  embedding jsonb not null,
  is_active boolean not null default true,
  created_at timestamptz not null default now(),
  unique (owner_id, content_hash)
);

create table public.signature_embeddings (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade,
  signature_id uuid not null references public.signature_samples(id) on delete cascade,
  model_version text not null,
  embedding jsonb not null,
  created_at timestamptz not null default now(),
  unique (signature_id, model_version)
);

create table public.model_versions (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade,
  version text not null,
  artifact_manifest jsonb not null,
  is_active boolean not null default false,
  created_at timestamptz not null default now(),
  unique (owner_id, version)
);

create table public.verification_events (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade,
  person_uuid uuid not null references public.persons(id) on delete cascade,
  query_original_path text,
  query_processed_path text,
  decision text not null check (decision in ('likely_match','review_required','no_match','invalid_input')),
  similarity_score double precision,
  raw_distance double precision,
  accept_threshold double precision not null,
  reject_threshold double precision not null,
  reference_count integer not null,
  quality_status text not null,
  quality_features jsonb not null,
  preprocessing_time_ms double precision not null default 0,
  embedding_time_ms double precision not null default 0,
  comparison_time_ms double precision not null default 0,
  inference_time_ms double precision not null default 0,
  total_request_time_ms double precision not null default 0,
  model_version text not null,
  model_config_snapshot jsonb not null,
  reference_scores jsonb not null default '[]',
  idempotency_key text,
  created_at timestamptz not null default now(),
  unique nulls not distinct (owner_id, idempotency_key)
);

create table public.verification_reference_scores (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade,
  verification_id uuid not null references public.verification_events(id) on delete cascade,
  signature_id uuid not null references public.signature_samples(id),
  distance double precision not null,
  rank integer not null,
  created_at timestamptz not null default now()
);

create table public.feedback_submissions (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade,
  verification_id uuid not null references public.verification_events(id) on delete cascade,
  correctness text not null check (correctness in ('correct','incorrect','unsure')),
  actual_label text not null check (actual_label in ('genuine','forged','unknown')),
  notes text,
  review_status text not null default 'pending' check (review_status in ('pending','approved','rejected')),
  reviewed_label text check (reviewed_label in ('genuine','forged','unknown')),
  review_notes text,
  reviewed_at timestamptz,
  created_at timestamptz not null default now(),
  unique (owner_id, verification_id)
);

create table public.feedback_reviews (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade,
  feedback_id uuid not null references public.feedback_submissions(id) on delete cascade,
  status text not null check (status in ('approved','rejected')),
  reviewed_label text not null check (reviewed_label in ('genuine','forged','unknown')),
  notes text,
  created_at timestamptz not null default now()
);

create table public.drift_reports (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade,
  model_version text not null,
  status text not null check (status in ('stable','warning','significant_drift','insufficient_data')),
  sample_size integer not null,
  window_size integer not null,
  metrics jsonb not null,
  created_at timestamptz not null default now()
);

create table public.audit_logs (
  id bigint generated always as identity primary key,
  owner_id uuid not null references auth.users(id) on delete cascade,
  action text not null,
  resource_type text not null,
  resource_id text,
  request_id text,
  details jsonb not null default '{}',
  created_at timestamptz not null default now()
);

create index persons_owner_idx on public.persons(owner_id, created_at desc);
create index signatures_person_idx on public.signature_samples(owner_id, person_uuid, is_active);
create index verifications_owner_time_idx on public.verification_events(owner_id, created_at desc);
create index feedback_review_idx on public.feedback_submissions(owner_id, review_status, created_at desc);

alter table public.profiles enable row level security;
alter table public.persons enable row level security;
alter table public.upload_batches enable row level security;
alter table public.signature_samples enable row level security;
alter table public.signature_embeddings enable row level security;
alter table public.model_versions enable row level security;
alter table public.verification_events enable row level security;
alter table public.verification_reference_scores enable row level security;
alter table public.feedback_submissions enable row level security;
alter table public.feedback_reviews enable row level security;
alter table public.drift_reports enable row level security;
alter table public.audit_logs enable row level security;

create policy profiles_owner_all on public.profiles for all to authenticated using ((select auth.uid()) = id) with check ((select auth.uid()) = id);

do $$
declare table_name text;
begin
  foreach table_name in array array['persons','upload_batches','signature_samples','signature_embeddings','model_versions','verification_events','verification_reference_scores','feedback_submissions','feedback_reviews','drift_reports','audit_logs']
  loop
    execute format('create policy %I_owner_all on public.%I for all to authenticated using ((select auth.uid()) = owner_id) with check ((select auth.uid()) = owner_id)', table_name, table_name);
  end loop;
end $$;

insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('signatures', 'signatures', false, 52428800, array['image/png','image/jpeg','application/zip','text/csv'])
on conflict (id) do update set public = false;

create policy signature_objects_select on storage.objects for select to authenticated
using (bucket_id = 'signatures' and (storage.foldername(name))[1] = (select auth.uid())::text);
create policy signature_objects_insert on storage.objects for insert to authenticated
with check (bucket_id = 'signatures' and (storage.foldername(name))[1] = (select auth.uid())::text);
create policy signature_objects_update on storage.objects for update to authenticated
using (bucket_id = 'signatures' and (storage.foldername(name))[1] = (select auth.uid())::text)
with check (bucket_id = 'signatures' and (storage.foldername(name))[1] = (select auth.uid())::text);

commit;

