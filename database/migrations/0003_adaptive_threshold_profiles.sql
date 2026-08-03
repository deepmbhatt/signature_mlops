begin;

alter table public.signature_samples
  add column if not exists model_version text not null default '1.0.0';

create table if not exists public.verification_profiles (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade,
  person_uuid uuid not null references public.persons(id) on delete cascade,
  model_version text not null,
  profile_version integer not null check (profile_version > 0),
  reference_count integer not null check (reference_count > 0),
  pair_count integer not null check (pair_count >= 0),
  reference_hash text not null,
  genuine_distance_median double precision not null,
  genuine_distance_mad double precision not null check (genuine_distance_mad >= 0),
  genuine_distance_mean double precision not null,
  genuine_distance_std double precision not null check (genuine_distance_std >= 0),
  maximum_reliable_genuine_distance double precision not null,
  reference_centroid jsonb not null,
  accept_threshold double precision not null,
  reject_threshold double precision not null,
  personal_threshold double precision not null,
  global_threshold double precision not null,
  personalization_weight double precision not null
    check (personalization_weight between 0 and 1),
  confidence_level text not null
    check (confidence_level in ('fallback','low','medium','high')),
  threshold_method text not null,
  status text not null
    check (status in ('ready','insufficient_references','invalid_model')),
  impostor_distance_count integer not null default 0 check (impostor_distance_count >= 0),
  created_at timestamptz not null default now(),
  check (accept_threshold < reject_threshold),
  unique (owner_id, person_uuid, model_version, profile_version)
);

create table if not exists public.profile_reference_samples (
  owner_id uuid not null references auth.users(id) on delete cascade,
  profile_id uuid not null references public.verification_profiles(id) on delete cascade,
  signature_sample_id uuid not null references public.signature_samples(id),
  quality_status text not null
    check (quality_status in ('valid','quality_warning','inactive')),
  outlier_status text not null
    check (outlier_status in ('inlier','statistical_outlier')),
  primary key (profile_id, signature_sample_id)
);

create table if not exists public.threshold_evaluations (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade,
  model_version text not null,
  evaluation_dataset text not null,
  threshold_method text not null,
  accuracy double precision,
  balanced_accuracy double precision,
  mcc double precision,
  far double precision,
  frr double precision,
  eer double precision,
  review_rate double precision,
  false_accepts integer not null default 0,
  false_rejects integer not null default 0,
  average_inference_time_ms double precision,
  created_at timestamptz not null default now()
);

alter table public.verification_events
  add column if not exists normalized_distance double precision,
  add column if not exists profile_version integer,
  add column if not exists threshold_source text not null default 'global_fallback',
  add column if not exists personalization_weight double precision not null default 0,
  add column if not exists profile_confidence text not null default 'fallback',
  add column if not exists profile_reference_count integer not null default 0,
  add column if not exists global_threshold_decision text,
  add column if not exists adaptive_threshold_decision text;

alter table public.verification_profiles enable row level security;
alter table public.profile_reference_samples enable row level security;
alter table public.threshold_evaluations enable row level security;

drop policy if exists verification_profiles_owner_select on public.verification_profiles;
drop policy if exists verification_profiles_owner_insert on public.verification_profiles;
create policy verification_profiles_owner_select
on public.verification_profiles for select to authenticated
using ((select auth.uid()) = owner_id);
create policy verification_profiles_owner_insert
on public.verification_profiles for insert to authenticated
with check ((select auth.uid()) = owner_id);

drop policy if exists profile_reference_samples_owner_select on public.profile_reference_samples;
drop policy if exists profile_reference_samples_owner_insert on public.profile_reference_samples;
create policy profile_reference_samples_owner_select
on public.profile_reference_samples for select to authenticated
using ((select auth.uid()) = owner_id);
create policy profile_reference_samples_owner_insert
on public.profile_reference_samples for insert to authenticated
with check (
  (select auth.uid()) = owner_id
  and exists (
    select 1
    from public.verification_profiles profile
    where profile.id = profile_reference_samples.profile_id
      and profile.owner_id = (select auth.uid())
  )
  and exists (
    select 1
    from public.signature_samples sample
    where sample.id = profile_reference_samples.signature_sample_id
      and sample.owner_id = (select auth.uid())
  )
);

drop policy if exists threshold_evaluations_owner_all on public.threshold_evaluations;
create policy threshold_evaluations_owner_all
on public.threshold_evaluations for all to authenticated
using ((select auth.uid()) = owner_id)
with check ((select auth.uid()) = owner_id);

create index if not exists verification_profiles_current_idx
  on public.verification_profiles(owner_id, person_uuid, model_version, profile_version desc);
create index if not exists profile_reference_outlier_idx
  on public.profile_reference_samples(owner_id, outlier_status);
create index if not exists threshold_evaluations_model_idx
  on public.threshold_evaluations(owner_id, model_version, created_at desc);

commit;
