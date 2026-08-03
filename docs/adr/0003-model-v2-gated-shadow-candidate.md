# ADR 0003: Model V2 is a gated, version-isolated shadow candidate

- Status: Accepted
- Date: 2026-08-03
- Scope: Phase 2B, Model V2

## Context

Phase 2B changes the encoder after Phase 2A changed threshold selection. Activating a newly
trained checkpoint immediately would confound the four-way experiment and could compare V2
query embeddings with V1 reference embeddings. Training success also says nothing about
external generalization, operational FAR, or rollback integrity.

## Decision

Model V2 starts from the reproducible V1 checkpoint and is trained with the configured
dynamic metric objective on writer-disjoint Dataset A splits. Validation selects the
candidate; test writers are never used for optimization.

Each encoder receives its own independently calibrated global thresholds. Both encoders are
then evaluated under global and adaptive thresholding on repeated leakage-safe enrollment
trials. The same protocol is repeated on external Dataset B, whose calibration and test
writers must be disjoint.

A candidate may advance only to `approved_for_shadow_reembedding` after the automated
release gate validates artifact checksums, all four configurations, required finite metrics,
FAR/review budgets, balanced-accuracy non-regression, external evaluation, and a valid V1
rollback manifest.

Reference embeddings are keyed by signature and model version. V2 re-embedding is explicit,
owner-scoped, and idempotent. Verification and profile calibration load only embeddings for
the configured active model. Absence of a matching embedding is a controlled error; falling
back to another model's vector is forbidden.

V2 initially runs with adaptive thresholding in shadow mode. Promotion to adaptive production
remains a separate reviewed-live-evidence decision.

## Consequences

- Threshold-only and encoder effects remain measurable through the four-way comparison.
- Training cannot silently promote a model.
- V1 and V2 artifacts, embeddings, profiles, and events remain independently reproducible.
- External Dataset B leakage stops evaluation before metrics are produced.
- Re-embedding may be retried safely after partial storage failures.
- A model switch requires migration 0004 and completed reference re-embedding.
- Rollback changes Render model/version/threshold configuration without deleting evidence.
- Missing Dataset A or Dataset B keeps Phase 2B scientifically incomplete.
