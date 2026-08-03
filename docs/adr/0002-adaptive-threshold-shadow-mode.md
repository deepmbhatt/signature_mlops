# ADR 0002: User-adaptive thresholds begin in shadow mode

- Status: Accepted
- Date: 2026-08-03
- Scope: Phase 2A, Model V1

## Context

Model V1 uses one validated global accept/reject band. Genuine variability differs by
writer, but immediately replacing the production decision would make it impossible to
measure safety regressions from personalization.

## Decision

Keep Model V1 unchanged. Build immutable per-person profiles from active, quality-valid
reference embeddings for the active model version. Estimate genuine variability with
median and MAD, consider same-tenant cross-person impostor distances, bound the personal
candidate, and shrink it toward the validated global threshold.

Calculate global and adaptive decisions for every valid query. Store both. While
`ADAPTIVE_SHADOW_MODE=true`, return the global decision to the user. Verification
queries, raw feedback, and unreviewed feedback never recalibrate profiles.

Profiles are recalculated only after valid reference enrollment, reference deactivation,
an explicit administrator request, a model-version change, or an algorithm deployment.

## Consequences

- Phase 2A isolates threshold effects from encoder retraining.
- Low-evidence profiles safely fall back to the global threshold.
- Every live case can later be evaluated using the same query and reviewed label.
- Profile records are immutable and retain reference lineage.
- Promotion requires reviewed FAR, FRR, MCC, review-rate, and disagreement evidence.
- Model V2 remains a separate Phase 2B experiment with a four-way comparison.
