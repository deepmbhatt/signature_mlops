# Phase 2 acceptance and release gates

## Phase 2A scope

Phase 2A changes thresholding only. The active encoder remains Model V1. The production
decision remains global until the shadow release gate passes.

## Implemented engineering controls

- Versioned per-person verification profiles.
- Active-model-only reference filtering.
- Robust median/MAD variability statistics.
- Impostor-aware, FAR-weighted personal candidate selection.
- Configured lower/upper safety bounds.
- Evidence-based shrinkage toward global thresholds.
- Confidence-dependent review-band width.
- Global fallback for fewer than three active references.
- Reference quality warnings and statistical outlier flags without automatic deletion.
- Normalized distance with epsilon protection.
- Automatic recalculation after valid enrollment and deactivation.
- Explicit administrator recalculation endpoint.
- Immutable profile/reference lineage in Supabase with owner RLS.
- Global and adaptive decisions stored on the same verification event.
- Shadow-mode comparison dashboard using approved reviewed evidence only.
- Rollback through `ADAPTIVE_THRESHOLD_ENABLED=false` or
  `ADAPTIVE_SHADOW_MODE=true`.

## Phase 2A release gate

Do not set `ADAPTIVE_SHADOW_MODE=false` until all conditions are met:

- The database migration has been applied and all eligible users are recalibrated.
- Validation uses writer-disjoint enrollment and held-out query sets.
- Enrollment-count experiments cover 3, 5, 7, 10, and all references.
- Adaptive FAR does not exceed the approved safety budget.
- Adaptive false accepts do not materially increase versus global.
- FRR improvement is measured with confidence intervals.
- Review rate and disagreement rate are documented by confidence and reference count.
- Low-confidence profiles show safe fallback behavior.
- Rollback is tested in staging.
- The threshold algorithm/configuration is versioned in the release report.

## Phase 2B research gate

Model V2 work begins only after the Phase 2A threshold-only report is frozen. Required
outputs are:

- Reproducible writer-disjoint training manifest.
- Dynamic-loss ablation experiments.
- Frozen Model V2 artifact and embedding version.
- New global calibration and new per-person profiles.
- External Dataset B evaluation without enrollment/query leakage.
- Four-way comparison: V1/global, V1/adaptive, V2/global, V2/adaptive.
- Model registry entry and tested rollback to Model V1.
- V1-initialized dynamic-loss candidate training with controlled hard-negative mining.
- Independent global calibration for V1 and V2.
- Repeated 3/5/7/10/all-available-minus-one enrollment experiments.
- Stratified metrics and global/adaptive disagreement evidence.
- Checksum-enforced Dataset A/Dataset B shadow-release gate.
- Versioned reference embeddings with no cross-model fallback.
- Idempotent owner-scoped V2 reference re-embedding and profile regeneration.

Engineering status: implemented. Scientific status: blocked until Dataset A images and an
external Dataset B are supplied, trained, evaluated, and accepted by the release gate.

Phase 2 is not scientifically complete until the Phase 2B and Dataset B gates are met.
The operational sequence is defined in `docs/requirements/phase2b_runbook.md`; evidence
should be recorded with `docs/requirements/phase2b_report_template.md`.
