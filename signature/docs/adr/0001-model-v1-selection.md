# ADR 0001: Model V1 checkpoint selection

## Decision

Use `best_triplet_model.pt` as the Phase 1 deployment baseline. It has the
ResNet-18 Siamese architecture expected by the extracted inference package,
128-dimensional normalized embeddings, and enrollment-verification metadata.

The writer-normalized checkpoint is retained as research material. Its decision
depends on per-writer score statistics and therefore is not compatible with the
locked Phase 1 mean-nearest-three strategy without changing model behavior.

## Release consequence

The existing triplet evaluation reports FAR/FRR around 6.5% at its EER operating
point. The requested FAR ≤ 1% and FRR ≤ 5% two-threshold gate must be recalibrated
against enrollment-style, writer-disjoint validation distances. Public release
is blocked if no ordered review band satisfies both targets. Provisional runtime
thresholds exist only to support integration and external evidence collection.

