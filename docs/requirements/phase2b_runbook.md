# Phase 2B runbook: Model V2 dynamic-loss experiment

## Current status

The engineering pipeline is implemented and tested. A scientific Model V2 artifact has not
been produced in this checkout because all 2,640 images referenced by the writer-disjoint
CEDAR CSV manifests are absent. External Dataset B is also absent. Do not substitute the
small local custom image folder or publish invented metrics.

Phase 2B is complete only after the data, training, internal four-way evaluation, external
evaluation, release gate, versioned re-embedding, and shadow observation steps below pass.

## 1. Freeze Phase 2A evidence

Before retraining, export and retain the Phase 2A report, configuration, reviewed denominator,
and Git commit. This keeps the threshold-only experiment independent from encoder retraining.

## 2. Restore Dataset A

Place the CEDAR image tree at the repository root so every path in these manifests resolves:

- `artifacts/train_genuine.csv`
- `artifacts/train_forged.csv`
- `artifacts/val_genuine.csv`
- `artifacts/val_forged.csv`
- `artifacts/test_genuine.csv`
- `artifacts/test_forged.csv`

The expected split has 38 train writers, 8 validation writers, and 9 test writers. Writers
must remain disjoint. Do not regenerate the split after seeing test results.

Run the fail-fast check:

```bash
python -m ml.src.train_v2 --config ml/configs/model_v2.yaml --validate-only
```

Expected result: a JSON split report and exit code 0. Missing files or writer overlap must
stop the run before a checkpoint is created.

## 3. Run dynamic-loss ablations

Run the same data split, seed, optimizer, and episode budget for each controlled variant:

```bash
python -m ml.src.train_v2 --config ml/configs/ablations/model_v2_no_hard_positive.yaml
python -m ml.src.train_v2 --config ml/configs/ablations/model_v2_no_hard_negative.yaml
python -m ml.src.train_v2 --config ml/configs/ablations/model_v2_static_weights.yaml
```

Compare the ablations and full objective using validation evidence only. Record every
manifest and history file in `docs/requirements/phase2b_report_template.md`. Do not choose
the final loss configuration after viewing Dataset A test or Dataset B results.

## 4. Train the candidate

Use a dedicated GPU environment, record the CUDA/PyTorch versions, and keep the YAML file
with the result.

```bash
python -m ml.src.train_v2 --config ml/configs/model_v2.yaml
```

The training pipeline:

- initializes the ResNet-18 Siamese encoder from the frozen V1 checkpoint;
- samples writer-balanced anchor/positive episodes;
- mixes skilled and random impostor candidates;
- mines the closest candidate negative in each episode;
- dynamically weights hard-positive and hard-negative losses after warmup;
- applies a variance anti-collapse regularizer, AdamW, and gradient clipping;
- selects the candidate only on validation loss; and
- never uses test writers for optimization or checkpoint selection.

Expected candidate outputs:

- `ml/artifacts/model_v2_candidate.pt`
- `ml/artifacts/model_v2_training_history.json`
- `ml/artifacts/model_v2_manifest.json`

The manifest remains `candidate_requires_four_way_evaluation`; training alone does not
authorize deployment.

## 5. Run Dataset A four-way evaluation

The validation writers independently calibrate a global accept/reject band for each encoder.
The test writers are then evaluated with repeated enrollment/held-out splits for 3, 5, 7,
10, and all-available-minus-one references.

```bash
python -m ml.src.evaluate_v2 --config ml/configs/evaluation_v2.yaml
```

Expected outputs:

- `ml/artifacts/model_v2_four_way_summary.json`
- `ml/artifacts/model_v2_four_way_trials.csv`

The report contains V1/global, V1/adaptive, V2/global, and V2/adaptive results; raw and
normalized scores; accuracy, balanced accuracy, MCC, FAR, FRR, EER, ROC AUC, review rate,
false accepts/rejects, inference time; and breakdowns by writer, reference plan, profile
confidence, and global/adaptive disagreement.

## 6. Prepare and evaluate external Dataset B

Dataset B must not be used for V2 training. Create four CSVs with the same columns as Dataset
A and place images under `datasets/dataset_b/`:

```text
datasets/dataset_b/calibration_genuine.csv
datasets/dataset_b/calibration_forged.csv
datasets/dataset_b/test_genuine.csv
datasets/dataset_b/test_forged.csv
datasets/dataset_b/<image files>
```

Calibration and test writer identities must be disjoint. Enrollment references come only
from each test writer's genuine enrollment subset; held-out genuine and forged queries
cannot influence profiles.

```bash
python -m ml.src.evaluate_v2 --config ml/configs/evaluation_dataset_b.yaml
```

Expected outputs:

- `ml/artifacts/dataset_b_four_way_summary.json`
- `ml/artifacts/dataset_b_four_way_trials.csv`

## 7. Gate the candidate for shadow re-embedding

The gate verifies checkpoint and rollback checksums, exact four-way report topology, finite
required metrics, both datasets, maximum FAR, maximum review rate, and balanced-accuracy
non-regression.

```bash
python -m ml.src.release_v2 \
  --candidate-manifest ml/artifacts/model_v2_manifest.json \
  --dataset-a-report ml/artifacts/model_v2_four_way_summary.json \
  --dataset-b-report ml/artifacts/dataset_b_four_way_summary.json
```

The output `ml/artifacts/model_v2_shadow_release.json` authorizes only controlled shadow
re-embedding. It does not authorize adaptive production decisions.

Record the complete approved JSON in the owner-scoped `model_versions.artifact_manifest`
row for version `2.0.0` with `is_active=false`. Keep the V1 registry row active until V2
reference re-embedding, profile generation, health checks, and the staging smoke test pass.

## 8. Apply the production data migration

Apply `database/migrations/0004_versioned_model_embeddings.sql` in Supabase after migrations
0001-0003. It backfills V1 embeddings and maintains one immutable logical embedding slot per
signature and model version. Confirm RLS remains enabled on `signature_embeddings`.

## 9. Deploy V2 in shadow mode

Keep the V1 deployment available for rollback. On Render set values from the approved
artifacts, not provisional defaults:

```text
MODEL_PATH=/app/model/model_v2_candidate.pt
MODEL_VERSION=2.0.0
MODEL_ARCHITECTURE=resnet18_siamese_dynamic_metric
ACCEPT_THRESHOLD=<V2 validated global accept threshold>
REJECT_THRESHOLD=<V2 validated global reject threshold>
ADAPTIVE_THRESHOLD_ENABLED=true
ADAPTIVE_SHADOW_MODE=true
```

After the new health endpoint reports Model V2, re-embed the signed-in owner's active
references explicitly:

```bash
curl -X POST \
  -H "Authorization: Bearer <user-access-token>" \
  "https://<render-host>/api/v1/models/2.0.0/reembed-references?confirm=true"
```

The operation is idempotent. It stores V2 embeddings separately, preserves V1 embeddings,
and recalculates V2 profiles only when all active references for a person were embedded.
Resolve every returned failure before online verification.

## 10. Online shadow checks

Verify the following with good and bad images:

- health and model-info report version 2.0.0 and the dynamic-metric architecture;
- V2 verification never uses a V1 embedding;
- invalid/noisy images return a controlled 422/invalid-input result;
- valid queries store global and adaptive decisions together;
- the user-facing decision remains global while shadow mode is true;
- profile model version, reference count, checksum lineage, and inference time are present;
- disagreement, FAR, FRR, review rate, confidence, and reference-count segments accumulate;
- verification queries and raw/unreviewed feedback never recalculate a profile.

Do not set `ADAPTIVE_SHADOW_MODE=false` until reviewed live evidence satisfies
`docs/requirements/phase2_acceptance.md`.

## 11. Rollback

Rollback is configuration-only because V1 artifacts and V1 reference embeddings are retained:

```text
MODEL_PATH=/app/model/best_triplet_model.pt
MODEL_VERSION=1.0.0
MODEL_ARCHITECTURE=resnet18_siamese_triplet
ACCEPT_THRESHOLD=<validated V1 accept threshold>
REJECT_THRESHOLD=<validated V1 reject threshold>
ADAPTIVE_SHADOW_MODE=true
```

Redeploy, confirm `/api/v1/health` and `/api/v1/model-info`, then run a known staging
verification. Never delete V2 embeddings, profiles, trials, or verification events during
rollback; they are audit evidence.
