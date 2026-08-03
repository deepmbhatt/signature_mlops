# Phase 2B experiment report

## Reproducibility

- Phase 2A frozen report/commit:
- Phase 2B commit:
- Dataset A version/checksum:
- Dataset B name/version/license:
- Split-manifest checksums:
- Training configuration:
- Random seed:
- Python/PyTorch/CUDA/GPU:
- V1 manifest/checkpoint checksum:
- V2 manifest/checkpoint checksum:
- Training duration:
- Best validation epoch/loss:

## Dynamic-loss experiment

Document the fixed V1 initialization and each ablation:

| Run | Metric loss | Hard positive | Hard negative | Regularizer | Dynamic schedule | Validation loss | Decision |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| V1 baseline | | | | | | | |
| V2 full | | | | | | | |
| Without hard-positive term | | | | | | | |
| Without hard-negative term | | | | | | | |
| Without dynamic schedule | | | | | | | |

State the selection rule before reporting test results.

## Dataset A four-way results

| Configuration | Accuracy | Balanced accuracy | MCC | FAR | FRR | EER | ROC AUC | Review rate | False accepts | False rejects | Mean inference ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 + global | | | | | | | | | | | |
| V1 + adaptive | | | | | | | | | | | |
| V2 + global | | | | | | | | | | | |
| V2 + adaptive | | | | | | | | | | | |

Add results by 3, 5, 7, 10, and all-available-minus-one references; profile confidence;
writer variability; and global/adaptive disagreement. Report reviewed denominators and
decisive coverage wherever a review band is used.

## External Dataset B four-way results

| Configuration | Accuracy | Balanced accuracy | MCC | FAR | FRR | EER | ROC AUC | Review rate | False accepts | False rejects | Mean inference ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 + global | | | | | | | | | | | |
| V1 + adaptive | | | | | | | | | | | |
| V2 + global | | | | | | | | | | | |
| V2 + adaptive | | | | | | | | | | | |

Document that Dataset B was not used for training and that calibration/test writers,
enrollment references, and held-out queries were isolated.

## Error and safety analysis

- Hard genuine cases:
- Close skilled forgeries:
- False-accept analysis:
- False-reject analysis:
- Review-band analysis:
- Performance by reference count:
- Performance by profile confidence:
- Performance by writer variability:
- Inference latency distribution:
- Quality/outlier effects:
- Limitations and dataset bias:

## Release decision

- Automated gate result/checksum:
- Maximum FAR budget:
- Maximum review-rate budget:
- Balanced-accuracy tolerance:
- Dataset A gate:
- Dataset B gate:
- V1 rollback manifest/checksum:
- Decision: reject / repeat experiment / approve shadow re-embedding
- Approver and date:

## Shadow deployment

- Migration 0004 applied:
- V2 reference re-embedding report:
- Eligible V2 profiles:
- Failed references resolved:
- Shadow observation window:
- Reviewed live cases:
- Global/adaptive disagreement:
- Global FAR/FRR/review rate:
- Adaptive FAR/FRR/review rate:
- Rollback drill:
- Decision on adaptive production promotion:
