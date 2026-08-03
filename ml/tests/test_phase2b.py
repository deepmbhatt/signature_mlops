from pathlib import Path

import numpy as np
import pytest
import torch
from signature_mlops.ml.src.data_v2 import (
    DatasetSplit,
    SignatureRecord,
    validate_dataset_files,
    validate_writer_splits,
)
from signature_mlops.ml.src.dynamic_loss import DynamicLossConfig, DynamicMetricLoss
from signature_mlops.ml.src.evaluate_v2 import (
    EmbeddedSplit,
    EvaluationConfig,
    evaluation_trials,
    summarize_four_way,
)


def test_dynamic_loss_is_finite_and_backpropagates() -> None:
    anchor = torch.randn(8, 16, requires_grad=True)
    positive = anchor.detach() + 0.25 * torch.randn(8, 16)
    negative = anchor.detach() + 0.5 * torch.randn(8, 16)
    output = DynamicMetricLoss()(
        anchor,
        positive,
        negative,
        epoch=4,
        total_epochs=20,
    )

    assert torch.isfinite(output.total)
    output.total.backward()
    assert anchor.grad is not None
    assert torch.isfinite(anchor.grad).all()


def test_close_negatives_receive_more_hard_negative_loss() -> None:
    anchor = torch.zeros(4, 8)
    positive = torch.full((4, 8), 0.02)
    close = torch.full((4, 8), 0.05)
    far = torch.full((4, 8), 0.8)
    criterion = DynamicMetricLoss()

    close_output = criterion(anchor, positive, close, epoch=10, total_epochs=20)
    far_output = criterion(anchor, positive, far, epoch=10, total_epochs=20)

    assert close_output.hard_negative > far_output.hard_negative


def test_hard_terms_ramp_after_warmup() -> None:
    criterion = DynamicMetricLoss(DynamicLossConfig(warmup_fraction=0.5))
    anchor = torch.zeros(2, 4)
    positive = torch.ones(2, 4) * 0.1
    negative = torch.ones(2, 4) * 0.2

    early = criterion(anchor, positive, negative, epoch=0, total_epochs=20)
    late = criterion(anchor, positive, negative, epoch=19, total_epochs=20)

    assert early.hard_positive_weight < late.hard_positive_weight
    assert early.hard_negative_weight < late.hard_negative_weight


def test_static_ablation_disables_dynamic_weight_schedule() -> None:
    config = DynamicLossConfig(
        hard_positive_weight=0.4,
        hard_negative_weight=0.8,
        dynamic_weighting=False,
    )
    criterion = DynamicMetricLoss(config)
    anchor = torch.zeros(2, 4)
    positive = torch.ones(2, 4) * 0.1
    negative = torch.ones(2, 4) * 0.2

    early = criterion(anchor, positive, negative, epoch=0, total_epochs=20)
    late = criterion(anchor, positive, negative, epoch=19, total_epochs=20)

    assert early.hard_positive_weight == pytest.approx(0.4)
    assert early.hard_negative_weight == pytest.approx(0.8)
    assert late.hard_positive_weight == pytest.approx(0.4)
    assert late.hard_negative_weight == pytest.approx(0.8)


def _record(path: str, writer: str, label: str) -> SignatureRecord:
    return SignatureRecord(Path(path), writer, label)


def test_writer_leakage_is_rejected_for_v2_splits() -> None:
    train = DatasetSplit((_record("a", "A", "genuine"),), ())
    validation = DatasetSplit((_record("b", "A", "genuine"),), ())
    test = DatasetSplit((_record("c", "C", "genuine"),), ())

    with pytest.raises(ValueError, match="leakage"):
        validate_writer_splits(train, validation, test)


def test_missing_dataset_images_fail_before_training(tmp_path: Path) -> None:
    split = DatasetSplit(
        (_record(str(tmp_path / "missing.png"), "A", "genuine"),),
        (),
    )
    with pytest.raises(FileNotFoundError, match="dataset images are missing"):
        validate_dataset_files(split)


def _writer_cluster(centre: float) -> np.ndarray:
    return np.asarray(
        [[centre + offset, 0.0] for offset in (0.0, 0.02, 0.04, 0.06, 0.08)],
        dtype=np.float32,
    )


def test_four_way_evaluation_is_deterministic_and_leakage_safe() -> None:
    embedded = EmbeddedSplit(
        genuine={"A": _writer_cluster(0.0), "B": _writer_cluster(1.4)},
        forged={
            "A": np.asarray([[1.2, 0.0], [1.3, 0.0]], dtype=np.float32),
            "B": np.asarray([[0.1, 0.0], [0.2, 0.0]], dtype=np.float32),
        },
        inference_ms={},
    )
    config = EvaluationConfig(reference_counts=(3, "all"), repeats=2, seed=7)

    first = evaluation_trials(
        "2.0.0",
        embedded,
        global_accept=0.3,
        global_reject=0.7,
        config=config,
    )
    second = evaluation_trials(
        "2.0.0",
        embedded,
        global_accept=0.3,
        global_reject=0.7,
        config=config,
    )

    assert first == second
    assert {row["reference_count"] for row in first} == {3, 4}
    assert {row["reference_plan"] for row in first} == {"3", "all_available_minus_one"}
    summary = summarize_four_way(first)
    assert set(summary) == {"2.0.0+global", "2.0.0+adaptive"}
    assert summary["2.0.0+adaptive"]["sample_count"] == len(first)
