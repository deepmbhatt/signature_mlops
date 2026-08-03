from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from .data_v2 import (
    DatasetSplit,
    DynamicTripletDataset,
    load_split,
    validate_dataset_files,
    validate_writer_splits,
)
from .dynamic_loss import DynamicLossConfig, DynamicMetricLoss
from .model import SiameseNet, load_model, seed_everything


@dataclass(frozen=True)
class TrainingConfig:
    model_version: str
    initialization_checkpoint: Path
    output_checkpoint: Path
    output_history: Path
    output_manifest: Path
    dataset_root: Path
    train_genuine_csv: Path
    train_forged_csv: Path
    validation_genuine_csv: Path
    validation_forged_csv: Path
    test_genuine_csv: Path
    test_forged_csv: Path
    embedding_dimension: int = 128
    image_size: int = 224
    epochs: int = 20
    episodes_per_epoch: int = 3000
    validation_episodes: int = 800
    batch_size: int = 12
    negative_candidates: int = 4
    skilled_negative_probability: float = 0.7
    learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    gradient_clip: float = 5.0
    seed: int = 42
    num_workers: int = 0


def _path(value: Any) -> Path:
    return Path(str(value)).expanduser().resolve()


def load_config(path: Path) -> tuple[TrainingConfig, DynamicLossConfig]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    model = raw["model"]
    dataset = raw["dataset"]
    training = raw["training"]
    outputs = raw["outputs"]
    loss = DynamicLossConfig(**raw.get("loss", {}))
    config = TrainingConfig(
        model_version=str(model["version"]),
        initialization_checkpoint=_path(model["initialization_checkpoint"]),
        output_checkpoint=_path(outputs["checkpoint"]),
        output_history=_path(outputs["history"]),
        output_manifest=_path(outputs["manifest"]),
        dataset_root=_path(dataset["root"]),
        train_genuine_csv=_path(dataset["train_genuine_csv"]),
        train_forged_csv=_path(dataset["train_forged_csv"]),
        validation_genuine_csv=_path(dataset["validation_genuine_csv"]),
        validation_forged_csv=_path(dataset["validation_forged_csv"]),
        test_genuine_csv=_path(dataset["test_genuine_csv"]),
        test_forged_csv=_path(dataset["test_forged_csv"]),
        embedding_dimension=int(model.get("embedding_dimension", 128)),
        image_size=int(model.get("image_size", 224)),
        epochs=int(training.get("epochs", 20)),
        episodes_per_epoch=int(training.get("episodes_per_epoch", 3000)),
        validation_episodes=int(training.get("validation_episodes", 800)),
        batch_size=int(training.get("batch_size", 12)),
        negative_candidates=int(training.get("negative_candidates", 4)),
        skilled_negative_probability=float(training.get("skilled_negative_probability", 0.7)),
        learning_rate=float(training.get("learning_rate", 1e-5)),
        weight_decay=float(training.get("weight_decay", 1e-4)),
        gradient_clip=float(training.get("gradient_clip", 5.0)),
        seed=int(training.get("seed", 42)),
        num_workers=int(training.get("num_workers", 0)),
    )
    if config.model_version == "1.0.0":
        raise ValueError("Model V2 training must use a new model version")
    return config, loss


def load_splits(config: TrainingConfig) -> tuple[DatasetSplit, DatasetSplit, DatasetSplit]:
    train = load_split(config.train_genuine_csv, config.train_forged_csv, config.dataset_root)
    validation = load_split(
        config.validation_genuine_csv,
        config.validation_forged_csv,
        config.dataset_root,
    )
    test = load_split(config.test_genuine_csv, config.test_forged_csv, config.dataset_root)
    validate_writer_splits(train, validation, test)
    validate_dataset_files(train, validation, test)
    return train, validation, test


def dataset_report(
    train: DatasetSplit, validation: DatasetSplit, test: DatasetSplit
) -> dict[str, dict[str, int]]:
    return {
        name: {
            "writers": len(split.writers),
            "genuine": len(split.genuine),
            "forged": len(split.forged),
        }
        for name, split in (
            ("train", train),
            ("validation", validation),
            ("test", test),
        )
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_manifest_report(config: TrainingConfig) -> dict[str, dict[str, str]]:
    manifests = {
        "train_genuine": config.train_genuine_csv,
        "train_forged": config.train_forged_csv,
        "validation_genuine": config.validation_genuine_csv,
        "validation_forged": config.validation_forged_csv,
        "test_genuine": config.test_genuine_csv,
        "test_forged": config.test_forged_csv,
    }
    return {name: {"path": str(path), "sha256": _sha256(path)} for name, path in manifests.items()}


def _hardest_negative(anchor: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    distances = torch.linalg.vector_norm(anchor[:, None, :] - candidates, dim=2)
    indices = distances.argmin(dim=1)
    return candidates[torch.arange(candidates.shape[0], device=candidates.device), indices]


def run_epoch(
    model: SiameseNet,
    loader: DataLoader,
    criterion: DynamicMetricLoss,
    *,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    optimizer: torch.optim.Optimizer | None = None,
    gradient_clip: float = 5.0,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {
        "loss": 0.0,
        "metric": 0.0,
        "hard_positive": 0.0,
        "hard_negative": 0.0,
        "regularization": 0.0,
        "positive_distance": 0.0,
        "negative_distance": 0.0,
    }
    samples = 0
    for batch in loader:
        anchor_images = batch["anchor"].to(device)
        positive_images = batch["positive"].to(device)
        negative_images = batch["negatives"].to(device)
        batch_size, candidates = negative_images.shape[:2]

        with torch.set_grad_enabled(training):
            anchor = model.forward_once(anchor_images)
            positive = model.forward_once(positive_images)
            flattened = negative_images.reshape(batch_size * candidates, *negative_images.shape[2:])
            candidate_embeddings = model.forward_once(flattened).reshape(batch_size, candidates, -1)
            negative = _hardest_negative(anchor, candidate_embeddings)
            output = criterion(
                anchor,
                positive,
                negative,
                epoch=epoch,
                total_epochs=total_epochs,
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                output.total.backward()
                clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()

        count = anchor_images.shape[0]
        samples += count
        totals["loss"] += output.total.item() * count
        totals["metric"] += output.metric.item() * count
        totals["hard_positive"] += output.hard_positive.item() * count
        totals["hard_negative"] += output.hard_negative.item() * count
        totals["regularization"] += output.regularization.item() * count
        totals["positive_distance"] += output.positive_distance.mean().item() * count
        totals["negative_distance"] += output.negative_distance.mean().item() * count
    return {key: value / max(samples, 1) for key, value in totals.items()}


def _loader(
    dataset: DynamicTripletDataset,
    config: TrainingConfig,
    *,
    shuffle: bool,
) -> DataLoader:
    generator = torch.Generator().manual_seed(config.seed + dataset.epoch)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def train(config: TrainingConfig, loss_config: DynamicLossConfig) -> dict:
    seed_everything(config.seed)
    train_split, validation_split, test_split = load_splits(config)
    report = dataset_report(train_split, validation_split, test_split)
    loaded = load_model(config.initialization_checkpoint, config.embedding_dimension)
    model = loaded.model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    split_manifests = split_manifest_report(config)
    training_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in asdict(config).items()
    }
    train_dataset = DynamicTripletDataset(
        train_split,
        episodes=config.episodes_per_epoch,
        negative_candidates=config.negative_candidates,
        skilled_negative_probability=config.skilled_negative_probability,
        seed=config.seed,
        image_size=config.image_size,
    )
    validation_dataset = DynamicTripletDataset(
        validation_split,
        episodes=config.validation_episodes,
        negative_candidates=config.negative_candidates,
        skilled_negative_probability=config.skilled_negative_probability,
        seed=config.seed + 100_000,
        image_size=config.image_size,
    )
    criterion = DynamicMetricLoss(loss_config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history = []
    best_validation = float("inf")
    started = time.time()
    config.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    config.output_history.parent.mkdir(parents=True, exist_ok=True)
    config.output_manifest.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(config.epochs):
        train_dataset.set_epoch(epoch)
        validation_dataset.set_epoch(epoch)
        train_metrics = run_epoch(
            model,
            _loader(train_dataset, config, shuffle=True),
            criterion,
            device=device,
            epoch=epoch,
            total_epochs=config.epochs,
            optimizer=optimizer,
            gradient_clip=config.gradient_clip,
        )
        validation_metrics = run_epoch(
            model,
            _loader(validation_dataset, config, shuffle=False),
            criterion,
            device=device,
            epoch=epoch,
            total_epochs=config.epochs,
        )
        row = {
            "epoch": epoch + 1,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        history.append(row)
        print(
            f"V2 [{epoch + 1:02d}/{config.epochs}] "
            f"train={train_metrics['loss']:.5f} "
            f"validation={validation_metrics['loss']:.5f} "
            f"positive={validation_metrics['positive_distance']:.5f} "
            f"negative={validation_metrics['negative_distance']:.5f}"
        )
        if validation_metrics["loss"] < best_validation:
            best_validation = validation_metrics["loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "embed_dim": config.embedding_dimension,
                    "model_version": config.model_version,
                    "epoch": epoch + 1,
                    "validation_loss": best_validation,
                    "initialization_checkpoint_sha256": _sha256(config.initialization_checkpoint),
                    "training_config": training_config,
                    "loss_config": asdict(loss_config),
                    "dataset_report": report,
                    "split_manifests": split_manifests,
                },
                config.output_checkpoint,
            )
        config.output_history.write_text(
            json.dumps(history, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    manifest = {
        "schema_version": "2.0.0",
        "model_version": config.model_version,
        "architecture": "resnet18_siamese_dynamic_metric",
        "checkpoint": str(config.output_checkpoint),
        "checkpoint_bytes": config.output_checkpoint.stat().st_size,
        "checkpoint_sha256": _sha256(config.output_checkpoint),
        "initialization_checkpoint": str(config.initialization_checkpoint),
        "initialization_checkpoint_sha256": _sha256(config.initialization_checkpoint),
        "embedding_dimension": config.embedding_dimension,
        "preprocessing_version": "1.0.0",
        "dataset_version": "dataset-a-writer-disjoint-v2",
        "dataset_report": report,
        "split_manifests": split_manifests,
        "training_config": training_config,
        "runtime": {
            "torch_version": str(torch.__version__),
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "best_validation_loss": best_validation,
        "training_seconds": time.time() - started,
        "loss": asdict(loss_config),
        "release_status": "candidate_requires_four_way_evaluation",
    }
    config.output_manifest.write_text(
        json.dumps(manifest, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2B Model V2")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("ml/configs/model_v2.yaml"),
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate split isolation and image availability without training",
    )
    args = parser.parse_args()
    config, loss_config = load_config(args.config)
    if args.validate_only:
        splits = load_splits(config)
        print(json.dumps(dataset_report(*splits), indent=2))
        return
    print(json.dumps(train(config, loss_config), indent=2, default=str))


if __name__ == "__main__":
    main()
