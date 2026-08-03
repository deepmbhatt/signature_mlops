from __future__ import annotations

import csv
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from .evaluate import assert_writer_disjoint
from .preprocessing import preprocess


@dataclass(frozen=True)
class SignatureRecord:
    path: Path
    writer_id: str
    label: str


@dataclass(frozen=True)
class DatasetSplit:
    genuine: tuple[SignatureRecord, ...]
    forged: tuple[SignatureRecord, ...]

    @property
    def writers(self) -> set[str]:
        return {record.writer_id for record in self.genuine}


def _normalized(row: dict[str, str]) -> dict[str, str]:
    return {
        key.strip().lower().replace(" ", "_"): (value or "").strip()
        for key, value in row.items()
        if key is not None
    }


def load_records(csv_path: Path, dataset_root: Path, label: str) -> tuple[SignatureRecord, ...]:
    if label not in {"genuine", "forged"}:
        raise ValueError("label must be genuine or forged")
    records = []
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        for line, raw in enumerate(csv.DictReader(handle), 2):
            row = _normalized(raw)
            relative = row.get("image_path")
            writer = row.get("global_writer_id") or row.get("writer_id") or row.get("writer")
            if not relative or not writer:
                raise ValueError(
                    f"{csv_path}:{line} requires image_path and writer identity columns"
                )
            path = Path(relative)
            if not path.is_absolute():
                path = dataset_root / path
            records.append(SignatureRecord(path.resolve(), str(writer), label))
    if not records:
        raise ValueError(f"{csv_path} contains no records")
    return tuple(records)


def load_split(
    genuine_csv: Path,
    forged_csv: Path,
    dataset_root: Path,
) -> DatasetSplit:
    genuine = load_records(genuine_csv, dataset_root, "genuine")
    forged = load_records(forged_csv, dataset_root, "forged")
    genuine_writers = {record.writer_id for record in genuine}
    invalid_forged = sorted({record.writer_id for record in forged} - genuine_writers)
    if invalid_forged:
        raise ValueError(
            "Forged rows have no genuine writer enrollment: " + ", ".join(invalid_forged[:10])
        )
    return DatasetSplit(genuine, forged)


def validate_dataset_files(*splits: DatasetSplit) -> None:
    missing = sorted(
        {
            str(record.path)
            for split in splits
            for record in (*split.genuine, *split.forged)
            if not record.path.is_file()
        }
    )
    if missing:
        preview = "\n".join(f"  - {path}" for path in missing[:10])
        suffix = f"\n  ... and {len(missing) - 10} more" if len(missing) > 10 else ""
        raise FileNotFoundError(f"{len(missing)} dataset images are missing:\n{preview}{suffix}")


def validate_writer_splits(
    train: DatasetSplit, validation: DatasetSplit, test: DatasetSplit
) -> None:
    assert_writer_disjoint(train.writers, validation.writers, test.writers)


def _pool(records: tuple[SignatureRecord, ...]) -> dict[str, list[SignatureRecord]]:
    result: dict[str, list[SignatureRecord]] = defaultdict(list)
    for record in records:
        result[record.writer_id].append(record)
    return dict(result)


def load_training_image(path: Path, image_size: int = 224) -> torch.Tensor:
    with Image.open(path) as image:
        return preprocess(image, image_size).squeeze(0)


class DynamicTripletDataset(Dataset):
    """Deterministic writer-balanced episodes with controlled negative candidates."""

    def __init__(
        self,
        split: DatasetSplit,
        *,
        episodes: int,
        negative_candidates: int = 4,
        skilled_negative_probability: float = 0.7,
        seed: int = 42,
        image_size: int = 224,
    ) -> None:
        if episodes < 1 or negative_candidates < 1:
            raise ValueError("episodes and negative_candidates must be positive")
        if not 0 <= skilled_negative_probability <= 1:
            raise ValueError("skilled_negative_probability must be between zero and one")
        self.genuine = _pool(split.genuine)
        self.forged = _pool(split.forged)
        self.writers = sorted(
            writer for writer, records in self.genuine.items() if len(records) >= 2
        )
        if len(self.writers) < 2:
            raise ValueError("At least two writers with two genuine samples are required")
        self.episodes = episodes
        self.negative_candidates = negative_candidates
        self.skilled_negative_probability = skilled_negative_probability
        self.seed = seed
        self.image_size = image_size
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.episodes

    def _negative(self, writer: str, rng: random.Random) -> SignatureRecord:
        skilled = self.forged.get(writer, [])
        if skilled and rng.random() < self.skilled_negative_probability:
            return rng.choice(skilled)
        other_writers = [candidate for candidate in self.writers if candidate != writer]
        other_writer = rng.choice(other_writers)
        return rng.choice(self.genuine[other_writer])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = random.Random(self.seed + self.epoch * self.episodes + index)
        writer = self.writers[index % len(self.writers)]
        anchor, positive = rng.sample(self.genuine[writer], 2)
        negatives = [self._negative(writer, rng) for _ in range(self.negative_candidates)]
        return {
            "anchor": load_training_image(anchor.path, self.image_size),
            "positive": load_training_image(positive.path, self.image_size),
            "negatives": torch.stack(
                [load_training_image(record.path, self.image_size) for record in negatives]
            ),
        }
