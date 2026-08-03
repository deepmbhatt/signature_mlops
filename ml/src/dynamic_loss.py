from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class DynamicLossConfig:
    margin: float = 0.35
    positive_boundary: float = 0.75
    negative_boundary: float = 0.95
    temperature: float = 0.1
    metric_weight: float = 1.0
    hard_positive_weight: float = 0.5
    hard_negative_weight: float = 1.0
    regularization_weight: float = 0.05
    dynamic_weighting: bool = True
    variance_floor: float = 0.04
    warmup_fraction: float = 0.2


@dataclass(frozen=True)
class DynamicLossOutput:
    total: torch.Tensor
    metric: torch.Tensor
    hard_positive: torch.Tensor
    hard_negative: torch.Tensor
    regularization: torch.Tensor
    positive_distance: torch.Tensor
    negative_distance: torch.Tensor
    hard_positive_weight: float
    hard_negative_weight: float


class DynamicMetricLoss(nn.Module):
    """Boundary-aware metric loss for Phase 2B.

    Hard genuine pairs receive more pressure as their distance approaches or
    exceeds the positive boundary. Close impostors receive stronger pressure as
    they approach the negative boundary. The hard-example terms ramp in after a
    short warmup so the V1 geometry is not destroyed at the start of fine-tuning.
    """

    def __init__(self, config: DynamicLossConfig | None = None) -> None:
        super().__init__()
        self.config = config or DynamicLossConfig()
        if self.config.temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0 <= self.config.warmup_fraction <= 1:
            raise ValueError("warmup_fraction must be between zero and one")

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
        *,
        epoch: int,
        total_epochs: int,
    ) -> DynamicLossOutput:
        if anchor.shape != positive.shape or anchor.shape != negative.shape:
            raise ValueError("anchor, positive, and negative embeddings must have equal shapes")
        if anchor.ndim != 2 or not anchor.shape[0]:
            raise ValueError("a non-empty embedding batch is required")
        if total_epochs < 1 or epoch < 0:
            raise ValueError("epoch metadata is invalid")

        cfg = self.config
        positive_distance = torch.linalg.vector_norm(anchor - positive, dim=1)
        negative_distance = torch.linalg.vector_norm(anchor - negative, dim=1)

        metric = F.relu(positive_distance - negative_distance + cfg.margin).mean()
        positive_emphasis = 1.0 + torch.sigmoid(
            (positive_distance.detach() - cfg.positive_boundary) / cfg.temperature
        )
        negative_emphasis = 1.0 + torch.sigmoid(
            (cfg.negative_boundary - negative_distance.detach()) / cfg.temperature
        )
        hard_positive = (positive_emphasis * positive_distance.square()).mean()
        hard_negative = (
            negative_emphasis * F.relu(cfg.negative_boundary - negative_distance).square()
        ).mean()

        combined = torch.cat((anchor, positive, negative), dim=0)
        feature_std = combined.std(dim=0, unbiased=False)
        regularization = F.relu(cfg.variance_floor - feature_std).square().mean()

        progress = min(1.0, (epoch + 1) / max(total_epochs, 1))
        warmup = max(cfg.warmup_fraction, 1e-8)
        ramp = min(1.0, progress / warmup)
        separation = (negative_distance.mean() - positive_distance.mean()).detach()
        difficulty = torch.sigmoid((cfg.margin - separation) / cfg.temperature).item()
        dynamic_scale = ramp * (0.5 + 0.5 * difficulty) if cfg.dynamic_weighting else 1.0
        hard_positive_weight = cfg.hard_positive_weight * dynamic_scale
        hard_negative_weight = cfg.hard_negative_weight * dynamic_scale

        total = (
            cfg.metric_weight * metric
            + hard_positive_weight * hard_positive
            + hard_negative_weight * hard_negative
            + cfg.regularization_weight * regularization
        )
        return DynamicLossOutput(
            total=total,
            metric=metric,
            hard_positive=hard_positive,
            hard_negative=hard_negative,
            regularization=regularization,
            positive_distance=positive_distance,
            negative_distance=negative_distance,
            hard_positive_weight=hard_positive_weight,
            hard_negative_weight=hard_negative_weight,
        )
