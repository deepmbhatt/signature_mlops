from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models


class ResNetEmbeddingNet(nn.Module):
    """Architecture extracted unchanged from the Model V1 notebook."""

    def __init__(self, embed_dim: int = 128) -> None:
        super().__init__()
        backbone = models.resnet18(weights=None)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.projection = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, embed_dim),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projection(self.backbone(image)), p=2, dim=1)


class SiameseNet(nn.Module):
    def __init__(self, embed_dim: int = 128) -> None:
        super().__init__()
        self.encoder = ResNetEmbeddingNet(embed_dim)

    def forward_once(self, image: torch.Tensor) -> torch.Tensor:
        return self.encoder(image)

    def forward(
        self, first: torch.Tensor, second: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_once(first), self.forward_once(second)


@dataclass(frozen=True)
class LoadedModel:
    model: SiameseNet
    checkpoint: dict


def load_model(path: str | Path, embed_dim: int = 128) -> LoadedModel:
    """Load only tensor/primitive checkpoint content to avoid pickle code execution."""
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint)
    model = SiameseNet(int(checkpoint.get("embed_dim", embed_dim)))
    model.load_state_dict(state)
    model.eval()
    return LoadedModel(model=model, checkpoint=checkpoint)


def seed_everything(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
