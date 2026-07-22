from __future__ import annotations

from typing import Protocol

import numpy as np
import torch
from PIL import Image

from .model import SiameseNet
from .preprocessing import preprocess

Embedding = np.ndarray


class EmbeddingProvider(Protocol):
    def generate(self, image: Image.Image) -> Embedding: ...


class PyTorchEmbeddingProvider:
    def __init__(self, model: SiameseNet) -> None:
        self.model = model.eval()

    def generate(self, image: Image.Image) -> Embedding:
        with torch.inference_mode():
            return self.model.forward_once(preprocess(image)).cpu().numpy()[0].astype(np.float32)


class FakeEmbeddingProvider:
    def generate(self, image: Image.Image) -> Embedding:
        value = float(np.asarray(image.convert("L"), dtype=np.float32).mean() / 255.0)
        result = np.zeros(128, dtype=np.float32)
        result[0] = value
        result[1] = 1.0 - value
        return result / max(float(np.linalg.norm(result)), 1e-8)
