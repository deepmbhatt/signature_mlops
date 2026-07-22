from __future__ import annotations

from io import BytesIO

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


class ImageDecodeError(ValueError):
    pass


def decode_image(content: bytes) -> Image.Image:
    try:
        source = Image.open(BytesIO(content))
        image_format = source.format
        source.verify()
        source = Image.open(BytesIO(content))
        image = ImageOps.exif_transpose(source).convert("L")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageDecodeError("The upload is not a valid PNG or JPEG image.") from exc
    if image_format not in {"PNG", "JPEG"}:
        raise ImageDecodeError("Only PNG and JPEG images are supported.")
    return image


def preprocess(image: Image.Image, size: int = 224) -> torch.Tensor:
    resized = image.convert("L").resize((size, size), Image.Resampling.BILINEAR).convert("RGB")
    array = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    normalized = (array - MEAN) / STD
    return torch.from_numpy(normalized).unsqueeze(0)


def processed_png(image: Image.Image) -> bytes:
    target = BytesIO()
    image.convert("L").save(target, format="PNG", optimize=True)
    return target.getvalue()
