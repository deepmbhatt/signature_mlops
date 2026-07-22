from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

import cv2


@dataclass(frozen=True)
class QualityReport:
    status: str
    reason_codes: tuple[str, ...]
    warnings: tuple[str, ...]
    width: int
    height: int
    aspect_ratio: float
    background_brightness: float
    ink_ratio: float
    bbox_coverage: float
    blur_score: float
    cropping_score: float

    def to_dict(self) -> dict:
        return asdict(self)


def assess_quality(image: Image.Image) -> QualityReport:
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    height, width = gray.shape
    threshold = min(230.0, float(np.percentile(gray, 85)) - 12.0)
    foreground = gray < threshold
    ink_ratio = float(foreground.mean())
    reasons: list[str] = []
    warnings: list[str] = []
    if width < 64 or height < 32:
        reasons.append("dimensions_too_small")
    if ink_ratio < 0.001:
        reasons.append("no_signature_detected")
    if ink_ratio > 0.55:
        reasons.append("background_too_noisy")

    bbox_coverage = 0.0
    cropping_score = 0.0
    points = np.argwhere(foreground)
    if points.size:
        y0, x0 = points.min(axis=0)
        y1, x1 = points.max(axis=0)
        bbox_coverage = float(((y1 - y0 + 1) * (x1 - x0 + 1)) / (width * height))
        margins = np.array(
            [x0 / width, (width - x1 - 1) / width, y0 / height, (height - y1 - 1) / height]
        )
        cropping_score = float(margins.min())
        if cropping_score < 0.005:
            reasons.append("signature_excessively_cropped")
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_score < 25.0:
        warnings.append("image_may_be_blurred")
    return QualityReport(
        status="invalid" if reasons else "valid",
        reason_codes=tuple(sorted(set(reasons))),
        warnings=tuple(warnings),
        width=width,
        height=height,
        aspect_ratio=float(width / max(height, 1)),
        background_brightness=float(gray.mean() / 255.0),
        ink_ratio=ink_ratio,
        bbox_coverage=bbox_coverage,
        blur_score=blur_score,
        cropping_score=cropping_score,
    )
