"""Small compatibility fallback used when OpenCV is unavailable locally.

Production installs opencv-python-headless from pyproject.toml. This module only
implements the Laplacian operation required by the quality check so tests can
run in minimal environments.
"""

import numpy as np

CV_64F = np.float64


def Laplacian(image: np.ndarray, _depth) -> np.ndarray:
    values = image.astype(np.float64)
    output = np.zeros_like(values)
    if values.shape[0] > 2 and values.shape[1] > 2:
        output[1:-1, 1:-1] = (
            -4 * values[1:-1, 1:-1]
            + values[:-2, 1:-1]
            + values[2:, 1:-1]
            + values[1:-1, :-2]
            + values[1:-1, 2:]
        )
    return output
