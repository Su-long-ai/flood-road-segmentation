from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class RiskAssessment:
    flood_ratio_percent: float
    risk_band: str
    message: str


def assess_flood_coverage(mask: np.ndarray) -> RiskAssessment:
    """Map a binary segmentation mask to a coarse visual coverage band.

    This is deliberately *not* a water-depth estimator. The thresholds are a
    transparent demo heuristic over image-area coverage and are not physically
    calibrated for emergency or traffic decisions.
    """

    array = np.asarray(mask)
    if array.size == 0:
        raise ValueError("mask must not be empty")
    binary = array > 0
    ratio = float(binary.mean() * 100.0)

    if ratio < 4.0:
        return RiskAssessment(ratio, "low", "Small segmented flood coverage in the image.")
    if ratio < 22.0:
        return RiskAssessment(ratio, "moderate", "Moderate segmented flood coverage in the image.")
    return RiskAssessment(ratio, "high", "Large segmented flood coverage in the image.")


def overlay_mask(image_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Overlay a blue visualization on positive mask pixels."""

    image = np.asarray(image_bgr)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image_bgr must have shape [H, W, 3]")
    binary = np.asarray(mask) > 0
    if binary.shape != image.shape[:2]:
        raise ValueError("mask shape must match image height and width")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")

    result = image.astype(np.float32).copy()
    blue = np.asarray([255.0, 0.0, 0.0], dtype=np.float32)
    result[binary] = result[binary] * (1.0 - alpha) + blue * alpha
    return np.clip(result, 0, 255).astype(np.uint8)
