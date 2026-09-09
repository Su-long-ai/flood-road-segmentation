import numpy as np
import pytest

from flood_core import assess_flood_coverage, overlay_mask


def mask_with_ratio(percent: float) -> np.ndarray:
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask.flat[: int(percent)] = 1
    return mask


def test_risk_bands_are_deterministic() -> None:
    assert assess_flood_coverage(mask_with_ratio(3)).risk_band == "low"
    assert assess_flood_coverage(mask_with_ratio(10)).risk_band == "moderate"
    assert assess_flood_coverage(mask_with_ratio(30)).risk_band == "high"


def test_assessment_reports_coverage_not_depth() -> None:
    result = assess_flood_coverage(mask_with_ratio(25))
    assert result.flood_ratio_percent == pytest.approx(25.0)
    assert not hasattr(result, "depth")


def test_overlay_changes_only_positive_pixels() -> None:
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    mask = np.asarray([[1, 0], [0, 0]], dtype=np.uint8)
    result = overlay_mask(image, mask, alpha=1.0)
    assert result[0, 0].tolist() == [255, 0, 0]
    assert result[0, 1].tolist() == [0, 0, 0]


def test_empty_mask_is_rejected() -> None:
    with pytest.raises(ValueError):
        assess_flood_coverage(np.asarray([], dtype=np.uint8))
