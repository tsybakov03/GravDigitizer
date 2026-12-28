"""RapidOCR tile core ownership must be applied BEFORE fixed group cap."""

import cv2
import numpy as np
import pytest

from gravdigitizer.labels import _localized_patches
from gravdigitizer.rapid_ocr import detect_rapid_review_anchors


def _circles(centers):
    im = np.full((100, 160), 255, np.uint8)
    for x, y in centers:
        cv2.circle(im, (x, y), 6, 0, 2)
    return im


def test_margin_cannot_consume_core_budget_and_default_order_unchanged():
    im = _circles([(12, 25), (28, 25), (44, 25), (82, 65), (101, 65), (123, 67)])
    _, all_locations, _ = _localized_patches(im, max_groups=10)
    _, old, _ = _localized_patches(im, max_groups=1)
    _, new, _ = _localized_patches(im, max_groups=1, core_bounds=(70, 0, 160, 100))
    assert len(old) == len(new) == 2
    assert old == all_locations[:2]
    assert all(x < 70 for x, y in old)
    assert all(x >= 70 for x, y in new)
    assert new == [(x, y) for x, y in all_locations if x >= 70][:2]


def test_half_open_center_boundary_and_no_double_owned_triplet():
    im = _circles([(48, 40), (64, 40), (80, 40)])
    _, whole, _ = _localized_patches(im, max_groups=5)
    _, left, _ = _localized_patches(im, max_groups=5, core_bounds=(0, 0, 64, 100))
    _, right, _ = _localized_patches(im, max_groups=5, core_bounds=(64, 0, 160, 100))
    assert whole == [(64.0, 40.0)] * 2
    assert not left and right == whole


@pytest.mark.parametrize(
    "bounds", [(0, 0, 161, 100), (2, 0, 2, 100), (False, 0, 160, 100), (0, 0, 160)]
)
def test_invalid_local_core_rejected(bounds):
    with pytest.raises(ValueError, match="core_bounds"):
        _localized_patches(_circles([]), core_bounds=bounds)


def test_rapid_tiles_pass_exact_core_and_budget_still_bounded(monkeypatch):
    import gravdigitizer.rapid_ocr as backend

    calls = []
    patch = np.full((20, 40), 255, np.uint8)

    def fake(clean, *, max_groups, reference_side, core_bounds):
        calls.append((clean.shape, max_groups, core_bounds))
        x0, y0, x1, y1 = core_bounds
        return [patch, patch], [(x0 + 1, y0 + 1), (x1, y1)], [False, False]

    monkeypatch.setattr(backend, "_localized_patches", fake)
    a = detect_rapid_review_anchors(
        np.full((100, 250), 255, np.uint8),
        tile_size=128,
        max_groups=4,
        recognizer=lambda p: ("385", 0.99),
        implicit_decimal_places=1,
    )
    assert calls == [
        ((100, 160), 2, (0, 0, 128, 100)),
        ((100, 154), 2, (32, 0, 154, 100)),
    ]
    assert [(x.x, x.y) for x in a] == [(1.0, 1.0), (129.0, 1.0)]
