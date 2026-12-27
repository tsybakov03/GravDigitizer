from itertools import pairwise

import cv2
import numpy as np
import pytest

from gravdigitizer.contours import PixelContour, TextBridge
from gravdigitizer.hydro_graph import detect_hydrograph


def _contour(points, *, closed=False, bridges=()):
    points = np.asarray(points, dtype=float)
    return PixelContour(
        points,
        float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
        0.95,
        closed,
        bridges,
    )


def _crossings(thin, branches=False):
    image = np.full((240, 320), 255, np.uint8)
    contours = [_contour([(15, 120), (305, 120)])]
    cv2.line(image, (15, 120), (305, 120), 0, 1 if thin else 3)
    for x in (65, 130, 195, 255):
        cv2.line(image, (x, 30), (x, 210), 0, 3)
        contours.append(_contour([(x, 30), (x, 210)]))
    if branches:
        for x in (35, 160):
            cv2.line(image, (x, 120), (x + 18, 75), 0, 3)
    return image, contours


def test_repeated_crossings_require_directional_or_network_corroboration():
    image, candidates = _crossings(thin=False)
    assert detect_hydrograph(image, candidates, 20) == {}
    image, candidates = _crossings(thin=True)
    evidence = detect_hydrograph(image, candidates, 20)
    assert set(evidence) == {0}
    assert "raw_graph_repeated_thin_transverse_crossings" in evidence[0]
    image, candidates = _crossings(thin=False, branches=True)
    evidence = detect_hydrograph(image, candidates, 20)
    assert set(evidence) == {0}
    assert "raw_graph_crossings_and_repeated_long_branches" in evidence[0]


def test_short_fragments_can_share_independently_paired_raw_nodes():
    image, candidates = _crossings(thin=True)
    split = [15, 65, 130, 195, 255, 305]
    paths = [_contour([(x0, 120), (x1, 120)]) for x0, x1 in pairwise(split)]
    evidence = detect_hydrograph(image, paths + candidates[1:], 20)
    assert set(evidence) == set(range(5))
    assert all("raw_graph_opposed_junction_fragments" in x for x in evidence.values())


def test_label_gap_is_not_overridden_and_glyph_scale_is_validated():
    image, candidates = _crossings(thin=True)
    candidates[0] = _contour(
        [(15, 120), (305, 120)],
        bridges=(TextBridge(0, (25.0, 120.0), (40.0, 120.0)),),
    )
    assert detect_hydrograph(image, candidates, 20) == {}
    with pytest.raises(ValueError, match="glyph_height"):
        detect_hydrograph(image, candidates, float("nan"))


def test_resolution_changes_follow_glyph_height():
    image, candidates = _crossings(thin=True)
    up = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    scaled = [_contour((c.points + 0.5) * 2 - 0.5) for c in candidates]
    assert set(detect_hydrograph(up, scaled, 40)) == {0}
