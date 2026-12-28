"""Regression cases for conservative gravity-line triage."""

import cv2
import numpy as np
import pytest

from gravdigitizer.contours import PixelContour, TextBridge
from gravdigitizer.semantic import classify_contours


def _path(xy, closed=False, bridges=()):
    p = np.asarray(xy, np.float32)
    return PixelContour(
        p, float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), 0.9, closed, bridges
    )


def _draw(img, c, width=2):
    cv2.polylines(img, [np.rint(c.points).astype(np.int32)], False, 0, width)


def test_separate_curve_dashes_survey_and_review_small_loop():
    img = np.full((300, 400), 255, np.uint8)
    x = np.arange(30, 370)
    curve = _path(np.c_[x, 65 + 22 * np.sin(x / 50)])
    _draw(img, curve, 2)
    a = _path([[100, 100], [100, 175]])
    b = _path([[100, 190], [100, 282]])
    _draw(img, a, 1)
    _draw(img, b, 1)
    dash = _path([[155, 210], [370, 210]])
    for q in range(155, 370, 16):
        cv2.line(img, (q, 210), (q + 7, 210), 0, 1)
    t = np.linspace(0, 2 * np.pi, 40)
    tiny = _path(np.c_[280 + 5 * np.cos(t), 120 + 8 * np.sin(t)], closed=True)
    _draw(img, tiny, 1)
    cs = classify_contours(img, [curve, a, b, dash, tiny], glyph_height_px=18)
    assert cs[0].class_name == "gravity_candidate"
    assert [r.class_name for r in cs[1:4]] == ["other_line"] * 3
    assert cs[-1].class_name == "ambiguous"
    assert "repeated_dashes" in cs[3].reason


def test_known_text_bridge_not_counted_as_dotted_ink():
    img = np.full((150, 260), 255, np.uint8)
    c = _path(
        [[20, 80], [80, 60], [180, 60], [240, 80]],
        bridges=(TextBridge(0, (80.0, 60.0), (180.0, 60.0)),),
    )
    cv2.line(img, (20, 80), (80, 60), 0, 2)
    cv2.line(img, (180, 60), (240, 80), 0, 2)
    cs = classify_contours(img, [c], glyph_height_px=12)
    assert cs[0].class_name == "gravity_candidate"


def test_semantic_classification_uses_raw_trace_not_simplified_output():
    img = np.full((180, 320), 255, np.uint8)
    x = np.arange(20, 300, dtype=np.float32)
    raw = np.column_stack((x, 90 + 18 * np.sin(x / 45))).astype(np.float32)
    cv2.polylines(img, [np.rint(raw).astype(np.int32)], False, 0, 2)
    simplified = np.array([[20, 90], [299, 90]], dtype=np.float32)
    length = float(np.linalg.norm(np.diff(raw, axis=0), axis=1).sum())
    contour = PixelContour(simplified, length, 0.9, False, raw_points=raw)
    plain_simplified = _path(simplified)

    with_raw_trace = classify_contours(img, [contour], glyph_height_px=18)[0]
    without_raw_trace = classify_contours(img, [plain_simplified], glyph_height_px=18)[
        0
    ]

    assert with_raw_trace.class_name == "gravity_candidate"
    assert without_raw_trace.class_name == "ambiguous"


def test_bad_options_rejected_and_empty_stable():
    img = np.full((40, 40), 255, np.uint8)
    assert classify_contours(img, []) == []
    with pytest.raises(ValueError):
        classify_contours(img, [], threshold=0.1)


def test_thin_transverse_meander_with_multiple_crossings_is_reviewed():
    img = np.full((360, 360), 255, np.uint8)
    x = np.arange(20, 340)
    curves = [_path(np.c_[x, y + 16 * np.sin(x / 60)]) for y in (70, 130, 195, 260)]
    y = np.arange(20, 340)
    river = _path(np.c_[170 + 7 * np.sin(y / 8), y])
    for c in curves:
        _draw(img, c, 3)
    _draw(img, river, 1)
    results = classify_contours(img, [*curves, river], glyph_height_px=15)
    assert all(c.class_name == "gravity_candidate" for c in results[:-1])
    assert results[-1].class_name == "ambiguous"
    assert any(
        "hydro" in r or "reversals" in r or "raw_graph" in r for r in results[-1].reason
    )


def test_single_kink_in_continuous_curve_is_not_overpenalized():
    curve = _path([[50, 40], [50, 55], [50, 70], [60, 70], [60, 85]])
    mixed = _path(
        [[50, 40], [50, 50], [60, 50], [60, 60], [70, 60], [70, 70], [80, 70], [80, 85]]
    )
    curve_image = np.full((150, 150), 255, np.uint8)
    mixed_image = np.full_like(curve_image, 255)
    _draw(curve_image, curve)
    _draw(mixed_image, mixed)

    result = classify_contours(curve_image, [curve], glyph_height_px=21)[0]
    mixed_result = classify_contours(mixed_image, [mixed], glyph_height_px=21)[0]

    assert result.class_name == "gravity_candidate"
    assert "angular_or_mixed" in result.reason
    assert mixed_result.class_name == "ambiguous"


def test_component_glyph_scale_is_not_inflated_by_minlength_candidate_bias():
    from gravdigitizer.contours import ink_mask
    from gravdigitizer.semantic import _component_glyph_scale

    img = np.full((300, 400), 255, np.uint8)
    # Character ink can be small even if minimum length excludes every character.
    for y in range(25, 275, 40):
        for x in range(20, 380, 40):
            cv2.putText(img, "3", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1)
    candidates = [_path([[10, 10], [10, 42], [30, 42]]) for _ in range(10)]
    glyph = _component_glyph_scale(ink_mask(img).astype(np.uint8), candidates)
    assert 5 < glyph < 20
