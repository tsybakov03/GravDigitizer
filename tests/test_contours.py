"""Synthetic geometry / mask regression tests, no private survey files required."""

import cv2
import numpy as np
import pytest

from gravdigitizer.contours import detect_map_frame, extract_contours, ink_mask


def test_legacy_low_range_palette():
    im = np.full((120, 130), 16, np.uint8)
    im[12:110, 14:117] = 1
    im[50:54, 25:100] = 0
    mask = ink_mask(im)
    assert mask.sum() == 4 * 75
    assert mask[51, 40]
    assert not mask[0, 0]
    assert not mask[30, 30]


def test_warped_dark_exterior_not_a_big_contour():
    im = np.full((200, 200), 16, np.uint8)
    im[10:190, 10:190] = 255
    im[60, 40:160] = 0
    mask = ink_mask(im)
    assert mask.sum() == 120
    assert not mask[0, 0]


def test_closed_loop_traced_once():
    im = np.full((200, 200), 255, np.uint8)
    cv2.circle(im, (100, 100), 45, 0, 3)
    candidates = extract_contours(im, min_length_px=30, auto_frame=False, max_gap_px=0)
    assert len(candidates) == 1
    line = candidates[0]
    assert line.closed
    assert np.array_equal(line.points[0], line.points[-1])
    radius = np.linalg.norm(line.points - [100, 100], axis=1)
    assert np.max(np.abs(radius - 45)) < 2.5


def test_simplification_keeps_unsimplified_analysis_trace():
    im = np.full((200, 200), 255, np.uint8)
    cv2.circle(im, (100, 100), 45, 0, 3)
    raw = extract_contours(
        im, min_length_px=30, auto_frame=False, max_gap_px=0, simplify_px=0
    )
    simplified = extract_contours(
        im, min_length_px=30, auto_frame=False, max_gap_px=0, simplify_px=2
    )

    assert len(raw) == len(simplified) == 1
    assert len(simplified[0].points) < len(raw[0].points)
    assert np.array_equal(raw[0].points, simplified[0].analysis_points)


def test_crossing_keeps_two_straight_centrelines():
    im = np.full((160, 160), 255, np.uint8)
    cv2.line(im, (20, 80), (140, 80), 0, 1)
    cv2.line(im, (80, 20), (80, 140), 0, 1)
    candidates = extract_contours(im, min_length_px=20, auto_frame=False, max_gap_px=0)
    assert len(candidates) == 2
    for line in candidates:
        assert line.length_px == pytest.approx(120, abs=1)
        assert np.min(np.ptp(line.points, axis=0)) < 1
        assert np.max(np.ptp(line.points, axis=0)) > 115


def test_short_gap_rejoins_only_aligned_ends():
    im = np.full((150, 200), 255, np.uint8)
    cv2.line(im, (20, 70), (90, 70), 0, 1)
    cv2.line(im, (100, 70), (180, 70), 0, 1)
    cv2.line(im, (20, 82), (180, 82), 0, 1)
    candidates = extract_contours(im, min_length_px=20, auto_frame=False, max_gap_px=13)
    assert len(candidates) == 2
    assert all(np.ptp(c.points[:, 1]) < 1 for c in candidates)
    assert all(np.ptp(c.points[:, 0]) == pytest.approx(160, abs=1) for c in candidates)


def test_gap_does_not_cross_existing_geometry():
    im = np.full((200, 200), 255, np.uint8)
    cv2.line(im, (20, 80), (88, 80), 0, 1)
    cv2.line(im, (112, 80), (180, 80), 0, 1)
    cv2.line(im, (100, 20), (100, 160), 0, 1)
    candidates = extract_contours(im, min_length_px=20, auto_frame=False, max_gap_px=27)
    assert len(candidates) == 3
    assert not any(np.ptp(c.points[:, 0]) > 140 for c in candidates)


def test_roi_is_exclusive_and_returns_original_pixels():
    im = np.full((200, 250), 255, np.uint8)
    cv2.line(im, (40, 100), (160, 100), 0, 1)
    cv2.line(im, (10, 10), (200, 10), 0, 1)
    cs = extract_contours(im, min_length_px=20, roi=(50, 80, 151, 120), max_gap_px=0)
    assert len(cs) == 1
    assert cs[0].points[:, 0].min() == 50
    assert cs[0].points[:, 0].max() == 150
    assert np.all(cs[0].points[:, 1] == 100)
    with pytest.raises(ValueError):
        extract_contours(im, roi=(-1, 0, 25, 30))


def test_frame_excludes_footer_and_frame_while_retaining_interior():
    im = np.full((500, 550), 255, np.uint8)
    cv2.rectangle(im, (30, 45), (520, 390), 0, 3)
    cv2.ellipse(im, (240, 200), (95, 60), 20, 0, 360, 0, 2)
    cv2.line(im, (120, 450), (420, 450), 0, 3)
    frame = detect_map_frame(ink_mask(im))
    assert frame is not None
    cs = extract_contours(im, min_length_px=20, auto_frame=True, max_gap_px=0)
    assert len(cs) == 1 and cs[0].closed
    assert cs[0].points[:, 1].max() < 390


def test_constant_image_empty_and_invalid_input():
    assert extract_contours(np.ones((100, 100), np.uint8)) == []
    with pytest.raises(ValueError):
        ink_mask(np.ones(100))
    with pytest.raises(ValueError):
        extract_contours(np.ones((10, 10)), color_mode="red")


def test_large_image_working_reduction_preserves_native_coordinates():
    im = np.full((1000, 1200), 255, np.uint8)
    cv2.line(im, (200, 350), (950, 350), 0, 5)
    cs = extract_contours(
        im, min_length_px=20, auto_frame=False, max_gap_px=0, max_working_pixels=160000
    )
    assert len(cs) == 1
    assert cs[0].length_px == pytest.approx(750, abs=15)
    assert np.mean(cs[0].points[:, 1]) == pytest.approx(350, abs=4)


def test_thin_connected_network_touching_boundary_not_exterior():
    im = np.full((150, 150), 255, np.uint8)
    for k in range(0, 150, 10):
        cv2.line(im, (k, 0), (k, 149), 0, 1)
        cv2.line(im, (0, k), (149, k), 0, 1)
    assert ink_mask(im).sum() == np.count_nonzero(im == 0)


def test_dotted_short_strokes_not_linked_into_false_contour():
    im = np.full((160, 220), 255, np.uint8)
    for x in range(20, 195, 9):
        im[50, x : x + 4] = 0
    cv2.line(im, (20, 90), (190, 90), 0, 1)
    cs = extract_contours(im, min_length_px=30, max_gap_px=12, auto_frame=False)
    assert len(cs) == 1
    assert np.all(cs[0].points[:, 1] == 90)


def test_light_ink_and_rgb_matches_gray():
    im = np.zeros((100, 100), np.uint8)
    im[30, 10:90] = 255
    assert np.array_equal(ink_mask(im), ink_mask(im, color_mode="light"))
    assert np.array_equal(ink_mask(im), ink_mask(np.repeat(im[..., None], 3, axis=-1)))


def test_text_bridge_tracks_region_and_original_coordinates():
    from types import SimpleNamespace

    import cv2

    from gravdigitizer.contours import extract_contours

    image = np.full((120, 200), 255, np.uint8)
    cv2.line(image, (10, 60), (70, 60), 0, 2)
    cv2.line(image, (122, 60), (190, 60), 0, 2)
    cv2.putText(image, "350", (76, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1)
    text = np.zeros_like(image, dtype=bool)
    text[45:70, 74:118] = True
    region = SimpleNamespace(bbox=(74, 45, 118, 70), axis=(1.0, 0.0))
    contours = extract_contours(
        image,
        roi=(4, 5, 195, 115),
        min_length_px=15,
        auto_frame=False,
        max_gap_px=8,
        text_mask=text,
        text_regions=[region],
    )
    bridges = [b for c in contours for b in c.text_bridges]
    assert len(bridges) == 1
    b = bridges[0]
    assert b.region_index == 0
    assert min(b.start[0], b.end[0]) < 73
    assert max(b.start[0], b.end[0]) > 120
    assert abs(b.start[1] - 60) < 3 and abs(b.end[1] - 60) < 3


def test_short_gap_reconnection_never_crosses_existing_line():
    import numpy as np

    from gravdigitizer.contours import _connect_paths

    # Endpoints at (8,10) and (12,10) admit a perfectly aligned four-pixel gap.
    # A separate vertical stroke occupies (10,10) and must block the bridge.
    paths = [
        np.array([[x, 10] for x in range(9)], dtype=np.float32),
        np.array([[x, 10] for x in range(12, 21)], dtype=np.float32),
        np.array([[10, y] for y in range(21)], dtype=np.float32),
    ]
    linked, debts = _connect_paths(paths, 5)
    assert len(linked) == 3
    assert sum(debts) == 0
