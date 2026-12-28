"""Regression: remote OCR proposals must not change frame/grid-cleanup inputs."""

import cv2
import numpy as np

from gravdigitizer import contours as cont


def sample(monkeypatch, remove_grid=True, auto_frame=True):
    im = np.full((220, 240), 255, np.uint8)
    # Independent clean horizontal stroke and remote rectangular ink group.
    cv2.line(im, (30, 145), (205, 145), 0, 3)
    im[35:48, 35:60] = 0
    mask = np.zeros(im.shape, bool)
    mask[32:52, 30:64] = True
    calls = []

    def detect(raw):
        calls.append(("frame", raw.copy()))
        return np.array([[0, 0], [239, 0], [239, 219], [0, 219]], np.float32)

    def grid(raw, frame):
        calls.append(("grid", raw.copy()))
        out = raw.copy()
        # Real detector is complex; inject representative *global* coupling:
        # changed remote ink can change a grid hypothesis through the local stroke.
        if not raw[42, 46]:
            out[135:156, 110:131] = False
        return out

    monkeypatch.setattr(cont, "detect_map_frame", detect)
    monkeypatch.setattr(cont, "_frame_interior", lambda shape, *a: np.ones(shape, bool))
    monkeypatch.setattr(cont, "_remove_long_grid", grid)
    kwargs = {
        "min_length_px": 8,
        "max_gap_px": 0,
        "simplify_px": 0,
        "auto_frame": auto_frame,
        "remove_grid": remove_grid,
    }
    base = cont.extract_contours(im, **kwargs)
    masked = cont.extract_contours(im, text_mask=mask, **kwargs)
    return im, mask, calls, base, masked


def coverage(cs, x=120, y=145):
    return min(np.linalg.norm(c.analysis_points - [x, y], axis=-1).min() for c in cs)


def test_remote_ocr_mask_does_not_change_frame_grid_hypotheses_or_unrelated_stroke(
    monkeypatch,
):
    _im, _mask, calls, base, masked = sample(monkeypatch)
    assert [name for name, _ in calls] == ["frame", "grid", "frame", "grid"]
    assert np.array_equal(calls[0][1], calls[2][1])
    assert np.array_equal(calls[1][1], calls[3][1])
    assert coverage(base) < 2 and coverage(masked) < 2
    assert (
        min(np.linalg.norm(c.analysis_points - [46, 42], axis=-1).min() for c in masked)
        > 15
    )


def test_mask_still_applies_with_frame_but_without_grid(monkeypatch):
    _im, _mask, calls, base, masked = sample(monkeypatch, remove_grid=False)
    assert [name for name, _ in calls] == ["frame", "frame"]
    assert np.array_equal(calls[0][1], calls[1][1])
    assert coverage(base) < 2 and coverage(masked) < 2
    assert (
        min(np.linalg.norm(c.analysis_points - [46, 42], axis=-1).min() for c in masked)
        > 15
    )


def test_mask_still_applies_with_frame_detection_disabled(monkeypatch):
    _im, _mask, calls, base, masked = sample(monkeypatch, auto_frame=False)
    assert not calls
    assert coverage(base) < 2 and coverage(masked) < 2
    assert (
        min(np.linalg.norm(c.analysis_points - [46, 42], axis=-1).min() for c in masked)
        > 15
    )


def test_roi_masks_original_coordinate_glyph_without_frame(monkeypatch):
    im = np.full((220, 240), 255, np.uint8)
    cv2.line(im, (30, 145), (205, 145), 0, 3)
    im[35:48, 35:60] = 0
    mask = np.zeros(im.shape, bool)
    mask[32:52, 30:64] = True
    original_mask = mask.copy()

    def no_call(*a):
        raise AssertionError("ROI bypasses automatic map frame")

    monkeypatch.setattr(cont, "detect_map_frame", no_call)
    monkeypatch.setattr(cont, "_remove_long_grid", no_call)
    kwargs = {
        "roi": (20, 20, 220, 195),
        "min_length_px": 8,
        "max_gap_px": 0,
        "simplify_px": 0,
        "auto_frame": True,
    }
    masked = cont.extract_contours(im, text_mask=mask, **kwargs)
    assert np.array_equal(mask, original_mask)
    assert coverage(masked) < 2
    assert (
        min(np.linalg.norm(c.analysis_points - [46, 42], axis=-1).min() for c in masked)
        > 15
    )


def test_working_resize_keeps_hypotheses_stable_and_masks_same_native_glyph(
    monkeypatch,
):
    im = np.full((220, 240), 255, np.uint8)
    cv2.line(im, (30, 145), (205, 145), 0, 7)
    im[35:48, 35:60] = 0
    mask = np.zeros(im.shape, bool)
    mask[31:53, 29:65] = True
    original_mask = mask.copy()
    calls = []

    def detect(raw):
        calls.append(("frame", raw.copy()))
        return np.array(
            [
                [0, 0],
                [raw.shape[1] - 1, 0],
                [raw.shape[1] - 1, raw.shape[0] - 1],
                [0, raw.shape[0] - 1],
            ],
            np.float32,
        )

    def grid(raw, frame):
        calls.append(("grid", raw.copy()))
        return raw.copy()

    monkeypatch.setattr(cont, "detect_map_frame", detect)
    monkeypatch.setattr(cont, "_frame_interior", lambda shape, *a: np.ones(shape, bool))
    monkeypatch.setattr(cont, "_remove_long_grid", grid)
    kwargs = {
        "min_length_px": 8,
        "max_gap_px": 0,
        "simplify_px": 0,
        "max_working_pixels": 13200,
    }
    base = cont.extract_contours(im, **kwargs)
    masked = cont.extract_contours(im, text_mask=mask, **kwargs)
    assert [name for name, _ in calls] == ["frame", "grid", "frame", "grid"]
    assert calls[0][1].shape == (110, 120)
    assert np.array_equal(calls[0][1], calls[2][1])
    assert np.array_equal(calls[1][1], calls[3][1])
    assert coverage(base) < 3 and coverage(masked) < 3
    assert (
        min(np.linalg.norm(c.analysis_points - [46, 42], axis=-1).min() for c in masked)
        > 15
    )
    assert np.array_equal(mask, original_mask)
