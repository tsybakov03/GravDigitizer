import cv2
import numpy as np

from gravdigitizer.labels import LabelAnchor, _paper_u8
from gravdigitizer.textmask import build_label_text_mask


def _scan():
    im = np.full((220, 320), 255, np.uint8)
    cv2.putText(im, "385", (118, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    cv2.line(im, (5, 107), (110, 107), 0, 2)
    cv2.line(im, (185, 107), (315, 107), 0, 2)
    cv2.line(im, (5, 146), (315, 146), 0, 2)
    return np.where(im < 128, 0, 255).astype(np.uint8)


def test_removes_original_glyph_pixels_not_contours_or_box():
    im = _scan()
    a = LabelAnchor(147, 109, 38.5, 0.99, "rapid_ocr_unsigned", "385")
    result = build_label_text_mask(im, [a], max_glyph_px=34)
    assert len(result.regions) == 1
    region = result.regions[0]
    assert region.anchor == a and region.glyph_count == 3
    assert abs(region.axis[0]) > 0.95
    assert 100 < result.mask.sum() < 800
    assert np.all(_paper_u8(im)[result.mask] == 0)
    assert not result.mask[:, :115].any()
    assert not result.mask[:, 183:].any()
    assert not result.mask[140:, :].any()


def test_touching_contour_and_uncertain_or_manual_labels_not_erased():
    im = _scan()
    a = LabelAnchor(147, 109, -38.5, 0.99, "ocr", "385")
    # Join the first character to a long contour. This isn't an isolated
    # glyph group; the whole group must be left intact rather than crop ink.
    cv2.line(im, (108, 107), (127, 107), 0, 2)
    result = build_label_text_mask(im, [a], max_glyph_px=34)
    assert not result.mask.any()
    clean = _scan()
    low = LabelAnchor(147, 109, 38.5, 0.4, "ocr_unsigned", "385")
    manual = LabelAnchor(147, 109, -38.5)
    assert not build_label_text_mask(clean, [low, manual]).mask.any()


def test_rotated_text_and_roi_offsets():
    im = cv2.rotate(_scan(), cv2.ROTATE_90_CLOCKWISE)
    a = LabelAnchor(219 - 109, 147, 38.5, 0.99, "rapid_ocr_unsigned", "385")
    result = build_label_text_mask(im, [a], roi=(70, 90, 160, 200), max_glyph_px=34)
    assert len(result.regions) == 1
    region = result.regions[0]
    assert abs(region.axis[1]) > 0.95
    assert 90 <= region.bbox[1] < region.bbox[3] <= 200
    assert np.all(_paper_u8(im)[result.mask] == 0)
    assert region.anchor.value == 38.5
    assert region.anchor.source == "rapid_ocr_unsigned"


def test_only_confirmed_bridge_receives_calibrated_ocr_value():
    from types import SimpleNamespace

    from gravdigitizer.textmask import TextRegion, assign_label_regions

    lines = [
        np.array([[10, 100], [150, 100], [250, 100]]),
        np.array([[10, 104], [150, 104], [250, 104]]),
    ]
    regions = [
        TextRegion(
            LabelAnchor(150, 104, -38.5, 0.99, "ocr", "-385"),
            (120, 90, 180, 118),
            (1.0, 0.0),
            3,
            100,
        ),
        TextRegion(
            LabelAnchor(150, 104, 39.0, 0.99, "rapid_ocr_unsigned", "390"),
            (120, 90, 180, 118),
            (1.0, 0.0),
            3,
            100,
        ),
    ]
    bridge = SimpleNamespace(region_index=0)
    provisional = SimpleNamespace(region_index=1)
    result = assign_label_regions(
        lines, regions, [(bridge,), (provisional,)], trusted_ocr=True
    )
    assert result[0].value == -38.5  # actual restored bridge, not nearest line
    assert result[1].value is None
    assert result[0].reason == "confirmed restored text gap"
    assert all(
        a.value is None
        for a in assign_label_regions(
            lines, regions, [(bridge,), (bridge,)], trusted_ocr=True
        )
    )
    assert all(
        a.value is None
        for a in assign_label_regions(
            lines, regions, [(bridge,), ()], trusted_ocr=False
        )
    )
    assert all(
        a.value is None
        for a in assign_label_regions(lines, regions, [(), ()], trusted_ocr=True)
    )
    # Reviewed manual anchor overrides conflicting OCR bridge.
    result = assign_label_regions(
        lines,
        regions,
        [(bridge,), ()],
        trusted_ocr=True,
        manual_anchors=[LabelAnchor(130, 100, -39.0)],
        max_distance=2,
    )
    assert result[0].value == -39.0 and result[0].source == "manual"


def test_false_000_ocr_proposal_requires_independent_bridge_and_preserves_loops():
    from gravdigitizer.contours import extract_contours

    image = np.full((120, 180), 255, np.uint8)
    for x in (65, 87, 109):
        cv2.circle(image, (x, 60), 8, 0, 2, cv2.LINE_8)
    image = np.where(image < 128, 0, 255).astype(np.uint8)
    a = LabelAnchor(87, 60, 0.0, 0.99, "rapid_ocr_review", "000")
    proposal = build_label_text_mask(image, [a], max_glyph_px=30)
    assert len(proposal.regions) == 1
    assert proposal.mask.sum() > 0
    assert np.array_equal(proposal.mask_for_regions([0]), proposal.mask)
    baseline = extract_contours(image, min_length_px=12, auto_frame=False, max_gap_px=0)
    assert len(baseline) == 3 and all(c.closed for c in baseline)
    # OCR alone cannot confirm a contour gap. Reject the unsupported region
    # rather than erasing all loops, while retaining the raw proposal for audit.
    kept = extract_contours(
        image,
        min_length_px=12,
        auto_frame=False,
        max_gap_px=0,
        text_mask=proposal.mask_for_regions([]),
        text_regions=[],
    )
    assert len(kept) == 3 and all(c.closed for c in kept)
    assert not proposal.mask_for_regions([]).any()


def test_minus_shape_must_align_with_label_baseline():
    image = np.full((180, 260), 255, np.uint8)
    cv2.putText(image, "385", (118, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    a = LabelAnchor(147, 109, -38.5, 0.99, "ocr", "-385")
    # Same sign-like location, but perpendicular short contour stub.
    cv2.line(image, (107, 104), (107, 114), 0, 1)
    image = np.where(image < 128, 0, 255).astype(np.uint8)
    bad = build_label_text_mask(image, [a], max_glyph_px=34)
    assert len(bad.regions) == 1
    assert not bad.mask[104:115, 107].any()
    # True isolated dash axis agrees with baseline.
    image[104:115, 107] = 255
    image[109, 103:113] = 0
    good = build_label_text_mask(image, [a], max_glyph_px=34)
    assert len(good.regions) == 1
    assert good.mask[109, 103:113].all()


def test_provisional_bridge_labels_keep_value_separate_from_unsigned_magnitude():
    from types import SimpleNamespace

    from gravdigitizer.textmask import TextRegion, provisional_bridge_labels

    paths = [np.array([[0, 0], [100, 0]]), np.array([[0, 10], [100, 10]])]
    regions = [
        TextRegion(
            LabelAnchor(50, 0, -38.5, 0.99, "rapid_ocr_review", "-385"),
            (30, 0, 70, 10),
            (1.0, 0.0),
            3,
            100,
        ),
        TextRegion(
            LabelAnchor(50, 10, 39.0, 0.98, "rapid_ocr_unsigned", "390"),
            (30, 3, 70, 15),
            (1.0, 0.0),
            3,
            100,
        ),
    ]
    b0, b1 = SimpleNamespace(region_index=0), SimpleNamespace(region_index=1)
    results = provisional_bridge_labels(paths, regions, [(b0,), (b1,)])
    assert results[0]["value"] == -38.5 and results[0]["review_only"]
    assert results[0]["sign_state"] == "ocr_explicit_sign"
    assert results[1]["value"] is None and results[1]["magnitude"] == 39.0
    assert results[1]["sign_state"] == "unknown"
    assert provisional_bridge_labels(paths, regions, [(b0,), (b0,)]) == [None, None]
    conflict = provisional_bridge_labels(paths, regions, [(b0, b1), ()])
    assert conflict[0]["value"] is None and conflict[0]["magnitude"] is None
    assert conflict[0]["sign_state"] == "conflict"
