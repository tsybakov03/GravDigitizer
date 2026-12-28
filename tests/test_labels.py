import numpy as np
import pytest

from gravdigitizer.labels import (
    LabelAnchor,
    LabelAssignment,
    _paper_u8,
    _parse_ocr_number,
    assign_labels,
    load_label_anchors,
)


def test_load_manual_anchors(tmp_path):
    csv = tmp_path / "labels.csv"
    csv.write_text("x,y,value,confidence\n12,34,-32.5,0.9\n56,78,345,\n")
    assert load_label_anchors(csv) == [
        LabelAnchor(12, 34, -32.5, 0.9),
        LabelAnchor(56, 78, 345),
    ]
    js = tmp_path / "labels.json"
    js.write_text('{"anchors":[{"x":8,"y":9,"value":0}]}')
    assert load_label_anchors(js) == [LabelAnchor(8, 9, 0)]
    js.write_text('[{"x":8,"y":9,"value":"nan"}]')
    with pytest.raises(ValueError):
        load_label_anchors(js)


def test_native_numeric_convention_is_explicit():
    assert _parse_ocr_number("325") is None
    assert _parse_ocr_number("325", unsigned_sign=1) == 325
    assert _parse_ocr_number("32·5", unsigned_sign=1) == 32.5
    assert _parse_ocr_number("−32,5") == -32.5
    options = {
        "implicit_decimal_places": 1,
        "value_scale": 10,
        "unsigned_sign": 1,
        "value_range": (300, 400),
        "value_step": 5,
    }
    assert _parse_ocr_number("32.5", **options) == 325
    assert _parse_ocr_number("325", **options) == 325
    assert _parse_ocr_number("327", **options) is None
    assert _parse_ocr_number("585", **options) is None
    assert _parse_ocr_number("GR-350", **options) is None
    assert _parse_ocr_number("1234567") is None


def test_point_to_segments_and_unknowns():
    lines = [np.array([[0, 0], [100, 0]]), np.array([[0, 50], [100, 50]])]
    a = assign_labels(lines, [LabelAnchor(50, 1, -35)], max_distance=10)
    assert a[0].value == -35 and a[0].source == "manual"
    assert a[1] == LabelAssignment(None, 0.0, "unassigned", "no unambiguous label")


def test_equally_close_parallel_lines_are_ambiguous():
    lines = [[[0, 0], [100, 0]], [[0, 10], [100, 10]]]
    a = assign_labels(lines, [LabelAnchor(50, 5, 325)], max_distance=15)
    assert all(r.value is None for r in a)


def test_conflicting_manual_values_and_manual_priority():
    line = [[[0, 0], [100, 0]]]
    a = assign_labels(
        line, [LabelAnchor(10, 0, 325), LabelAnchor(80, 0, 330, 0.8, "ocr")]
    )
    assert a[0].value == 325 and a[0].source == "manual"
    a = assign_labels(line, [LabelAnchor(10, 0, 325), LabelAnchor(80, 0, 330)])
    assert a[0].value is None and a[0].reason == "conflicting labels"


def test_ocr_anchor_brackets_aligned_gap_only():
    lines = [[[0, 0], [30, 0]], [[70, 0], [100, 0]], [[0, 90], [100, 90]]]
    result = assign_labels(
        lines, [LabelAnchor(50, 0, 340, 0.9, "ocr")], max_distance=30
    )
    assert [r.value for r in result] == [340, 340, None]
    assert result[0].reason == "aligned label gap"


def test_arcgis_palette_and_bool():
    image = np.array([[16, 1, 16], [1, 0, 1]], dtype=np.uint8)
    result = _paper_u8(image)
    assert result[1, 1] == 0
    assert np.all(result[image > 0] == 255)
    assert np.array_equal(_paper_u8(image.astype(bool)), result)


def test_detached_ocr_does_not_label_nearby_parallel_contour():
    lines = [[[0, 0], [100, 0]]]
    a = assign_labels(lines, [LabelAnchor(50, 20, 330, 0.9, "ocr")])
    assert a[0].value is None
    b = assign_labels(lines, [LabelAnchor(50, 2, 330, 0.9, "ocr")])
    assert b[0].value == 330


def test_ocr_roi_returns_original_pixel_coordinates(monkeypatch):
    import sys
    from types import SimpleNamespace

    from gravdigitizer.labels import detect_label_anchors

    def fake_ocr(image, **kwargs):
        assert image.shape == (50, 50)
        return {
            "text": ["32.5", "327", "350"],
            "conf": [95, 98, 50],
            "left": [10, 20, 30],
            "top": [15, 25, 35],
            "width": [8] * 3,
            "height": [10] * 3,
        }

    monkeypatch.setitem(
        sys.modules,
        "pytesseract",
        SimpleNamespace(
            image_to_data=fake_ocr,
            Output=SimpleNamespace(DICT=True),
            TesseractNotFoundError=RuntimeError,
        ),
    )
    result = detect_label_anchors(
        np.full((100, 100), 255, np.uint8),
        roi=(30, 20, 80, 70),
        angles=(0,),
        min_confidence=0.8,
        implicit_decimal_places=1,
        value_scale=10,
        unsigned_sign=1,
        value_range=(300, 400),
        value_step=5,
        localized=False,
    )
    assert result == [LabelAnchor(44, 40, 325, 0.95, "ocr", "32.5")]


def test_physical_negative_convention_does_not_override_explicit_sign():
    options = {"implicit_decimal_places": 1, "unsigned_sign": -1}
    assert _parse_ocr_number("385", **options) == -38.5
    assert _parse_ocr_number("38.0", **options) == -38.0
    assert _parse_ocr_number("38·5", **options) == -38.5
    assert _parse_ocr_number("−38,5", **options) == -38.5
    assert _parse_ocr_number("-385", **options) == -38.5
    assert _parse_ocr_number("+385", **options) == 38.5
    assert _parse_ocr_number("+ 38.5", **options) == 38.5
    assert (
        _parse_ocr_number("−385", unsigned_sign=1, implicit_decimal_places=1) == -38.5
    )
    assert _parse_ocr_number("385", implicit_decimal_places=1) is None
    assert _parse_ocr_number("38.5", implicit_decimal_places=1) is None
    assert _parse_ocr_number("+385", implicit_decimal_places=1) == 38.5
    assert _parse_ocr_number("-385", implicit_decimal_places=1) == -38.5
    with pytest.raises(ValueError):
        _parse_ocr_number("385", unsigned_sign=0)
    with pytest.raises(ValueError):
        _parse_ocr_number("-385", value_scale=-1)


def test_physical_range_step_only_after_sign_and_decimal_normalization():
    options = {
        "implicit_decimal_places": 1,
        "unsigned_sign": -1,
        "value_range": (-50, -20),
        "value_step": 0.5,
    }
    assert _parse_ocr_number("385", **options) == -38.5
    assert _parse_ocr_number("380", **options) == -38.0
    assert _parse_ocr_number("-38,0", **options) == -38.0
    assert _parse_ocr_number("387", **options) is None
    assert _parse_ocr_number("+385", **options) is None
    assert _parse_ocr_number("585", **options) is None


def test_separated_explicit_sign_is_not_ignored(monkeypatch):
    import sys
    from types import SimpleNamespace

    from gravdigitizer.labels import detect_label_anchors

    def fake_ocr(image, **kwargs):
        return {
            "text": ["+", "385", "-", "380", "375"],
            "conf": [92, 98, 95, 98, 96],
            "left": [9, 15, 34, 40, 70],
            "top": [20, 17, 50, 48, 75],
            "width": [4, 12, 4, 12, 12],
            "height": [4, 10, 4, 10, 10],
        }

    monkeypatch.setitem(
        sys.modules,
        "pytesseract",
        SimpleNamespace(
            image_to_data=fake_ocr,
            Output=SimpleNamespace(DICT=True),
            TesseractNotFoundError=RuntimeError,
        ),
    )
    anchors = detect_label_anchors(
        np.full((100, 100), 255, np.uint8),
        angles=(0,),
        min_confidence=0.8,
        implicit_decimal_places=1,
        unsigned_sign=-1,
        localized=False,
    )
    assert [a.value for a in anchors] == [38.5, -38, -37.5]
    assert [a.text for a in anchors] == ["+385", "-380", "375"]


def test_ambiguous_adjacent_sign_is_rejected_not_overridden():
    from gravdigitizer.labels import _signed_word

    data = {
        "text": ["+", "385"],
        "conf": [54, 99],
        "left": [9, 15],
        "top": [20, 17],
        "width": [4, 12],
        "height": [4, 10],
    }
    assert _signed_word(data, 1, min_confidence=0.8) == ""
    data["conf"][0] = 92
    assert _signed_word(data, 1, min_confidence=0.8) == "+385"


def test_unsigned_review_is_not_an_assignment_and_requires_manual_export(tmp_path):
    a = LabelAnchor(50, 0, 38.5, 0.99, "ocr_unsigned", "385")
    lines = [[[0, 0], [100, 0]]]
    assert assign_labels(lines, [a])[0].value is None
    csv = tmp_path / "provisional.csv"
    csv.write_text("x,y,value,confidence,source,text\n50,0,38.5,.99,ocr_unsigned,385\n")
    with pytest.raises(ValueError, match="provisional unsigned OCR anchor"):
        load_label_anchors(csv)
    csv.write_text("x,y,value,source\n50,0,-38.5,manual\n")
    assert assign_labels(lines, load_label_anchors(csv))[0].value == -38.5


def test_unsigned_review_does_not_override_explicit_signed_candidate():
    from gravdigitizer.labels import _deduplicate_anchors

    signed = LabelAnchor(50, 50, -38.5, 0.82, "ocr", "-385")
    review = LabelAnchor(51, 50, 38.5, 0.99, "ocr_unsigned", "385")
    assert _deduplicate_anchors([signed, review]) == [signed]
    assert _deduplicate_anchors([review]) == [review]


def test_detection_returns_review_magnitudes_only_when_enabled(monkeypatch):
    import sys
    from types import SimpleNamespace

    from gravdigitizer.labels import detect_label_anchors

    def fake_ocr(image, **kwargs):
        return {
            "text": ["385", "-380", "+375", "327", "530", "broken"],
            "conf": [97] * 6,
            "left": [10, 60, 110, 160, 210, 260],
            "top": [20] * 6,
            "width": [12] * 6,
            "height": [12] * 6,
        }

    monkeypatch.setitem(
        sys.modules,
        "pytesseract",
        SimpleNamespace(
            image_to_data=fake_ocr,
            Output=SimpleNamespace(DICT=True),
            TesseractNotFoundError=RuntimeError,
        ),
    )
    im = np.full((100, 300), 255, np.uint8)
    options = {
        "angles": (0,),
        "implicit_decimal_places": 1,
        "value_range": (-50, -20),
        "value_step": 0.5,
        "localized": False,
    }
    result = detect_label_anchors(im, **options)
    assert [(a.source, a.value) for a in result] == [("ocr", -38.0)]
    result = detect_label_anchors(im, include_unsigned_review=True, **options)
    assert [(a.source, a.value, a.text) for a in result] == [
        ("ocr_unsigned", 38.5, "385"),
        ("ocr", -38.0, "-380"),
    ]
    result = detect_label_anchors(
        im, unsigned_sign=-1, include_unsigned_review=True, **options
    )
    assert [(a.source, a.value) for a in result] == [("ocr", -38.5), ("ocr", -38.0)]


def test_default_unknown_review_accepts_both_physical_sign_possibilities():
    from gravdigitizer.labels import _unsigned_review_magnitude

    assert (
        _unsigned_review_magnitude(
            "385",
            value_scale=1,
            implicit_decimal_places=1,
            value_range=(-50, -20),
            value_step=0.5,
        )
        == 38.5
    )
    assert (
        _unsigned_review_magnitude(
            "385",
            value_scale=1,
            implicit_decimal_places=1,
            value_range=(20, 50),
            value_step=0.5,
        )
        == 38.5
    )
    assert (
        _unsigned_review_magnitude(
            "385",
            value_scale=1,
            implicit_decimal_places=1,
            value_range=None,
            value_step=None,
        )
        == 38.5
    )
    assert (
        _unsigned_review_magnitude(
            "-385",
            value_scale=1,
            implicit_decimal_places=1,
            value_range=None,
            value_step=None,
        )
        is None
    )


def test_lower_unsigned_review_threshold_never_weakens_assignment(monkeypatch):
    import sys
    from types import SimpleNamespace

    from gravdigitizer.labels import detect_label_anchors

    def fake_ocr(image, **kwargs):
        return {
            "text": ["385", "-375", "-380", "360", "365"],
            "conf": [65, 65, 91, 58, 87],
            "left": [10, 60, 110, 160, 210],
            "top": [20] * 5,
            "width": [12] * 5,
            "height": [12] * 5,
        }

    monkeypatch.setitem(
        sys.modules,
        "pytesseract",
        SimpleNamespace(
            image_to_data=fake_ocr,
            Output=SimpleNamespace(DICT=True),
            TesseractNotFoundError=RuntimeError,
        ),
    )
    im = np.full((100, 300), 255, np.uint8)
    options = {
        "angles": (0,),
        "implicit_decimal_places": 1,
        "value_range": (-50, 50),
        "value_step": 0.5,
        "localized": False,
        "min_confidence": 0.8,
    }
    unchanged = detect_label_anchors(im, include_unsigned_review=True, **options)
    assert [(a.source, a.value) for a in unchanged] == [
        ("ocr", -38.0),
        ("ocr_unsigned", 36.5),
    ]
    expanded = detect_label_anchors(
        im, include_unsigned_review=True, review_min_confidence=0.6, **options
    )
    assert [(a.source, a.value) for a in expanded] == [
        ("ocr_unsigned", 38.5),
        ("ocr", -38.0),
        ("ocr_unsigned", 36.5),
    ]
    lines = [
        [[10, 26], [22, 26]],
        [[60, 26], [72, 26]],
        [[110, 26], [122, 26]],
        [[160, 26], [172, 26]],
        [[210, 26], [222, 26]],
    ]
    assert [a.value for a in assign_labels(lines, expanded)] == [
        None,
        None,
        -38.0,
        None,
        None,
    ]
    known_sign = detect_label_anchors(
        im,
        include_unsigned_review=True,
        review_min_confidence=0.6,
        unsigned_sign=-1,
        **options,
    )
    assert [(a.source, a.value) for a in known_sign] == [("ocr", -38.0), ("ocr", -36.5)]
    with pytest.raises(ValueError):
        detect_label_anchors(im, review_min_confidence=-0.1, **options)
