"""Regression for unsigned OCR glyphs overlapping a contour-arm extent.

The synthetic bitmap exercises actual optical geometry; recognition strings
are mocked to isolate the geometry acceptance policy.
"""

import numpy as np
import pytest
from shapely.geometry import LineString

from gravdigitizer import auto_values as av
from gravdigitizer._auto_value_glyphs import detect_with_context

ENDPOINTS = [(41, 50), (102, 50)]


def _raw(overlap, fragment):
    a = np.full((100, 160), 255, np.uint8)
    a[50, 10 : (49 if overlap else 42)] = 0
    a[50, 102:142] = 0
    glyphs = (
        "11110 00001 00001 01110 00001 00001 11110",
        "10010 10010 10010 11111 00010 00010 00010",
        "11111 10000 10000 11110 00001 00001 11110",
    )
    for i, glyph in enumerate(glyphs):
        v = np.repeat(
            np.repeat(
                np.array([[int(c) for c in r] for r in glyph.split()]), 2, axis=0
            ),
            2,
            axis=1,
        )
        if i == 0 and fragment:
            v[6] = 0
        a[32:46, 45 + 14 * i : 55 + 14 * i] = np.where(v, 0, 255)
    return a


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("fragment", [False, True])
@pytest.mark.parametrize("angle", [0, 180])
def test_unsigned_glyphs_respect_arm_extent(overlap, fragment, angle):
    ctx = av.context(_raw(overlap, fragment), ENDPOINTS)
    assert ctx["ok"]
    res = detect_with_context(ctx["paper"], ctx["endpoints"], angle=angle)
    assert res["raw_context"] and len(res["digits"]) == 3
    assert len(res["merged_components"]) == int(fragment)
    assert res["reason"] == (
        "digit intersects source-arm extent"
        if overlap
        else "no unique unambiguous leading dash"
    )


def _bridge_inputs():
    anchor = {
        "text": "345",
        "confidence": 0.99,
        "source": "rapid_ocr_review",
        "x": 65,
        "y": 39,
    }
    evidence = {
        "text": "345",
        "sign_state": "unknown",
        "readings": [{"region_index": 0, "text": "345", "source": "rapid_ocr_review"}],
    }
    row = {
        "layer": "main",
        "Id": 1,
        "candidate_index": 0,
        "accepted": True,
        "provisional_label_evidence": evidence,
        "text_bridges": [
            {
                "region_index": 0,
                "start": ENDPOINTS[0],
                "end": ENDPOINTS[1],
            }
        ],
        "class_name": "gravity_candidate",
        "reason": ["continuous_ink", "curved_shape"],
    }
    m = {
        "text_regions": [{"anchor": anchor, "glyph_count": 3, "removed_pixels": 50}],
        "semantic_classifications": [row],
        "label_convention": {},
    }
    ids = {1: LineString([(10, 50), *ENDPOINTS, (140, 50)])}
    csv_by = {
        ("main", 1): {
            "raw_text": "345",
            "candidate_source": "rapid_ocr_review",
            "region_index": "0",
        },
    }
    return m, ids, csv_by


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("fragment", [False, True])
@pytest.mark.parametrize("mode", ["0", "180", "abstain", "missing"])
def test_unsigned_bridge_rejects_arm_overlap_in_every_tier(
    monkeypatch, overlap, fragment, mode
):
    m, ids, csv_by = _bridge_inputs()

    def mock_tess(_ctx):
        if mode == "missing":
            raise av.pytesseract.TesseractNotFoundError
        if mode == "abstain":
            return []
        return [
            {
                "text": "345",
                "token": av.token("345"),
                "confidence": 0.95,
                "direction": int(mode),
                "alphabetic_conflict": False,
            }
        ]

    monkeypatch.setattr(av, "tess", mock_tess)
    (rec,) = av.bridge_records(m, _raw(overlap, fragment), ids, csv_by, ids, [])
    assert rec["draft_value"] == (None if overlap else -34.5)
    assert rec["strong_value"] == (
        -34.5 if not overlap and mode in ("0", "180") else None
    )
    if mode == "missing":
        assert rec["independent_tesseract_status"] == "unavailable"
