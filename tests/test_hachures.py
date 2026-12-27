import cv2
import numpy as np
import pytest

from gravdigitizer.contours import PixelContour
from gravdigitizer.hachures import (
    HachureEvidence,
    detect_hachures,
    infer_hachure_values,
)
from gravdigitizer.labels import LabelAssignment


def ring(r=45, center=(100, 100)):
    theta = np.linspace(0, 2 * np.pi, 181)
    pts = np.round(np.c_[np.cos(theta) * r, np.sin(theta) * r] + center).astype(float)
    return PixelContour(pts, 2 * np.pi * r, 0.95, True)


def ink_ring(img, contour, direction=None):
    points = contour.points.astype(np.int32)
    cv2.polylines(img, [points], True, 0, 1)
    if direction:
        center = points[:-1].mean(axis=0)
        for root in [points[0], points[90]]:
            v = (center - root) / np.linalg.norm(center - root)
            if direction == "outward":
                v = -v
            tip = np.rint(root + 12 * v).astype(int)
            cv2.line(img, tuple(root), tuple(tip), 0, 1)


@pytest.mark.parametrize("direction", ["inward", "outward"])
def test_direction(direction):
    img = np.full((220, 220), 255, np.uint8)
    c = ring()
    ink_ring(img, c, direction)
    evidence = detect_hachures(img, [c])[0]
    assert evidence.direction == direction
    assert len(evidence.ticks) == 2


def test_crossing_and_single():
    img = np.full((220, 220), 255, np.uint8)
    c = ring()
    ink_ring(img, c)
    cv2.line(img, (45, 100), (65, 100), 0, 1)
    cv2.line(img, (135, 100), (155, 100), 0, 1)
    e = detect_hachures(img, [c])[0]
    assert e.direction is None
    img[:] = 255
    ink_ring(img, c)
    cv2.line(img, (145, 100), (133, 100), 0, 1)
    assert detect_hachures(img, [c])[0].direction is None


def test_no_detached_stroke():
    img = np.full((220, 220), 255, np.uint8)
    c = ring()
    ink_ring(img, c)
    cv2.line(img, (140, 100), (131, 100), 0, 1)
    cv2.line(img, (60, 100), (69, 100), 0, 1)
    assert detect_hachures(img, [c])[0].direction is None


def test_inference_and_abstention():
    c = [ring(65), ring(30)]
    a = [
        LabelAssignment(-40.5, 1.0, "manual", "anchor"),
        LabelAssignment(None, 0, "unassigned", ""),
    ]
    e = {
        0: HachureEvidence("inward", 0.95, (), "test"),
        1: HachureEvidence("inward", 0.95, (), "test"),
    }
    assert (
        infer_hachure_values(c, a, e, step=0.5, convention="decrease")[1].value == -41
    )
    assert (
        infer_hachure_values(c, a, e, step=0.5, convention="increase")[1].value == -40
    )
    assert (
        infer_hachure_values(c, a, e, step=None, convention="decrease")[1].value is None
    )
    assert infer_hachure_values(c, a, e, step=0.5, convention=None)[1].value is None
    e[1] = HachureEvidence("outward", 0.95, (), "test")
    assert (
        infer_hachure_values(c, a, e, step=0.5, convention="decrease")[1].value is None
    )


def test_open_intermediary_blocks():
    c = [ring(65), ring(30)]
    points = np.array([[80, 145], [100, 145], [120, 145]], float)
    c.append(PixelContour(points, 40, 0.9, False))
    a = [LabelAssignment(-40.5, 1.0, "manual", "anchor")] + [
        LabelAssignment(None, 0, "unassigned", "")
    ] * 2
    e = {i: HachureEvidence("inward", 0.95, (), "test") for i in [0, 1]}
    assert (
        infer_hachure_values(c, a, e, step=0.5, convention="decrease")[1].value is None
    )


@pytest.mark.parametrize(
    "reason",
    [
        "conflicting labels",
        "ambiguous manual label",
        "ambiguous label bridge",
        "provisional label bridge",
    ],
)
def test_explicit_abstention_not_overwritten(reason):
    c = [ring(65), ring(30)]
    a = [
        LabelAssignment(-40.5, 1, "manual", "anchor"),
        LabelAssignment(None, 0, "unassigned", reason),
    ]
    e = {i: HachureEvidence("inward", 0.95, (), "test") for i in [0, 1]}
    assert infer_hachure_values(c, a, e, step=0.5, convention="decrease")[1] == a[1]


def test_short_plausible_intermediate_fragment_blocks():
    c = [
        ring(65),
        ring(30),
        PixelContour(
            np.array([[88, 145], [100, 145], [112, 145]], float), 24, 0.95, False
        ),
    ]
    a = [LabelAssignment(-40.5, 1, "manual", "anchor")] + [
        LabelAssignment(None, 0, "unassigned", "")
    ] * 2
    e = {i: HachureEvidence("inward", 0.95, (), "test") for i in [0, 1]}
    assert (
        infer_hachure_values(c, a, e, step=0.5, convention="decrease")[1].value is None
    )


@pytest.mark.parametrize("inner,expected", [(-38, None), (-41.5, -41)])
def test_known_immediate_descendant_consistency(inner, expected):
    c = [ring(65), ring(45), ring(20)]
    a = [
        LabelAssignment(-40.5, 1, "manual", "anchor"),
        LabelAssignment(None, 0, "unassigned", "no confirmed label bridge"),
        LabelAssignment(inner, 1, "manual", "anchor"),
    ]
    e = {i: HachureEvidence("inward", 0.95, (), "test") for i in [0, 1, 2]}
    assert (
        infer_hachure_values(c, a, e, step=0.5, convention="decrease")[1].value
        == expected
    )


def provisional(value=-40.5, sign="configured_sheet_sign", source="rapid_ocr_review"):
    reading = {
        "value": value,
        "magnitude": 40.5,
        "confidence": 0.95,
        "sign_state": sign,
        "source": source,
        "review_only": True,
        "region_index": 5,
        "text": "405",
    }
    return {**reading, "readings": [reading]}


@pytest.mark.parametrize("sign", ["configured_sheet_sign", "ocr_explicit_sign"])
def test_provisional_signed_suggestion_isolated(sign):
    from gravdigitizer.hachures import suggest_hachure_values

    c = [ring(65), ring(30)]
    a = [
        LabelAssignment(None, 0, "unassigned", "provisional label bridge"),
        LabelAssignment(None, 0, "unassigned", "no confirmed label bridge"),
    ]
    e = {i: HachureEvidence("inward", 0.95, (), "test") for i in [0, 1]}
    suggestions = suggest_hachure_values(
        c,
        a,
        e,
        provisional_labels={0: provisional(sign=sign)},
        step=0.5,
        convention="decrease",
    )
    assert len(suggestions) == 1
    s = suggestions[0]
    assert (
        s.candidate_index,
        s.parent_index,
        s.seed_value,
        s.suggested_value,
        s.delta,
    ) == (1, 0, -40.5, -41, -0.5)
    assert s.review_only and s.seed_sign_state == sign and s.confidence <= 0.65
    assert a[0].value is None and a[1].value is None
    assert all(
        v.value is None
        for v in infer_hachure_values(c, a, e, step=0.5, convention="decrease")
    )


@pytest.mark.parametrize(
    "record",
    [
        provisional(value=None, sign="unknown"),
        provisional(value=None, sign="conflict"),
        provisional(source="ocr_unsigned"),
        {**provisional(), "readings": []},
        {**provisional(), "confidence": 0.5},
    ],
)
def test_provisional_bad_seed_abstains(record):
    from gravdigitizer.hachures import suggest_hachure_values

    c = [ring(65), ring(30)]
    a = [
        LabelAssignment(None, 0, "unassigned", "provisional label bridge"),
        LabelAssignment(None, 0, "unassigned", ""),
    ]
    e = {i: HachureEvidence("inward", 0.95, (), "test") for i in [0, 1]}
    assert (
        suggest_hachure_values(
            c, a, e, provisional_labels={0: record}, step=0.5, convention="decrease"
        )
        == []
    )


def test_provisional_target_conflict_and_no_cascade():
    from gravdigitizer.hachures import suggest_hachure_values

    c = [ring(75), ring(45), ring(20)]
    a = [LabelAssignment(None, 0, "unassigned", "provisional label bridge")] + [
        LabelAssignment(None, 0, "unassigned", "")
    ] * 2
    e = {i: HachureEvidence("inward", 0.95, (), "test") for i in [0, 1, 2]}
    s = suggest_hachure_values(
        c, a, e, provisional_labels={0: provisional()}, step=0.5, convention="decrease"
    )
    assert [v.candidate_index for v in s] == [1]
    assert (
        suggest_hachure_values(
            c,
            a,
            e,
            provisional_labels={
                0: provisional(),
                1: provisional(value=None, sign="unknown"),
            },
            step=0.5,
            convention="decrease",
        )
        == []
    )
    a[1] = LabelAssignment(None, 0, "unassigned", "conflicting labels")
    assert (
        suggest_hachure_values(
            c,
            a,
            e,
            provisional_labels={0: provisional()},
            step=0.5,
            convention="decrease",
        )
        == []
    )


def test_provisional_seed_no_direction_or_intervening_line_abstains():
    from gravdigitizer.hachures import suggest_hachure_values

    c = [ring(65), ring(30)]
    a = [
        LabelAssignment(None, 0, "unassigned", "provisional label bridge"),
        LabelAssignment(None, 0, "unassigned", ""),
    ]
    e = {1: HachureEvidence("inward", 0.95, (), "test")}
    assert (
        suggest_hachure_values(
            c,
            a,
            e,
            provisional_labels={0: provisional()},
            step=0.5,
            convention="decrease",
        )
        == []
    )
    e[0] = e[1]
    c.append(
        PixelContour(
            np.array([[88, 145], [100, 145], [112, 145]], float), 24, 0.95, False
        )
    )
    a.append(LabelAssignment(None, 0, "unassigned", ""))
    assert (
        suggest_hachure_values(
            c,
            a,
            e,
            provisional_labels={0: provisional()},
            step=0.5,
            convention="decrease",
        )
        == []
    )


def test_provisional_duplicate_region_not_unique():
    from gravdigitizer.hachures import suggest_hachure_values

    c = [ring(65), ring(30), ring(15, center=(220, 220))]
    a = [
        LabelAssignment(None, 0, "unassigned", "provisional label bridge"),
        LabelAssignment(None, 0, "unassigned", ""),
        LabelAssignment(None, 0, "unassigned", "provisional label bridge"),
    ]
    e = {i: HachureEvidence("inward", 0.95, (), "test") for i in [0, 1]}
    assert (
        suggest_hachure_values(
            c,
            a,
            e,
            provisional_labels={0: provisional(), 2: provisional()},
            step=0.5,
            convention="decrease",
        )
        == []
    )


def test_provisional_rejected_descendant_veto():
    from gravdigitizer.hachures import suggest_hachure_values

    c = [ring(70), ring(45), ring(20)]
    a = [
        LabelAssignment(None, 0, "unassigned", "provisional label bridge"),
        LabelAssignment(None, 0, "unassigned", ""),
        LabelAssignment(None, 0, "unknown", "semantic_review"),
    ]
    e = {i: HachureEvidence("inward", 0.95, (), "test") for i in [0, 1, 2]}
    unknown = provisional(value=None, sign="unknown")
    unknown["readings"][0]["region_index"] = 6
    unknown["region_index"] = 6
    assert (
        suggest_hachure_values(
            c,
            a,
            e,
            provisional_labels={0: provisional(), 2: unknown},
            step=0.5,
            convention="decrease",
        )
        == []
    )


def test_single_tick_is_review_only_not_value_inference():
    img = np.full((220, 220), 255, np.uint8)
    c = ring(45)
    ink_ring(img, c)
    cv2.line(img, (145, 100), (133, 100), 0, 1)
    e = detect_hachures(img, [c])[0]
    assert e.direction is None
    assert e.review_direction == "inward"
    assert 0 < e.review_confidence < 0.5
    assert "review only" in e.review_reason


def test_single_glyph_scale_ring_no_review_direction():
    img = np.full((220, 220), 255, np.uint8)
    c = ring(6)
    ink_ring(img, c)
    cv2.line(img, (106, 100), (118, 100), 0, 1)
    e = detect_hachures(img, [c])[0]
    assert e.direction is None and e.review_direction is None
