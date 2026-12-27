import cv2
import numpy as np

from gravdigitizer.gap_ocr import merge_gap_anchors, propose_gap_review_anchors
from gravdigitizer.labels import LabelAnchor, assign_labels


def _scan():
    im = np.full((220, 320), 255, np.uint8)
    cv2.putText(im, "385", (118, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    cv2.line(im, (5, 107), (110, 107), 0, 2)
    cv2.line(im, (185, 107), (315, 107), 0, 2)
    cv2.line(im, (5, 146), (315, 146), 0, 2)
    im = np.where(im < 128, 0, 255).astype(np.uint8)
    lines = [
        np.array([[5, 107], [110, 107]]),
        np.array([[185, 107], [315, 107]]),
        np.array([[5, 146], [315, 146]]),
    ]
    return im, lines


def test_gap_ocr_is_review_only_and_preserves_native_coordinates():
    im, lines = _scan()
    result = propose_gap_review_anchors(
        im,
        lines,
        recognizer=lambda _: ("385", 0.99),
        implicit_decimal_places=1,
        value_range=(-50.0, 50.0),
        value_step=0.5,
        glyph_height_px=20,
    )
    assert result.stats["new_anchors"] == 1
    assert len(result.proposals) == 1 and len(result.anchors) == 1
    anchor = result.anchors[0]
    assert anchor.source == "rapid_ocr_unsigned" and anchor.value == 38.5
    assert 130 < anchor.x < 160 and 100 < anchor.y < 120
    evidence = result.proposals[0]
    assert evidence.endpoints[0] == (110.0, 107.0)
    assert evidence.endpoints[1] == (185.0, 107.0)
    assert evidence.status == "added_review_candidate"
    assert all(a.value is None for a in assign_labels(lines, result.anchors))
    # No sign inferred except explicit sheet config, still review-only.
    signed = propose_gap_review_anchors(
        im,
        lines,
        recognizer=lambda _: ("385", 0.99),
        implicit_decimal_places=1,
        unsigned_sign=-1,
        value_range=(-50.0, -20.0),
        value_step=0.5,
        glyph_height_px=20,
    )
    assert signed.anchors[0].value == -38.5
    assert signed.anchors[0].source == "rapid_ocr_review"


def test_crossing_and_ambiguous_endpoint_pairs_never_reach_ocr():
    im, lines = _scan()
    calls = []

    def mocked(patch):
        calls.append(patch.shape)
        return ("385", 0.99)

    # A crossing stroke through the gap joins one numeral or spans the text band.
    crossing = im.copy()
    cv2.line(crossing, (145, 35), (145, 190), 0, 2)
    result = propose_gap_review_anchors(
        crossing, lines, recognizer=mocked, glyph_height_px=20
    )
    assert not result.anchors and not calls
    # Competing equally aligned endpoint pairs do not silently select one.
    duplicate = [*lines, lines[1].copy()]
    result = propose_gap_review_anchors(
        im, duplicate, recognizer=mocked, glyph_height_px=20
    )
    assert not result.anchors and not calls
    # A cached endpoint at a crossing/interior of an existing contour is not
    # an ink terminator; do not make a new bridge through ink already present.
    extended = im.copy()
    cv2.line(extended, (110, 107), (125, 107), 0, 1)
    result = propose_gap_review_anchors(
        extended, lines, recognizer=mocked, glyph_height_px=20
    )
    assert not result.anchors and not calls
    assert result.stats["termination_rejections"] >= 1


def test_magnitude_conflict_and_existing_dedup_never_assign():
    im, lines = _scan()
    calls = iter(("385", "390"))
    result = propose_gap_review_anchors(
        im,
        lines,
        recognizer=lambda _: (next(calls, "385"), 0.99),
        glyph_height_px=20,
        implicit_decimal_places=1,
        value_step=0.5,
    )
    assert not result.anchors
    assert result.proposals[0].status == "conflicting_magnitudes"
    old = LabelAnchor(145, 109, -38.5, 0.9, "ocr", "-385")
    unsigned = LabelAnchor(146, 109, 38.5, 0.95, "rapid_ocr_unsigned", "385")
    wrong = LabelAnchor(146, 109, 39, 0.95, "rapid_ocr_unsigned", "390")
    assert merge_gap_anchors([old], unsigned) == ([old], "duplicate_existing_anchor")
    assert merge_gap_anchors([old], wrong) == ([old], "conflicting_existing_anchor")


def test_explicit_sign_conflict_cannot_be_hidden_by_configured_range():
    im, lines = _scan()
    answers = iter(("+385", "385"))
    result = propose_gap_review_anchors(
        im,
        lines,
        recognizer=lambda _: (next(answers, "385"), 0.99),
        glyph_height_px=20,
        implicit_decimal_places=1,
        value_range=(-50.0, -20.0),
        value_step=0.5,
        unsigned_sign=-1,
    )
    assert not result.anchors
    assert result.proposals[0].status == "conflicting_signs"


def test_conflicting_explicit_magnitude_kept_even_if_sign_out_of_range():
    im, lines = _scan()
    answers = iter(("+390", "385"))
    result = propose_gap_review_anchors(
        im,
        lines,
        recognizer=lambda _: (next(answers, "385"), 0.99),
        glyph_height_px=20,
        implicit_decimal_places=1,
        value_range=(-50.0, -20.0),
        value_step=0.5,
        unsigned_sign=-1,
    )
    assert not result.anchors
    evidence = result.proposals[0]
    assert evidence.status == "conflicting_magnitudes"
    assert evidence.conflict_center is not None
    assert 130 < evidence.conflict_center[0] < 160
    assert 100 < evidence.conflict_center[1] < 120


def test_unrelated_geometry_crossing_veto_even_when_raster_ink_absent():
    im, lines = _scan()
    # Existing unmasked geometry can disagree with local raster crop, e.g.
    # a previously joined river/profile; this is contrary geometry evidence.
    crossed = [*lines, np.array([[146.0, 35.0], [146.0, 190.0]])]
    calls = []
    result = propose_gap_review_anchors(
        im,
        crossed,
        recognizer=lambda a: calls.append(a.shape) or ("385", 0.99),
        glyph_height_px=20,
    )
    assert not result.anchors and not calls
    assert result.stats["crossing_rejections"] >= 1


def test_contradictory_gap_cluster_order_independent_and_no_merged_anchor():
    from gravdigitizer.gap_ocr import GapOCRProposal, _resolve_proposal_clusters

    def prop(x, value):
        a = LabelAnchor(x, 100.0, value, 0.99, "rapid_ocr_review", str(value))
        return GapOCRProposal(
            (0, 1),
            ((x - 30, 100.0), (x + 30, 100.0)),
            0.9,
            0.9,
            60,
            0.9,
            (2, 2),
            (int(x - 35), 70, int(x + 35), 130),
            (("385", 0.99, "oriented_gap"),),
            a,
            "ocr_review_candidate",
        )

    a, b = prop(100.0, -38.5), prop(108.0, -39.0)
    for proposals in ([a, b], [b, a]):
        merged, resolved = _resolve_proposal_clusters([], proposals, 12.0)
        assert merged == []
        assert all(
            p.anchor is None and p.status == "conflicting_gap_cluster" for p in resolved
        )
        assert all(p.conflict_center is not None and p.readings for p in resolved)


def test_nearby_internal_conflict_blocks_other_gap_candidate():
    from dataclasses import replace

    from gravdigitizer.gap_ocr import GapOCRProposal, _resolve_proposal_clusters

    accepted = GapOCRProposal(
        (0, 1),
        ((70.0, 100.0), (130.0, 100.0)),
        0.9,
        0.9,
        60,
        0.9,
        (2, 2),
        (65, 70, 135, 130),
        (("385", 0.99, "oriented_gap"),),
        LabelAnchor(100.0, 100.0, 38.5, 0.99, "rapid_ocr_unsigned", "385"),
        "ocr_review_candidate",
    )
    ambiguous = replace(
        accepted,
        anchor=None,
        status="conflicting_magnitudes",
        conflict_center=(108.0, 100.0),
        readings=(
            ("385", 0.99, "oriented_gap"),
            ("390", 0.99, "localized_glyph_group"),
        ),
    )
    merged, proposals = _resolve_proposal_clusters([], [accepted, ambiguous], 12.0)
    assert not merged
    assert all(
        p.anchor is None and p.status == "conflicting_gap_cluster" for p in proposals
    )
