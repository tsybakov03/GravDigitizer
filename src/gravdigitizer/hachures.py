"""Conservative hachure evidence from original raster ink, with explicit semantics.

A short perpendicular terminal stroke is directional evidence, not a value.
Only a closed, geometrically unambiguous nested pair of agreeing directions
with an already assigned enclosing contour can support a one-step inference.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from skimage.morphology import skeletonize

from gravdigitizer.contours import PixelContour, ink_mask
from gravdigitizer.labels import LabelAssignment


@dataclass(frozen=True)
class HachureTick:
    root: tuple[float, float]
    tip: tuple[float, float]
    direction: str
    length_px: float
    normal_alignment: float


@dataclass(frozen=True)
class HachureEvidence:
    direction: str | None
    confidence: float
    ticks: tuple[HachureTick, ...]
    reason: str
    # Single-stroke review hint: never consumed by value inference.
    review_direction: str | None = None
    review_confidence: float = 0.0
    review_reason: str | None = None


def _ring(contour: PixelContour):
    if not contour.closed or len(contour.points) < 4:
        return None
    pts = np.asarray(contour.points, dtype=float)
    if not np.isfinite(pts).all():
        return None
    if np.linalg.norm(pts[0] - pts[-1]) > 2.0:
        return None
    poly = Polygon(pts)
    if not poly.is_valid or poly.area < 30:
        return None
    return poly


def _densify(pts):
    result = []
    for a, b in itertools.pairwise(pts):
        n = max(1, math.ceil(np.linalg.norm(b - a)))
        result.extend(a + (b - a) * t / n for t in range(n))
    result.append(pts[-1])
    return np.asarray(result)


def detect_hachures(
    image,
    contours: Sequence[PixelContour],
    *,
    min_tick_px: float = 4.0,
    max_tick_px: float = 22.0,
    corridor_px: float = 3.0,
    min_ticks: int = 2,
    color_mode: str = "auto",
) -> dict[int, HachureEvidence]:
    """Detect isolated short terminal strokes on the inside/outside of rings.

    Uses original ink (not pruned contour skeleton); parameters are working
    pixels and must be scaled if a scan has been substantially downsampled.
    Contradictory or single tick evidence is retained but direction withheld.
    """
    if not 0 < corridor_px < min_tick_px < max_tick_px or min_ticks < 2:
        raise ValueError("invalid hachure lengths or minimum tick count")
    ink = ink_mask(image, color_mode=color_mode)
    height, width = ink.shape
    result = {}
    for i, contour in enumerate(contours):
        poly = _ring(contour)
        if poly is None:
            continue
        coords = np.asarray(poly.exterior.coords)
        x0, y0, x1, y1 = poly.bounds
        pad = math.ceil(max_tick_px + 4)
        l, t = max(0, int(x0) - pad), max(0, int(y0) - pad)
        r, b = min(width, int(x1) + pad + 1), min(height, int(y1) + pad + 1)
        if r - l < 8 or b - t < 8 or (r - l) * (b - t) > 1_500_000:
            continue
        local = coords - [l, t]
        stroke = np.zeros((b - t, r - l), np.uint8)
        cv2.polylines(stroke, [np.rint(local).astype(np.int32)], True, 1, 1)
        dist = cv2.distanceTransform(1 - stroke, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        # Entire candidate component beyond the ring corridor must be short:
        # continuing lines, large text components and crossings don't qualify.
        remaining = ink[t:b, l:r] & (dist > corridor_px)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(
            remaining.astype(np.uint8), 8
        )
        ringpts = _densify(local)
        tree = cKDTree(ringpts)
        ticks = []
        for j in range(1, n):
            x, y, w, h, area = stats[j]
            if (
                area < 3
                or area > max_tick_px * max_tick_px
                or max(w, h) > max_tick_px + 3
            ):
                continue
            if max(w, h) < min_tick_px - corridor_px:
                continue
            yy, xx = np.nonzero(lab[y : y + h, x : x + w] == j)
            points = np.c_[xx + x, yy + y].astype(float)
            dvals, k = tree.query(points)
            near = int(np.argmin(dvals))
            far = int(np.argmax(dvals))
            if (
                dvals[near] > corridor_px + 2.0
                or not min_tick_px <= dvals[far] <= max_tick_px
            ):
                continue
            root = ringpts[k[near]]
            tip = points[far]
            v = tip - root
            length = float(np.linalg.norm(v))
            if not min_tick_px <= length <= max_tick_px + 2:
                continue
            # One root, not an arc running alongside the contour.
            attach = points[dvals <= corridor_px + 2]
            if np.ptp(attach, axis=0).max() > max(4.0, length * 0.55):
                continue
            # Skeleton must be a nearly straight, simple terminal stroke.
            component = lab[y : y + h, x : x + w] == j
            sk = skeletonize(np.pad(component, 1))
            dy, dx = np.nonzero(sk)
            if len(dx) < 3:
                continue
            s = np.c_[dx + x - 1, dy + y - 1].astype(float)
            shift = s - root
            along = shift @ v / length
            across = np.abs(shift @ np.array([-v[1], v[0]]) / length)
            if np.max(across) > max(2.5, length * 0.24) or np.ptp(along) < max(
                2.0, length * 0.35
            ):
                continue
            if len(s) > length * 1.35 + 3:
                continue
            # Local contour tangent, estimated either side of attachment.
            root_index = int(k[near])
            nn = len(ringpts) - 1
            q = max(3, round(length * 0.4))
            tangent = ringpts[(root_index + q) % nn] - ringpts[(root_index - q) % nn]
            tn = np.linalg.norm(tangent)
            if tn == 0:
                continue
            normal = abs(float(tangent[0] * v[1] - tangent[1] * v[0])) / (tn * length)
            if normal < 0.80:
                continue
            # Require a connected ink bridge through the corridor, not an
            # isolated annotation merely close to the ring.
            segment = np.rint(
                np.linspace(root, points[near], max(3, math.ceil(dvals[near]) + 1))
            ).astype(int)
            if not all(
                0 <= xx < r - l and 0 <= yy < b - t and ink[t + yy, l + xx]
                for xx, yy in segment
            ):
                continue
            root_world = root + [l, t]
            tip_world = tip + [l, t]
            from shapely.geometry import Point

            direction = "inward" if poly.contains(Point(tip_world)) else "outward"
            # Ensure the whole distal stroke lies on the same side.
            probe = s[np.linalg.norm(s - root, axis=1) > corridor_px + 1]
            if len(probe) < 2 or any(
                poly.contains(Point(p + [l, t])) != (direction == "inward")
                for p in probe
            ):
                continue
            ticks.append(
                HachureTick(
                    tuple(map(float, root_world)),
                    tuple(map(float, tip_world)),
                    direction,
                    length,
                    normal,
                )
            )
        # Deduplicate nearby strokes and reject opposing directions.
        kept = []
        for tick in sorted(ticks, key=lambda a: -a.normal_alignment):
            if all(
                np.linalg.norm(np.subtract(tick.root, k.root)) > max(5, corridor_px * 2)
                for k in kept
            ):
                kept.append(tick)
        directions = {tick.direction for tick in ticks}
        # A through-line cut by the corridor creates opposing tick fragments.
        if len(directions) > 1:
            result[i] = HachureEvidence(
                None, 0.0, tuple(kept), "conflicting tick directions"
            )
        elif len(kept) < min_ticks:
            # One well-attached perpendicular stroke on a ring much larger
            # than the stroke itself can help a reviewer. Small glyph-shaped
            # loops often have a terminal stroke too; exclude them here.
            review_direction = None
            review_confidence = 0.0
            review_reason = None
            if len(kept) == 1:
                tick = kept[0]
                if (
                    tick.normal_alignment >= 0.90
                    and tick.length_px >= max(min_tick_px + 2, corridor_px * 2)
                    and poly.length >= max(45, 4 * tick.length_px)
                    and poly.area >= max(90, 0.8 * tick.length_px**2)
                ):
                    review_direction = tick.direction
                    review_confidence = 0.40
                    review_reason = "single attached normal terminal stroke on non-glyph-scale ring; human review only"
            result[i] = HachureEvidence(
                None,
                0.0,
                tuple(kept),
                "insufficient independent terminal strokes",
                review_direction,
                review_confidence,
                review_reason,
            )
        else:
            confidence = min(0.95, 0.65 + 0.08 * len(kept))
            result[i] = HachureEvidence(
                kept[0].direction,
                confidence,
                tuple(kept),
                "consistent isolated perpendicular terminal strokes",
            )
    return result


def infer_hachure_values(
    contours: Sequence[PixelContour],
    assignments: Sequence[LabelAssignment],
    evidence: dict[int, HachureEvidence],
    *,
    step: float | None,
    convention: str | None,
) -> list[LabelAssignment]:
    """Infer at most one step from directly labelled immediate enclosing ring.

    Both rings must have agreeing, independently detected direction. Opposite
    signs imply a possible same-level reversal, not a reliable +/- increment.
    No unlabelled intermediary may be skipped; no cascading inferred values.
    """
    return _infer_nested(
        contours,
        assignments,
        evidence,
        step=step,
        convention=convention,
        trusted_sources={"manual", "ocr", "ocr_bridge"},
        result_source="hachure_inferred",
    )


def _infer_nested(
    contours, assignments, evidence, *, step, convention, trusted_sources, result_source
):
    if len(contours) != len(assignments):
        raise ValueError("contours and assignments differ in length")
    if convention not in (None, "decrease", "increase"):
        raise ValueError("unknown hachure convention")
    if step is not None and (not math.isfinite(step) or step <= 0):
        raise ValueError("step must be positive finite")
    if step is None or convention is None:
        return list(assignments)
    polygons = {i: p for i, c in enumerate(contours) if (p := _ring(c)) is not None}
    # Explicit conflict, ambiguity or provisional readings must remain null.
    # Unknown/review-only targets also must not acquire inferred values.
    absence_reasons = {
        "",
        "no nearby label",
        "no unambiguous label",
        "no confirmed label bridge",
    }
    result = list(assignments)
    for i, e in evidence.items():
        if (
            i not in polygons
            or assignments[i].value is not None
            or assignments[i].source != "unassigned"
            or assignments[i].reason not in absence_reasons
            or e.direction is None
        ):
            continue
        child = polygons[i]
        enclosing = sorted(
            (j for j, p in polygons.items() if j != i and p.contains(child)),
            key=lambda j: polygons[j].area,
        )
        if not enclosing:
            continue
        j = enclosing[0]
        parent = polygons[j]
        if parent.boundary.distance(child.boundary) <= 2:
            continue
        p_e = evidence.get(j)
        anchor = assignments[j]
        # Never cascade from previous spatial inferences or trust uncertain OCR.
        if (
            anchor.value is None
            or anchor.confidence < 0.8
            or anchor.source not in trusted_sources
            or p_e is None
            or p_e.direction != e.direction
        ):
            continue
        # A crossing/open candidate between the rings makes adjacency uncertain.
        # Ignore short detached fragments but do not extrapolate through longer traces.
        from shapely.geometry import LineString

        annulus = parent.difference(child)
        ambiguous = False
        for k, c in enumerate(contours):
            if k in (i, j) or c.length_px < 20 or len(c.points) < 2:
                continue
            line = LineString(c.points)
            if line.intersection(annulus).length > max(5, c.length_px * 0.1):
                ambiguous = True
                break
        if ambiguous:
            continue
        sign = -1 if convention == "decrease" else 1
        if e.direction == "outward":
            sign = -sign
        value = float(anchor.value) + sign * float(step)
        # Cross-check independently labelled immediate descendants. A known
        # inner adjacent level must not contradict this proposed level.
        # Do not impose one-step adjacency across another nested ring.
        contradictory = False
        for k, inner in polygons.items():
            if k in (i, j) or not child.contains(inner):
                continue
            if any(
                m not in (i, k) and child.contains(mid) and mid.contains(inner)
                for m, mid in polygons.items()
            ):
                continue
            inner_label = assignments[k]
            if inner_label.value is None:
                if (
                    inner_label.source == "unassigned"
                    and inner_label.reason not in absence_reasons
                ):
                    contradictory = True
                    break
                continue
            if (
                inner_label.confidence < 0.8
                or inner_label.source not in trusted_sources
            ):
                contradictory = True
                break
            inner_direction = evidence.get(k)
            if inner_direction is not None and inner_direction.direction == e.direction:
                expected = value + sign * float(step)
                if not math.isclose(
                    inner_label.value, expected, abs_tol=1e-7, rel_tol=0
                ):
                    contradictory = True
                    break
            elif abs(inner_label.value - value) > float(step) + 1e-7:
                contradictory = True
                break
        if contradictory:
            continue
        conf = min(0.75, anchor.confidence * e.confidence * p_e.confidence)
        result[i] = LabelAssignment(
            value,
            conf,
            result_source,
            f"parent contour {j}; anchor={anchor.value:g}; child/parent {e.direction}; convention={convention}; step={step:g}; one-step nesting candidate",
        )
    return result


@dataclass(frozen=True)
class HachureSuggestion:
    """A signed review suggestion, never a trusted contour assignment."""

    candidate_index: int
    parent_index: int
    seed_value: float
    seed_sign_state: str
    seed_confidence: float
    suggested_value: float
    delta: float
    confidence: float
    rule: str
    alternatives: tuple[float, ...] = ()
    review_only: bool = True


def _verified_provisional(record):
    """Validate a unique signed RapidOCR bridge review reading."""
    if not isinstance(record, Mapping) or record.get("review_only") is not True:
        return None
    if record.get("source") != "rapid_ocr_review" or record.get("sign_state") not in {
        "ocr_explicit_sign",
        "configured_sheet_sign",
    }:
        return None
    try:
        value = float(record["value"])
        confidence = float(record["confidence"])
        magnitude = float(record["magnitude"])
    except (ValueError, TypeError, KeyError):
        return None
    if (
        not math.isfinite(value)
        or not math.isfinite(confidence)
        or not 0.8 <= confidence <= 1
        or not math.isclose(abs(value), magnitude, abs_tol=1e-7)
    ):
        return None
    readings = record.get("readings")
    if not isinstance(readings, list) or not readings:
        return None
    indices = set()
    for reading in readings:
        if (
            not isinstance(reading, Mapping)
            or reading.get("review_only") is not True
            or reading.get("source") != "rapid_ocr_review"
            or reading.get("sign_state")
            not in {"ocr_explicit_sign", "configured_sheet_sign"}
        ):
            return None
        try:
            v = float(reading["value"])
            c = float(reading["confidence"])
            m = float(reading["magnitude"])
            idx = reading["region_index"]
            if (
                not isinstance(idx, int)
                or idx in indices
                or not 0.8 <= c <= 1
                or not math.isclose(value, v, abs_tol=1e-7, rel_tol=0)
                or not math.isclose(abs(v), m, abs_tol=1e-7, rel_tol=0)
            ):
                return None
            indices.add(idx)
        except (ValueError, TypeError, KeyError):
            return None
    return value, confidence


def suggest_hachure_values(
    contours: Sequence[PixelContour],
    assignments: Sequence[LabelAssignment],
    evidence: dict[int, HachureEvidence],
    *,
    provisional_labels: Mapping[int, Mapping],
    step: float | None,
    convention: str | None,
) -> list[HachureSuggestion]:
    """Evaluate signed provisional bridge seeds in an isolated review channel.

    Uses exactly the confirmed nesting/annulus/descendant checks, with explicit
    review-only seed source. Does not mutate assignments, grant trusted labels
    to seeds, or permit inferred suggestions to act as new seeds.
    """
    if len(contours) != len(assignments):
        raise ValueError("contours and assignments differ in length")
    # Keep provisional target conflicts and unknown sign visible as negative
    # evidence, even if an upstream assignment represented them as absent.
    work = list(assignments)
    seeds = {}
    allowed_reasons = {
        "",
        "no nearby label",
        "no unambiguous label",
        "no confirmed label bridge",
        "provisional label bridge",
        "nearby unresolved direct label evidence",
    }
    region_claims = {}
    for i, rec in provisional_labels.items():
        if not isinstance(rec, Mapping):
            continue
        readings = rec.get("readings")
        if not isinstance(readings, list):
            continue
        for reading in readings:
            if isinstance(reading, Mapping) and isinstance(
                reading.get("region_index"), int
            ):
                region_claims.setdefault(reading["region_index"], set()).add(i)
    for i, rec in provisional_labels.items():
        if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(work):
            raise ValueError("provisional label index invalid")
        old = assignments[i]
        validated = _verified_provisional(rec)
        if validated is not None and any(
            len(region_claims[r["region_index"]]) > 1 for r in rec["readings"]
        ):
            validated = None
        if old.value is not None:
            # A conflicting direct/provisional value cannot support a review
            # suggestion. Direct assignment is never changed outside this copy.
            if validated is None or not math.isclose(
                old.value, validated[0], abs_tol=1e-7, rel_tol=0
            ):
                work[i] = LabelAssignment(
                    None, 0, "unassigned", "conflicting provisional review evidence"
                )
            continue
        if old.source != "unassigned":
            # A rejected geometry is never a seed. Its unresolved direct
            # evidence still vetoes contradictory nearest-descendant checks.
            work[i] = LabelAssignment(
                None, 0, "unassigned", "provisional review geometry evidence"
            )
            continue
        if old.reason not in allowed_reasons:
            continue
        work[i] = LabelAssignment(None, 0, "unassigned", "provisional label bridge")
        if validated is None:
            continue
        value, confidence = validated
        work[i] = LabelAssignment(
            value,
            confidence,
            "provisional_hachure_seed",
            "unique signed RapidOCR bridge (review only)",
        )
        seeds[i] = rec
    proposals = _infer_nested(
        contours,
        work,
        evidence,
        step=step,
        convention=convention,
        trusted_sources={"manual", "ocr", "ocr_bridge", "provisional_hachure_seed"},
        result_source="hachure_review_suggestion",
    )
    polygons = {i: p for i, c in enumerate(contours) if (p := _ring(c)) is not None}
    output = []
    for i, proposed in enumerate(proposals):
        if (
            proposed.source != "hachure_review_suggestion"
            or proposed.value is None
            or i in provisional_labels
        ):
            continue
        child = polygons[i]
        enclosing = sorted(
            (j for j, p in polygons.items() if j != i and p.contains(child)),
            key=lambda j: polygons[j].area,
        )
        if not enclosing or enclosing[0] not in seeds:
            # This channel reports only review suggestions using a provisional
            # seed; confirmed-parent inference remains a separate operation.
            continue
        j = enclosing[0]
        record = seeds[j]
        value = float(record["value"])
        output.append(
            HachureSuggestion(
                candidate_index=i,
                parent_index=j,
                seed_value=value,
                seed_sign_state=str(record["sign_state"]),
                seed_confidence=float(record["confidence"]),
                suggested_value=float(proposed.value),
                delta=float(proposed.value) - value,
                confidence=min(0.65, proposed.confidence),
                rule=proposed.reason
                + "; provisional RapidOCR seed, human review required",
            )
        )
    return output
