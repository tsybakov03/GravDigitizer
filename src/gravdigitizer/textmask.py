"""Conservative OCR-guided separation of label ink from contour ink.

The recognized location is evidence, not a license to erase a rectangle.
Only small, isolated, collinear original-ink components can be suppressed.
All coordinates and the returned mask are in the working raster pixel space.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass

import cv2
import numpy as np

from gravdigitizer.labels import LabelAnchor, _paper_u8


@dataclass(frozen=True)
class TextRegion:
    """One reconstructed numeric glyph group, not a certified contour value."""

    anchor: LabelAnchor
    bbox: tuple[int, int, int, int]
    axis: tuple[float, float]
    glyph_count: int
    removed_pixels: int


@dataclass(frozen=True)
class TextMaskResult:
    mask: np.ndarray
    regions: list[TextRegion]
    # Sparse provenance for each proposed region. Bounding boxes may overlap
    # even when their foreground pixels do not.
    region_masks: tuple[np.ndarray, ...] = ()

    def mask_for_regions(self, indices) -> np.ndarray:
        """Reconstruct only the independently supported subset of proposed ink."""
        if len(self.region_masks) != len(self.regions):
            raise ValueError("missing per-region pixel provenance")
        selected = np.zeros_like(self.mask, dtype=bool)
        for idx in set(indices):
            if not isinstance(idx, (int, np.integer)) or not 0 <= idx < len(
                self.regions
            ):
                raise ValueError("invalid text region index")
            x0, y0, x1, y1 = self.regions[idx].bbox
            selected[y0:y1, x0:x1] |= self.region_masks[idx]
        return selected


def _minus_shape(labels, cid, axis, glyph_size):
    """Short isolated stroke parallel to the adjacent digit baseline."""
    yy, xx = np.where(labels == cid)
    if len(xx) < 3:
        return False
    pixels = np.column_stack((xx, yy)).astype(float)
    normal = np.array([-axis[1], axis[0]])
    longitudinal = float(np.ptp(pixels @ axis) + 1)
    transverse = float(np.ptp(pixels @ normal) + 1)
    if (
        longitudinal < 3
        or longitudinal < 1.8 * transverse
        or longitudinal > 0.9 * glyph_size + 1
        or transverse > max(2.5, 0.36 * glyph_size)
    ):
        return False
    _, singular, vectors = np.linalg.svd(
        pixels - pixels.mean(axis=0), full_matrices=False
    )
    return bool(
        abs(float(vectors[0] @ axis)) >= 0.90
        and singular[0] >= 1.8 * max(float(singular[-1]), 1e-8)
    )


def _group_geometry(points, spans, center):
    """Return geometric score/axis if components resemble one text baseline."""
    points = np.asarray(points, dtype=float)
    mean = points.mean(axis=0)
    _, _, vectors = np.linalg.svd(points - mean, full_matrices=False)
    axis = vectors[0]
    if axis[0] < 0 or (abs(axis[0]) < 1e-8 and axis[1] < 0):
        axis = -axis
    local = points - mean
    offsets = local @ axis
    orthogonal = np.linalg.norm(local - offsets[:, None] * axis, axis=1)
    step = np.diff(np.sort(offsets))
    size = float(np.median(spans))
    error = float(np.linalg.norm(center - mean))
    if (
        size <= 0
        or error > 0.65 * size
        or np.max(orthogonal) > 0.24 * size
        or not len(step)
        or np.min(step) < 0.38 * size
        or np.max(step) > 1.65 * size
        or np.min(step) < 0.48 * np.max(step)
        or np.max(spans) > 1.8 * np.min(spans)
    ):
        return None
    # Prefer the OCR center, tight baseline and approximately even character spacing.
    score = error / size + np.max(orthogonal) / size + 0.25 * np.std(step) / size
    return float(score), axis, size


def build_label_text_mask(
    image: np.ndarray,
    anchors: list[LabelAnchor],
    *,
    roi: tuple[int, int, int, int] | None = None,
    min_confidence: float = 0.8,
    min_digits: int = 3,
    max_glyph_px: int | None = None,
) -> TextMaskResult:
    """Propose isolated OCR-supported numeric glyph components for review.

    The output mask is a candidate, not independently confirmed text.
    An OCR engine can misread actual small closed contours as digits. The
    caller must preserve unmasked geometry for audit and apply only regions
    with independently corroborated gap evidence. No erase rectangle, dilation,
    inferred sign or direct contour edit happens here.
    OCR words with ambiguous group geometry or touching contour ink are left
    untouched. Components cut by the local crop/ROI edge are never removed.
    Manual point-on-contour anchors are ignored unless they carry explicit
    numeric text evidence. Values and confidence remain unchanged.
    """
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between zero and one")
    if min_digits not in (2, 3):
        raise ValueError("min_digits must be 2 or 3")
    ar = np.asarray(image)
    if ar.ndim not in (2, 3) or not ar.size:
        raise ValueError("image must be nonempty grayscale or RGB")
    h, w = ar.shape[:2]
    bx0, by0, bx1, by1 = (0, 0, w, h) if roi is None else roi
    if not (0 <= bx0 < bx1 <= w and 0 <= by0 < by1 <= h):
        raise ValueError("ROI is outside the raster")
    upper = (
        max_glyph_px
        if max_glyph_px is not None
        else max(26, min(80, round(max(h, w) * 0.013)))
    )
    if not isinstance(upper, int) or upper < 8 or upper > 200:
        raise ValueError("max_glyph_px must be an integer from 8 to 200")
    lower = max(6, min(11, round(max(h, w) * 0.0025)))
    mask = np.zeros((h, w), dtype=bool)
    regions = []
    region_masks = []
    for anchor in sorted(anchors, key=lambda a: a.confidence, reverse=True):
        if anchor.confidence < min_confidence or not anchor.text:
            continue
        word = str(anchor.text).strip().replace("−", "-").replace("–", "-")
        word = re.sub(r"^([+-])\s+", r"\1", word)
        if not re.fullmatch(r"[+-]?\d+(?:[.,·∙]\d+)?", word):
            continue
        digits = sum(c.isdigit() for c in word)
        if not min_digits <= digits <= 5:
            continue
        if not (bx0 <= anchor.x < bx1 and by0 <= anchor.y < by1):
            continue
        radius = math.ceil(upper * (digits / 2 + 1.1))
        x0 = max(bx0, math.floor(anchor.x) - radius)
        x1 = min(bx1, math.ceil(anchor.x) + radius + 1)
        y0 = max(by0, math.floor(anchor.y) - radius)
        y1 = min(by1, math.ceil(anchor.y) + radius + 1)
        paper = _paper_u8(ar[y0:y1, x0:x1])
        _, labels, stats, cents = cv2.connectedComponentsWithStats(
            (paper == 0).astype(np.uint8), 8
        )
        if len(stats) <= digits:
            continue
        x, y, width, height, area = stats.T
        span = np.maximum(width, height)
        inside = (
            (x > 0)
            & (y > 0)
            & (x + width < paper.shape[1])
            & (y + height < paper.shape[0])
        )
        density = area / np.maximum(width * height, 1)
        center = np.asarray([anchor.x - x0, anchor.y - y0])
        dist = np.linalg.norm(cents - center, axis=1)
        ids = np.flatnonzero(
            inside
            & (span >= lower)
            & (span <= upper)
            & (np.minimum(width, height) >= 3)
            & (area >= 12)
            & (area <= np.maximum(20, span**2 * 0.65))
            & (density >= 0.12)
            & (density <= 0.86)
            & (dist <= upper * (digits / 2 + 0.15))
        )
        ids = ids[np.argsort(dist[ids])][:14]
        choices = []
        for group in itertools.combinations(ids.tolist(), digits):
            g = np.asarray(group)
            geometry = _group_geometry(cents[g], span[g], center)
            if geometry is None:
                continue
            score, axis, size = geometry
            choices.append((score, group, axis, size))
        if not choices:
            continue
        choices.sort(key=lambda c: c[0])
        score, group, axis, size = choices[0]
        if len(choices) > 1 and choices[1][0] <= score + 0.16:
            # Competing groups near OCR position: no deletion.
            continue
        selected = list(group)
        points = cents[selected]
        mean = points.mean(axis=0)
        proj = (points - mean) @ axis
        # A detached explicit sign is removable only if it is short, isolated,
        # axis-aligned and unambiguously next to one outer glyph. The OCR may
        # have recognized rotated text, so either baseline end is permitted.
        # A plus-shaped glyph can be indistinguishable from a survey crossing;
        # preserve it unless independently recognized by a future symbol model.
        if word.startswith("-"):
            sign_candidates = []
            for cid in np.flatnonzero(
                inside
                & (area >= 3)
                & (area <= max(4, np.median(area[selected]) * 0.65))
                & (span >= 3)
                & (span <= size * 0.90)
            ):
                if cid in selected:
                    continue
                delta = cents[cid] - mean
                along = float(delta @ axis)
                across = float(np.linalg.norm(delta - along * axis))
                outside = max(float(proj.min() - along), float(along - proj.max()))
                if (
                    0.32 * size <= outside <= 1.12 * size
                    and across <= 0.26 * size
                    and _minus_shape(labels, cid, axis, size)
                ):
                    sign_candidates.append(int(cid))
            if len(sign_candidates) == 1:
                selected.extend(sign_candidates)
        # A decimal point is similarly tiny and inside the numeric baseline.
        if any(c in word for c in ".,·∙"):
            dots = []
            for cid in np.flatnonzero(
                inside
                & (area >= 2)
                & (area <= max(4, np.median(area[selected]) * 0.24))
                & (span <= size * 0.38)
            ):
                if cid in selected:
                    continue
                delta = cents[cid] - mean
                along = float(delta @ axis)
                across = float(np.linalg.norm(delta - along * axis))
                if (
                    proj.min() < along < proj.max()
                    and across <= 0.70 * size
                    and np.min(abs(proj - along)) >= 0.18 * size
                ):
                    dots.append(int(cid))
            if len(dots) == 1:
                selected.extend(dots)
        local_mask = np.isin(labels, selected)
        target = mask[y0:y1, x0:x1]
        if np.any(
            target & local_mask
        ):  # overlapping OCR words are duplicates/ambiguous
            continue
        target |= local_mask
        sy, sx = np.where(local_mask)
        bbox = (
            int(x0 + sx.min()),
            int(y0 + sy.min()),
            int(x0 + sx.max() + 1),
            int(y0 + sy.max() + 1),
        )
        regions.append(
            TextRegion(
                anchor,
                bbox,
                (float(axis[0]), float(axis[1])),
                digits,
                int(local_mask.sum()),
            )
        )
        region_masks.append(
            local_mask[sy.min() : sy.max() + 1, sx.min() : sx.max() + 1].copy()
        )
    return TextMaskResult(mask, regions, tuple(region_masks))


def assign_label_regions(
    polylines,
    regions,
    bridges,
    *,
    manual_anchors=(),
    trusted_ocr: bool = False,
    max_distance: float = 30.0,
    min_confidence: float = 0.8,
):
    """Attach OCR values only to an explicitly restored text gap.

    The bridges argument is one iterable of TextBridge records per final
    polyline, aligned in the same order. Duplicate claims of one region or
    conflicting values leave a contour unassigned. Manual anchors remain the
    first priority; provisional OCR readings are never accepted as values.
    """
    from gravdigitizer.labels import LabelAssignment, _polyline_distance, assign_labels

    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between zero and one")
    lines = list(polylines)
    regions = list(regions)
    bridges = list(bridges)
    if len(bridges) != len(lines):
        raise ValueError("one bridge list per polyline is required")
    manual_anchors = [a for a in manual_anchors if a.source == "manual"]
    manual = assign_labels(lines, manual_anchors, max_distance=max_distance)
    rejected_manual = set()
    for i, current in enumerate(manual):
        if current.value is not None or current.reason == "conflicting labels":
            continue
        line = np.asarray(lines[i], dtype=float)
        lo, hi = line.min(axis=0) - max_distance, line.max(axis=0) + max_distance
        for anchor in manual_anchors:
            point = np.array([anchor.x, anchor.y])
            if (
                np.all((point >= lo) & (point <= hi))
                and _polyline_distance(line, point) <= max_distance
            ):
                rejected_manual.add(i)
                break
    by_region = {}
    for i, records in enumerate(bridges):
        for bridge in records:
            region_index = bridge.region_index
            if not isinstance(region_index, int) or not 0 <= region_index < len(
                regions
            ):
                raise ValueError("bridge must reference valid text region")
            by_region.setdefault(region_index, set()).add(i)
    evidence = [[] for _ in lines]
    ambiguous = set()
    provisional = set()
    for region_index, paths in by_region.items():
        # One label region must correspond to exactly one restored contour.
        if len(paths) != 1:
            ambiguous.update(paths)
            continue
        i = next(iter(paths))
        a = regions[region_index].anchor
        if not trusted_ocr or a.source != "ocr" or a.confidence < min_confidence:
            provisional.add(i)
            continue
        evidence[i].append((a.value, a.confidence))
    result = []
    for i, (current, records) in enumerate(zip(manual, evidence, strict=True)):
        if current.value is not None or current.reason == "conflicting labels":
            result.append(current)
        elif i in rejected_manual:
            result.append(
                LabelAssignment(None, 0.0, "unassigned", "ambiguous manual label")
            )
        elif i in ambiguous:
            result.append(
                LabelAssignment(None, 0.0, "unassigned", "ambiguous label bridge")
            )
        elif i in provisional:
            result.append(
                LabelAssignment(None, 0.0, "unassigned", "provisional label bridge")
            )
        elif not records:
            result.append(
                LabelAssignment(None, 0.0, "unassigned", "no confirmed label bridge")
            )
        elif not all(math.isclose(v, records[0][0], abs_tol=1e-7) for v, _ in records):
            result.append(
                LabelAssignment(None, 0.0, "unassigned", "conflicting labels")
            )
        else:
            result.append(
                LabelAssignment(
                    records[0][0],
                    max(c for _, c in records),
                    "ocr",
                    "confirmed restored text gap",
                )
            )
    return result


def provisional_bridge_labels(
    polylines, regions, bridges, *, min_confidence: float = 0.8
) -> list[dict | None]:
    """Report review-only OCR readings paired with unique restored geometry.

    The physical signed value is null for unknown sign, while its recognized
    magnitude remains available. A recognized or explicitly configured sign
    is still only a review suggestion here. Conflicting readings stay null,
    with their evidence retained. These dictionaries must not be used to
    populate Z_mGal, infer neighboring values or bypass human validation.
    """
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between zero and one")
    lines, regions, bridges = list(polylines), list(regions), list(bridges)
    if len(lines) != len(bridges):
        raise ValueError("one bridge list per polyline is required")
    claims = {}
    for i, records in enumerate(bridges):
        for record in records:
            idx = record.region_index
            if not isinstance(idx, int) or not 0 <= idx < len(regions):
                raise ValueError("bridge must reference valid text region")
            claims.setdefault(idx, set()).add(i)
    evidence = [[] for _ in lines]
    for idx, paths in claims.items():
        a = regions[idx].anchor
        if (
            len(paths) != 1
            or a.source
            not in ("ocr_unsigned", "rapid_ocr_unsigned", "rapid_ocr_review")
            or a.confidence < min_confidence
        ):
            continue
        unknown = a.source in ("ocr_unsigned", "rapid_ocr_unsigned")
        explicit = bool(a.text and a.text.lstrip().startswith(("+", "-", "−", "–")))
        evidence[next(iter(paths))].append(
            {
                "region_index": idx,
                "value": None if unknown else float(a.value),
                "magnitude": abs(float(a.value)),
                "sign_state": "unknown"
                if unknown
                else ("ocr_explicit_sign" if explicit else "configured_sheet_sign"),
                "confidence": float(a.confidence),
                "source": str(a.source),
                "text": a.text,
                "review_only": True,
            }
        )
    output = []
    for records in evidence:
        if not records:
            output.append(None)
            continue
        best = max(records, key=lambda a: a["confidence"])
        magnitudes = [r["magnitude"] for r in records]
        signed = [r["value"] for r in records if r["value"] is not None]
        if any(
            not math.isclose(m, magnitudes[0], abs_tol=1e-7) for m in magnitudes
        ) or any(not math.isclose(v, signed[0], abs_tol=1e-7) for v in signed):
            output.append(
                {
                    "value": None,
                    "magnitude": None,
                    "sign_state": "conflict",
                    "confidence": float(best["confidence"]),
                    "source": str(best["source"]),
                    "text": best["text"],
                    "region_index": best["region_index"],
                    "review_only": True,
                    "readings": records,
                }
            )
        else:
            # Even one unresolved sign on the line keeps the candidate sign
            # open. Geometry support must not manufacture a physical sign.
            chosen = dict(best)
            if any(r["value"] is None for r in records):
                chosen["value"] = None
                chosen["sign_state"] = "unknown"
            chosen["readings"] = records
            output.append(chosen)
    return output
