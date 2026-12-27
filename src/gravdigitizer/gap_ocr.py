"""Experimental, geometry-first local OCR proposals for interrupted labels.

The input consists of native unmasked candidate centerlines, not verified
isoanomalies. No geometry is edited here. The proposal backend complements
full-image OCR; numeric/sign evidence is review-only and must still pass the
independent safe text-mask / bridge workflow before geometry is changed.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.spatial import cKDTree

from gravdigitizer.labels import (
    LabelAnchor,
    _localized_patches,
    _paper_u8,
    _remove_long_components,
)
from gravdigitizer.rapid_ocr import RapidLocalRecognizer, _review_number
from gravdigitizer.textmask import build_label_text_mask


@dataclass(frozen=True)
class GapOCRProposal:
    path_indices: tuple[int, int]
    endpoints: tuple[tuple[float, float], tuple[float, float]]
    geometry_score: float
    tangent_alignment: float
    gap_length_px: float
    glyph_score: float
    endpoint_ink_runs_px: tuple[int, int]
    crop_bbox: tuple[int, int, int, int]
    readings: tuple[tuple[str, float, str], ...]
    anchor: LabelAnchor | None
    status: str
    conflict_center: tuple[float, float] | None = None


@dataclass(frozen=True)
class GapOCRResult:
    anchors: list[LabelAnchor]
    proposals: list[GapOCRProposal]
    stats: dict[str, int]


def _endpoint_tangent(points, end, reach):
    pp = points if end == 0 else points[::-1]
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pp, axis=0), axis=1))]
    if cum[-1] < reach * 1.5:
        return None
    tip = np.array([np.interp(reach, cum, pp[:, i]) for i in (0, 1)])
    tangent = pp[0] - tip
    n = np.linalg.norm(tangent)
    return tangent / n if n > 5 else None


def _gap_crop(image, p, q, half, roi, inset=3):
    axis = q - p
    length = float(np.linalg.norm(axis))
    axis /= length
    normal = np.array([-axis[1], axis[0]])
    start = p + axis * inset
    transform = np.array(
        [
            [axis[0], axis[1], -float(start @ axis)],
            [normal[0], normal[1], half - float(start @ normal)],
        ]
    )
    bx0, by0, bx1, by1 = roi
    x0 = max(bx0, math.floor(min(p[0], q[0]) - half - 5))
    y0 = max(by0, math.floor(min(p[1], q[1]) - half - 5))
    x1 = min(bx1, math.ceil(max(p[0], q[0]) + half + 6))
    y1 = min(by1, math.ceil(max(p[1], q[1]) + half + 6))
    paper = _paper_u8(image[y0:y1, x0:x1])
    offset = np.array([x0, y0])
    transform[:, 2] += transform[:, :2] @ offset
    patch = cv2.warpAffine(
        paper,
        transform,
        (max(1, round(length - 2 * inset)), 2 * half + 1),
        flags=cv2.INTER_NEAREST,
        borderValue=255,
    )
    return patch, cv2.invertAffineTransform(transform), offset, paper, (x0, y0, x1, y1)


def _endpoint_ink_run(paper, p, q):
    """Check that the candidate endpoint is a terminator, not an X junction
    with a long continuation already drawn inside the proposed gap."""
    v = q - p
    v /= np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    h, w = paper.shape
    support = []
    for distance in range(23):
        samples = [p + distance * v + side * n for side in (-2, -1, 0, 1, 2)]
        support.append(
            any(
                paper[round(float(y)), round(float(x))] == 0
                for x, y in samples
                if 0 <= round(float(x)) < w and 0 <= round(float(y)) < h
            )
        )
    for k in range(1, len(support) - 2):
        if not any(support[k : k + 3]):
            return k
    return 23


def _glyph_evidence(patch, scale):
    """Require one isolated, aligned three-glyph group and reject a
    connected transverse stroke through the interior label corridor."""
    _, _, stats, centers = cv2.connectedComponentsWithStats(
        (patch == 0).astype(np.uint8), 8
    )
    x, y, w, h, area = stats.T
    span = np.maximum(w, h)
    density = area / np.maximum(w * h, 1)
    long_ids = np.flatnonzero((span > scale * 2.7) & (area > scale))
    for cid in long_ids:
        if cid == 0:
            continue
        if (
            y[cid] <= 1
            and y[cid] + h[cid] >= patch.shape[0] - 1
            and x[cid] > 2
            and x[cid] + w[cid] < patch.shape[1] - 2
        ):
            return None
    ids = np.flatnonzero(
        (span >= scale * 0.45)
        & (span <= scale * 1.9)
        & (np.minimum(w, h) >= 3)
        & (area >= 11)
        & (density >= 0.10)
        & (density <= 0.9)
        & (x > 0)
        & (y > 0)
        & (x + w < patch.shape[1])
        & (y + h < patch.shape[0])
    )
    ids = sorted(ids, key=lambda i: abs(centers[i, 1] - patch.shape[0] / 2))[:15]
    choices = []
    for tri in itertools.combinations(ids, 3):
        cc = centers[list(tri)]
        order = np.argsort(cc[:, 0])
        cc = cc[order]
        sp = span[list(tri)][order]
        ds = np.diff(cc[:, 0])
        typ = float(np.median(sp))
        if (
            min(ds) < 0.35 * typ
            or max(ds) > 1.65 * typ
            or min(ds) < 0.48 * max(ds)
            or np.ptp(cc[:, 1]) > typ * 0.65
            or max(sp) > 1.9 * min(sp)
            or abs(cc[:, 0].mean() - patch.shape[1] / 2) > typ * 0.9
            or abs(cc[:, 1].mean() - patch.shape[0] / 2) > typ * 0.7
        ):
            continue
        score = (
            1.0
            - abs(cc[:, 0].mean() - patch.shape[1] / 2) / (typ * 3)
            - np.ptp(cc[:, 1]) / (typ * 3)
        )
        choices.append((float(score), cc))
    choices.sort(key=lambda c: -c[0])
    if not choices or len(choices) > 1 and choices[1][0] > choices[0][0] - 0.08:
        return None
    return choices[0]


def _ocr_readings(
    patch,
    recognizer,
    *,
    min_confidence,
    value_range,
    value_step,
    value_scale,
    implicit_decimal_places,
    unsigned_sign,
    reference_side,
):
    raw = []
    parsed = []
    explicit_evidence = []

    def add(reading, source):
        if not reading:
            return
        word, confidence = reading
        confidence = float(confidence)
        word = str(word).strip().replace("−", "-").replace("–", "-").replace(" ", "")
        if not math.isfinite(confidence) or not min_confidence <= confidence <= 1:
            return
        raw.append((word, confidence, source))
        if not re.fullmatch(r"[+-]?[0-9]+(?:[.,·∙][0-9]+)?", word):
            return
        if sum(c.isdigit() for c in word) != 3:
            return
        if word.startswith(("+", "-")):
            uncalibrated = _review_number(
                word,
                value_scale=value_scale,
                implicit_decimal_places=implicit_decimal_places,
                unsigned_sign=None,
                value_range=None,
                value_step=None,
                include_unsigned_review=False,
            )
            if uncalibrated is not None:
                explicit_evidence.append(float(uncalibrated[0]))
        result = _review_number(
            word,
            value_scale=value_scale,
            implicit_decimal_places=implicit_decimal_places,
            unsigned_sign=unsigned_sign,
            value_range=value_range,
            value_step=value_step,
            include_unsigned_review=True,
        )
        if result is not None:
            value, tag = result
            parsed.append((word, confidence, source, value, tag))

    for angle in (0, 180):
        view = patch if angle == 0 else cv2.rotate(patch, cv2.ROTATE_180)
        view = cv2.copyMakeBorder(view, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
        add(recognizer(view), "oriented_gap")
    groups, locations, _ = _localized_patches(
        _remove_long_components(patch), max_groups=3, reference_side=reference_side
    )
    for group, loc in zip(groups, locations, strict=True):
        if np.linalg.norm(np.asarray(loc) - np.array(patch.shape[::-1]) / 2) > 30:
            continue
        padded = cv2.copyMakeBorder(group, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
        add(recognizer(padded), "localized_glyph_group")

    if not parsed:
        return tuple(raw), None, "ocr_no_calibrated_reading"
    magnitude = abs(float(parsed[0][3]))
    if any(not math.isclose(abs(float(r[3])), magnitude, abs_tol=1e-7) for r in parsed):
        return tuple(raw), None, "conflicting_magnitudes"
    # A magnitude plausible under either physical sign is still competing
    # evidence even when its explicit sign violates the configured range.
    plausible_explicit = [
        v
        for v in explicit_evidence
        if (
            value_range is None
            or any(
                value_range[0] <= sign * abs(v) <= value_range[1] for sign in (-1, 1)
            )
        )
        and (
            value_step is None
            or math.isclose(
                abs(v) / value_step, round(abs(v) / value_step), abs_tol=1e-6
            )
        )
    ]
    if any(
        not math.isclose(abs(v), magnitude, abs_tol=1e-7) for v in plausible_explicit
    ):
        return tuple(raw), None, "conflicting_magnitudes"
    signed = [r for r in parsed if r[4] == "rapid_ocr_review"]
    relevant_explicit = [
        v for v in explicit_evidence if math.isclose(abs(v), magnitude, abs_tol=1e-7)
    ]
    if relevant_explicit and any(
        not math.isclose(v, relevant_explicit[0], abs_tol=1e-7)
        for v in relevant_explicit
    ):
        return tuple(raw), None, "conflicting_signs"
    if (
        signed
        and relevant_explicit
        and any(
            not math.isclose(v, signed[0][3], abs_tol=1e-7) for v in relevant_explicit
        )
    ):
        return tuple(raw), None, "conflicting_signs"
    if signed and any(
        not math.isclose(r[3], signed[0][3], abs_tol=1e-7) for r in signed
    ):
        return tuple(raw), None, "conflicting_signs"
    # Explicit OCR signs or explicitly configured sign convention are still
    # provisional; prefer the reviewable signed evidence over magnitude-only.
    best = max(signed or parsed, key=lambda r: r[1])
    return tuple(raw), best, "ocr_review_candidate"


def merge_gap_anchors(
    existing: Iterable[LabelAnchor],
    new: LabelAnchor,
    *,
    radius: float = 12.0,
) -> tuple[list[LabelAnchor], str]:
    """Deduplicate against existing text anchors without replacing or
    silently downgrading their signed evidence. A conflict stays in audit."""
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be positive and finite")
    anchors = list(existing)
    near = [
        a
        for a in anchors
        if a.text is not None and math.hypot(a.x - new.x, a.y - new.y) <= radius
    ]
    if not near:
        return [*anchors, new], "added_review_candidate"
    unsigned = {"ocr_unsigned", "rapid_ocr_unsigned"}
    same = all(
        math.isclose(abs(a.value), abs(new.value), abs_tol=1e-7)
        and (
            a.source in unsigned
            or new.source in unsigned
            or math.isclose(a.value, new.value, abs_tol=1e-7)
        )
        for a in near
    )
    return (
        anchors,
        "duplicate_existing_anchor" if same else "conflicting_existing_anchor",
    )


def _unrelated_crosses_gap(paths, boxes, p, q, excluded, min_length):
    """Reject crossing/overlapping line evidence independent of raster glyphs."""
    lo, hi = np.minimum(p, q), np.maximum(p, q)
    active = np.flatnonzero(np.all((boxes[:, 0] <= hi) & (boxes[:, 1] >= lo), axis=1))
    v = q - p
    denom_v = float(v @ v)

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    for i in active:
        if i in excluded:
            continue
        path = paths[int(i)]
        seg = np.diff(path, axis=0)
        if float(np.sum(np.linalg.norm(seg, axis=1))) < min_length:
            continue
        delta = path[:-1] - p
        denom = cross(v, seg)
        ok = abs(denom) > 1e-8
        if np.any(ok):
            t = cross(delta[ok], seg[ok]) / denom[ok]
            u = cross(delta[ok], v) / denom[ok]
            if np.any((t > 0.10) & (t < 0.90) & (u >= -1e-8) & (u <= 1 + 1e-8)):
                return True
        parallel = ~ok & (abs(cross(delta, v)) / math.sqrt(denom_v) <= 1.0)
        if np.any(parallel):
            t0 = delta[parallel] @ v / denom_v
            t1 = (delta[parallel] + seg[parallel]) @ v / denom_v
            overlap = np.minimum(np.maximum(t0, t1), 0.9) - np.maximum(
                np.minimum(t0, t1), 0.1
            )
            if np.any(overlap > 0.15):
                return True
    return False


def _resolve_proposal_clusters(existing, proposals, radius):
    """Resolve nearby proposed values together, before merging any anchors.
    A conflict chain cannot leave an earlier contradictory anchor in output.
    """
    proposals = list(proposals)
    existing = list(existing)
    anchors = list(existing)
    centers = {}
    for i, proposal in enumerate(proposals):
        if proposal.anchor is not None:
            centers[i] = (proposal.anchor.x, proposal.anchor.y)
        elif proposal.conflict_center is not None:
            centers[i] = proposal.conflict_center
    groups = []
    remaining = set(centers)
    while remaining:
        group = [remaining.pop()]
        for i in group:
            nearby = {
                j for j in remaining if math.dist(centers[i], centers[j]) <= radius
            }
            group.extend(sorted(nearby))
            remaining.difference_update(nearby)
        groups.append(group)
    unsigned = {"ocr_unsigned", "rapid_ocr_unsigned"}
    for group in groups:
        valid = [i for i in group if proposals[i].anchor is not None]
        if not valid:
            continue
        aa = [proposals[i].anchor for i in valid]
        signed = [a.value for a in aa if a.source not in unsigned]
        conflict = (
            any(proposals[i].status.startswith("conflicting") for i in group)
            or any(
                not math.isclose(abs(a.value), abs(aa[0].value), abs_tol=1e-7)
                for a in aa
            )
            or any(not math.isclose(v, signed[0], abs_tol=1e-7) for v in signed)
        )
        if conflict:
            for i in group:
                proposals[i] = replace(
                    proposals[i],
                    anchor=None,
                    status="conflicting_gap_cluster",
                    conflict_center=centers[i],
                )
            continue
        # Compare *every* proposal against original page OCR, so a nearby
        # conflict can't hide when a different duplicate wins on confidence.
        existing_statuses = [
            merge_gap_anchors(existing, proposals[i].anchor, radius=radius)[1]
            for i in valid
        ]
        if "conflicting_existing_anchor" in existing_statuses:
            for i in valid:
                proposals[i] = replace(
                    proposals[i],
                    status="conflicting_existing_anchor",
                    conflict_center=centers[i],
                )
            continue
        if "duplicate_existing_anchor" in existing_statuses:
            for i in valid:
                proposals[i] = replace(proposals[i], status="duplicate_existing_anchor")
            continue
        best = max(
            valid,
            key=lambda i: (
                proposals[i].anchor.source not in unsigned,
                proposals[i].anchor.confidence,
                -proposals[i].anchor.x,
                -proposals[i].anchor.y,
            ),
        )
        anchors, status = merge_gap_anchors(
            anchors, proposals[best].anchor, radius=radius
        )
        proposals[best] = replace(proposals[best], status=status)
        for i in valid:
            if i != best:
                proposals[i] = replace(proposals[i], status="duplicate_existing_anchor")
    return anchors, proposals


def propose_gap_review_anchors(
    image: np.ndarray,
    contours: Iterable,
    *,
    existing_anchors: Iterable[LabelAnchor] = (),
    min_confidence: float = 0.8,
    value_range: tuple[float, float] | None = None,
    value_step: float | None = None,
    value_scale: float = 1.0,
    implicit_decimal_places: int = 0,
    unsigned_sign: int | None = None,
    roi: tuple[int, int, int, int] | None = None,
    max_proposals: int = 100,
    threads: int = 1,
    glyph_height_px: float | None = None,
    recognizer: Callable[[np.ndarray], tuple[str, float] | None] | None = None,
) -> GapOCRResult:
    """Propose local OCR anchored to unique facing contour endpoint pairs.

    Native pixel coordinates are (x=column,y=row). Candidate centerlines must
    be unmasked. Gap OCR only accepts review-only RapidOCR source tags;
    distinct glyph evidence, crossing/termination checks and a unique tangent
    pair constrain proposals. The function neither joins lines nor fills
    Z_mGal. Existing full-image anchors are preserved.
    """
    ar = np.asarray(image)
    if ar.ndim not in (2, 3) or not ar.size:
        raise ValueError("image must be nonempty grayscale or RGB")
    h, w = ar.shape[:2]
    frame = (0, 0, w, h) if roi is None else roi
    x0, y0, x1, y1 = frame
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("ROI is outside the raster")
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between zero and one")
    if not isinstance(max_proposals, int) or not 1 <= max_proposals <= 500:
        raise ValueError("max_proposals must be an integer from 1 to 500")
    if threads not in (1, 2):
        raise ValueError("RapidOCR threads must be 1 or 2")
    if unsigned_sign not in (None, -1, 1) or isinstance(unsigned_sign, bool):
        raise ValueError("unsigned_sign must be -1, 1 or None")
    if (
        not isinstance(implicit_decimal_places, int)
        or not 0 <= implicit_decimal_places <= 6
    ):
        raise ValueError("implicit_decimal_places must be an integer from 0 to 6")
    if not math.isfinite(value_scale) or value_scale <= 0:
        raise ValueError("value_scale must be positive and finite")
    if value_step is not None and (not math.isfinite(value_step) or value_step <= 0):
        raise ValueError("value_step must be a positive finite number")
    if value_range is not None and (
        len(value_range) != 2
        or not all(math.isfinite(v) for v in value_range)
        or value_range[0] > value_range[1]
    ):
        raise ValueError("value_range must be an ordered pair of finite numbers")
    if glyph_height_px is not None and (
        not math.isfinite(glyph_height_px) or not 6 <= glyph_height_px <= 100
    ):
        raise ValueError("glyph_height_px must be 6..100")
    scale = float(glyph_height_px or np.clip(max(h, w) * 0.0042, 12, 24))
    cv2.setNumThreads(threads)
    paths = [
        np.asarray(c.points if hasattr(c, "points") else c, dtype=float)
        for c in contours
    ]
    endpoints, tangents, indices = [], [], []
    for i, p in enumerate(paths):
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
            raise ValueError("candidate paths must be finite Nx2 pixel polylines")
        length = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
        if length < max(55, scale * 2.8) or np.linalg.norm(p[0] - p[-1]) < 2:
            continue
        for end in (0, -1):
            x, y = p[end]
            if not (x0 <= x < x1 and y0 <= y < y1):
                continue
            t = _endpoint_tangent(p, end, max(10, scale * 0.8))
            if t is not None:
                endpoints.append(p[end])
                tangents.append(t)
                indices.append(i)
    anchors = list(existing_anchors)
    stats = {
        "path_count": len(paths),
        "eligible_endpoints": len(endpoints),
        "aligned_pairs": 0,
        "crowded_endpoints": 0,
        "geometry_budget_exhausted": 0,
        "termination_rejections": 0,
        "crossing_rejections": 0,
        "glyph_pairs": 0,
        "unique_pairs": 0,
        "ocr_attempts": 0,
        "new_anchors": 0,
        "duplicates": 0,
        "conflicts": 0,
    }
    if len(endpoints) < 2:
        return GapOCRResult(anchors, [], stats)
    ep, ts = np.asarray(endpoints), np.asarray(tangents)
    boxes = np.asarray([(p.min(axis=0), p.max(axis=0)) for p in paths])
    pairs = []
    tree = cKDTree(ep)
    counts = tree.query_ball_point(ep, scale * 6, return_length=True)
    # A dense endpoint cloud cannot justify a unique pair. Avoid allocating
    # a quadratic query_pairs array and abstain in crowded neighborhoods.
    stats["crowded_endpoints"] = int(np.count_nonzero(counts > 128))

    def local_pairs():
        for ai in range(len(ep)):
            if counts[ai] > 128:
                continue
            for bi in tree.query_ball_point(ep[ai], scale * 6):
                if bi > ai and counts[bi] <= 128:
                    yield ai, bi

    for ai, bi in local_pairs():
        if indices[ai] == indices[bi]:
            continue
        p, q = ep[ai], ep[bi]
        distance = float(np.linalg.norm(q - p))
        if not scale * 1.7 <= distance <= scale * 6:
            continue
        axis = (q - p) / distance
        u, v = ts[ai], ts[bi]
        align = min(float(u @ axis), float(-v @ axis), float(-u @ v))
        if align < 0.84:
            continue
        stats["aligned_pairs"] += 1
        if stats["aligned_pairs"] > 10000:
            # Do not silently select order-dependent prefixes on an
            # abnormal dense sheet: preserve full-page OCR and report.
            stats["geometry_budget_exhausted"] = 1
            return GapOCRResult(anchors, [], stats)
        if _unrelated_crosses_gap(
            paths, boxes, p, q, {indices[ai], indices[bi]}, max(30.0, scale * 2)
        ):
            stats["crossing_rejections"] += 1
            continue
        half = max(14, min(64, round(scale * 1.15)))
        patch, inverse, offset, paper, bbox = _gap_crop(ar, p, q, half, frame)
        runs = (
            _endpoint_ink_run(paper, p - offset, q - offset),
            _endpoint_ink_run(paper, q - offset, p - offset),
        )
        if max(runs) > max(8, round(scale * 0.4)):
            stats["termination_rejections"] += 1
            continue
        evidence = _glyph_evidence(patch, scale)
        if evidence is None:
            continue
        glyph_score, centers = evidence
        score = (
            align * 0.55
            + glyph_score * 0.40
            + 0.05 * (1 - min(1, abs(distance - scale * 3.5) / (scale * 3.5)))
        )
        pairs.append(
            {
                "ai": int(ai),
                "bi": int(bi),
                "score": float(score),
                "align": align,
                "distance": distance,
                "glyph": glyph_score,
                "centers": centers,
                "patch": patch,
                "inverse": inverse,
                "offset": offset,
                "bbox": bbox,
                "runs": runs,
            }
        )
    stats["glyph_pairs"] = len(pairs)
    by_end = defaultdict(list)
    for pair in pairs:
        by_end[pair["ai"]].append(pair)
        by_end[pair["bi"]].append(pair)
    for choices in by_end.values():
        choices.sort(key=lambda p: -p["score"])
    unique = []
    for pair in pairs:
        if any(
            by_end[k][0] is not pair
            or len(by_end[k]) > 1
            and by_end[k][1]["score"] > pair["score"] - 0.10
            for k in (pair["ai"], pair["bi"])
        ):
            continue
        unique.append(pair)
    unique.sort(key=lambda p: -p["score"])
    stats["unique_pairs"] = len(unique)
    if not unique:
        return GapOCRResult(anchors, [], stats)
    read = RapidLocalRecognizer(threads=threads) if recognizer is None else recognizer
    proposals = []
    for pair in unique[:max_proposals]:
        stats["ocr_attempts"] += 1
        p, q = ep[pair["ai"]], ep[pair["bi"]]
        patch = pair["patch"]
        readings, best, status = _ocr_readings(
            patch,
            read,
            min_confidence=min_confidence,
            value_range=value_range,
            value_step=value_step,
            value_scale=value_scale,
            implicit_decimal_places=implicit_decimal_places,
            unsigned_sign=unsigned_sign,
            reference_side=max(h, w),
        )
        anchor = None
        center = np.mean(pair["centers"], axis=0)
        mapped = pair["inverse"] @ np.r_[center, 1.0] + pair["offset"]
        if best is not None:
            word, confidence, _, value, tag = best
            local = LabelAnchor(
                float(center[0]), float(center[1]), value, confidence, tag, word
            )
            confirmed = build_label_text_mask(
                patch,
                [local],
                min_confidence=min_confidence,
                max_glyph_px=min(200, round(scale * 2.2)),
            )
            if not confirmed.regions or abs(confirmed.regions[0].axis[0]) < 0.9:
                status = "ocr_glyph_geometry_disagrees"
            else:
                anchor = LabelAnchor(
                    float(mapped[0]), float(mapped[1]), value, confidence, tag, word
                )
        proposals.append(
            GapOCRProposal(
                (indices[pair["ai"]], indices[pair["bi"]]),
                (tuple(map(float, p)), tuple(map(float, q))),
                pair["score"],
                pair["align"],
                pair["distance"],
                pair["glyph"],
                pair["runs"],
                pair["bbox"],
                readings,
                anchor,
                status,
                tuple(map(float, mapped)) if status.startswith("conflicting") else None,
            )
        )
    anchors, proposals = _resolve_proposal_clusters(
        anchors, proposals, max(8, scale * 0.8)
    )
    stats["new_anchors"] = sum(p.status == "added_review_candidate" for p in proposals)
    stats["duplicates"] = sum(
        p.status == "duplicate_existing_anchor" for p in proposals
    )
    stats["conflicts"] = sum(p.status.startswith("conflicting") for p in proposals)
    return GapOCRResult(anchors, proposals, stats)
