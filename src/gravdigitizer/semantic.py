"""Conservative semantic triage of monochrome gravity-map line candidates.

Scores are morphological evidence, not calibrated class probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from gravdigitizer.contours import PixelContour, ink_mask


@dataclass(frozen=True)
class ContourClassification:
    class_name: str
    confidence: float
    reason: tuple[str, ...]


@dataclass(frozen=True)
class _Evidence:
    length: float
    span: float
    chord: float
    center: np.ndarray
    axis: np.ndarray
    deviation: float
    radial_width: float
    ink_fraction: float
    gap_runs: int
    sharp_turns: float
    near_axis: bool
    straight: bool
    gap_fraction: float
    periodic_gaps: bool
    stroke_width: float
    turn_reversal_density: float


def _resample(points: np.ndarray, step: float) -> tuple[np.ndarray, float]:
    p = np.asarray(points, dtype=float)
    if len(p) < 2:
        return p, 0.0
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    total = float(cum[-1])
    if total < step:
        return p, total
    samples = np.r_[np.arange(0, total, step), total]
    return np.column_stack([np.interp(samples, cum, p[:, i]) for i in range(2)]), total


def _glyph_scale(contours: list[PixelContour], shape: tuple[int, int]) -> float:
    spans = []
    for c in contours:
        p = np.asarray(c.analysis_points, dtype=float)
        if len(p) < 2:
            continue
        sx, sy = np.ptp(p, axis=0)
        if min(sx, sy) > 0 and max(sx, sy) / min(sx, sy) < 3.5:
            span = float(np.hypot(sx, sy))
            if 5 <= span <= max(40, min(shape) * 0.012):
                spans.append(span)
    if len(spans) >= 6:
        return float(np.clip(np.percentile(spans, 40), 6, 40))
    return float(np.clip(max(shape) / 230, 9, 24))


def _component_glyph_scale(mask: np.ndarray, contours: list[PixelContour]) -> float:
    # Compact isolated *ink* components estimate character height even when
    # min-length omits most glyphs from the vector candidate population.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    del labels
    w, h, area = stats[1:, 2:5].T
    span = np.hypot(w, h)
    upper = float(np.clip(max(mask.shape) / 100, 25, 50))
    keep = (
        (area >= 10)
        & (span > 5)
        & (span <= upper)
        & (np.maximum(w, h) / np.maximum(1, np.minimum(w, h)) < 3.5)
        & (area / np.maximum(1, w * h) > 0.10)
    )
    if keep.sum() >= 12:
        return float(np.clip(np.percentile(span[keep], 75), 6, 45))
    return _glyph_scale(contours, mask.shape)


def _evidence(
    c: PixelContour,
    width: np.ndarray,
    background: np.ndarray,
    mask: np.ndarray,
    glyph: float,
) -> _Evidence:
    points = c.analysis_points
    p, length = _resample(points, 1.0)
    if len(p) < 2:
        p = np.zeros((2, 2), dtype=float)
    h, w = width.shape
    x = np.clip(np.rint(p[:, 0]).astype(int), 0, w - 1)
    y = np.clip(np.rint(p[:, 1]).astype(int), 0, h - 1)
    exact = width[y, x] > 0
    good = background[y, x] <= 1.3
    # Masked-label bridges are already independently bracketed in geometry;
    # do not confuse the intentional gap with a dotted river.
    known = np.zeros(len(p), dtype=bool)
    for bridge in c.text_bridges:
        a, b = np.array(bridge.start), np.array(bridge.end)
        delta = b - a
        norm2 = float(delta @ delta)
        if norm2 == 0:
            continue
        t = (p - a) @ delta / norm2
        dist = np.linalg.norm(p - a - t[:, None] * delta, axis=1)
        known |= (t >= 0) & (t <= 1) & (dist <= 1.5)
    padded = np.r_[False, ~(good | known), False].astype(np.int8)
    starts = np.flatnonzero(np.diff(padded) == 1)
    ends = np.flatnonzero(np.diff(padded) == -1)
    valid_gap = (ends - starts) >= max(2, round(glyph * 0.12))
    gaps = int(np.sum(valid_gap))
    lengths = (ends - starts)[valid_gap]
    locations = starts[valid_gap]
    cadence = np.diff(locations)
    gap_fraction = float(np.sum(lengths) / max(len(p), 1))
    periodic = bool(
        gaps >= 3
        and np.median(lengths) >= 2
        and np.mean(cadence) > 0
        and np.std(cadence) / np.mean(cadence) < 0.75
        and gaps / max(length, 1) > 1 / 45
    )
    # Estimate stroke width across the local tangent. Unlike distance-transform
    # radii, this separates a one-pixel and two-pixel raster stroke.
    qwidth, _ = _resample(points, max(3.0, glyph * 0.3))
    if len(qwidth) >= 2:
        tangent = np.gradient(qwidth, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-8)
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        counts = np.zeros(len(qwidth), float)
        for offset in np.arange(-3, 3.01, 0.5):
            qp = np.rint(qwidth + normal * offset).astype(int)
            counts += (
                mask[np.clip(qp[:, 1], 0, h - 1), np.clip(qp[:, 0], 0, w - 1)] * 0.5
            )
        stroke_width = (
            float(np.median(counts[counts > 0])) if np.any(counts > 0) else 0.0
        )
    else:
        stroke_width = 0.0

    span = float(np.linalg.norm(np.ptp(p, axis=0)))
    delta = p[-1] - p[0]
    chord = float(np.linalg.norm(delta))
    axis = delta / max(chord, 1e-8)
    center = p.mean(axis=0)
    ortho = np.array([-axis[1], axis[0]])
    dev = float(np.percentile(np.abs((p - p[0]) @ ortho), 90))
    radii = width[y, x]
    radial_width = float(np.median(radii[exact])) if exact.any() else 0.0
    near_axis = bool(min(abs(axis[0]), abs(axis[1])) < np.sin(np.deg2rad(12)))
    straight = bool(
        chord > 0.85 * length
        and dev <= max(2.2 * max(radial_width, 1.0), 0.012 * chord)
    )
    q, _ = _resample(points, max(3.0, glyph * 0.45))
    angles = np.diff(q, axis=0)
    if len(angles) > 1:
        norms = np.linalg.norm(angles, axis=1)
        cosine = np.sum(angles[:-1] * angles[1:], axis=1) / np.maximum(
            norms[:-1] * norms[1:], 1e-8
        )
        sharp = float(np.mean(cosine < 0.25))
    else:
        sharp = 0.0
    vpath, _ = _resample(points, max(2.5, glyph * 0.21))
    reversals = 0.0
    if len(vpath) >= 5:
        smooth = gaussian_filter1d(vpath, 1.0, axis=0, mode="nearest")
        velocity = np.diff(smooth, axis=0)
        theta = np.unwrap(np.arctan2(velocity[:, 1], velocity[:, 0]))
        turns = np.diff(theta)
        significant = turns[np.abs(turns) > 0.08]
        reversals = float(
            np.sum(significant[1:] * significant[:-1] < 0) * glyph / max(length, 1)
        )
    support = float((good | known).mean())
    return _Evidence(
        length,
        span,
        chord,
        center,
        axis,
        dev,
        radial_width,
        support,
        gaps,
        sharp,
        near_axis,
        straight,
        gap_fraction,
        periodic,
        stroke_width,
        reversals,
    )


def classify_contours(
    image: np.ndarray,
    contours: list[PixelContour],
    *,
    color_mode: str = "auto",
    threshold: float = 0.65,
    glyph_height_px: float | None = None,
) -> list[ContourClassification]:
    """Return one decision per candidate, in input order.

    gravity_candidate means supported by heuristic morphology, not proven
    geophysics. other_line denotes strong contrary evidence; ambiguous
    is reserved for cases that require visual review.
    """
    if not 0.5 <= threshold <= 0.95:
        raise ValueError("classification threshold must be between 0.5 and 0.95")
    if glyph_height_px is not None and not 4 <= glyph_height_px <= 200:
        raise ValueError("glyph_height_px must be 4..200")
    if not contours:
        return []
    mask = ink_mask(image, color_mode=color_mode).astype(np.uint8)
    width = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    background = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    glyph = float(glyph_height_px or _component_glyph_scale(mask, contours))
    data = [_evidence(c, width, background, mask, glyph) for c in contours]
    del width, background, mask
    # Repeated axis-aligned near-straight fragments form a corroborated
    # survey/grid run, unlike an isolated naturally straight contour.
    ids = [
        i
        for i, e in enumerate(data)
        if e.near_axis and e.straight and e.chord > 1.6 * glyph
    ]
    corroborated: set[int] = set()
    for pos, i in enumerate(ids):
        a = data[i]
        total = a.chord
        members = [i]
        normal = np.array([-a.axis[1], a.axis[0]])
        for j in ids[pos + 1 :]:
            b = data[j]
            if abs(float(np.dot(a.axis, b.axis))) < 0.996:
                continue
            delta = b.center - a.center
            across = abs(float(np.dot(delta, normal)))
            along = abs(float(np.dot(delta, a.axis)))
            if (
                across > max(2.5, 0.17 * glyph)
                or along > (a.chord + b.chord) / 2 + 5 * glyph
            ):
                continue
            if across < 1 and along < min(a.chord, b.chord) * 0.4:
                continue
            total += b.chord
            members.append(j)
        if len(members) > 1 and total >= 6 * glyph:
            corroborated.update(members)
    # A traced chain can turn onto a survey stroke at a junction. Inspect
    # segments along it for a sustained run within a corroborated corridor.
    mixed = set()
    for i, c in enumerate(contours):
        if i in corroborated or data[i].span < 3 * glyph:
            continue
        q, _ = _resample(c.analysis_points, max(2.0, glyph * 0.15))
        if len(q) < 3:
            continue
        for j in corroborated:
            b = data[j]
            normal = np.array([-b.axis[1], b.axis[0]])
            offset = q - b.center
            in_corridor = (np.abs(offset @ normal) < max(2.5, glyph * 0.17)) & (
                np.abs(offset @ b.axis) < b.chord / 2 + 5 * glyph
            )
            starts = np.flatnonzero(
                np.diff(np.r_[False, in_corridor, False].astype(np.int8)) == 1
            )
            ends = np.flatnonzero(
                np.diff(np.r_[False, in_corridor, False].astype(np.int8)) == -1
            )
            run = float(np.max(ends - starts, initial=0)) * max(2.0, glyph * 0.15)
            if run > max(3 * glyph, 0.13 * data[i].length):
                mixed.add(i)
                break
    # Detect a hydrographic trunk through transverse intersections with
    # multiple independent, smoother contour-like neighbors. A contour
    # intersected by one river is not itself a hydrographic trunk.
    sample, axes, owners = [], [], []
    for i, c in enumerate(contours):
        e = data[i]
        if i in corroborated or e.span < 2.5 * glyph or e.periodic_gaps:
            continue
        q, _ = _resample(c.analysis_points, max(2.5, min(4.0, glyph * 0.20)))
        if len(q) < 3:
            continue
        v = np.gradient(q, axis=0)
        v /= np.maximum(np.linalg.norm(v, axis=1)[:, None], 1e-8)
        sample.append(q)
        axes.append(v)
        owners.append(np.full(len(q), i, dtype=int))
    crossing = {i: set() for i in range(len(contours))}
    if sample:
        pts = np.concatenate(sample)
        directions = np.concatenate(axes)
        own = np.concatenate(owners)
        pairs = cKDTree(pts).query_pairs(r=2.8, output_type="ndarray")
        if len(pairs):
            a, b = pairs.T
            ok = (own[a] != own[b]) & (
                np.abs(np.sum(directions[a] * directions[b], axis=1)) < 0.55
            )
            for i, j in np.unique(
                np.sort(np.column_stack([own[a[ok]], own[b[ok]]]), axis=1), axis=0
            ):
                crossing[int(i)].add(int(j))
                crossing[int(j)].add(int(i))
    from gravdigitizer.hydro_graph import detect_hydrograph

    raw_hydro = detect_hydrograph(image, contours, glyph, color_mode=color_mode)
    # A perfectly smooth, long isocontour may cross a river and several
    # hachures/annotation stubs. Raw branch evidence alone is symmetric; do
    # not suppress the contour without thickness asymmetry or curvature cue.
    raw_hydro = {
        i: reasons
        for i, reasons in raw_hydro.items()
        if data[i].turn_reversal_density >= 0.20
        or "raw_graph_repeated_thin_transverse_crossings" in reasons
        or data[i].span < 4 * glyph
    }
    hydro = set(raw_hydro)
    for i, neighbors in crossing.items():
        e = data[i]
        if (
            contours[i].closed
            or contours[i].text_bridges
            or len(neighbors) < 3
            or e.span < 4 * glyph
            or e.turn_reversal_density < 0.32
        ):
            continue
        leaves = [
            j
            for j in neighbors
            if len(crossing[j]) <= 2
            and data[j].ink_fraction > 0.92
            and not data[j].straight
        ]
        if len(leaves) >= 3:
            med = float(np.median([data[j].stroke_width for j in leaves]))
            if e.stroke_width <= 0.85 * med or (
                len(leaves) >= 4 and e.stroke_width <= 1.05 * med
            ):
                hydro.add(i)
    # Thin, frequently reversing meanders are an additional hydro cue.
    # Require scale-normalized length and frequent reversals, not mere bend.
    widths = [
        e.stroke_width
        for e in data
        if e.span > 5 * glyph and e.ink_fraction > 0.95 and e.stroke_width > 0
    ]
    typical = float(np.median(widths)) if widths else 2.0
    meanders = {
        i
        for i, e in enumerate(data)
        if e.length > 3 * glyph
        and e.turn_reversal_density > 0.65
        and e.stroke_width <= 1.05 * typical
        and not contours[i].closed
        and not contours[i].text_bridges
    }
    # A short interrupted neighboring fragment on the same meander is also
    # ambiguous; bound propagation to two short, aligned thin fragments.
    endpoints = []
    endpoint_axes = []
    endpoint_owners = []
    for i, c in enumerate(contours):
        q, _ = _resample(c.analysis_points, max(2.5, glyph * 0.21))
        if len(q) < 3 or c.closed or c.text_bridges:
            continue
        for sign in (0, 1):
            z = q if sign == 0 else q[::-1]
            v = z[0] - z[min(4, len(z) - 1)]
            endpoints.append(z[0])
            endpoint_axes.append(v / max(np.linalg.norm(v), 1e-8))
            endpoint_owners.append(i)
    hydro_adjacent = set()
    if endpoints:
        ep = np.array(endpoints)
        ax = np.array(endpoint_axes)
        pairs = cKDTree(ep).query_pairs(glyph * 1.6, output_type="ndarray")
        first_seeds = hydro | meanders
        seeds = first_seeds
        # Max two small, comparable-width aligned fragments. The second
        # continuation requires stronger direction and relative thinness.
        for hop in range(2):
            new = set()
            for a, b in pairs:
                i, j = endpoint_owners[a], endpoint_owners[b]
                if (i in seeds) == (j in seeds):
                    continue
                if i not in seeds:
                    a, b = b, a
                    i, j = j, i
                if j in first_seeds or j in hydro_adjacent:
                    continue
                e = data[j]
                dist = float(np.linalg.norm(ep[b] - ep[a]))
                if (
                    e.length > 5 * glyph
                    or e.stroke_width > (1.1 if hop == 0 else 0.85) * typical
                    or dist < 2.5
                ):
                    continue
                d = (ep[b] - ep[a]) / dist
                alignment = min(float(ax[a] @ d), -float(ax[b] @ d))
                opposite = -float(ax[a] @ ax[b])
                if alignment > (0.70 if hop == 0 else 0.83) and opposite > (
                    0.60 if hop == 0 else 0.90
                ):
                    new.add(j)
            hydro_adjacent.update(new)
            seeds = new
            if not seeds:
                break
    out = []
    for i, e in enumerate(data):
        reasons = []
        # Tiny closed extrema can be real; keep ambiguous, not hard erased.
        if e.span <= 1.5 * glyph:
            out.append(
                ContourClassification(
                    "ambiguous", 0.20, ("compact_glyph_or_small_loop",)
                )
            )
            continue
        if e.periodic_gaps and e.gap_fraction >= 0.07:
            out.append(ContourClassification("other_line", 0.10, ("repeated_dashes",)))
            continue
        if i in corroborated:
            out.append(
                ContourClassification(
                    "other_line", 0.12, ("collinear_axis_survey_run",)
                )
            )
            continue
        if i in hydro_adjacent:
            out.append(
                ContourClassification(
                    "ambiguous", 0.35, ("hydrograph_neighbor_fragment",)
                )
            )
            continue
        if i in meanders:
            out.append(
                ContourClassification(
                    "ambiguous", 0.35, ("thin_rapid_direction_reversals",)
                )
            )
            continue
        if i in hydro:
            out.append(
                ContourClassification(
                    "ambiguous",
                    0.30,
                    raw_hydro.get(i, ("transverse_hydrographic_trunk",)),
                )
            )
            continue
        if i in mixed:
            out.append(
                ContourClassification("ambiguous", 0.30, ("mixed_survey_corridor",))
            )
            continue
        if e.radial_width <= 1.05 and e.span < 2 * glyph and e.chord < 0.8 * e.length:
            out.append(
                ContourClassification(
                    "ambiguous", 0.30, ("thin_small_topographic_loop",)
                )
            )
            continue
        if e.near_axis and e.straight and e.chord > 3.5 * glyph:
            out.append(
                ContourClassification("ambiguous", 0.35, ("straight_axis_stroke",))
            )
            continue
        score = 0.42
        if e.ink_fraction >= 0.97:
            score += 0.22
            reasons.append("continuous_ink")
        elif e.ink_fraction >= 0.93:
            score += 0.12
            reasons.append("mostly_continuous_ink")
        else:
            reasons.append("weak_ink_support")
        if e.span >= 2.8 * glyph:
            score += 0.12
            reasons.append("extends_beyond_glyph_scale")
        elif e.span >= 1.8 * glyph:
            score += 0.06
        if not e.straight and e.chord > 0:
            score += 0.14
            reasons.append("curved_shape")
        elif e.chord / max(e.length, 1) < 0.15 and e.span > 2.8 * glyph:
            score += 0.10
            reasons.append("large_loop")
        if e.sharp_turns > 0.17:
            well_supported_curve = (
                e.ink_fraction >= 0.97
                and not e.straight
                and e.span >= 1.8 * glyph
                and e.sharp_turns <= 0.25
            )
            score -= 0.10 if well_supported_curve else 0.20
            reasons.append("angular_or_mixed")
        if e.gap_runs >= 2 and e.gap_fraction > 0.07:
            score -= 0.10
            reasons.append("multiple_ink_gaps")
        if e.near_axis and e.straight:
            score -= 0.14
            reasons.append("possible_survey_stroke")
        score = float(np.clip(score, 0.0, 0.94))
        cls = "gravity_candidate" if score >= threshold else "ambiguous"
        out.append(ContourClassification(cls, score, tuple(reasons)))
    return out
