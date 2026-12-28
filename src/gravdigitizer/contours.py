"""Conservative pixel-space tracing of monochrome geophysical contour scans.

Outputs are candidate line geometries, not a semantic interpretation. Contour
ink may touch annotation, survey lines, roads and map symbols; no values or
geospatial coordinates are inferred by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, sqrt

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize


@dataclass(frozen=True)
class TextBridge:
    region_index: int
    start: tuple[float, float]
    end: tuple[float, float]


@dataclass(frozen=True)
class PixelContour:
    """Candidate centreline; points are pixel-centre (column, row) coordinates."""

    points: np.ndarray
    length_px: float
    confidence: float
    closed: bool
    text_bridges: tuple[TextBridge, ...] = ()
    raw_points: np.ndarray | None = None

    @property
    def analysis_points(self) -> np.ndarray:
        """Return the unsimplified trace when available."""
        return self.points if self.raw_points is None else self.raw_points


def ink_mask(image: np.ndarray, *, color_mode: str = "auto") -> np.ndarray:
    """Return foreground ink; legacy palette 0/1/16 is ink/paper/exterior."""
    ar = np.asarray(image)
    if ar.ndim == 3 and ar.shape[-1] in (3, 4):
        ar = cv2.cvtColor(ar[..., :3].astype(np.float32), cv2.COLOR_RGB2GRAY)
    if ar.ndim != 2 or not ar.size:
        raise ValueError("image must be nonempty grayscale H×W or RGB H×W×3")
    if color_mode not in ("auto", "dark", "light"):
        raise ValueError("color_mode must be auto, dark, or light")
    finite = np.isfinite(ar)
    if not finite.any():
        return np.zeros(ar.shape, bool)
    low, high = (
        (float(ar.min()), float(ar.max()))
        if finite.all()
        else (float(ar[finite].min()), float(ar[finite].max()))
    )
    if low == high:
        return np.zeros(ar.shape, bool)
    sample = ar[:: max(1, ar.shape[0] // 1000), :: max(1, ar.shape[1] // 1000)]
    vals = set(np.unique(sample[np.isfinite(sample)]).tolist())
    if (
        color_mode == "auto"
        and high <= 16
        and low == 0
        and 1 in vals
        and vals <= {0, 1, 16}
    ):
        mask = (ar == 0).astype(np.uint8)
    else:
        if ar.dtype == np.uint8 and low == 0 and high == 255:
            grey = ar
        else:
            grey = np.nan_to_num(
                (ar.astype(np.float32) - low) * (255.0 / (high - low)),
                nan=255,
                posinf=255,
                neginf=255,
            ).astype(np.uint8)
        inverse = color_mode != "light"
        if color_mode == "auto":
            h, w = grey.shape
            inverse = (
                float(np.median(grey[h // 5 : h - h // 5, w // 5 : w - w // 5])) >= 127
            )
        _, mask = cv2.threshold(
            grey,
            0,
            1,
            (cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY) | cv2.THRESH_OTSU,
        )
    if not finite.all():
        mask[~finite] = 0
    h, w = mask.shape
    if np.any(mask[0]) or np.any(mask[-1]) or np.any(mask[:, 0]) or np.any(mask[:, -1]):
        _, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        ids = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        area = stats[ids, cv2.CC_STAT_AREA]
        bw = stats[ids, cv2.CC_STAT_WIDTH]
        bh = stats[ids, cv2.CC_STAT_HEIGHT]
        bad = ids[
            (ids > 0)
            & (area > 0.008 * w * h)
            & (bw > 0.10 * w)
            & (bh > 0.10 * h)
            & (area > 0.10 * bw * bh)
        ]
        if len(bad):
            # Large dense networks of thin contour strokes can also touch the
            # ROI boundary. A warped black exterior must contain broad filled
            # ink, not merely connected linework.
            k = max(3, round(min(h, w) * 0.002))
            k = k + 1 if k % 2 == 0 else k
            core = cv2.erode(mask, np.ones((k, k), np.uint8))
            thick = np.bincount(lab[core > 0], minlength=len(stats))
            bad = bad[thick[bad] > 0.30 * stats[bad, cv2.CC_STAT_AREA]]
            if len(bad):
                mask[np.isin(lab, bad)] = 0
    return mask.astype(bool)


def _small_mask(mask: np.ndarray, limit: int = 1200) -> tuple[np.ndarray, float]:
    scale = min(1.0, limit / max(mask.shape))
    small = cv2.resize(
        mask.astype(np.float32), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
    return small, scale


def _frame_from_lines(
    small: np.ndarray, angle: float | None = None
) -> np.ndarray | None:
    h, w = small.shape
    segments = cv2.HoughLinesP(
        (small > 0.065).astype(np.uint8),
        1,
        np.pi / 720,
        threshold=max(40, int(min(h, w) * 0.10)),
        minLineLength=int(min(h, w) * 0.32),
        maxLineGap=max(15, int(min(h, w) * 0.045)),
    )
    if segments is None:
        return None
    seg = segments.reshape(-1, 2, 2).astype(float)
    delta = seg[:, 1] - seg[:, 0]
    length = np.linalg.norm(delta, axis=1)
    theta = np.arctan2(delta[:, 1], delta[:, 0])
    folded = (theta + np.pi / 4) % (np.pi / 2) - np.pi / 4
    if angle is None:
        centers = np.linspace(-np.pi / 8, np.pi / 8, 181)
        score = np.array(
            [np.sum(length[np.abs(folded - a) < np.deg2rad(1.7)] ** 2) for a in centers]
        )
        angle = centers[np.argmax(score)]
    e = np.array([np.cos(angle), np.sin(angle)])
    f = np.array([-e[1], e[0]])
    coords = seg @ np.stack([e, f], axis=1)
    dif = coords[:, 1] - coords[:, 0]
    hs = (np.abs(dif[:, 1]) < 0.045 * length) & (length > max(h, w) * 0.36)
    vs = (np.abs(dif[:, 0]) < 0.045 * length) & (length > min(h, w) * 0.36)
    if hs.sum() < 2 or vs.sum() < 2:
        return None
    cx, cy = coords[vs, :, 0].mean(1), coords[hs, :, 1].mean(1)
    xlo, xhi, ylo, yhi = cx.min(), cx.max(), cy.min(), cy.max()
    area = (xhi - xlo) * (yhi - ylo) / small.size
    if area < 0.22 or area > 0.98 or min(xhi - xlo, yhi - ylo) < 0.35 * min(h, w):
        return None
    quad = np.array([[xlo, ylo], [xhi, ylo], [xhi, yhi], [xlo, yhi]]) @ np.stack([e, f])
    if (
        quad[:, 0].min() < -w * 0.06
        or quad[:, 0].max() > w * 1.06
        or quad[:, 1].min() < -h * 0.06
        or quad[:, 1].max() > h * 1.06
    ):
        return None
    return quad


def detect_map_frame(mask: np.ndarray) -> np.ndarray | None:
    """Estimate map-frame corners in original pixels or return None."""
    small, scale = _small_mask(np.asarray(mask, bool))
    if min(small.shape) < 120:
        return None
    candidates = []
    for k in (3, 5, 7, 9):
        connected = cv2.morphologyEx(
            (small > 0.1).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)
        )
        cs, _ = cv2.findContours(connected, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            a = cv2.contourArea(c)
            if a < 0.22 * small.size:
                continue
            r = cv2.minAreaRect(c)
            rect_area = r[1][0] * r[1][1]
            if not rect_area:
                continue
            fill = a / rect_area
            if fill > 0.80 and a < 0.98 * small.size:
                candidates.append((a * fill**3, fill, cv2.boxPoints(r)))
    if candidates:
        _, fill, quad = max(candidates, key=lambda x: x[0])
        if fill > 0.92:
            return quad / scale
        edge = quad[1] - quad[0]
        angle = (np.arctan2(edge[1], edge[0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4
        line_quad = _frame_from_lines(small, angle)
        if line_quad is not None:
            # Hough may select interior grid lines when the outer map frame is
            # interrupted. Do not silently drop a substantial portion of the
            # larger plausible enclosed ink rectangle.
            rough_area = cv2.contourArea(quad.astype(np.float32))
            line_area = cv2.contourArea(line_quad.astype(np.float32))
            overlap, _ = cv2.intersectConvexConvex(
                quad.astype(np.float32), line_quad.astype(np.float32)
            )
            if overlap >= 0.82 * rough_area and line_area >= 0.82 * rough_area:
                return line_quad / scale
            if fill > 0.83:
                return quad / scale
            return None
        if fill > 0.83:
            return quad / scale
        return None
    line_quad = _frame_from_lines(small)
    return None if line_quad is None else line_quad / scale


def _frame_interior(
    shape: tuple[int, int], quad: np.ndarray, inset: float
) -> np.ndarray:
    quad = np.asarray(quad, np.float32)
    center = quad.mean(axis=0)
    width = min(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[1]))
    ratio = max(0.70, 1 - 2 * inset / max(width, 1))
    inner = center + ratio * (quad - center)
    inside = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(inside, np.rint(inner).astype(np.int32), 1)
    return inside.astype(bool)


def _remove_long_grid(mask: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Erase long nearly-orthogonal strokes parallel to a detected frame."""
    small, scale = _small_mask(mask)
    h, w = small.shape
    if min(h, w) < 250:
        return mask
    binary = (small > 0.10).astype(np.uint8)
    segs = cv2.HoughLinesP(
        binary,
        1,
        np.pi / 720,
        threshold=int(min(h, w) * 0.065),
        minLineLength=int(min(h, w) * 0.25),
        maxLineGap=int(min(h, w) * 0.03),
    )
    if segs is None:
        return mask
    out = mask.astype(np.uint8)
    edge = quad[1] - quad[0]
    angle = np.arctan2(edge[1], edge[0])
    support = cv2.dilate(binary, np.ones((3, 3), np.uint8))
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        line_angle = np.arctan2(y2 - y1, x2 - x1)
        diff = abs((line_angle - angle + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        if diff > np.deg2rad(3.2):
            continue
        length = hypot(x2 - x1, y2 - y1)
        if length < min(h, w) * 0.28:
            continue
        sample = np.linspace([x1, y1], [x2, y2], int(length) + 1).round().astype(int)
        # Dense contour areas can vote for false Hough lines. Require actual
        # sustained ink near the proposed straight stroke.
        if float(support[sample[:, 1], sample[:, 0]].mean()) < 0.83:
            continue
        a = (round(x1 / scale), round(y1 / scale))
        b = (round(x2 / scale), round(y2 / scale))
        cv2.line(out, a, b, 0, thickness=max(3, round(2.2 / scale)))
    return out.astype(bool)


def _graph(skeleton: np.ndarray) -> tuple[np.ndarray, list[list[int]]]:
    rr, cc = np.nonzero(skeleton)
    points = np.column_stack([cc, rr]).astype(np.int32)
    if not len(points):
        return points, []
    ids = np.full(skeleton.shape, -1, np.int32)
    ids[rr, cc] = np.arange(len(points), dtype=np.int32)
    adj = [[] for _ in range(len(points))]
    h, w = skeleton.shape
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        yy, xx = rr + dy, cc + dx
        ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        ii = np.flatnonzero(ok)
        jj = ids[yy[ok], xx[ok]]
        good = jj >= 0
        ii, jj = ii[good], jj[good]
        if dy and dx:
            # Drop diagonal shortcuts around orthogonal corners.
            good = ~(skeleton[rr[ii], xx[ii]] | skeleton[yy[ii], cc[ii]])
            ii, jj = ii[good], jj[good]
        for i, j in zip(ii.tolist(), jj.tolist()):
            adj[i].append(j)
            adj[j].append(i)
    return points, adj


def _segments(points: np.ndarray, adj: list[list[int]]) -> list[np.ndarray]:
    degree = np.array([len(n) for n in adj], np.int8)
    seen = set()
    out = []

    def walk(start, b):
        a = start
        path = [a, b]
        seen.add((min(a, b), max(a, b)))
        while degree[b] == 2 and b != start:
            c = adj[b][0] if adj[b][1] == a else adj[b][1]
            key = (min(b, c), max(b, c))
            if key in seen:
                break
            seen.add(key)
            path.append(c)
            a, b = b, c
        out.append(points[path].astype(np.float32))

    for a in np.flatnonzero((degree != 2) & (degree > 0)).tolist():
        for b in adj[a]:
            if (min(a, b), max(a, b)) not in seen:
                walk(a, b)
    for a in np.flatnonzero(degree == 2).tolist():
        for b in adj[a]:
            if (min(a, b), max(a, b)) not in seen:
                walk(a, b)
    return out


def _length(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def _tangent(p: np.ndarray, end: int, look: float = 12.0) -> np.ndarray:
    if end:
        p = p[::-1]
    cum = np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))
    j = min(len(p) - 1, int(np.searchsorted(cum, look)) + 1)
    v = p[0] - p[j]
    return v / max(float(np.linalg.norm(v)), 1e-8)


def _connect_paths(
    paths: list[np.ndarray],
    max_gap: float,
    *,
    junction_only: bool = False,
    text_regions: list[tuple[int, np.ndarray, np.ndarray]] | None = None,
    bridge_records: list[list[TextBridge]] | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    """Pair aligned endpoints, then traverse chains and account for bridges."""
    if not paths:
        return [], []
    length = np.array([_length(p) for p in paths])
    consider = [
        i
        for i, p in enumerate(paths)
        if len(p) >= 2
        and not np.array_equal(p[0], p[-1])
        and length[i] >= (2 if junction_only else max(5, max_gap * 0.65))
    ]
    if not consider:
        if bridge_records is not None:
            bridge_records.extend([[] for _ in paths])
        return paths, [0.0] * len(paths)
    ep = np.asarray([paths[i][-1 if e else 0] for i in consider for e in (0, 1)], float)
    tangents = np.asarray([_tangent(paths[i], e) for i in consider for e in (0, 1)])
    index = [(i, e) for i in consider for e in (0, 1)]
    candidates = []
    region_data = []
    for rid, box, axis in text_regions or []:
        lo, hi = box
        center = (lo + hi) / 2
        norm = np.array([-axis[1], axis[0]])
        half = (hi - lo) / 2
        axial = float(np.abs(axis) @ half)
        cross = float(np.abs(norm) @ half)
        region_data.append((rid, center, axis, norm, axial, cross))
    search_gap = max(
        [max_gap, *(min(200.0, ax * 3.4) for _, _, _, _, ax, _ in region_data)]
    )
    for a, b in cKDTree(ep).query_pairs(search_gap, output_type="ndarray"):
        i, ei = index[a]
        k, ek = index[b]
        if i == k and length[i] < max_gap * 5:
            continue
        u, v = tangents[a], tangents[b]
        opposite = -float(np.dot(u, v))
        delta = ep[b] - ep[a]
        dist = float(np.linalg.norm(delta))
        region_id = None
        if not junction_only and dist > 5:
            midpoint = (ep[a] + ep[b]) / 2
            direction = delta / dist
            near_region = False
            matches = []
            for rid, center, axis, normal, axial, cross in region_data:
                offset = midpoint - center
                if (
                    abs(float(offset @ axis)) > axial + 2
                    or abs(float(offset @ normal)) > cross + 2
                ):
                    continue
                near_region = True
                da, db = (ep[a] - center), (ep[b] - center)
                pa, pb = float(da @ axis), float(db @ axis)
                if (
                    pa * pb < 0
                    and min(abs(pa), abs(pb)) >= axial * 0.55
                    and max(abs(pa), abs(pb)) <= axial * 1.8 + 4
                    and max(abs(float(da @ normal)), abs(float(db @ normal)))
                    <= max(3.0, cross * 0.8)
                    and abs(float(direction @ axis)) >= 0.91
                    and min(float(u @ direction), -float(v @ direction), opposite)
                    >= 0.9
                ):
                    matches.append(rid)
            if near_region and len(matches) != 1:
                continue
            if len(matches) == 1:
                region_id = matches[0]
            elif dist > max_gap:
                continue
        elif dist > max_gap:
            continue
        if dist <= 1.5:
            if opposite < (0.45 if junction_only else 0.72):
                continue
            score = (1 - opposite) * 3 + dist / max(max_gap, 1)
        else:
            if junction_only:
                continue
            d = delta / dist
            align1 = float(np.dot(u, d))
            align2 = -float(np.dot(v, d))
            if min(align1, align2, opposite) < 0.84:
                continue
            score = (
                dist / max(search_gap if region_id is not None else max_gap, 1)
                + (2 - align1 - align2) * 4
                + (1 - opposite) * 2
            )
        score += 0.5 / (1 + min(length[i], length[k]) / 15)
        candidates.append((score, i, ei, k, ek, dist, region_id))
    # Do not silently choose a contour when two plausible paths bracket the
    # same text region. Keep fragmented paths for review in that case.
    region_counts = {}
    for item in candidates:
        rid = item[-1]
        if rid is not None:
            region_counts[rid] = region_counts.get(rid, 0) + 1
    candidates = [
        item for item in candidates if item[-1] is None or region_counts[item[-1]] == 1
    ]
    link = {}
    occupied = None if junction_only else cKDTree(np.concatenate(paths))
    accepted = set()
    for _, i, ei, k, ek, dist, region_id in sorted(candidates, key=lambda a: a[:6]):
        if (i, ei) in link or (k, ek) in link:
            continue
        if occupied is not None and dist > 1.5:
            start = paths[i][-1 if ei else 0]
            finish = paths[k][-1 if ek else 0]
            # Test the *entire* bridge interior, including four-pixel gaps.
            # Excluding a short end margin avoids treating either intended
            # endpoint as an obstacle.
            margin = min(1.25, dist / 2)
            weights = np.linspace(
                margin / dist, 1 - margin / dist, max(2, int(dist * 2))
            )
            bridge = start[None, :] + weights[:, None] * (finish - start)[None, :]
            if np.any(occupied.query(bridge)[0] < min(0.95, margin * 0.85)):
                continue
            # Integer-grid occupancy keeps crossing checks linear even on dense
            # overview sheets with thousands of proposed bridges.
            pixels = [tuple(x) for x in np.rint(bridge).astype(int).tolist()]
            if any(
                (x + dx, y + dy) in accepted
                for x, y in pixels
                for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
            ):
                continue
            accepted.update(pixels)
        link[i, ei] = (k, ek, dist, region_id)
        link[k, ek] = (i, ei, dist, region_id)
    visited = set()
    result = []
    debt = []

    def start_walk(i, end):
        parts = []
        gap = 0.0
        records = []
        first = (i, end)
        while i not in visited:
            visited.add(i)
            p = paths[i] if end == 0 else paths[i][::-1]
            if parts and np.array_equal(parts[-1][-1], p[0]):
                p = p[1:]
            if len(p):
                parts.append(p)
            t = link.get((i, 1 - end))
            if t is None:
                break
            k, ek, d, region_id = t
            gap += d
            if region_id is not None:
                records.append(
                    TextBridge(
                        region_id,
                        tuple(map(float, paths[i][-1 if not end else 0])),
                        tuple(map(float, paths[k][-1 if ek else 0])),
                    )
                )
            if (k, ek) == first:
                if not np.array_equal(parts[-1][-1], parts[0][0]):
                    parts.append(parts[0][0:1])
                break
            i, end = k, ek
        if parts:
            result.append(np.vstack(parts))
            debt.append(gap)
            if bridge_records is not None:
                bridge_records.append(records)

    for i in range(len(paths)):
        if i in visited:
            continue
        if (i, 0) not in link:
            start_walk(i, 0)
        elif (i, 1) not in link:
            start_walk(i, 1)
    for i in range(len(paths)):
        if i not in visited:
            start_walk(i, 0)
    return result, debt


def extract_contours(
    image: np.ndarray,
    *,
    min_length_px: float = 30,
    color_mode: str = "auto",
    roi: tuple[int, int, int, int] | None = None,
    auto_frame: bool = True,
    remove_grid: bool = True,
    max_gap_px: float | None = None,
    simplify_px: float = 0.8,
    max_working_pixels: int = 24000000,
    text_mask: np.ndarray | None = None,
    text_regions: list | None = None,
) -> list[PixelContour]:
    """Extract pixel-centre candidates.

    ROI=(x0,y0,x1,y1) is half-open and bypasses auto frame. Optional gap
    closure is bounded by the native-pixel tolerance, or auto-scaled.
    Very large images are reduced to a memory-safe working resolution and
    converted back to the original pixel coordinate system. Confidence is
    an uncalibrated geometric support score, not a semantic probability.
    """
    if (
        min_length_px < 0
        or simplify_px < 0
        or (max_gap_px is not None and max_gap_px < 0)
        or max_working_pixels < 10000
    ):
        raise ValueError(
            "invalid length, gap, simplification or working size tolerance"
        )
    ar = np.asarray(image)
    if ar.ndim not in (2, 3) or not ar.size:
        raise ValueError("invalid image")
    h, w = ar.shape[:2]
    if text_mask is not None:
        text_mask = np.asarray(text_mask, dtype=bool)
        if text_mask.shape != (h, w):
            raise ValueError("text_mask must match original raster dimensions")
    origin = np.zeros(2, dtype=np.float32)
    if roi is not None:
        x0, y0, x1, y1 = map(int, roi)
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("roi must lie within image (x0,y0,x1,y1)")
        ar = ar[y0:y1, x0:x1]
        if text_mask is not None:
            text_mask = text_mask[y0:y1, x0:x1]
        origin[:] = [x0, y0]
    native_h, native_w = ar.shape[:2]
    scale = min(1.0, sqrt(max_working_pixels / (native_h * native_w)))
    if scale < 1:
        # Avoid float arrays over the entire large sheet. Preserve low-range
        # palette before interpolation and suppress sparse-pixel aliasing.
        if ar.dtype == bool:
            ar = ar.astype(np.uint8) * 255
        sample = ar[:: max(1, native_h // 800), :: max(1, native_w // 800)]
        vals = set(np.unique(sample).tolist())
        if ar.ndim == 2 and 1 in vals and vals <= {0, 1, 16} and ar.min() == 0:
            ar = (ar != 0).astype(np.uint8) * 255
        ar = cv2.resize(
            ar,
            (max(1, round(native_w * scale)), max(1, round(native_h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    sx = ar.shape[1] / native_w
    sy = ar.shape[0] / native_h
    mask = ink_mask(ar, color_mode=color_mode)
    if text_mask is not None and text_mask.shape != mask.shape:
        text_mask = cv2.resize(
            text_mask.astype(np.uint8),
            (mask.shape[1], mask.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    regions = []
    for idx, region in enumerate(text_regions or []):
        box = (
            np.array(region.bbox, dtype=float).reshape(2, 2) - origin + 0.5
        ) * np.array([sx, sy]) - 0.5
        axis = np.asarray(region.axis, dtype=float) * np.array([sx, sy])
        axis /= max(float(np.linalg.norm(axis)), 1e-8)
        regions.append((idx, box, axis))
    h, w = mask.shape
    frame = None
    # Infer sheet-wide frame/grid geometry from original ink. A remote
    # OCR proposal must not change the Hough cleanup of unrelated strokes.
    if roi is None and auto_frame:
        frame = detect_map_frame(mask)
        if frame is not None:
            mask &= _frame_interior(mask.shape, frame, max(5.0, min(h, w) * 0.009))
            if remove_grid:
                mask = _remove_long_grid(mask, frame)
    # Subtract OCR glyph support only after sheet-wide cleanup is fixed.
    # Small-component removal, thinning and graph tracing still see the mask.
    if text_mask is not None:
        mask &= ~text_mask
    if not mask.any():
        return []
    _, lab, stat, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    small = np.flatnonzero(stat[:, cv2.CC_STAT_AREA] < 3)
    small = small[small != 0]
    if len(small):
        mask &= ~np.isin(lab, small)
    del lab
    thin = skeletonize(mask)
    width = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    widths = width[thin]
    width_reference = max(1.0, float(np.percentile(widths, 65))) if len(widths) else 1.0
    pts, adj = _graph(thin)
    paths = _segments(pts, adj)
    del pts, adj
    paths, _ = _connect_paths(paths, 1.5, junction_only=True)
    gap = float(
        max_gap_px * scale
        if max_gap_px is not None
        else np.clip(min(mask.shape) * 0.005, 3, 28)
    )
    minlen = min_length_px * scale
    paths = [p for p in paths if _length(p) >= min(minlen / 2, max(5, gap * 0.65))]
    records: list[list[TextBridge]] = []
    if gap > 0:
        paths, debts = _connect_paths(
            paths, gap, text_regions=regions, bridge_records=records
        )
    else:
        debts = [0.0] * len(paths)
        records = [[] for _ in paths]
    result = []
    for p, debt, bridges in zip(paths, debts, records, strict=True):
        length = _length(p)
        if length < minlen:
            continue
        closed = bool(np.array_equal(p[0], p[-1]))
        if closed and (np.ptp(p[:, 0]) < 3 or np.ptp(p[:, 1]) < 3):
            continue
        if simplify_px:
            q = cv2.approxPolyDP(
                p.reshape(-1, 1, 2), simplify_px * scale, closed
            ).reshape(-1, 2)
            if closed and len(q) > 2 and not np.array_equal(q[0], q[-1]):
                q = np.vstack((q, q[0]))
            if len(q) < 2 or (closed and len(q) < 4):
                q = p
        else:
            q = p
        ip = np.rint(p).astype(np.int32)
        width_ratio = float(
            np.mean(width[ip[:, 1], ip[:, 0]] >= max(1.0, width_reference * 0.90))
        )
        if width_reference <= 1.05:
            width_ratio = 1.0
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        sample = np.arange(0, cum[-1], max(3.0, min(10.0, length / 8)))
        smoothness = 1.0
        if len(sample) >= 4:
            z = np.column_stack([np.interp(sample, cum, p[:, axis]) for axis in (0, 1)])
            v = np.diff(z, axis=0)
            norm = np.linalg.norm(v, axis=1)
            dots = np.sum(v[:-1] * v[1:], axis=1) / np.maximum(
                norm[:-1] * norm[1:], 1e-6
            )
            smoothness = 1 - float(np.mean(dots < 0.45))
        # Residual straight survey strokes and small glyphs receive review-only
        # scores instead of silent deletion. Naturally straight contours can
        # exist, so the default still returns them.
        shape_factor = 1.0
        span = float(np.linalg.norm(np.ptp(p, axis=0)))
        glyph_size = max(6.0, min(h, w) * 0.004)
        if span < glyph_size * 1.6 and (not closed or smoothness < 0.8):
            shape_factor *= 0.65 + 0.35 * min(1.0, span / (glyph_size * 1.6))
        if frame is not None and not closed and length > min(h, w) * 0.045:
            chord = p[-1] - p[0]
            chord_len = float(np.linalg.norm(chord))
            if chord_len / length > 0.92:
                axis = frame[1] - frame[0]
                angle = np.arctan2(chord[1], chord[0]) - np.arctan2(axis[1], axis[0])
                angle = abs((angle + np.pi / 4) % (np.pi / 2) - np.pi / 4)
                perpendicular = np.array([-chord[1], chord[0]]) / max(chord_len, 1)
                deviation = float(np.max(np.abs((p - p[0]) @ perpendicular)))
                if angle < np.deg2rad(4) and deviation < max(2.5, chord_len * 0.009):
                    shape_factor *= 0.64
        score = (
            0.94
            * shape_factor
            * (1 - debt / max(length, 1))
            * (0.58 + 0.42 * min(1, length / max(5 * minlen, 1)))
            * (0.68 + 0.32 * width_ratio)
            * (0.66 + 0.34 * smoothness)
        )
        conf = float(np.clip(score, 0.05, 0.94))
        scale_xy = np.array([sx, sy], np.float32)
        raw_points = None
        if not np.array_equal(q, p):
            raw_points = (p.astype(np.float32) + 0.5) / scale_xy - 0.5 + origin
        q = (q.astype(np.float32) + 0.5) / scale_xy - 0.5 + origin
        native_length = _length(p / np.array([sx, sy], np.float32))

        def native_point(point):
            return tuple(
                map(float, (np.array(point) + 0.5) / np.array([sx, sy]) - 0.5 + origin)
            )

        native_bridges = tuple(
            TextBridge(b.region_index, native_point(b.start), native_point(b.end))
            for b in bridges
        )
        result.append(
            PixelContour(q, native_length, conf, closed, native_bridges, raw_points)
        )
    result.sort(
        key=lambda c: (-c.length_px, float(c.points[0, 1]), float(c.points[0, 0]))
    )
    return result
