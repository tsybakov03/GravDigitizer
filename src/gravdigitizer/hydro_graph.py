"""Conservative hydrograph review evidence from original-ink skeleton topology.

Multiple transverse crossings alone are symmetric; a river and an isocontour
can both cross other strokes. Require directional, width, or persistent
branch-network corroboration. Returned indices are hypotheses for review, not
labels or permission to delete linework.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from gravdigitizer.contours import PixelContour, ink_mask


@dataclass(frozen=True)
class _Node:
    point: np.ndarray
    directions: np.ndarray
    widths: np.ndarray


def _clusters(points: np.ndarray, radius: float):
    if not len(points):
        return []
    parent = list(range(len(points)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in cKDTree(points).query_pairs(radius, output_type="ndarray"):
        pa, pb = find(int(a)), find(int(b))
        if pa != pb:
            parent[pb] = pa
    groups = {}
    for i, p in enumerate(points):
        groups.setdefault(find(i), []).append(p)
    centers = []
    for group in groups.values():
        ps = np.asarray(group)
        mean = ps.mean(axis=0)
        centers.append(ps[np.argmin(np.sum((ps - mean) ** 2, axis=1))])
    return centers


def _raw_nodes(ink: np.ndarray, glyph: float):
    skel = skeletonize(ink)
    yy, xx = np.nonzero(skel)
    if not len(xx):
        return []
    # Crossing number of the circular 8-neighborhood, not degree inflated
    # by diagonal shortcuts. Junction clusters from a thick X are contracted.
    padded = np.pad(skel, 1)
    neighbors = np.asarray(
        [
            padded[yy + 1 + dy, xx + 1 + dx]
            for dy, dx in [
                (-1, 0),
                (-1, 1),
                (0, 1),
                (1, 1),
                (1, 0),
                (1, -1),
                (0, -1),
                (-1, -1),
            ]
        ]
    )
    cn = np.sum(neighbors & ~np.roll(neighbors, 1, axis=0), axis=0)
    candidates = np.c_[xx[cn >= 3], yy[cn >= 3]]
    centers = _clusters(candidates, max(2.0, glyph * 0.35))
    del padded, neighbors, cn
    radius = max(6, round(glyph * 0.78))
    inner = max(4, round(radius * 0.72))
    yy0, xx0 = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    d2 = xx0 * xx0 + yy0 * yy0
    disk = d2 <= radius * radius
    shell = disk & (d2 >= inner * inner)
    core = d2 <= max(2, round(glyph * 0.12)) ** 2
    h, w = ink.shape
    out = []
    for x, y in centers:
        if x < radius or y < radius or x + radius >= w or y + radius >= h:
            continue
        sl = np.s_[y - radius : y + radius + 1, x - radius : x + radius + 1]
        local = skel[sl]
        # Count only branches physically joined to a junction in the disk,
        # not nearby unrelated contour/glyph components touching its shell.
        _, component = cv2.connectedComponents((local & disk).astype(np.uint8), 8)
        central = np.unique(component[core & local])
        central = central[central > 0]
        if not len(central):
            continue
        alive = np.isin(component, central) & shell
        n, groups, stats, _ = cv2.connectedComponentsWithStats(
            alive.astype(np.uint8), 8
        )
        arms = [j for j in range(1, n) if stats[j, cv2.CC_STAT_AREA] >= 2]
        if len(arms) not in (3, 4):
            continue
        # The local transform avoids allocating an image-wide distance map.
        distance = cv2.distanceTransform(ink[sl].astype(np.uint8), cv2.DIST_L2, 3)
        directions, widths = [], []
        for j in arms:
            ry, rx = np.where(groups == j)
            v = np.array([rx.mean() - radius, ry.mean() - radius])
            norm = np.linalg.norm(v)
            if norm < inner * 0.7:
                break
            directions.append(v / norm)
            widths.append(float(np.median(np.maximum(1, 2 * distance[ry, rx] - 1))))
        if len(directions) != len(arms):
            continue
        vectors = np.asarray(directions)
        # Multiple shell fragments in essentially the same direction are
        # ambiguous, e.g. a nearby parallel stroke or wide glyph.
        similarity = vectors @ vectors.T
        np.fill_diagonal(similarity, -1)
        if similarity.max() > 0.85:
            continue
        out.append(_Node(np.array([x, y], float), vectors, np.asarray(widths)))
    return out


def _samples(points: np.ndarray, step: float):
    p = np.asarray(points, dtype=float)
    lengths = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(lengths)]
    if not len(lengths) or cum[-1] <= 0:
        return np.empty((0, 2)), np.empty(0)
    locs = np.r_[np.arange(0, cum[-1], step), cum[-1]]
    return np.column_stack([np.interp(locs, cum, p[:, i]) for i in range(2)]), locs


def _node_kind(node: _Node, tangent: np.ndarray):
    dots = node.directions @ tangent
    a, b = int(np.argmax(dots)), int(np.argmin(dots))
    if dots[a] < 0.80 or dots[b] > -0.80:
        return None
    other = [j for j in range(len(dots)) if j not in (a, b)]
    # Avoid an acute contact mistaken for a crossing.
    if max(abs(dots[j]) for j in other) > 0.76:
        return None
    own = float(np.mean(node.widths[[a, b]]))
    cross = float(np.mean(node.widths[other]))
    if len(other) == 1:
        # A continuing third arm at >= ~40° beyond glyph-scale shell is
        # network evidence, not yet proof of hydrography.
        if node.widths[other[0]] <= max(1.5, 1.4 * own):
            return "Y", own, cross
        return None
    if node.directions[other[0]] @ node.directions[other[1]] > -0.65:
        return None
    return "X", own, cross


def detect_hydrograph(
    image: np.ndarray,
    contours: list[PixelContour],
    glyph_height_px: float,
    *,
    color_mode: str = "auto",
) -> dict[int, tuple[str, ...]]:
    """Return candidate-index review reasons corroborated by raw graph evidence.

    Pixel dimensions depend on the caller's working raster glyph height.
    Closed rings, OCR-restored labels and insufficiently supported linework
    are not classified here. A mixed trace receives review evidence only.
    """
    glyph = float(glyph_height_px)
    if not np.isfinite(glyph) or not 4 <= glyph <= 200:
        raise ValueError("glyph_height_px must be finite and 4..200")
    if not contours:
        return {}
    ink = ink_mask(image, color_mode=color_mode)
    nodes = _raw_nodes(ink, glyph)
    if not nodes:
        return {}
    tree = cKDTree([n.point for n in nodes])
    step = max(1.0, min(3.0, glyph * 0.12))
    look = max(2, round(glyph * 0.45 / step))
    near = max(2.5, glyph * 0.2)
    result = {}
    evidence = {}
    samples = {}
    for i, contour in enumerate(contours):
        if contour.closed or contour.text_bridges or contour.length_px < 1.8 * glyph:
            continue
        q, locs = _samples(contour.analysis_points, step)
        if len(q) < 2 * look + 1:
            continue
        samples[i] = q
        # Store each junction only once despite densely sampled polylines.
        d, nd = tree.query(q, distance_upper_bound=near)
        closest = {}
        for k, (dist, j) in enumerate(zip(d, nd)):
            if (
                np.isfinite(dist)
                and look <= k < len(q) - look
                and (int(j) not in closest or dist < closest[int(j)][0])
            ):
                closest[int(j)] = (dist, k)
        events = []
        for j, (_, k) in closest.items():
            tangent = q[k + look] - q[k - look]
            norm = np.linalg.norm(tangent)
            if norm <= 0:
                continue
            e = _node_kind(nodes[j], tangent / norm)
            if e is not None:
                events.append((float(locs[k]), j, *e))
        # Events from nearby pseudo-junction clusters cannot act as
        # independent evidence. Keep one per arclength interval.
        events.sort()
        distinct = []
        for event in events:
            if not distinct or event[0] - distinct[-1][0] >= glyph * 0.70:
                distinct.append(event)
        evidence[i] = distinct
    # Reconnect evidence across uniquely opposed endpoint arms without editing
    # candidate geometry. A trace fragmented at a raw X may carry only one
    # crossing per exported path, although the hydrographic trunk is long.
    parents = {i: i for i in samples}

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    endpoint_arms = {}
    endpoint_near = max(3.0, glyph * 0.40)
    for i, q in samples.items():
        for end, inside in ((0, look), (-1, -1 - look)):
            v = q[inside] - q[end]
            norm = np.linalg.norm(v)
            if norm <= 0:
                continue
            d, j = tree.query(q[end], distance_upper_bound=endpoint_near)
            if not np.isfinite(d):
                continue
            j = int(j)
            scores = nodes[j].directions @ (v / norm)
            order = np.argsort(scores)
            arm = int(order[-1])
            if scores[arm] < 0.80 or scores[arm] - scores[order[-2]] < 0.12:
                continue
            endpoint_arms.setdefault(j, {}).setdefault(arm, []).append(
                (i, end, v / norm)
            )
    for j, arms in endpoint_arms.items():
        node = nodes[j]
        for a, first in arms.items():
            if len(first) != 1:
                continue
            opposite = node.directions @ node.directions[a]
            b = int(np.argmin(opposite))
            second = arms.get(b, [])
            if b <= a or opposite[b] > -0.78 or len(second) != 1:
                continue
            i, end, v = first[0]
            k, other_end, u = second[0]
            if i == k or v @ u > -0.78:
                continue
            if (
                np.linalg.norm(samples[i][end] - samples[k][other_end])
                > endpoint_near * 2
            ):
                continue
            ev = _node_kind(node, v)
            if ev is None:
                continue
            pi, pk = find(i), find(k)
            if pi != pk:
                parents[pk] = pi
            evidence[i].append((0.0, j, *ev))
            evidence[k].append((0.0, j, *ev))
    groups = {}
    for i in samples:
        groups.setdefault(find(i), []).append(i)
    for group in groups.values():
        events = {}
        for i in group:
            for event in evidence[i]:
                events.setdefault(event[1], event)
        distinct = []
        # Even graph nodes from separate paths may be neighboring fragments
        # of one intersection; require spatial separation.
        for event in events.values():
            if all(
                np.linalg.norm(nodes[event[1]].point - nodes[e[1]].point)
                >= glyph * 0.70
                for e in distinct
            ):
                distinct.append(event)
        xs = [e for e in distinct if e[2] == "X"]
        ys = [e for e in distinct if e[2] == "Y"]
        thin_x = sum(own <= 0.82 * cross for _, _, _, own, cross in xs)
        reasons = []
        if len(xs) >= 3 and thin_x >= 2 and thin_x / len(xs) >= 0.60:
            reasons.append("raw_graph_repeated_thin_transverse_crossings")
        if len(xs) >= 2 and len(ys) >= 2:
            reasons.append("raw_graph_crossings_and_repeated_long_branches")
        if len(xs) >= 4 and len(ys) >= 1 and thin_x >= 1:
            reasons.append("raw_graph_transverse_network_branch")
        # Weaker corroboration is deliberately marked review rather than
        # certain hydrography: historical copies can have river and contour
        # stroke widths that overlap completely. Multi-X + a long branch is
        # incompatible with ordinary isolated isocontour geometry but could
        # be a mixed trace. Do not silently erase the whole chain.
        if len(xs) >= 2 and len(ys) >= 1 and not reasons:
            reasons.append("raw_graph_crossing_branch_review")
        if len(group) >= 3 and len(xs) >= 3 and thin_x >= 1 and not reasons:
            reasons.append("raw_graph_linked_crossing_review")
        if reasons:
            for i in group:
                # A linked fragment is reviewable but not hard-rejected.
                result[i] = tuple(reasons) + (
                    ("raw_graph_opposed_junction_fragments",) if len(group) > 1 else ()
                )
    # A shorter fragment sharing a genuine raw junction with a corroborated
    # hydro trunk may be mixed. Require independent evidence on the fragment
    # too; proximity to a river is insufficient to reclassify a contour.
    seed_nodes = {
        event[1] for i in result for event in evidence.get(i, []) if event[2] == "Y"
    }
    if seed_nodes:
        branch_tree = cKDTree([nodes[j].point for j in sorted(seed_nodes)])
        for i, events in evidence.items():
            if i in result or len(events) < 1:
                continue
            q = samples[i]
            if np.min(branch_tree.query(q[[0, -1]])[0]) > near:
                continue
            thin_x = sum(e[2] == "X" and e[3] <= 0.82 * e[4] for e in events)
            if thin_x or sum(e[2] == "Y" for e in events) >= 2:
                result[i] = ("raw_graph_network_linked_fragment",)
    return result
