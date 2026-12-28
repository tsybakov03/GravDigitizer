"""AM-01 tangent-aware unit-capacity arclength support (evaluation only).

Uniform sample lattice over canonicalized parts, with tangent-compatible,
exact maximum-cardinality bipartite matching. Not a classifier or topology
metric. No reference geometry is ever passed to raster inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

# Conservative explicit resource limits: never silently coarsen or subsample.
MAX_SAMPLES = 500_000  # per layer
MAX_SPATIAL_EDGES = 4_000_000  # before tangent filtering
QUERY_BATCH = 2048
PAIR_BATCH = 250_000


@dataclass
class _Layer:
    xy: np.ndarray
    tangent: np.ndarray
    valid_tangent: np.ndarray
    info: dict


def _least_rotation(seq):
    """Booth's linear-time least lexicographic cyclic rotation."""
    n = len(seq)
    if n < 2:
        return seq
    i, j, k = 0, 1, 0
    doubled = seq + seq
    while i < n and j < n and k < n:
        a, b = doubled[i + k], doubled[j + k]
        if a == b:
            k += 1
            continue
        if a > b:
            i += k + 1
            if i == j:
                i += 1
        else:
            j += k + 1
            if i == j:
                j += 1
        k = 0
    start = min(i, j)
    return doubled[start : start + n]


def _canonical(a):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all():
        raise ValueError("Arclength comparison requires finite 2-D lines")
    if len(a) < 2:
        return a
    a = a[np.r_[True, np.any(a[1:] != a[:-1], axis=1)]]
    if len(a) < 2:
        return a
    vertices = list(map(tuple, a))
    if vertices[0] == vertices[-1]:
        ring = vertices[:-1]
        can = min(_least_rotation(ring), _least_rotation(ring[::-1]))
        return np.asarray(can + [can[0]], float)
    return a[::-1].copy() if vertices[-1] < vertices[0] else a.copy()


def _sample(lines, spacing):
    vals = []
    zero = raw = 0
    for line in lines:
        raw += 1
        a = _canonical(line.coords)
        if len(a) < 2:
            zero += 1
            continue
        dl = np.linalg.norm(np.diff(a, axis=0), axis=1)
        if np.any(~np.isfinite(dl)):
            raise ValueError("Arclength line length is not finite")
        s = np.r_[0, np.cumsum(dl)]
        if not math.isfinite(float(s[-1])):
            raise ValueError("Arclength line length is not finite")
        if s[-1] <= 0:
            zero += 1
            continue
        vals.append((tuple(map(tuple, a)), a, s))
    vals.sort(key=lambda t: t[0])
    sizes = np.asarray([v[2][-1] for v in vals], float)
    ends = np.r_[0.0, np.cumsum(sizes)]
    total = float(ends[-1])
    if not math.isfinite(total) or not math.isfinite(total / spacing):
        raise ValueError("Arclength total length/sample count is not finite")
    n = math.ceil(max(0.0, total / spacing - 0.5))
    if n > MAX_SAMPLES:
        raise ValueError(
            f"Arclength sample limit ({MAX_SAMPLES:,} per layer) exceeded: "
            "use an explicit larger --arclength-spacing-m or a verified clip area"
        )
    lattice = spacing * (np.arange(n, dtype=float) + 0.5)
    lattice = lattice[lattice < total]
    idx = np.searchsorted(ends[1:], lattice, side="right")
    counts = np.bincount(idx, minlength=len(vals))
    begins = np.r_[0, np.cumsum(counts)]
    xy = np.zeros((len(lattice), 2))
    tangent = xy.copy()
    valid = np.zeros(len(lattice), dtype=bool)
    for k, (_, a, s) in enumerate(vals):
        sl = slice(begins[k], begins[k + 1])
        s0 = lattice[sl] - ends[k]
        if not len(s0):
            continue
        s0 = np.clip(s0, 0, s[-1])

        def interp(positions, s=s, a=a):
            return np.column_stack([np.interp(positions, s, a[:, i]) for i in range(2)])

        xy[sl] = interp(s0)
        t = interp(np.minimum(s[-1], s0 + spacing / 2)) - interp(
            np.maximum(0, s0 - spacing / 2)
        )
        norm = np.linalg.norm(t, axis=1)
        valid[sl] = norm > 1e-10
        tangent[sl] = np.divide(
            t, norm[:, None], out=np.zeros_like(t), where=norm[:, None] > 1e-10
        )
    info = {
        "length_m": total,
        "spacing_m": spacing,
        "samples": len(lattice),
        "invalid_tangent_samples": int(np.count_nonzero(~valid)),
        "input_parts": raw,
        "zero_length_parts": zero,
        "positive_length_parts": len(vals),
        "unsampled_positive_parts": int(np.count_nonzero(counts == 0)),
        "unsampled_positive_length_m": float(sizes[counts == 0].sum()),
        "exact_duplicate_parts": sum(
            vals[i][0] == vals[i - 1][0] for i in range(1, len(vals))
        ),
        "sampled_nominal_length_m": len(lattice) * spacing,
        "total_sampling_quantization_m": len(lattice) * spacing - total,
    }
    return _Layer(xy, tangent, valid, info)


def _stat(p, r, npred, nref):
    pp = p / npred if npred else None
    rr = r / nref if nref else None
    harmonic = None
    if pp is not None and rr is not None:
        harmonic = 2 * pp * rr / (pp + rr) if pp + rr else 0.0
    return {
        "pred_points_with_support": int(p),
        "ref_points_with_support": int(r),
        "pred_support": pp,
        "ref_support": rr,
        "harmonic": harmonic,
    }


def _score(pred, ref, spacing, distance, angle):
    P, R = len(pred.xy), len(ref.xy)
    ps, rs = np.zeros(P, bool), np.zeros(R, bool)
    pt, rt = np.zeros(P, bool), np.zeros(R, bool)
    chunks = []
    counts = np.zeros(P, dtype=np.int64)
    num_spatial = 0
    if P and R:
        kdtree = cKDTree(ref.xy)
        lengths = np.zeros(P, dtype=np.int64)
        # First use counts ONLY, before the KD-tree can allocate Python lists
        # for arbitrarily dense neighborhoods. Reject unsafe size exactly.
        for i0 in range(0, P, QUERY_BATCH):
            i1 = min(i0 + QUERY_BATCH, P)
            lengths[i0:i1] = kdtree.query_ball_point(
                pred.xy[i0:i1], r=distance, return_length=True
            )
            num_spatial += int(lengths[i0:i1].sum())
            if num_spatial > MAX_SPATIAL_EDGES:
                raise ValueError(
                    f"Arclength spatial adjacency limit ({MAX_SPATIAL_EDGES:,}) "
                    "exceeded: use an explicit larger --arclength-spacing-m, "
                    "smaller --tolerance-m or a verified clip area"
                )
        prefix = np.r_[0, np.cumsum(lengths)]
        i0 = 0
        dot_min = math.cos(math.radians(angle))
        while i0 < P:
            # At most bounded pairs per temporary query, except for one
            # individual neighborhood (itself <= MAX_SAMPLES).
            stop = int(
                np.searchsorted(prefix, prefix[i0] + PAIR_BATCH, side="right") - 1
            )
            i1 = min(P, i0 + QUERY_BATCH, max(i0 + 1, stop))
            groups = kdtree.query_ball_point(
                pred.xy[i0:i1], r=distance, return_sorted=True
            )
            sizes = lengths[i0:i1]
            ii = np.repeat(np.arange(i0, i1, dtype=np.int32), sizes)
            if ii.size:
                jj = np.fromiter(
                    (j for group in groups for j in group),
                    dtype=np.int32,
                    count=len(ii),
                )
                ps[ii] = True
                rs[jj] = True
                ok = (
                    pred.valid_tangent[ii]
                    & ref.valid_tangent[jj]
                    & (
                        np.abs(np.einsum("ij,ij->i", pred.tangent[ii], ref.tangent[jj]))
                        >= dot_min
                    )
                )
                ii, jj = ii[ok], jj[ok]
                pt[ii] = True
                rt[jj] = True
                if len(ii):
                    counts[i0:i1] = np.bincount(ii - i0, minlength=i1 - i0)
                    chunks.append(jj)
            i0 = i1
    indices = np.concatenate(chunks) if chunks else np.empty(0, np.int32)
    ptr = np.r_[0, np.cumsum(counts)]
    if len(indices):
        graph = csr_matrix(
            (np.ones(len(indices), np.uint8), indices, ptr), shape=(P, R)
        )
        # Exact same maximum cardinality as AM-01's unit-flow formulation.
        # Unlike feature matching, only cardinality is reported (ties need
        # not define a scientifically meaningful unique pair).
        match = int(
            np.count_nonzero(maximum_bipartite_matching(graph, perm_type="column") >= 0)
        )
    else:
        match = 0
    one = _stat(match, match, P, R)
    one["harmonic"] = 2 * match / (P + R) if P + R else None
    one["matched_samples"] = match
    one["supported_nominal_length_m"] = match * spacing
    return {
        "distance_m": distance,
        "max_angle_deg": angle,
        "one_to_one": one,
        "many_to_one_spatial": _stat(ps.sum(), rs.sum(), P, R),
        "many_to_one_tangent": _stat(pt.sum(), rt.sum(), P, R),
        "spatial_candidate_edges": num_spatial,
        "candidate_edges": len(indices),
        "pred_tangent_support_lost_to_capacity": int(pt.sum() - match),
        "ref_tangent_support_lost_to_capacity": int(rt.sum() - match),
    }


def compare_arclength(
    pred_lines, ref_lines, *, spacing_m, tolerance_m, max_angle_deg=20
):
    """Exact cardinality on a finite sample lattice in a local metre CRS."""
    spacing_m = float(spacing_m)
    tolerance_m = float(tolerance_m)
    max_angle_deg = float(max_angle_deg)
    if not math.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("Arclength spacing must be finite and positive")
    if not math.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError("Arclength tolerance must be finite and positive")
    if not math.isfinite(max_angle_deg) or not 0 < max_angle_deg < 90:
        raise ValueError("Arclength angle must be between zero and 90 degrees")
    pred, ref = _sample(pred_lines, spacing_m), _sample(ref_lines, spacing_m)
    return {
        "prediction": pred.info,
        "reference": ref.info,
        **_score(pred, ref, spacing_m, tolerance_m, max_angle_deg),
        "spacing_m": spacing_m,
        "reference_completeness_assumed": False,
        "resource_limits": {
            "samples_per_layer": MAX_SAMPLES,
            "spatial_candidate_edges": MAX_SPATIAL_EDGES,
        },
        "note": (
            "Tangent-compatible one-to-one sample support, not feature identity, "
            "exact continuous arclength, or whole-map precision. Partial reference "
            "cannot prove unmatched predictions false. Short unsampled parts and "
            "sampling phase/fragmentation can affect results. Existing numeric "
            "label metrics remain independent proximity measures."
        ),
    }
