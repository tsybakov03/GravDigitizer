"""Experimental read-only contour-neighbor value audit. Does not write Z or infer magnitude.

All geometries in a common local working coordinate system (e.g. native
pixels), all candidate contours and review/profile/hydro barriers retained.
A geometric neighboring pair alone NEVER asserts consecutive field levels:
only a separately verified complete local transect/level count may constrain
absolute difference. Equal-level neighbors permitted (saddle/reversal).
"""

import itertools
from collections import defaultdict, deque
from dataclasses import dataclass
from math import floor, hypot, isclose, isfinite


@dataclass(frozen=True)
class Magnitude:
    id: str
    magnitude: float | None
    explicit_sign: int | None = None
    unique: bool = True
    calibrated: bool = True
    accepted: bool = True
    provenance: str = "ocr_unique_association"


@dataclass(frozen=True)
class Interval:
    a: str
    b: str
    # None means geometry-only; no trustworthy missing-level count.
    max_steps: int | None = None
    # Same-value always allowed; a separate trusted ordering may require exact.
    exact_steps: bool = False
    evidence: str = "reciprocal_normal_transsects"


@dataclass(frozen=True)
class Path:
    id: str
    points: tuple
    gravity: bool = True  # False = possible hydro/profile/text/review barrier


def _finite(v):
    return isinstance(v, (float, int)) and not isinstance(v, bool) and isfinite(v)


def sign_domains(
    labels, intervals, *, step=0.5, dataset_sign=None, search_limit=100000
):
    """Return sign evidence with alternatives, component conflicts; no Z writes.

    User-authorized dataset sign constrains only unique calibrated magnitudes
    in that dataset. Explicit contradictory sign is a conflict, not flipped.
    Geometric adjacency alone never propagates sign: an interval can become
    active only with separately verified complete local contour ordering/count.
    Full exact feasible-domain solve (bounded search); if ambiguous/timeout,
    abstain rather than choose. Unlabelled magnitudes remain null.
    """
    labels = list(labels)
    if (
        not _finite(step)
        or step <= 0
        or dataset_sign not in (-1, 1, None)
        or isinstance(dataset_sign, bool)
    ):
        raise ValueError("invalid calibration")
    D = {}
    result = {}
    provenance = {}
    graph = defaultdict(list)
    constraints = []
    for n in labels:
        if n.id in result:
            raise ValueError("duplicate label id")
        provenance[n.id] = n.provenance
        result[n.id] = {
            "value_evidence": None,
            "status": "abstain",
            "reason": "uninitialised",
            "alternatives": [],
        }
        m = n.magnitude
        if (
            not (n.unique and n.calibrated and n.accepted)
            or not _finite(m)
            or m < 0
            or not isclose(m / step, round(m / step), abs_tol=1e-7, rel_tol=0)
        ):
            result[n.id].update(
                reason="missing/ambiguous/uncalibrated magnitude or non-gravity"
            )
            continue
        if n.explicit_sign not in (-1, 1, None) or isinstance(n.explicit_sign, bool):
            result[n.id].update(
                status="conflict", reason="invalid/conflicting explicit sign"
            )
            continue
        m = float(m)
        if m == 0:
            dom = {0.0}
        elif (
            n.explicit_sign is not None
            and dataset_sign is not None
            and n.explicit_sign != dataset_sign
        ):
            # Empty domain preserved so reliable neighbors also marked unresolved.
            dom = set()
            result[n.id].update(
                status="conflict",
                reason="explicit sign contradicts authorized dataset sign",
            )
        elif n.explicit_sign is not None:
            dom = {n.explicit_sign * m}
        elif dataset_sign is not None:
            dom = {dataset_sign * m}
        else:
            dom = {-m, m}
        D[n.id] = dom
        result[n.id]["alternatives"] = sorted(dom)
    for e in intervals:
        if e.a == e.b or e.a not in D or e.b not in D:
            continue
        if e.max_steps is None:
            continue  # weak geometric adjacency is NOT complete evidence
        if type(e.max_steps) is not int or e.max_steps < 0 or not e.evidence.strip():
            raise ValueError("invalid verified interval")

        def allowed(a, b, e=e):
            delta = abs(a - b) / step
            if not isclose(delta, round(delta), rel_tol=0, abs_tol=1e-7):
                return False
            if e.exact_steps:
                return isclose(delta, e.max_steps, rel_tol=0, abs_tol=1e-7)
            return delta <= e.max_steps + 1e-7  # same level can occur

        constraints.append((e, allowed))
        graph[e.a].append((e.b, allowed, e))
        graph[e.b].append((e.a, allowed, e))
    seen = set()
    for start in D:
        if start in seen:
            continue
        comp = {start}
        queue = [start]
        while queue:
            u = queue.pop()
            for v, _, _ in graph[u]:
                if v not in comp:
                    comp.add(v)
                    queue.append(v)
        seen |= comp
        evidence = [
            {
                "a": e.a,
                "b": e.b,
                "max_steps": e.max_steps,
                "exact_steps": e.exact_steps,
                "evidence": e.evidence,
            }
            for e, _ in constraints
            if e.a in comp and e.b in comp
        ]
        counter = [0]

        def prune(dom, comp=comp):
            q = deque((u, v, fn) for u in comp for v, fn, _ in graph[u])
            while q:
                u, v, fn = q.popleft()
                valid = {a for a in dom[u] if any(fn(a, b) for b in dom[v])}
                if valid != dom[u]:
                    dom[u] = valid
                    if not valid:
                        return None
                    q.extend((w, u, func) for w, func, _ in graph[u] if w != v)
            return dom if all(dom.values()) else None

        def sat(dom, comp=comp, counter=counter):
            counter[0] += 1
            if counter[0] > search_limit:
                raise TimeoutError
            dom = prune(dom)
            if dom is None:
                return False
            free = [u for u in comp if len(dom[u]) > 1]
            if not free:
                return True
            u = min(free, key=lambda k: (len(dom[k]), -len(graph[k]), str(k)))
            for value in sorted(dom[u]):
                branch = {k: set(v) for k, v in dom.items()}
                branch[u] = {value}
                if sat(branch):
                    return True
            return False

        dom = {u: set(D[u]) for u in comp}
        try:
            if not sat({u: set(a) for u, a in dom.items()}):
                for u in comp:
                    reason = (
                        result[u]["reason"]
                        if result[u]["status"] == "conflict"
                        else "inconsistent verified contour-neighbor component"
                    )
                    result[u].update(
                        status="conflict",
                        reason=reason,
                        alternatives=[],
                        constraint_evidence=evidence,
                    )
                continue
            possible = {}
            for u in comp:
                possible[u] = []
                for value in sorted(dom[u]):
                    trial = {k: set(v) for k, v in dom.items()}
                    trial[u] = {value}
                    if sat(trial):
                        possible[u].append(value)
            for u in comp:
                choices = possible[u]
                result[u].update(alternatives=choices, constraint_evidence=evidence)
                if len(choices) == 1:
                    n = next(n for n in labels if n.id == u)
                    basis = (
                        "zero_unique_magnitude"
                        if choices[0] == 0
                        else "explicit_signed_anchor"
                        if n.explicit_sign is not None
                        else "authorized_dataset_sign"
                        if dataset_sign is not None
                        else "verified_neighbor_consistency"
                    )
                    result[u].update(
                        status="unique_sign_evidence",
                        reason=basis,
                        value_evidence=choices[0],
                        provenance=provenance[u],
                    )
                else:
                    result[u].update(reason="multiple feasible signed values")
        except TimeoutError:
            for u in comp:
                result[u].update(
                    status="abstain",
                    reason="bounded feasibility search exhausted",
                    constraint_evidence=evidence,
                )
    return result


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def mul(a, t):
    return (a[0] * t, a[1] * t)


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def norm(a):
    return hypot(*a)


def unit(a):
    return mul(a, 1 / norm(a))


def intersect(a, b, c, d, eps=1e-8):
    """Segment intersection, return parameter on first segment or collinear."""
    v = sub(b, a)
    w = sub(d, c)
    k = cross(v, w)
    p = sub(c, a)
    if abs(k) <= eps:
        if abs(cross(p, v)) > eps:
            return None
        vv = dot(v, v)
        if vv <= eps:
            return None
        low, high = sorted((dot(p, v) / vv, dot(sub(d, a), v) / vv))
        if high >= -eps and low <= 1 + eps:
            return ("overlap", max(0.0, low))
        return None
    t = cross(p, w) / k
    s = cross(p, v) / k
    if -eps <= t <= 1 + eps and -eps <= s <= 1 + eps:
        return ("point", max(0.0, min(1.0, t)))
    return None


class SegmentIndex:
    def __init__(self, paths, cell=64.0):
        self.cell = cell
        self.grid = defaultdict(list)
        self.segments = []
        for p in paths:
            for j, (a, b) in enumerate(zip(p.points, p.points[1:])):
                if norm(sub(a, b)) < 1e-8:
                    continue
                k = len(self.segments)
                self.segments.append((p.id, j, a, b))
                for key in self.cells(a, b):
                    self.grid[key].append(k)

    def cells(self, a, b):
        for x in range(
            floor(min(a[0], b[0]) / self.cell), floor(max(a[0], b[0]) / self.cell) + 1
        ):
            for y in range(
                floor(min(a[1], b[1]) / self.cell),
                floor(max(a[1], b[1]) / self.cell) + 1,
            ):
                yield x, y

    def query(self, a, b):
        ids = {k for key in self.cells(a, b) for k in self.grid.get(key, ())}
        return [self.segments[k] for k in ids]


def samples(path, spacing, min_inset):
    """Uniform arc-length samples, tangent estimated over ±inset."""
    pts = path.points
    lengths = [0.0]
    for a, b in itertools.pairwise(pts):
        lengths.append(lengths[-1] + norm(sub(b, a)))
    L = lengths[-1]
    if L < 2 * min_inset + spacing * 2:
        return

    def at(s):
        for j in range(len(lengths) - 1):
            a, b = lengths[j : j + 2]
            if b > a and a <= s <= b:
                return add(pts[j], mul(sub(pts[j + 1], pts[j]), (s - a) / (b - a)))
        return pts[-1]

    i = 0
    s = min_inset + spacing / 2
    while s < L - min_inset:
        p = at(s)
        v = sub(at(s + min_inset / 2), at(s - min_inset / 2))
        if norm(v) > min_inset * 0.6:
            yield i, s, p, unit(v)
        i += 1
        s += spacing


def reliable_adjacency(
    paths,
    *,
    spacing=12.0,
    max_distance=100.0,
    min_inset=10.0,
    min_count=3,
    min_alignment=0.87,
):
    """Bidirectional normal-transect adjacency, weak geometry evidence only.

    Use *all* contours and barriers; candidate path geometry must be classified
    externally. First ray hit only, reject overlaps, tied hit path IDs,
    near-transverse tangent or barrier/self-hit. Minimum consecutive
    reciprocal transect run with matching side, no actual A/B intersections.
    This does NOT establish any missing contour count or level order.
    """
    if len({p.id for p in paths}) != len(paths):
        raise ValueError("duplicate path id")
    if (
        not all(_finite(v) and v > 0 for v in (spacing, max_distance, min_inset))
        or type(min_count) is not int
        or min_count < 3
        or not _finite(min_alignment)
        or not 0 < min_alignment <= 1
    ):
        raise ValueError("invalid geometry settings")
    if any(
        len(p.points) < 2
        or any(len(q) != 2 or not all(_finite(v) for v in q) for q in p.points)
        for p in paths
    ):
        raise ValueError("invalid path coordinates")
    byid = {p.id: p for p in paths}
    idx = SegmentIndex(paths, cell=max(16.0, max_distance / 2))
    hits = defaultdict(list)
    for p in paths:
        if not p.gravity:
            continue
        for n, s, center, tan in samples(p, spacing, min_inset):
            normal = (-tan[1], tan[0])
            for side in (-1, 1):
                dest = add(center, mul(normal, side * max_distance))
                obs = []
                for tid, j, a, b in idx.query(center, dest):
                    hit = intersect(center, dest, a, b)
                    if hit is None:
                        continue
                    kind, t = hit
                    if t * max_distance <= 1e-5:
                        if tid != p.id:
                            obs.append((0.0, tid, 0.0, kind))
                        continue
                    align = abs(dot(tan, unit(sub(b, a))))
                    obs.append((t * max_distance, tid, align, kind))
                if not obs:
                    continue
                obs.sort(key=lambda t: t[0])
                first = obs[0]
                near = [v for v in obs if abs(v[0] - first[0]) < 1e-5]
                if len({v[1] for v in near}) != 1 or any(v[3] != "point" for v in near):
                    continue
                _, target, _, _ = first
                if (
                    target == p.id
                    or not byid[target].gravity
                    or min(v[2] for v in near) < min_alignment
                ):
                    continue
                hits[(p.id, target, side)].append(
                    (
                        n,
                        s,
                        center,
                        first[0],
                        min(v[2] for v in near),
                        add(center, mul(normal, side * first[0])),
                    )
                )

    # Require consecutive local runs (one dropped ray is NOT bridged).
    def longest(vals):
        runs = []
        run = []
        for item in vals:
            if run and item[0] != run[-1][0] + 1:
                runs.append(run)
                run = []
            run.append(item)
        if run:
            runs.append(run)
        return max(runs, key=len, default=[])

    evidence = []
    done = set()
    for (a, b, side), vals in sorted(hits.items()):
        key = tuple(sorted((a, b)))
        if key in done:
            continue
        run = longest(vals)
        if len(run) < min_count:
            continue
        rev_side, rev = max(
            ((other, longest(hits.get((b, a, other), []))) for other in (-1, 1)),
            key=lambda t: len(t[1]),
        )
        if len(rev) < min_count:
            continue
        # Both coherent runs must refer to same local region, not opposite ends.
        ac = [v[2] for v in run]
        bc = [v[2] for v in rev]
        if min(norm(sub(p, q)) for p in ac for q in bc) > max_distance:
            continue
        # Reciprocal hits must land near the other direction's sampled local run.
        fcoverage = sum(
            min(norm(sub(v[5], q)) for q in bc) <= 1.5 * spacing for v in run
        ) / len(run)
        rcoverage = sum(
            min(norm(sub(v[5], q)) for q in ac) <= 1.5 * spacing for v in rev
        ) / len(rev)
        if min(fcoverage, rcoverage) < 0.60:
            continue
        # Geometric intersection anywhere vetoes adjacency between split/mixed
        # paths. No geometry changes or barrier erasure.
        pa = byid[a]
        crossed = any(
            intersect(c, d, e, f) is not None
            for c, d in zip(pa.points, pa.points[1:])
            for tid, j, e, f in idx.query(c, d)
            if tid == b
        )
        if crossed:
            continue
        done.add(key)
        evidence.append(
            {
                "a": a,
                "b": b,
                "forward_count": len(run),
                "reverse_count": len(rev),
                "forward_side": side,
                "reverse_side": rev_side,
                "forward_indices": [v[0] for v in run],
                "reverse_indices": [v[0] for v in rev],
                "forward_centers": [v[2] for v in run],
                "reverse_centers": [v[2] for v in rev],
                "forward_hits": [v[5] for v in run],
                "reverse_hits": [v[5] for v in rev],
                "reciprocal_run_coverage": [fcoverage, rcoverage],
                "distance_range": [
                    min(v[3] for v in run + rev),
                    max(v[3] for v in run + rev),
                ],
                "min_tangent_alignment": min(v[4] for v in run + rev),
                "verified_level_count": None,
                "status": "geometric_adjacency_only",
            }
        )
    return evidence


def two_sided_consistency(
    candidate_id, value, independent_signed_anchors, adjacency, *, step=0.5, min_count=3
):
    """Corroboration only: unique opposed neighbors, simultaneous local rays.

    independent_signed_anchors must contain already independently accepted
    signed readings, never propagated or derived from current candidate.
    No raster completeness assertion, no new label acceptance or Z writes.
    """
    if not _finite(value) or not _finite(step) or step <= 0:
        return {"status": "abstain", "reason": "invalid candidate or step"}
    byside = defaultdict(list)
    for e in adjacency:
        if e["a"] == candidate_id:
            other = e["b"]
            side = e["forward_side"]
            indices = set(e["forward_indices"])
        elif e["b"] == candidate_id:
            other = e["a"]
            side = e["reverse_side"]
            indices = set(e["reverse_indices"])
        else:
            continue
        if other in independent_signed_anchors and _finite(
            independent_signed_anchors[other]
        ):
            byside[side].append((other, independent_signed_anchors[other], indices))
    if len(byside[-1]) != 1 or len(byside[1]) != 1:
        return {
            "status": "abstain",
            "reason": "no unique two independent signed neighbors on opposite sides",
        }
    a, va, ia = byside[-1][0]
    b, vb, ib = byside[1][0]
    if a == b:
        return {"status": "abstain", "reason": "same neighbor on both sides"}
    shared = sorted(ia & ib)
    longest = 0
    run = 0
    last = None
    for i in shared:
        run = run + 1 if last is not None and i == last + 1 else 1
        longest = max(longest, run)
        last = i
    if longest < min_count:
        return {"status": "abstain", "reason": "opposed rays not locally simultaneous"}
    if not (
        isclose(min(va, vb), value - step, rel_tol=0, abs_tol=1e-7)
        and isclose(max(va, vb), value + step, rel_tol=0, abs_tol=1e-7)
    ):
        return {
            "status": "abstain",
            "reason": "not unique monotone signed bracket; reversal or conflict possible",
        }
    return {
        "status": "two_sided_geometry_and_value_consistency",
        "candidate_value_evidence": value,
        "anchor_ids": [a, b],
        "anchor_values": [va, vb],
        "coincident_indices": shared,
        "consecutive_count": longest,
        "note": "Independent OCR anchors and geometric first-hit order corroborate candidate; not an automatic acceptance or proof of raster completeness.",
    }


def audit_neighbor_values(
    report_path,
    main_path,
    review_path,
    values_csv_path,
    unmasked_path,
    output_path,
    *,
    unsigned_sign,
    decimal_places,
    step,
    spacing_m=90.0,
    max_distance_m=650.0,
    min_inset_m=75.0,
    expected_report_sha256=None,
):
    """Read-only audit of a source-bound automatic run, producing fresh JSON.

    User explicitly supplies dataset calibration. OCR evidence stays review-only;
    this function cannot assign Z or merge paths. Geometry-only adjacency never
    proves complete raster contour counts, so it only reports consistency.
    """
    import csv
    import hashlib
    import json
    import os
    import re
    from pathlib import Path as FilePath

    from pyproj import CRS, network

    from gravdigitizer.apply_values import layer_fingerprint
    from gravdigitizer.restore_gaps import _vector

    def ensure(ok, msg):
        if not ok:
            raise ValueError(msg)

    ensure(not network.is_network_enabled(), "Disable PROJ network before audit")
    ensure(
        type(unsigned_sign) is int and unsigned_sign in (-1, 1),
        "Explicit authorized dataset sign (-1 or +1) required",
    )
    ensure(
        type(decimal_places) is int
        and 0 <= decimal_places <= 3
        and _finite(step)
        and step > 0,
        "Invalid explicit decimal/step calibration",
    )
    paths = {
        k: FilePath(v).resolve(strict=True)
        for k, v in (
            ("report", report_path),
            ("main", main_path),
            ("review", review_path),
            ("values", values_csv_path),
            ("unmasked", unmasked_path),
        )
    }
    ensure(not FilePath(output_path).is_symlink(), "Output symlink not allowed")
    dest = FilePath(output_path).resolve()
    ensure(
        len(set(paths.values())) == len(paths) and dest not in paths.values(),
        "Source/output path collision",
    )
    ensure(
        dest.suffix.lower() == ".json" and not dest.exists() and dest.parent.is_dir(),
        "Choose a fresh .json audit path in an existing directory",
    )
    ensure(all(p.is_file() for p in paths.values()), "Expected local source files")

    def filehash(p):
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def snapshot():
        return (
            {k: filehash(p) for k, p in paths.items()},
            {k: layer_fingerprint(paths[k]) for k in ("main", "review", "unmasked")},
        )

    sha, fps = snapshot()
    if expected_report_sha256 is not None:
        ensure(
            expected_report_sha256 == sha["report"],
            "Report SHA256 differs from expected bound version",
        )
    doc = json.loads(paths["report"].read_text(encoding="utf-8"))
    reports = doc.get("maps", [doc])
    ensure(len(reports) == 1, "Expected a single-sheet automatic run report")
    r = reports[0]
    ensure(
        r.get("status") == "completed"
        and r.get("coordinate_space") == "world"
        and r.get("georef_approximate") is False
        and r.get("gravity_review") is True,
        "Unreferenced/approximate/non-semantic run cannot support metric neighbor audit",
    )
    ensure(
        r.get("source_fingerprints") == {k: fps[k] for k in ("main", "review")}
        and r.get("gap_ocr_review", {}).get("unmasked_fingerprint") == fps["unmasked"],
        "Stale or unbound source layer fingerprints",
    )
    for k, field in [
        ("main", "output"),
        ("review", "semantic_review_layer"),
        ("unmasked", "unmasked_audit_layer"),
        ("values", "values_review_csv"),
    ]:
        ensure(
            FilePath(r[field]).name == paths[k].name,
            "Report source filename mismatch: " + k,
        )
    cal = r["label_convention"]
    ensure(
        cal.get("implicit_decimal_places") == decimal_places
        and cal.get("scale") == 1.0,
        "Reported OCR magnitude calibration differs from explicit decimal/scale",
    )
    ensure(
        cal.get("unsigned_sign") is None
        or type(cal["unsigned_sign"]) is int
        and cal["unsigned_sign"] == unsigned_sign,
        "Recorded sheet sign conflicts with explicit dataset sign",
    )
    if cal.get("step") is not None:
        ensure(
            isclose(float(cal["step"]), step, abs_tol=1e-8, rel_tol=0),
            "Reported step conflicts with explicit step",
        )
    main, review, unmasked = (_vector(paths[k]) for k in ("main", "review", "unmasked"))
    crs = CRS.from_user_input(main.crs)
    ensure(
        crs
        == CRS.from_user_input(review.crs)
        == CRS.from_user_input(unmasked.crs)
        == CRS.from_user_input(r["output_crs"])
        and crs.is_projected
        and len(crs.axis_info) == 2
        and all(
            isclose(a.unit_conversion_factor, 1.0, abs_tol=1e-12, rel_tol=0)
            for a in crs.axis_info
        ),
        "Audit requires common local projected CRS in metres",
    )
    ensure(
        crs.to_epsg() != 3857
        and "popular visualisation pseudo mercator"
        not in str(crs.coordinate_operation).casefold()
        and "pseudo-mercator" not in crs.name.casefold(),
        "Web Mercator is not a suitable local ground-distance CRS",
    )
    classes = {}
    for c in r["semantic_classifications"]:
        layer = c.get("layer")
        if layer is None:
            continue
        ensure(
            layer in ("main", "review")
            and type(c.get("Id")) is int
            and c["Id"] > 0
            and type(c.get("candidate_index")) is int,
            "Invalid semantic candidate mapping",
        )
        key = (layer, c["Id"])
        ensure(key not in classes, "Duplicate semantic candidate mapping")
        classes[key] = c
    ids = {
        (k, int(i))
        for k, frame in [("main", main), ("review", review)]
        for i in frame.index
    }
    ensure(
        ids == set(classes)
        and len({c["candidate_index"] for c in classes.values()}) == len(classes),
        "Semantic report does not map every geometry to a unique candidate",
    )
    with paths["values"].open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        mandatory = {
            "layer",
            "Id",
            "candidate_index",
            "class_name",
            "source_fingerprint",
            "approved",
            "approved_value",
            "candidate_value",
            "magnitude",
            "sign_state",
            "raw_text",
            "candidate_source",
            "candidate_confidence",
            "region_index",
            "candidate_review_only",
            "Z_mGal",
            "Z_method",
        }
        ensure(
            reader.fieldnames
            and mandatory <= set(reader.fieldnames)
            and len(reader.fieldnames) == len(set(reader.fieldnames)),
            "Malformed review CSV schema",
        )
        rows = {}
        for row in reader:
            ensure(None not in row and None not in row.values(), "Malformed CSV row")
            key = (row["layer"], int(row["Id"]))
            ensure(key in classes and key not in rows, "Duplicate/unknown CSV mapping")
            c = classes[key]
            e = c.get("provisional_label_evidence") or {}
            ensure(
                row["source_fingerprint"] == fps[key[0]]
                and row["class_name"] == c["class_name"]
                and int(row["candidate_index"]) == c["candidate_index"]
                and row["approved"].casefold() == "false"
                and not row["approved_value"],
                "CSV is not the bound, unapproved automatic candidate row",
            )
            # Compare actual OCR fields against structured report, not only
            # untrusted CSV source fingerprint. Hachure suggestions are excluded.
            if e:
                for column, field in [
                    ("candidate_value", "value"),
                    ("magnitude", "magnitude"),
                    ("sign_state", "sign_state"),
                    ("raw_text", "text"),
                    ("candidate_source", "source"),
                    ("candidate_confidence", "confidence"),
                    ("region_index", "region_index"),
                ]:
                    expected = e.get(field)
                    actual = row[column]
                    if isinstance(expected, (int, float)):
                        same = bool(actual) and isclose(
                            float(actual), float(expected), abs_tol=1e-9, rel_tol=0
                        )
                    else:
                        same = actual == ("" if expected is None else str(expected))
                    ensure(same, "CSV OCR evidence differs from report: " + column)
                ensure(
                    row["candidate_review_only"].casefold() == "true",
                    "OCR not review-only",
                )
            else:
                ensure(
                    row["candidate_source"] in ("", "hachure_review_suggestion"),
                    "Unbound OCR value in CSV",
                )
            rows[key] = row
    ensure(set(rows) == ids, "Review CSV does not enumerate every bound geometry")
    # No trusted hachure-derived or unsigned nearest-line seeds. Keep all
    # geometries as ray obstacles; uncertain semantic paths cannot be neighbors.
    paths_geo = []
    for layer, frame in [("main", main), ("review", review)]:
        for i, g in frame.geometry.items():
            c = classes[layer, int(i)]
            paths_geo.append(
                Path(
                    f"{layer}:{int(i)}",
                    tuple(g.coords),
                    layer == "main"
                    and c.get("accepted") is True
                    and c.get("class_name") == "gravity_candidate",
                )
            )
    adjacency = reliable_adjacency(
        paths_geo,
        spacing=spacing_m,
        max_distance=max_distance_m,
        min_inset=min_inset_m,
        min_count=3,
        min_alignment=0.87,
    )
    region_count = defaultdict(int)
    for c in r["semantic_classifications"]:
        # Region ownership includes every bridge claim, even rejected/filtered
        # candidates without a primary OCR proposal.
        e = c.get("provisional_label_evidence") or {}
        claims = {
            b["region_index"]
            for b in c.get("text_bridges", [])
            if b.get("region_index") is not None
        }
        if e.get("region_index") is not None:
            claims.add(e["region_index"])
        for region in claims:
            region_count[region] += 1
    labels = []
    states = {}
    bindings = {}
    for key, c in classes.items():
        if key[0] != "main":
            continue
        name = f"main:{key[1]}"
        e = c.get("provisional_label_evidence") or {}
        bindings[name] = {
            "Id": key[1],
            "candidate_index": c["candidate_index"],
            "region_index": e.get("region_index"),
            "raw_text": e.get("text"),
            "ocr_sign_state": e.get("sign_state"),
            "ocr_magnitude": e.get("magnitude"),
            "ocr_confidence": e.get("confidence"),
            "source_fingerprint": fps["main"],
        }
        states[name] = {
            "status": "abstain",
            "reason": "no unique calibrated OCR bridge",
            "value_evidence": None,
        }
        if e.get("sign_state") == "conflict" or e.get("gap_ocr_conflicts"):
            states[name].update(status="conflict", reason="existing OCR conflict")
            continue
        if not (
            c.get("accepted") is True
            and c.get("class_name") == "gravity_candidate"
            and c.get("hydro_action") == "protected"
            and e.get("review_only") is True
            and e.get("source") in ("rapid_ocr_review", "rapid_ocr_unsigned")
            and e.get("sign_state")
            in ("configured_sheet_sign", "ocr_explicit_sign", "unknown")
            and type(e.get("region_index")) is int
            and 0 <= e["region_index"] < len(r.get("text_regions", []))
            and region_count[e["region_index"]] == 1
            and len(
                [
                    b
                    for b in c.get("text_bridges", [])
                    if b.get("region_index") == e["region_index"]
                ]
            )
            == 1
            and _finite(e.get("confidence"))
            and e["confidence"] >= 0.8
        ):
            continue
        text = str(e.get("text") or "").strip().replace("−", "-").replace(",", ".")
        if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text):
            continue
        parsed = abs(float(text)) / (10**decimal_places if "." not in text else 1.0)
        m = e.get("magnitude")
        if not _finite(m) or not isclose(parsed, m, abs_tol=1e-8, rel_tol=0):
            states[name].update(
                status="conflict",
                reason="OCR magnitude differs from explicit decimal parsing",
            )
            continue
        explicit = -1 if text.startswith("-") else 1 if text.startswith("+") else None
        if e["sign_state"] == "ocr_explicit_sign" and explicit is None:
            states[name].update(
                status="conflict",
                reason="reported explicit sign missing from raw token",
            )
            continue
        if e["sign_state"] != "ocr_explicit_sign" and explicit is not None:
            states[name].update(
                status="conflict",
                reason="raw explicit sign differs from report sign state",
            )
            continue
        anchor = r["text_regions"][e["region_index"]].get("anchor") or {}
        if (
            anchor.get("text") != e.get("text")
            or not _finite(anchor.get("confidence"))
            or not isclose(
                anchor["confidence"], e["confidence"], abs_tol=1e-8, rel_tol=0
            )
        ):
            states[name].update(
                status="conflict",
                reason="OCR proposal differs from its associated region anchor",
            )
            continue
        if e["sign_state"] == "ocr_explicit_sign":
            expected_value = explicit * m
        elif e["sign_state"] == "configured_sheet_sign":
            if cal.get("unsigned_sign") != unsigned_sign:
                states[name].update(
                    status="conflict",
                    reason="configured proposal lacks matching run sign",
                )
                continue
            expected_value = unsigned_sign * m
        else:
            expected_value = None
        stored = e.get("value")
        if (
            expected_value is None
            and stored is not None
            or expected_value is not None
            and (
                not _finite(stored)
                or not isclose(stored, expected_value, abs_tol=1e-8, rel_tol=0)
            )
        ):
            states[name].update(
                status="conflict",
                reason="stored proposal sign/value contradicts raw/calibrated reading",
            )
            continue
        # Preserve high-confidence alternate readings as contradiction evidence.
        # An alternative explicit plus on a negative-series map is not silently
        # converted to the configured minus, and two inconsistent magnitudes
        # cannot support automatic neighbor evidence.
        contradiction = False
        for reading in e.get("readings", []):
            conf = reading.get("confidence")
            if not _finite(conf) or conf < 0.8:
                continue
            alt = reading.get("magnitude")
            alt_text = str(reading.get("text") or "").strip().replace("−", "-")
            if _finite(alt) and not isclose(float(alt), m, abs_tol=1e-8, rel_tol=0):
                contradiction = True
            if m != 0 and (
                (alt_text.startswith("+") and unsigned_sign < 0)
                or (alt_text.startswith("-") and unsigned_sign > 0)
            ):
                contradiction = True
        if contradiction:
            states[name].update(
                status="conflict", reason="conflicting alternate OCR reading"
            )
            continue
        labels.append(
            Magnitude(
                name,
                float(m),
                explicit,
                provenance="unique automatic OCR bridge, review only",
            )
        )
    eligible = {x.id for x in labels}
    paired = [e for e in adjacency if e["a"] in eligible and e["b"] in eligible]
    states.update(
        sign_domains(
            labels,
            [Interval(e["a"], e["b"]) for e in paired],
            step=step,
            dataset_sign=unsigned_sign,
        )
    )
    # No manually supplied signed anchors in audit: provisional OCR is
    # never promoted into independent acceptance. Neighbor rows only describe
    # compatibility/conflicts of signed evidence, not step-based assignments.
    for e in paired:
        left = states[e["a"]]["value_evidence"]
        right = states[e["b"]]["value_evidence"]
        e["signed_candidate_a"] = left
        e["signed_candidate_b"] = right
        if left is None or right is None:
            e["consistency"] = "unresolved_or_conflicting_sign"
        elif isclose(left, right, abs_tol=1e-8, rel_tol=0):
            e["consistency"] = "same_level_reversal_possible"
        elif isclose(abs(left - right), step, abs_tol=1e-8, rel_tol=0):
            e["consistency"] = "one_step_compatible_not_proven_complete"
        else:
            e["consistency"] = "multiple_levels_or_ocr_error_unresolved"
    ensure(snapshot() == (sha, fps), "Source changed during read-only neighbor audit")
    result = {
        "schema_version": "gravdigitizer.neighbor-value-audit.v1",
        "operation": "read_only_no_Z_or_geometry_changes",
        "review_only": True,
        "source": {
            "paths": {k: str(v) for k, v in paths.items()},
            "file_sha256": sha,
            "layer_fingerprints": fps,
            "raster": FilePath(r["input"]).name,
            "crs": crs.to_string(),
        },
        "calibration": {
            "unsigned_sign": unsigned_sign,
            "decimal_places": decimal_places,
            "step_mgal": step,
            "source": "explicit caller dataset calibration",
        },
        "parameters": {
            "spacing_m": spacing_m,
            "max_distance_m": max_distance_m,
            "min_inset_m": min_inset_m,
            "min_count": 3,
            "min_alignment": 0.87,
        },
        "counts": {
            "main": len(main),
            "review_barriers": len(review),
            "unmasked_audit": len(unmasked),
            "provisional_magnitude_eligible": len(labels),
            "weak_geometric_pairs": len(adjacency),
            "both_labeled_pairs": len(paired),
            "unique_sign_evidence": sum(
                s["status"] == "unique_sign_evidence" for s in states.values()
            ),
            "conflicts": sum(s["status"] == "conflict" for s in states.values()),
            "abstentions": sum(s["status"] == "abstain" for s in states.values()),
        },
        "candidate_bindings": bindings,
        "signed_candidate_states": states,
        "weak_geometric_adjacency": adjacency,
        "both_labeled_pair_checks": paired,
        "limitations": [
            "Main/review traced geometry may omit native ink or mixed arms; no complete-level count verified.",
            "Unmasked layer fingerprint retained only as audit source, not used to erase barriers.",
            "No Z_mGal assignment, no reference geometry and no approved value file.",
        ],
    }
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    # O_EXCL also rejects symlink/existing output races.
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(payload)
    return result


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Read-only automatic contour-neighbor value audit"
    )
    for a in ("report", "main", "review", "values-csv", "unmasked", "output"):
        parser.add_argument("--" + a, required=True)
    parser.add_argument("--unsigned-sign", type=int, choices=(-1, 1), required=True)
    parser.add_argument("--decimal-places", type=int, required=True)
    parser.add_argument("--step", type=float, required=True)
    parser.add_argument("--spacing-m", type=float, default=90.0)
    parser.add_argument("--max-distance-m", type=float, default=650.0)
    parser.add_argument("--min-inset-m", type=float, default=75.0)
    parser.add_argument("--expected-report-sha256")
    args = parser.parse_args()
    res = audit_neighbor_values(
        args.report,
        args.main,
        args.review,
        args.values_csv,
        args.unmasked,
        args.output,
        unsigned_sign=args.unsigned_sign,
        decimal_places=args.decimal_places,
        step=args.step,
        spacing_m=args.spacing_m,
        max_distance_m=args.max_distance_m,
        min_inset_m=args.min_inset_m,
        expected_report_sha256=args.expected_report_sha256,
    )
    print(res["counts"])


if __name__ == "__main__":
    main()
