"""Experimental, pure assisted transect preview. No project/geometry writes."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import itertools
import json
import re
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

MAX_CANDIDATES = 2000
MAX_SEGMENTS = 50000
MAX_CROSSINGS = 30
MAX_PAIR_CHECKS = 200000
MAX_JSON_BYTES = 16 * 1024 * 1024
HEX = re.compile(r"[0-9a-f]{64}")
COORD = re.compile(r"-?(?:0|[1-9][0-9]{0,8})(?:\.[0-9]{1,64})?")
VALUE = re.compile(r"[+-]?(?:0|[1-9][0-9]{0,5})(?:\.[0-9]{1,6})?")
SHEET = re.compile(r"[^/\\\s]{1,64}")
KEY = re.compile(r"[^/\\\s]{1,64}/(?:main|review)/[1-9][0-9]{0,9}")


class Refusal(Exception):
    pass


def stop(reason):
    raise Refusal(reason)


def require(condition, reason):
    if not condition:
        stop(reason)


def canonical_sha(obj):
    return hashlib.sha256(
        json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def is_hash(v):
    return isinstance(v, str) and HEX.fullmatch(v) is not None


def exact_keys(obj, names, reason):
    require(type(obj) is dict and set(obj) == set(names.split()), reason)


def nonempty(x):
    return isinstance(x, str) and bool(x.strip()) and len(x) <= 2048


def coord(x):
    if type(x) is int and abs(x) < 10**9:
        return Fraction(x)
    if type(x) is str and COORD.fullmatch(x):
        return Fraction(x)
    stop("GEOMETRY_INVALID")


def point(p, w, h):
    require(type(p) is list and len(p) == 2, "GEOMETRY_INVALID")
    x, y = map(coord, p)
    require(0 <= x <= w - 1 and 0 <= y <= h - 1, "GEOMETRY_INVALID")
    return x, y


def parse_z(x, reason, anchor=False):
    require(type(x) is str and VALUE.fullmatch(x) is not None, reason)
    n = Decimal(x)
    require(n * 2 == (n * 2).to_integral_value(), reason)
    if anchor and n != 0:
        require(x[0] in "+-", reason)
    return n


def format_z(x):
    if not x:
        return "0"
    t = format(x.normalize(), "f")
    return "+" + t if x > 0 else t


def sub(a, b):
    return a[0] - b[0], a[1] - b[1]


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def norm2(a):
    return dot(a, a)


def subtract_params(a, b):
    return a - b


def segment_hit(a, b, c, d):
    """Return None, ('point',t,u), or ('overlap',tlo,thi). Exact, closed segments."""
    v = sub(b, a)
    w = sub(d, c)
    ca = sub(c, a)
    den = cross(v, w)
    if den:
        t = cross(ca, w) / den
        u = cross(ca, v) / den
        if 0 <= t <= 1 and 0 <= u <= 1:
            return "point", t, u
        return None
    if cross(v, ca):
        return None
    # both segments nondegenerate by validation
    p = dot(ca, v) / norm2(v)
    q = dot(sub(d, a), v) / norm2(v)
    low = max(Fraction(0), min(p, q))
    high = min(Fraction(1), max(p, q))
    if low > high:
        return None
    if low < high:
        return "overlap", low, high
    hit = (a[0] + v[0] * low, a[1] + v[1] * low)
    u = dot(sub(hit, c), w) / norm2(w)
    return "point", low, u


class Budget:
    def __init__(self):
        self.pairs = 0

    def hit(self, *args):
        self.pairs += 1
        require(self.pairs <= MAX_PAIR_CHECKS, "COMPUTATION_BUDGET")
        return segment_hit(*args)


def transverse(v, w):
    return 4 * cross(v, w) ** 2 >= norm2(v) * norm2(w) and bool(cross(v, w))


def path_event(c, a, b, budget):
    """Classify all touches, including uncertain or overlapping cases."""
    p = c["path"]
    v = sub(b, a)
    hits = {}
    overlap = False
    for i, (q, r) in enumerate(itertools.pairwise(p)):
        result = budget.hit(a, b, q, r)
        if result is None:
            continue
        kind, t, u = result
        if kind == "overlap":
            overlap = True
            hits.setdefault(t, [])
        else:
            hits.setdefault(t, []).append((i, u))
    if not hits:
        return None, None
    times = sorted(hits)
    base = {
        "key": c["key"],
        "source_geometry_sha256": c["source_geometry_sha256"],
        "points_sha256": c["points_sha256"],
        "state": c["state"],
        "existing_z": c["existing_z"],
        "value_verified": c["value_verified"],
        "hazards": copy.deepcopy(c["hazards"]),
        "rejection": copy.deepcopy(c["rejection"]),
        "crossing_parameters": [str(t) for t in times],
        "kind": "crossing_observed",
    }
    if c["state"] in {"pending", "deferred"}:
        return (times[0], base), "UNDECIDED_CROSSING"
    if c["hazards"]:
        return (times[0], base), "CROSSING_HAZARD"
    if c["state"] == "rejected" and not c["rejection"]:
        return (times[0], base), "REJECTION_NOT_PROVEN"
    if p[0] == p[-1]:
        return (times[0], base), "CLOSED_CROSSING"
    if overlap:
        return (times[0], base), "NONTRANSVERSE"
    if len(times) != 1:
        return (times[0], base), "REPEATED_CROSSING"
    t = times[0]
    matches = hits[t]
    if t in (0, 1):
        return (t, base), "NONTRANSVERSE"
    if len(matches) == 1:
        i, u = matches[0]
        if u in (0, 1) or not transverse(v, sub(p[i + 1], p[i])):
            return (t, base), "NONTRANSVERSE"
    elif len(matches) == 2:
        (i, u), (j, k) = matches
        if not (j == i + 1 and u == 1 and k == 0):
            return (t, base), "NONTRANSVERSE"
        # Only one polyline interior vertex, neighboring arms on opposite sides.
        pa = sub(p[i], a)
        pc = sub(p[j + 1], a)
        if (
            cross(v, pa) * cross(v, pc) >= 0
            or not transverse(v, sub(p[i + 1], p[i]))
            or not transverse(v, sub(p[j + 1], p[j]))
        ):
            return (t, base), "NONTRANSVERSE"
    else:
        return (t, base), "NONTRANSVERSE"
    base["kind"] = (
        "ignored_rejected_nuisance"
        if c["state"] == "rejected"
        else "confirmed_crossing"
    )
    return (t, base), None


def self_check(path, budget):
    segments = list(itertools.pairwise(path))
    for i, (a, b) in enumerate(segments):
        for j in range(i + 1, len(segments)):
            c, d = segments[j]
            hit = budget.hit(a, b, c, d)
            if hit is None:
                continue
            # Adjacent edges may share their single endpoint only, never backtrack.
            if j == i + 1 and hit == ("point", Fraction(1), Fraction(0)):
                continue
            stop("SELF_INTERSECTION")


def pair_check(a, b, budget):
    for p, q in itertools.pairwise(a):
        for r, s in itertools.pairwise(b):
            if budget.hit(p, q, r, s) is not None:
                stop("SELECTED_INTERSECTION")


def snapshot_validate(s, r):
    exact_keys(
        s,
        "schema source_binding session_binding revision sheet inventory_complete grid candidates snapshot_sha256",
        "SNAPSHOT_INVALID",
    )
    require(s["schema"] == "transect.snapshot.v1", "SNAPSHOT_INVALID")
    require(
        is_hash(s["source_binding"])
        and is_hash(s["session_binding"])
        and is_hash(s["snapshot_sha256"]),
        "SNAPSHOT_INVALID",
    )
    require(
        type(s["revision"]) is int and 0 <= s["revision"] < 2**53, "SNAPSHOT_INVALID"
    )
    require(type(s["sheet"]) is str and SHEET.fullmatch(s["sheet"]), "SNAPSHOT_INVALID")
    require(s["inventory_complete"] is True, "INCOMPLETE_INVENTORY")
    require(
        canonical_sha({k: v for k, v in s.items() if k != "snapshot_sha256"})
        == s["snapshot_sha256"],
        "SNAPSHOT_INTEGRITY",
    )
    exact_keys(
        r,
        "expected_source_binding expected_session_binding expected_revision expected_snapshot_sha256 sheet transect first last step attestations",
        "REQUEST_INVALID",
    )
    require(
        type(r["expected_revision"]) is int
        and (
            r["expected_source_binding"],
            r["expected_session_binding"],
            r["expected_revision"],
            r["expected_snapshot_sha256"],
        )
        == (
            s["source_binding"],
            s["session_binding"],
            s["revision"],
            s["snapshot_sha256"],
        ),
        "STALE_BINDING",
    )
    require(r["sheet"] == s["sheet"], "SHEET_MISMATCH")
    exact_keys(s["grid"], "kind width height", "GRID_INVALID")
    g = s["grid"]
    w = g["width"]
    h = g["height"]
    require(
        g["kind"] in {"native_pixels", "working_pixels"}
        and type(w) is int
        and type(h) is int
        and 1 < w <= 100000
        and 1 < h <= 100000,
        "GRID_INVALID",
    )
    require(
        type(s["candidates"]) is list and len(s["candidates"]) <= MAX_CANDIDATES,
        "INPUT_BUDGET",
    )
    require(type(r["transect"]) is list and len(r["transect"]) == 2, "GEOMETRY_INVALID")
    a, b = [point(p, w, h) for p in r["transect"]]
    require(a != b, "GEOMETRY_INVALID")
    seen = set()
    candidates = []
    total = 0
    for c in s["candidates"]:
        exact_keys(
            c,
            "key sheet state points points_sha256 source_geometry_sha256 existing_z value_verified hazards rejection",
            "CANDIDATE_INVALID",
        )
        require(c["sheet"] == s["sheet"], "SHEET_MISMATCH")
        key = c["key"]
        require(
            type(key) is str and KEY.fullmatch(key) and key.split("/")[0] == s["sheet"],
            "CANDIDATE_INVALID",
        )
        require(key not in seen, "DUPLICATE_KEY")
        seen.add(key)
        require(
            c["state"] in {"confirmed", "pending", "deferred", "rejected"},
            "CANDIDATE_INVALID",
        )
        require(
            is_hash(c["source_geometry_sha256"]) and is_hash(c["points_sha256"]),
            "GEOMETRY_INTEGRITY",
        )
        require(type(c["points"]) is list and len(c["points"]) >= 2, "GEOMETRY_INVALID")
        total += len(c["points"]) - 1
        require(total <= MAX_SEGMENTS, "INPUT_BUDGET")
        require(canonical_sha(c["points"]) == c["points_sha256"], "GEOMETRY_INTEGRITY")
        path = [point(p, w, h) for p in c["points"]]
        require(all(p != q for p, q in itertools.pairwise(path)), "GEOMETRY_INVALID")
        z = (
            None
            if c["existing_z"] is None
            else parse_z(c["existing_z"], "EXISTING_Z_INVALID")
        )
        require(
            type(c["value_verified"]) is bool
            and (not c["value_verified"] or z is not None),
            "CANDIDATE_INVALID",
        )
        require(
            type(c["hazards"]) is list
            and len(c["hazards"]) <= 16
            and all(nonempty(x) for x in c["hazards"]),
            "CANDIDATE_INVALID",
        )
        rej = c["rejection"]
        if rej is not None:
            exact_keys(rej, "class note", "CANDIDATE_INVALID")
            require(
                rej["class"] == "non_gravity"
                and nonempty(rej["note"])
                and c["state"] == "rejected",
                "CANDIDATE_INVALID",
            )
        candidates.append(dict(c, path=path, z=z))
    return a, b, candidates


def anchors_validate(r):
    for key in ("first", "last"):
        a = r[key]
        exact_keys(a, "key value physical_verified evidence", "ANCHOR_INVALID")
        require(
            type(a["key"]) is str
            and KEY.fullmatch(a["key"])
            and a["physical_verified"] is True
            and nonempty(a["evidence"]),
            "ANCHOR_INVALID",
        )
    first = parse_z(r["first"]["value"], "ANCHOR_INVALID", True)
    last = parse_z(r["last"]["value"], "ANCHOR_INVALID", True)
    require(r["step"] in ("+0.5", "-0.5"), "STEP_INVALID")
    d = Decimal(r["step"])
    a = r["attestations"]
    names = "monotonic_confirmed complete_visible_run_confirmed no_extrema_or_hachure_reversal_confirmed checked_all_crossings note"
    exact_keys(a, names, "OPERATOR_ATTESTATION")
    require(
        all(a[k] is True for k in names.split()[:-1]) and nonempty(a["note"]),
        "OPERATOR_ATTESTATION",
    )
    return first, last, d


def preview(snapshot, request):
    """Returns JSON-compatible preview, never mutates input or reads files.
    The trusted caller must supply a current authenticated complete snapshot.
    """
    out = {
        "schema": "transect.preview.v1",
        "mode": "assisted_transect_preview_only",
        "automatic": False,
        "scientific_certification": False,
        "status": "refused",
        "reason": "INPUT_INVALID",
        "events": [],
        "suggestions": [],
    }
    if type(snapshot) is dict:
        out["binding"] = {
            k: copy.deepcopy(snapshot.get(k))
            for k in (
                "source_binding",
                "session_binding",
                "snapshot_sha256",
                "revision",
                "sheet",
                "grid",
            )
        }
    if type(request) is dict:
        out["request"] = {
            k: copy.deepcopy(request.get(k))
            for k in ("transect", "first", "last", "step", "attestations")
        }
    budget = Budget()
    try:
        a, b, candidates = snapshot_validate(snapshot, request)
        first, last, delta = anchors_validate(request)
        paths = {c["key"]: c for c in candidates}
        observed = []
        failures = []
        for c in candidates:
            evt, reason = path_event(c, a, b, budget)
            if evt is not None:
                t, e = evt
                if reason:
                    e["refusal_reason"] = reason
                    failures.append((t, c["key"], reason))
                observed.append((t, e))
        observed.sort(key=lambda x: (x[0], x[1]["key"]))
        out["events"] = [e for _, e in observed]
        if failures:
            stop(min(failures)[2])
        for (t, e), (u, f) in itertools.pairwise(observed):
            if 4 * (t - u) ** 2 * norm2(sub(b, a)) < 1:
                stop("CROSSINGS_TOO_CLOSE")
        selected = [e for _, e in observed if e["kind"] == "confirmed_crossing"]
        require(3 <= len(selected) <= MAX_CROSSINGS, "CROSSING_COUNT")
        # Selected geometries must not cross themselves or each other anywhere.
        # Also refuse malformed ignored geometries: an ignored item is not a license to
        # bypass geometric uncertainty.
        for _, e in observed:
            self_check(paths[e["key"]]["path"], budget)
        for i, e in enumerate(selected):
            for f in selected[i + 1 :]:
                pair_check(paths[e["key"]]["path"], paths[f["key"]]["path"], budget)
        require(
            (selected[0]["key"], selected[-1]["key"])
            == (request["first"]["key"], request["last"]["key"]),
            "ANCHOR_ORDER",
        )
        require(last - first == (len(selected) - 1) * delta, "ANCHOR_STEP_COUNT")
        proposals = []
        for i, e in enumerate(selected):
            z = first + i * delta
            c = paths[e["key"]]
            require(c["z"] is None or c["z"] == z, "KNOWN_Z_CONFLICT")
            kind = (
                "anchor_user_verified"
                if i in (0, len(selected) - 1)
                else "existing_match_preview"
                if c["z"] is not None
                else "hypothetical_for_null"
            )
            proposals.append(
                {
                    "key": e["key"],
                    "source_geometry_sha256": e["source_geometry_sha256"],
                    "points_sha256": e["points_sha256"],
                    "crossing_parameters": copy.deepcopy(e["crossing_parameters"]),
                    "existing_z": c["existing_z"],
                    "value_verified": c["value_verified"],
                    "proposed_z": format_z(z),
                    "kind": kind,
                }
            )
        out.update(
            status="accepted_preview", reason="PREVIEW_ONLY", suggestions=proposals
        )
    except Refusal as e:
        out.update(status="refused", reason=str(e), suggestions=[])
    except (
        TypeError,
        ValueError,
        KeyError,
        OverflowError,
        ArithmeticError,
        RecursionError,
    ):
        out.update(status="refused", reason="INPUT_INVALID", suggestions=[])
    out["pair_checks"] = budget.pairs
    return out


def write_preview(result, directory):
    """Exclusive fresh subtree. No existing path overwritten, no source output."""
    p = Path(directory)
    # Serialize before filesystem operations; a failed write cannot be mistaken as complete.
    payload = (
        json.dumps(
            result, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
        )
        + "\n"
    )
    fields = [
        "status",
        "reason",
        "order",
        "key",
        "state",
        "kind",
        "existing_z",
        "value_verified",
        "proposed_z",
        "source_geometry_sha256",
        "points_sha256",
        "crossing_parameters",
        "rejection_note",
        "refusal_reason",
    ]
    suggestion = (
        {x["key"]: x for x in result["suggestions"]}
        if result["status"] == "accepted_preview"
        else {}
    )
    p.mkdir(exist_ok=False, parents=False)
    with (p / "transect_preview.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, e in enumerate(result["events"] or [{}], 1):
            s = suggestion.get(e.get("key"), {})
            row = {k: e.get(k, "") for k in fields}
            row.update(
                status=result["status"],
                reason=result["reason"],
                order=i,
                kind=s.get("kind", e.get("kind", "")),
                proposed_z=s.get("proposed_z", ""),
                crossing_parameters=";".join(e.get("crossing_parameters", [])),
                rejection_note=(e.get("rejection") or {}).get("note", ""),
            )
            writer.writerow(row)
    # JSON written last, as completion marker.
    with (p / "transect_preview.json").open("x", encoding="utf-8", newline="\n") as f:
        f.write(payload)


def read_json(path):
    def pairs(xs):
        d = {}
        for k, v in xs:
            if k in d:
                raise ValueError("duplicate JSON key")
            d[k] = v
        return d

    def invalid(x):
        raise ValueError("nonfinite JSON value")

    with open(path, "rb") as f:
        data = f.read(MAX_JSON_BYTES + 1)
    if len(data) > MAX_JSON_BYTES:
        raise ValueError("JSON too large")
    return json.loads(
        data.decode("utf-8"), object_pairs_hook=pairs, parse_constant=invalid
    )


def main(argv=None):
    cli = argparse.ArgumentParser(
        description="Standalone synthetic assisted transect preview; never alters source or decisions"
    )
    cli.add_argument("snapshot")
    cli.add_argument("request")
    cli.add_argument("output_directory")
    args = cli.parse_args(argv)
    try:
        ret = preview(read_json(args.snapshot), read_json(args.request))
        write_preview(ret, args.output_directory)
    except (OSError, ValueError, TypeError) as e:
        print("No completed preview:", e, file=sys.stderr)
        return 2
    print(ret["status"], ret["reason"])
    return 0 if ret["status"] == "accepted_preview" else 3


if __name__ == "__main__":
    raise SystemExit(main())
