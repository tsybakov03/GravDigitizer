"""Experimental adapter for the exact v0.4.1 ReviewJob/ReviewSession interface.

Transport must use existing authenticated ReviewHandler POST routing. Never
accept browser-supplied candidates, decisions or geometry. Separate preview only.
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
import re
import secrets
import tempfile
from decimal import Decimal
from pathlib import Path

from .transect_preview import canonical_sha, format_z, write_preview
from .transect_preview import preview as core_preview

HEX = re.compile(r"[0-9a-f]{64}")
COORD = re.compile(r"-?(?:0|[1-9][0-9]{0,8})(?:\.[0-9]{1,64})?")
EXPLICIT_NON_GRAVITY = {"hydro_solid", "dashed_topo_or_hydro", "profile_grid", "text"}
SOURCE_HAZARDS = {
    "angular_or_mixed",
    "mixed_survey_corridor",
    "thin_rapid_direction_reversals",
    "compact_glyph_or_small_loop",
    "thin_small_topographic_loop",
    "large_loop",
    "possible_survey_stroke",
}
CONTEXT_FIELDS = {"sheet", "revision", "binding", "display_grid"}
PREVIEW_FIELDS = CONTEXT_FIELDS | {
    "context_sha256",
    "transect",
    "first",
    "last",
    "step",
    "attestations",
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(v):
    return isinstance(v, str) and HEX.fullmatch(v) is not None


def exact_coordinate(x):
    """Preserve exact binary64, not rounded decimal. Bound pathological lengths."""
    if type(x) is int:
        text = str(x)
    elif type(x) is float:
        _require(math.isfinite(x), "Nonfinite display coordinate")
        text = format(Decimal.from_float(x), "f")
    elif type(x) is str:
        text = x
    else:
        raise ValueError("Invalid display coordinate")
    _require(
        COORD.fullmatch(text) is not None,
        "Display coordinate not exactly representable in bounded preview",
    )
    return text


def _point(p):
    _require(type(p) is list and len(p) == 2, "Invalid display point")
    return [exact_coordinate(v) for v in p]


def _source_value(x):
    if x is None:
        return None
    _require(type(x) in (float, int) and math.isfinite(x), "Nonfinite source Z")
    z = Decimal.from_float(x) if type(x) is float else Decimal(x)
    _require(z * 2 == (z * 2).to_integral_value(), "Source Z not exact half-step")
    return format_z(z)


def _frame_value(x):
    # pandas' validated numeric cells return NaN for NULL; preserve actual zero.
    if x is None:
        return None
    v = float(x)
    return None if math.isnan(v) else v


def _file_path_ok(p):
    p = Path(p)
    _require(
        p.is_absolute()
        and p.resolve() == p
        and not any(q.is_symlink() for q in (p, *p.parents)),
        "Unsafe preview export path",
    )
    return p


class ReviewTransectAdapter:
    """One instance per running verified review server, private epoch for context."""

    def __init__(self, session):
        self.session = session
        self._epoch = secrets.token_hex(32)

    def _checked_state_locked(self, *, sheet, revision, binding, display_grid):
        s = self.session
        j = s.job
        s._revision(revision)  # includes external state hash check
        s._validate(s.state)
        _require(
            _sha(binding) and binding == j.binding_hash == canonical_sha(j.binding),
            "Stale source binding",
        )
        _require(sheet in j.sheets and type(sheet) is str, "Unknown sheet")
        obj = j.sheets[sheet]
        _require(not obj.blocked, "Blocked sheet has no verified overlay")
        grid = "working_pixels" if obj.working_grid else "native_pixels"
        _require(display_grid == grid, "Display grid differs from verified source")
        _require(
            type(obj.width) is int
            and type(obj.height) is int
            and obj.width > 1
            and obj.height > 1,
            "Invalid display grid",
        )
        j.recheck_sheet(sheet)
        state_sha = canonical_sha(s.state)
        return j, obj, state_sha

    def _snapshot_locked(self, *, sheet, revision, binding, display_grid):
        j, obj, state_sha = self._checked_state_locked(
            sheet=sheet, revision=revision, binding=binding, display_grid=display_grid
        )
        _require(type(j.binding.get("sheets")) is list, "Missing source sheet binding")
        entries = [x for x in j.binding["sheets"] if x.get("sheet") == sheet]
        _require(
            len(entries) == 1 and entries[0] == obj.binding,
            "Source sheet binding changed",
        )
        native = obj.binding.get("native", {})
        _require(
            native.get("width") == obj.width
            and native.get("height") == obj.height
            and native.get("working_grid") == obj.working_grid,
            "Display grid binding changed",
        )
        _require(
            set(obj.frames) == {"main", "review"} and type(obj.candidates) is list,
            "Expected complete original main/review inventory",
        )
        list_sha = canonical_sha(
            [
                {
                    k: c[k]
                    for k in ("key", "geometry_sha256", "value", "method", "points")
                }
                for c in obj.candidates
            ]
        )
        _require(
            _sha(obj.binding.get("candidate_sha256"))
            and obj.binding["candidate_sha256"] == list_sha,
            "Candidate cache geometry/value binding changed",
        )
        keys = [c["key"] for c in obj.candidates]
        indexed = [
            key
            for key, c in j.candidates.items()
            if c.get("sheet") == sheet or key.startswith(sheet + "/")
        ]
        _require(
            len(keys) == len(set(keys)) and set(keys) == set(indexed),
            "Incomplete or duplicate indexed candidates",
        )
        _require(
            all(j.candidates[k] == c for k, c in zip(keys, obj.candidates)),
            "Indexed candidate cache changed",
        )
        semantics = {}
        for item in obj.report.get("semantic_classifications", []):
            if item.get("layer") in {"main", "review"}:
                k = (item["layer"], item["Id"])
                _require(k not in semantics, "Duplicate source semantic record")
                semantics[k] = item
        frame_keys = []
        result = []
        states = self.session.state["decisions"]
        for layer in ("main", "review"):
            for row in obj.frames[layer].itertuples(index=False):
                idx = int(row.Id)
                _require(idx > 0 and idx == row.Id, "Invalid source candidate ID")
                key = f"{sheet}/{layer}/{idx}"
                frame_keys.append(key)
                _require(key in j.candidates, "Missing source candidate")
                c = j.candidates[key]
                _require(
                    (c["key"], c["sheet"], c["layer"], c["id"], c["blocked"])
                    == (key, sheet, layer, idx, False),
                    "Source candidate identity changed",
                )
                _require(
                    _sha(c["geometry_sha256"])
                    and hashlib.sha256(row.geometry.wkb).hexdigest()
                    == c["geometry_sha256"],
                    "Source candidate WKB changed",
                )
                _require(
                    _frame_value(row.Z_mGal) == c["value"]
                    and str(row.Method) == c["method"],
                    "Source candidate attributes changed",
                )
                sem = semantics.get((layer, idx))
                _require(sem is not None, "Missing source semantic record")
                expected_reason = (
                    [str(v) for v in sem.get("reason", [])]
                    if isinstance(sem.get("reason"), list)
                    else []
                )
                _require(
                    str(sem.get("class_name", "unknown")) == c["class_name"]
                    and c["reasons"] == expected_reason,
                    "Source candidate semantic cache changed",
                )
                _require(
                    type(c["points"]) is list and len(c["points"]) >= 2,
                    "Missing verified display points",
                )
                points = [_point(p) for p in c["points"]]
                record = states.get(key)
                status = record["state"] if record else "pending"
                checked = bool(record and record["value_verified"])
                if record:
                    _require(
                        record["geometry_sha256"] == c["geometry_sha256"],
                        "Stale decision geometry",
                    )
                rejection = None
                if status == "rejected":
                    cls = record.get("rejection_class")
                    r = record.get("feedback_revision")
                    stamp = record.get("updated_utc")
                    if (
                        cls in EXPLICIT_NON_GRAVITY
                        and type(r) is int
                        and 0 < r <= revision
                        and type(stamp) is str
                        and stamp.strip()
                    ):
                        rejection = {
                            "class": "non_gravity",
                            "note": f"Operator candidate rejection_class={cls}; feedback_revision={r}; decision_updated_utc={stamp}; not pixel truth",
                        }
                hazards = [
                    f"source:{reason}"
                    for reason in expected_reason
                    if reason in SOURCE_HAZARDS
                    or any(
                        x in reason.lower()
                        for x in ("hachure", "extremum", "reversal", "mixed")
                    )
                ]
                if status == "confirmed" and c["class_name"] != "gravity_candidate":
                    hazards.append(f"source_class:{c['class_name']}")
                result.append(
                    {
                        "key": key,
                        "sheet": sheet,
                        "state": status,
                        "points": points,
                        "points_sha256": canonical_sha(points),
                        "source_geometry_sha256": c["geometry_sha256"],
                        "existing_z": _source_value(c["value"]),
                        "value_verified": checked,
                        "hazards": hazards,
                        "rejection": rejection,
                    }
                )
        _require(
            frame_keys == keys and len(semantics) == len(keys),
            "Source frame order or complete candidate inventory changed",
        )
        snapshot = {
            "schema": "transect.snapshot.v1",
            "source_binding": binding,
            "session_binding": canonical_sha(
                {"epoch": self._epoch, "state_sha256": state_sha}
            ),
            "revision": revision,
            "sheet": sheet,
            "grid": {"kind": display_grid, "width": obj.width, "height": obj.height},
            "inventory_complete": True,
            "candidates": result,
        }
        snapshot["snapshot_sha256"] = canonical_sha(snapshot)
        proof = {
            "manifest_sha256": j.binding["manifest_sha256"],
            "source_job_binding_sha256": binding,
            "sheet_candidate_sha256": list_sha,
            "session_state_sha256": state_sha,
            "snapshot_sha256": snapshot["snapshot_sha256"],
            "display_grid": display_grid,
            "width": obj.width,
            "height": obj.height,
            "candidate_count": len(result),
            "working_grid": copy.deepcopy(obj.working_grid),
            "review_revision": revision,
        }
        return snapshot, proof

    def _recheck_locked(self, context, proof):
        # Re-read complete verified in-memory inventory as well as file hashes. Official
        # decision mutations are serialized by the existing ReviewSession lock.
        _, current = self._snapshot_locked(**context)
        _require(
            current == proof, "Source/session/candidate context changed during preview"
        )

    def context(self, *, sheet, revision, binding, display_grid):
        params = {
            "sheet": sheet,
            "revision": revision,
            "binding": binding,
            "display_grid": display_grid,
        }
        with self.session.mutex:
            snap, proof = self._snapshot_locked(**params)
            self._recheck_locked(params, proof)
            return {
                **params,
                "context_sha256": snap["snapshot_sha256"],
                "count": proof["candidate_count"],
            }

    def _preview_locked(self, body):
        _require(
            type(body) is dict and set(body) == PREVIEW_FIELDS, "Unknown preview fields"
        )
        params = {k: body[k] for k in CONTEXT_FIELDS}
        snap, proof = self._snapshot_locked(**params)
        _require(
            _sha(body["context_sha256"])
            and body["context_sha256"] == snap["snapshot_sha256"],
            "Stale preview context; reload verified sheet",
        )
        _require(
            type(body["transect"]) is list and len(body["transect"]) == 2,
            "Expected two display pixel-center clicks",
        )
        request = {
            "expected_source_binding": snap["source_binding"],
            "expected_session_binding": snap["session_binding"],
            "expected_revision": snap["revision"],
            "expected_snapshot_sha256": snap["snapshot_sha256"],
            "sheet": snap["sheet"],
            "transect": [_point(p) for p in body["transect"]],
            **{
                k: copy.deepcopy(body[k])
                for k in ("first", "last", "step", "attestations")
            },
        }
        result = core_preview(snap, request)
        result["review_source_proof"] = proof
        self._recheck_locked(params, proof)
        return (
            {
                "result": result,
                "result_sha256": canonical_sha(result),
                "context_sha256": snap["snapshot_sha256"],
            },
            params,
            proof,
        )

    def preview(self, body):
        with self.session.mutex:
            response, _, _ = self._preview_locked(body)
            return response

    def export(self, body):
        """Explicit artifact only. Recompute and verify prior preview digest before disk write."""
        _require(
            type(body) is dict
            and set(body) == PREVIEW_FIELDS | {"expected_result_sha256"},
            "Unknown export fields",
        )
        expected = body["expected_result_sha256"]
        _require(_sha(expected), "Missing expected preview hash")
        with self.session.mutex:
            response, params, proof = self._preview_locked(
                {k: v for k, v in body.items() if k != "expected_result_sha256"}
            )
            _require(
                expected == response["result_sha256"],
                "Preview result changed; inspect it again",
            )
            root = _file_path_ok(self.session.path)
            exports = _file_path_ok(root / "exports")
            exports.mkdir(exist_ok=True)
            _require(
                exports.is_dir() and _file_path_ok(exports) == exports,
                "Unsafe export directory",
            )
            # Stage fresh JSON/CSV; no client-supplied paths.
            name = "transect-preview-" + secrets.token_hex(16)
            final = exports / name
            with tempfile.TemporaryDirectory(
                prefix=".transect-preview-", dir=exports
            ) as tmp:
                stage = Path(tmp) / "artifact"
                write_preview(response["result"], stage)
                self._recheck_locked(params, proof)
                _file_path_ok(final).mkdir(
                    exist_ok=False
                )  # exclusive, cannot replace existing empty folder
                for file in ("transect_preview.csv", "transect_preview.json"):
                    # JSON last is completion marker; exclusive file opens, no overwrite.
                    dest = _file_path_ok(final / file)
                    with dest.open("xb") as f:
                        f.write((stage / file).read_bytes())
                        f.flush()
                        os.fsync(f.fileno())
            return {
                "directory": f"exports/{name}",
                "result_sha256": expected,
                "status": response["result"]["status"],
                "revision": params["revision"],
            }
