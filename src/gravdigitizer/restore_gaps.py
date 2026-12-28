"""Conservative, explicit main-to-main connector approval; never automatic."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from affine import Affine
from pyproj import CRS, network
from shapely import get_coordinates
from shapely.geometry import LineString, Point, Polygon, box

from gravdigitizer.apply_values import _signed_value, layer_fingerprint
from gravdigitizer.georef import load_raster


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def row_hash(row):
    return hashlib.sha256(
        json.dumps(
            row, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def geometry_hash(geometry):
    return hashlib.sha256(geometry.wkb).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _xy(raw):
    a = np.asarray(raw, dtype=float)
    _require(a.shape == (2,) and np.isfinite(a).all(), "Expected finite XY")
    return a


def _distance(a, b):
    return float(np.linalg.norm(_xy(a) - _xy(b)))


def _vector(path):
    _require(
        path.suffix.lower() == ".gpkg" and len(gpd.list_layers(path)) == 1,
        "V1 requires single-layer GeoPackages",
    )
    frame = gpd.read_file(path)
    _require(
        frame.crs is not None and {"Id", "Z_mGal", "Method", "LConf"} <= set(frame),
        "Missing CRS or required fields",
    )
    ids = frame.Id
    _require(
        ids.notna().all()
        and ids.is_unique
        and all(isinstance(i, (int, np.integer)) and i > 0 for i in ids),
        "IDs must be unique positive integers",
    )
    _require(
        all(
            g.geom_type == "LineString"
            and not g.is_empty
            and g.is_valid
            and not g.has_z
            and np.isfinite(np.asarray(g.coords)).all()
            for g in frame.geometry
        ),
        "Expected valid finite 2D LineStrings",
    )
    return frame.set_index("Id", drop=False)


def raster_sidecar_hashes(raster_path):
    """Fingerprint all existing same-stem and appended raster sidecars."""
    path = Path(raster_path).resolve()
    return {
        p.name: file_hash(p)
        for p in path.parent.iterdir()
        if p.is_file()
        and p != path
        and (
            p.stem.casefold() == path.stem.casefold()
            or p.name.casefold().startswith(path.name.casefold() + ".")
        )
        and p.suffix.lower() not in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    }


def _recomputed_affine_matches(reconstructed, expected):
    """Bound floating-point coefficient rounding; never relax above 1e-7."""
    actual = np.asarray(reconstructed, dtype=float)
    wanted = np.asarray(expected, dtype=float)
    if (
        actual.shape != (6,)
        or wanted.shape != (6,)
        or not (np.isfinite(actual).all() and np.isfinite(wanted).all())
    ):
        return False
    with np.errstate(over="ignore", invalid="ignore"):
        tolerance = np.minimum(1e-7, np.maximum(1e-8, 8 * np.abs(np.spacing(wanted))))
        return bool(np.all(np.abs(actual - wanted) <= tolerance))


def reproduce_restoration_raster(raster_path, source, report, *, gcps_path=None):
    """Read-only reproduction of native working pixels and saved georeference.

    For historical external GCP runs, the plan must bind the saved control file
    by SHA-256 and reproduce the report's exact control count, affine and CRS.
    Older reports without a digest require the reported original file to
    remain available with matching bytes. Inline GCP runs are not
    supported because no saved source exists to bind independently.
    """
    from gravdigitizer.pipeline import load_gcps_with_hash

    path = Path(raster_path).resolve()
    _require(
        path.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"},
        "Expected local raster",
    )
    with path.open("rb") as stream:
        magic = stream.read(8)
    _require(
        magic.startswith(
            (
                b"II*\x00",
                b"MM\x00*",
                b"II+\x00",
                b"MM\x00+",
                b"\x89PNG\r\n\x1a\n",
                b"\xff\xd8",
            )
        ),
        "Expected actual local raster bytes, not a virtual dataset",
    )
    _require(
        not network.is_network_enabled(), "Disable PROJ network before restoration"
    )
    _require(
        source["coordinate_space"] == "working_pixel_centers_x_col_y_row"
        and source["rectified"] is False
        and source["resampled"] is False
        and report["rectified"] is False
        and report["resampled"] is False
        and report["georef_approximate"] is False,
        "Restoration requires native nonrectified, nonresampled raster",
    )
    _require(
        path.name == source["raster"] == Path(report["input"]).name
        and file_hash(path) == source["raw_raster_sha256"]
        and raster_sidecar_hashes(path) == source["source_sidecar_hashes"],
        "Stale raster or sidecar fingerprint",
    )
    count = report.get("gcp_input_count", 0)
    recorded = report.get("gcp_input_source")
    external = report.get("georef_source") == "explicit_gcps" or count != 0
    if external:
        _require(
            type(count) is int
            and count >= 3
            and isinstance(recorded, str)
            and recorded != "inline"
            and report.get("georef_source") == "explicit_gcps",
            "External GCP run must name a saved control file",
        )
        _require(
            gcps_path is not None and source.get("gcp_sha256"),
            "Explicit GCP run requires saved GCP path and SHA-256",
        )
        control = Path(gcps_path).resolve()
        _require(
            control.suffix.lower() in {".csv", ".json"}
            and control.is_file()
            and control.name == Path(recorded).name,
            "Saved GCP file does not match report source name",
        )
        digest = file_hash(control)
        _require(digest == source["gcp_sha256"], "Stale GCP fingerprint")
        original = Path(recorded)
        _require(
            not original.is_file() or file_hash(original) == digest,
            "Saved GCP bytes differ from reported original file",
        )
        historical_digest = report.get("gcp_input_sha256")
        _require(
            historical_digest is not None or original.is_file(),
            "Historical run has no GCP digest and original file is unavailable; rerun digitize with saved controls",
        )
        _require(
            historical_digest is None or historical_digest == digest,
            "Saved GCP bytes differ from run report digest",
        )
        gcps, parsed_digest = load_gcps_with_hash(control)
        _require(parsed_digest == digest, "Saved GCP bytes changed during parse")
        _require(len(gcps) == count, "Saved GCP count differs from run report")
        raster = load_raster(path, gcps=gcps, crs=report["crs"])
        _require(
            raster.source == "explicit_gcps" and file_hash(control) == digest,
            "GCP georeference not reproduced or GCP file changed",
        )
        saved_rmse = report.get("gcp_rmse_native_units")
        actual_rmse = raster.geo.gcp_rmse
        _require(
            isinstance(saved_rmse, (int, float))
            and not isinstance(saved_rmse, bool)
            and math.isfinite(saved_rmse)
            and saved_rmse >= 0
            and actual_rmse is not None
            and math.isfinite(actual_rmse)
            and math.isclose(actual_rmse, saved_rmse, rel_tol=0, abs_tol=1e-6),
            "GCP fit RMSE differs from run report; rerun digitize with saved controls",
        )
    else:
        _require(
            gcps_path is None and not source.get("gcp_sha256") and recorded is None,
            "Unexpected GCP file for a run without explicit GCPs",
        )
        raster = load_raster(path)
    # Independent least-squares recomputation can differ by a few floating-point
    # ULPs across BLAS builds; allow up to eight ULPs, bounded by 1e-7
    # native units. The stored report-v-plan check remains tighter.
    _require(
        raster.crs is not None
        and raster.georeferenced
        and not raster.approximate
        and not raster.rectified
        and not raster.resampled
        and raster.width == source["working_width"] == report["width"]
        and raster.height == source["working_height"] == report["height"]
        and _recomputed_affine_matches(
            tuple(raster.transform)[:6], source["working_affine"]
        )
        and np.allclose(
            report["transform"], source["working_affine"], rtol=0, atol=1e-8
        )
        and CRS.from_user_input(raster.crs)
        == CRS.from_user_input(source["working_crs_wkt"])
        == CRS.from_user_input(report["crs"])
        and hashlib.sha256(raster.image.tobytes()).hexdigest()
        == source["working_raster_sha256"],
        "Cannot reproduce approved working raster/transform",
    )
    return raster


def apply_gap_restorations(plan_path, output, audit_path):
    """Apply a complete explicitly approved v1 plan to a fresh GeoPackage.

    Native, nonrectified independently reproducible raster only. A conservative
    barrier check rejects even potentially legitimate crossings. No review
    promotion or automatic value/geometry approval.
    """
    plan_path, output, audit_path = map(Path, (plan_path, output, audit_path))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    _require(
        plan.get("schema_version") == "gravdigitizer.restore-gap.v1"
        and plan.get("operation") == "restore_reviewed_gaps"
        and plan.get("example_only") is False,
        "Unknown or example-only plan",
    )
    _require(
        output.suffix.lower() == ".gpkg" and audit_path.suffix.lower() == ".json",
        "Use new GPKG and JSON outputs",
    )
    _require(
        not network.is_network_enabled(), "Disable PROJ network before restoration"
    )
    s = plan["source"]
    paths = {
        k: (plan_path.parent / s["paths"][k]).resolve()
        for k in (
            "raster",
            "main",
            "review",
            "unmasked",
            "report",
            "gap_csv",
            "textmask",
        )
    }
    if "gcps" in s["paths"]:
        paths["gcps"] = (plan_path.parent / s["paths"]["gcps"]).resolve()
    _require(len(set(paths.values())) == len(paths), "Source paths must be distinct")
    _require(
        s["coordinate_space"] == "working_pixel_centers_x_col_y_row"
        and s["rectified"] is False
        and s["resampled"] is False,
        "V1 requires native nonrectified, nonresampled raster",
    )
    sidecars = raster_sidecar_hashes(paths["raster"])

    def fingerprints():
        return {
            k: (
                layer_fingerprint(p)
                if k in {"main", "review", "unmasked"}
                else file_hash(p)
            )
            for k, p in paths.items()
        }

    snapshot = fingerprints()
    expected = {
        "raster": s["raw_raster_sha256"],
        "main": s["main_fingerprint"],
        "review": s["review_fingerprint"],
        "unmasked": s["unmasked_fingerprint"],
        "report": s["run_report_sha256"],
        "gap_csv": s["gap_csv_sha256"],
        "textmask": s["textmask_sha256"],
    }
    if "gcps" in paths:
        expected["gcps"] = s["gcp_sha256"]
    _require(
        snapshot == expected and sidecars == s["source_sidecar_hashes"],
        "Stale source fingerprint or sidecar",
    )
    plan_hash = file_hash(plan_path)
    for dest in (output, audit_path):
        _require(
            dest.resolve() not in {*paths.values(), plan_path.resolve()},
            "Output collides with input",
        )

    # Refuse existing outputs and active journal even when DB itself absent.
    def fresh(dest):
        names = {dest.name.casefold()} | {
            (dest.name + ext).casefold() for ext in ("-wal", "-shm", "-journal")
        }
        _require(
            not dest.parent.exists()
            or not any(p.name.casefold() in names for p in dest.parent.iterdir()),
            "Output or journal already exists",
        )

    fresh(output)
    fresh(audit_path)
    report = json.loads(paths["report"].read_text(encoding="utf-8"))
    reports = report.get("maps", [report])
    _require(len(reports) == 1, "Use a one-sheet run report")
    r = reports[0]
    _require(
        Path(r["input"]).name == s["raster"] == paths["raster"].name
        and r["status"] == "completed"
        and r["coordinate_space"] == "world"
        and r["rectified"] is False
        and r["resampled"] is False
        and r["georef_approximate"] is False
        and r["source_fingerprints"]
        == {"main": snapshot["main"], "review": snapshot["review"]},
        "Report does not bind source layers/native sheet",
    )
    _require(
        r["gap_ocr_review"]["unmasked_fingerprint"] == snapshot["unmasked"],
        "Report does not bind unmasked layer",
    )
    raster = reproduce_restoration_raster(
        paths["raster"], s, r, gcps_path=paths.get("gcps")
    )
    main, review, unmasked = (_vector(paths[k]) for k in ("main", "review", "unmasked"))
    crs = CRS.from_user_input(main.crs)
    _require(
        crs
        == CRS.from_user_input(review.crs)
        == CRS.from_user_input(unmasked.crs)
        == CRS.from_user_input(r["output_crs"])
        == CRS.from_user_input(s["output_crs_wkt"])
        and crs.is_projected,
        "Invalid or mismatched projected CRS",
    )
    # Reuse the same offline, known-accuracy operation guard as hydro review.
    from gravdigitizer.hydro_overlay import _operation

    native_crs = CRS.from_user_input(raster.crs)
    forward, forward_operation = _operation(native_crs, crs)
    backward, backward_operation = _operation(crs, native_crs)
    aff = Affine(*s["working_affine"])

    def to_world(p):
        native = aff * tuple(_xy(p) + 0.5)
        return native if forward is None else forward.transform(*native, errcheck=True)

    def to_pixel(p):
        native = p if backward is None else backward.transform(*p, errcheck=True)
        return np.asarray(~aff * native) - 0.5

    with paths["gap_csv"].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_index = {int(row["proposal_index"]): row for row in rows}
    _require(len(rows) == len(by_index), "Duplicate proposal index")
    approvals = plan["approvals"]
    _require(isinstance(approvals, list) and approvals, "No explicitly approved pairs")
    used, seen, joins, lineage = set(), set(), [], []
    next_id = int(max(main.Id)) + 1
    for approval in sorted(approvals, key=lambda a: a["proposal_index"]):
        idx = approval["proposal_index"]
        _require(idx in by_index and idx not in seen, "Unknown or reused proposal")
        seen.add(idx)
        row = by_index[idx]
        _require(
            row_hash(row) == approval["gap_row_sha256"]
            and row["source_raster"] == s["raster"]
            and row["unmasked_fingerprint"] == snapshot["unmasked"]
            and row["coordinate_space"] == s["coordinate_space"]
            and row["status"] == "added_review_candidate"
            and row["review_only"].casefold() == "true"
            and int(row["working_width"]) == raster.width
            and int(row["working_height"]) == raster.height,
            "Stale, conflicting or ineligible gap row",
        )
        rev = approval["review"]
        _require(
            all(
                rev.get(k) is True
                for k in (
                    "geometry_approved",
                    "whole_features_verified_gravity",
                    "signed_value_approved",
                )
            )
            and all(
                isinstance(rev.get(k), str) and rev[k].strip()
                for k in ("raw_text_reviewed", "reviewer", "reviewed_at_utc", "note")
            ),
            "Explicit independent whole-feature, geometry and signed-value approval required",
        )
        _require(isinstance(rev["approved_value"], str), "Use signed decimal string")
        value = _signed_value(rev["approved_value"])
        cal = rev["calibration"]
        lo, hi = map(float, cal["label_range_mgal"])
        step = float(cal["label_step_mgal"])
        _require(
            math.isfinite(step)
            and math.isfinite(lo)
            and math.isfinite(hi)
            and step > 0
            and lo <= value <= hi
            and math.isclose(value / step, round(value / step), abs_tol=1e-7)
            and (
                cal["unsigned_sign"] is None
                or type(cal["unsigned_sign"]) is int
                and cal["unsigned_sign"] in (-1, 1)
            )
            and type(cal["implicit_decimal_places"]) is int
            and 0 <= cal["implicit_decimal_places"] <= 3
            and bool(str(cal["legend_evidence"]).strip()),
            "Invalid reviewed calibration",
        )
        raw = rev["raw_text_reviewed"].strip().replace("−", "-").replace(",", ".")
        _require(
            re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", raw),
            "Reviewed raw print must be a legible numeric reading",
        )
        sign = (
            -1
            if raw.startswith("-")
            else (1 if raw.startswith("+") else cal["unsigned_sign"])
        )
        magnitude = abs(float(raw)) / (
            10 ** cal["implicit_decimal_places"] if "." not in raw else 1
        )
        _require(
            (sign is not None or magnitude == 0)
            and math.isclose((sign or 1) * magnitude, value, abs_tol=1e-8, rel_tol=0),
            "Approved value does not match signed/decimal reviewed print",
        )
        _require(
            len(approval["parents"]) == len(approval["unmasked"]) == 2,
            "Require exactly two main and two audit endpoints",
        )
        parent_ids, ends, sequences = [], [], []
        for letter, u, p in zip(
            "ab", approval["unmasked"], approval["parents"], strict=True
        ):
            loc = json.loads(row[f"endpoint_{letter}_px"])
            uid = int(row[f"unmasked_Id_{letter}"])
            _require(
                u["Id"] == uid
                and uid in unmasked.index
                and _distance(loc, u["endpoint_xy_px"]) < 1e-6
                and min(
                    _distance(to_pixel(end), loc)
                    for end in (
                        unmasked.loc[uid].geometry.coords[0],
                        unmasked.loc[uid].geometry.coords[-1],
                    )
                )
                < 1e-4,
                "Unmasked endpoint binding failed",
            )
            pid = p["Id"]
            _require(
                p["layer"] == "main"
                and pid in main.index
                and pid not in used
                and pid not in parent_ids
                and p["endpoint_side"] in ("start", "end")
                and bool(str(p["correspondence_note"]).strip()),
                "Invalid/reused main parent",
            )
            g = main.loc[pid].geometry
            _require(
                g.is_simple
                and not g.is_closed
                and geometry_hash(g) == p["geometry_sha256"],
                "Stale, self-crossing or closed parent",
            )
            coords = list(g.coords)
            endpoint = coords[0 if p["endpoint_side"] == "start" else -1]
            px = to_pixel(endpoint)
            _require(
                _distance(endpoint, p["endpoint_xy_world"]) < 1e-7
                and _distance(px, p["endpoint_xy_px"]) < 1e-4
                and _distance(px, loc) <= 1,
                "Parent endpoint not exact or not corresponding",
            )
            old = main.loc[pid].Z_mGal
            _require(pd.isna(old) or float(old) == value, "Conflicting existing Z_mGal")
            parent_ids.append(pid)
            ends.append(px)
            # Sequence A ends at gap; B starts at gap.
            sequences.append(
                coords
                if (p["endpoint_side"] == ("end" if letter == "a" else "start"))
                else coords[::-1]
            )
        used.update(parent_ids)
        _require(
            not main.loc[parent_ids[0]].geometry.intersects(
                main.loc[parent_ids[1]].geometry
            ),
            "Parents already intersect",
        )
        c = approval["connector"]
        pts = [_xy(pt) for pt in c["points_xy_px"]]
        _require(
            len(pts) >= 2
            and _distance(pts[0], ends[0]) < 1e-4
            and _distance(pts[-1], ends[1]) < 1e-4
            and bool(str(c["evidence_note"]).strip()),
            "Connector endpoints/evidence invalid",
        )
        _require(
            all(0 <= p[0] < raster.width and 0 <= p[1] < raster.height for p in pts),
            "Connector outside working raster",
        )
        corridor = Polygon(c["label_polygon_xy_px"])
        crop = box(*json.loads(row["crop_bbox_px"]))
        line_px = LineString(pts)
        _require(
            corridor.is_valid
            and not corridor.is_empty
            and crop.covers(corridor)
            and corridor.buffer(1e-6).covers(line_px)
            and line_px.is_simple
            and 0
            < line_px.length
            <= min(
                float(c["max_reviewed_length_px"]),
                float(row["gap_length_px"]) * 1.25,
                150,
            ),
            "Connector outside reviewed label corridor or length bound",
        )
        world = [sequences[0][-1], *(to_world(p) for p in pts[1:-1]), sequences[1][0]]
        connector = LineString(world)
        _require(connector.is_simple and connector.length > 0, "Invalid connector")
        for seq, origin, direction in (
            (sequences[0], ends[0], pts[1] - pts[0]),
            (sequences[1][::-1], ends[1], pts[-2] - pts[-1]),
        ):
            tangent = origin - to_pixel(seq[-2])
            _require(
                np.linalg.norm(tangent) > 0
                and np.linalg.norm(direction) > 0
                and float(
                    tangent
                    @ direction
                    / (np.linalg.norm(tangent) * np.linalg.norm(direction))
                )
                >= 0.7,
                "Connector not aligned with parent tangent",
            )
        for pid, geom in main.geometry.items():
            overlap = connector.intersection(geom)
            if pid in parent_ids:
                expected_endpoint = Point(world[0 if pid == parent_ids[0] else -1])
                _require(
                    overlap.equals(expected_endpoint),
                    "Connector intersects parent interior",
                )
            else:
                _require(
                    overlap.is_empty, "Connector crosses/touches another main path"
                )
        _require(
            not any(connector.intersects(g) for g in review.geometry),
            "Connector crosses/touches review barrier",
        )
        # Parent interior intersections are unresolved branch evidence; reject
        # rather than changing the interpretation of a mixed feature.
        for pid in parent_ids:
            parent = main.loc[pid].geometry
            _require(
                not any(
                    parent.intersects(g)
                    for oid, g in main.geometry.items()
                    if oid not in parent_ids
                ),
                "Parent intersects another main path",
            )
            _require(
                not any(parent.intersects(g) for g in review.geometry),
                "Parent intersects a review barrier",
            )
        # Audit glyph strokes entirely inside the reviewed corridor may cross
        # its connector. Any unrelated unmasked path extending beyond it is
        # unresolved topology, even if semantic selection removed it.
        selected_audit = {u["Id"] for u in approval["unmasked"]}
        _require(len(selected_audit) == 2, "Unmasked parents must be distinct")
        for uid, geom in unmasked.geometry.items():
            if not connector.intersects(geom):
                continue
            if uid in selected_audit:
                ep = next(
                    u["endpoint_xy_px"] for u in approval["unmasked"] if u["Id"] == uid
                )
                _require(
                    all(
                        _distance(to_pixel(p), ep) <= 1.1
                        for p in get_coordinates(connector.intersection(geom))
                    ),
                    "Connector crosses selected unmasked parent interior",
                )
                continue
            gp = LineString([to_pixel(p) for p in geom.coords])
            _require(
                corridor.buffer(1e-6).covers(gp), "Connector crosses unmasked barrier"
            )
        _require(
            not any(connector.intersects(old) for old in joins),
            "Approved connectors intersect",
        )
        joined = LineString([*sequences[0], *world[1:-1], *sequences[1]])
        _require(
            joined.is_valid
            and joined.is_simple
            and not joined.is_closed
            and math.isclose(
                joined.length,
                sum(main.loc[i].geometry.length for i in parent_ids) + connector.length,
                rel_tol=1e-9,
            ),
            "Joined geometry failed preservation",
        )
        joins.append(connector)
        new = main.loc[parent_ids[0]].copy()
        new["Id"], new["Z_mGal"], new["Method"], new["LConf"] = (
            next_id,
            value,
            "manual_gap_restore",
            1.0,
        )
        if "Conf" in new:
            new["Conf"] = (
                min(main.loc[parent_ids].Conf)
                if main.loc[parent_ids].Conf.notna().all()
                else None
            )
        new[main.geometry.name] = joined
        lineage.append(
            {
                "new_id": next_id,
                "new_geometry_sha256": geometry_hash(joined),
                "parent_ids": parent_ids,
                "proposal_index": idx,
                "approval": approval,
                "connector_world": world,
                "parent_attributes": [
                    {
                        k: None if pd.isna(v) else v
                        for k, v in main.loc[i]
                        .drop(labels=[main.geometry.name])
                        .items()
                    }
                    for i in parent_ids
                ],
                "_row": new,
            }
        )
        next_id += 1
    unchanged = main.drop(index=list(used))
    result = gpd.GeoDataFrame(
        pd.concat(
            [unchanged, pd.DataFrame([x.pop("_row") for x in lineage])],
            ignore_index=True,
        ),
        geometry=main.geometry.name,
        crs=main.crs,
    )
    _require(len(result) == len(main) - len(lineage), "Unexpected result count")
    result["Id"] = result.Id.astype("int64")

    def stable_sources():
        _require(
            fingerprints() == snapshot
            and file_hash(plan_path) == plan_hash
            and raster_sidecar_hashes(paths["raster"]) == sidecars,
            "Source changed during validation",
        )

    stable_sources()
    report_out = {
        "operation": "manual_gap_restore",
        "source": snapshot,
        "source_paths": {k: str(v) for k, v in paths.items()},
        "source_sidecar_hashes": sidecars,
        "forward_coordinate_operation": forward_operation,
        "backward_coordinate_operation": backward_operation,
        "output": str(output),
        "plan_sha256": plan_hash,
        "input_count": len(main),
        "output_count": len(result),
        "restored_count": len(lineage),
        "review_unchanged": str(paths["review"]),
        "unmasked_unchanged": str(paths["unmasked"]),
        "lineage": lineage,
        "note": "Explicit reviewed geometry; not automatic scientific certification. Old review CSV IDs/fingerprint are stale.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "stage.gpkg"
        result.to_file(stage, driver="GPKG", layer="contours", index=False)
        reread = _vector(stage)
        expected = result.set_index("Id", drop=False)
        _require(
            reread.crs == expected.crs and set(reread.index) == set(expected.index),
            "Output roundtrip changed IDs/CRS",
        )
        for i in expected.index:
            _require(
                reread.loc[i].geometry.wkb == expected.loc[i].geometry.wkb,
                "Output roundtrip changed vertices",
            )
            for key in expected.columns.drop(expected.geometry.name):
                a, b = expected.loc[i, key], reread.loc[i, key]
                _require(
                    (pd.isna(a) and pd.isna(b)) or a == b,
                    "Output roundtrip changed attributes",
                )
        report_out["output_fingerprint"] = layer_fingerprint(stage)
        payload = json.dumps(
            report_out, ensure_ascii=False, indent=2, default=lambda v: v.item()
        ).encode()
        stable_sources()
        fresh(output)
        fresh(audit_path)
        # Exclusive destination link; rollback this new output if audit creation fails.
        with tempfile.TemporaryDirectory(dir=audit_path.parent) as audit_temp:
            audit_stage = Path(audit_temp) / "audit.json"
            audit_stage.write_bytes(payload)
            os.link(stage, output)
            try:
                os.link(audit_stage, audit_path)
            except Exception:
                output.unlink()
                raise
    return report_out
