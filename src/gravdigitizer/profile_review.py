"""Experimental, read-only survey-profile overlap audit.

Detect long near-linear ink supported by compact regularly spaced station dots.
Only report sustained directional overlap *intervals* on exact candidate paths.
No reconstruction, promotion, deletion, value assignment or reference input.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
from dataclasses import asdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from affine import Affine
from pyproj import CRS, network
from shapely.geometry import LineString
from shapely.strtree import STRtree

from gravdigitizer._profile_detector import POLICY, detect, overlap
from gravdigitizer.apply_values import layer_fingerprint
from gravdigitizer.contours import ink_mask
from gravdigitizer.georef import load_raster
from gravdigitizer.hydro_overlay import _metric_crs, _operation
from gravdigitizer.pipeline import load_gcps_with_hash
from gravdigitizer.restore_gaps import file_hash, geometry_hash, raster_sidecar_hashes


def _digest(value):
    return str(value).removeprefix("sha256:").lower()


def _snapshot(paths):
    result = {
        key: (layer_fingerprint(path) if key == "main" else file_hash(path))
        for key, path in paths.items()
    }
    result["raster_sidecars"] = raster_sidecar_hashes(paths["raw"])
    return result


def union_intervals(runs, length):
    """Union overlapping or touching arclength intervals, retain provenance.

    Duplicate detections of the same axis/partial axis must not inflate length
    or coverage. Separate intervals are not filled across any positive gap.
    """
    if not math.isfinite(length) or length <= 0:
        raise ValueError("Invalid feature length")
    entries = []
    for run in runs:
        a, b = float(run["start_arclength_px"]), float(run["end_arclength_px"])
        if not (math.isfinite(a) and math.isfinite(b) and 0 <= a < min(b, length) and b <= length + 1e-7):
            raise ValueError("Invalid profile overlap arclength interval")
        entries.append((a, min(b, length), int(run["profile"])))
    merged = []
    for a, b, profile in sorted(entries):
        if merged and a <= merged[-1]["end_arclength_px"]:
            prior = merged[-1]
            prior["end_arclength_px"] = max(prior["end_arclength_px"], b)
            prior["profiles"] = sorted(set(prior["profiles"]) | {profile})
        else:
            merged.append({
                "start_arclength_px": a,
                "end_arclength_px": b,
                "profiles": [profile],
            })
    for interval in merged:
        interval["length_px"] = interval["end_arclength_px"] - interval["start_arclength_px"]
    total = sum(v["length_px"] for v in merged)
    return merged, total, min(1.0, total / length)


def _paths_and_report(main, report, raw, expected_raw_sha256, expected_report_sha256, gcps, expected_gcps_sha256):
    paths = {"main": Path(main), "report": Path(report), "raw": Path(raw)}
    if paths["main"].suffix.casefold() != ".gpkg":
        raise ValueError("A local single-layer GeoPackage is required")
    with paths["main"].open("rb") as f:
        if f.read(16) != b"SQLite format 3\x00":
            raise ValueError("Expected actual GeoPackage bytes, not a virtual dataset")
    if paths["raw"].suffix.casefold() not in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}:
        raise ValueError("Expected local TIFF/PNG/JPEG native raster")
    with paths["raw"].open("rb") as f:
        if not f.read(8).startswith((b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+", b"\x89PNG\r\n\x1a\n", b"\xff\xd8")):
            raise ValueError("Expected actual local raster bytes")
    report_digest = file_hash(paths["report"])
    if report_digest != _digest(expected_report_sha256):
        raise ValueError("Expected report SHA-256 mismatch")
    data = json.loads(paths["report"].read_text(encoding="utf-8-sig"))
    if not isinstance(data.get("maps"), list) or len(data["maps"]) != 1:
        raise ValueError("Expected exactly one completed map report")
    m = data["maps"][0]
    if m.get("status") != "completed" or Path(m.get("input", "")).name != paths["raw"].name:
        raise ValueError("Wrong or incomplete map report")
    if Path(m.get("output", "")).name != paths["main"].name:
        raise ValueError("Report/main filename mismatch")
    if (
        m.get("rectified") is not False
        or m.get("resampled") is not False
        or m.get("georef_approximate") is not False
        or not m.get("working_pixel_coordinates")
        or m.get("coordinate_space") != "world"
    ):
        raise ValueError("Exact nonapproximate native world-coordinate report required")
    # Both coordinate systems are metric; corner differences below are only
    # floating-point reproduction tolerances, not extra map error allowances.
    _metric_crs(m["crs"])
    _metric_crs(m["output_crs"])
    count = m.get("gcp_input_count", 0)
    recorded = m.get("gcp_input_source")
    external = m.get("georef_source") == "explicit_gcps" or count != 0
    if external:
        if type(count) is not int or count < 3 or not isinstance(recorded, str) or recorded == "inline" or m.get("georef_source")!="explicit_gcps":
            raise ValueError("Native external controls must have a saved GCP file")
        # Do not dereference a path from imported report text. Caller supplies
        # exact independently verified controls and their digest, including
        # legacy reports that did not record the original digest.
        if gcps is None or expected_gcps_sha256 is None:
            raise ValueError("Explicit saved GCP path and expected GCP SHA-256 required")
        control = Path(gcps)
        if control.name != Path(recorded).name or not control.is_file() or control.suffix.casefold() not in {".csv", ".json"}:
            raise ValueError("Saved GCP file is absent or mismatched")
        digest = file_hash(control)
        historical = m.get("gcp_input_sha256")
        if _digest(expected_gcps_sha256) != digest or (historical is not None and _digest(historical) != digest):
            raise ValueError("Saved GCP fingerprint mismatch")
        paths["gcps"] = control
    elif gcps is not None or expected_gcps_sha256 is not None or recorded is not None:
        raise ValueError("Unexpected external GCP file for georeferencing source")
    before = _snapshot(paths)
    if before["report"] != report_digest or before["raw"] != _digest(expected_raw_sha256):
        raise ValueError("Raw or report SHA-256 mismatch")
    if m.get("source_fingerprints", {}).get("main") != before["main"]:
        raise ValueError("Stale main vector fingerprint")
    # When a draft report contains historical exact raw/sidecar bindings,
    # verify them rather than allowing a newly supplied digest to override.
    draft = m.get("automatic_value_draft")
    if draft:
        if draft.get("experimental") is not True or draft.get("scientific_certification") is not False or draft.get("method") != "auto_ocr_draft":
            raise ValueError("Invalid automatic draft provenance")
        bound = draft.get("source_bindings", {})
        for key in ("main","report","raw","review","unmasked","values","gap","textmask"):
            if not re.fullmatch(r"[0-9a-f]{64}", _digest(bound.get(key))):
                raise ValueError("Incomplete automatic draft source bindings")
        if _digest(bound.get("raw")) != before["raw"] or bound.get("raster_sidecars") != before["raster_sidecars"]:
            raise ValueError("Draft report original raw/sidecar binding mismatch")
        if draft.get("output_fingerprint") != before["main"]:
            raise ValueError("Draft output fingerprint mismatch")
        if "gcps" in paths and _digest(bound.get("gcps")) != before["gcps"]:
            raise ValueError("Draft historical GCP fingerprint mismatch")
    return paths, m, before, external


def _native_raster(paths, m, before, external):
    if network.is_network_enabled():
        raise ValueError("Disable PROJ network access for local profile audit")
    if external:
        gcps, digest = load_gcps_with_hash(paths["gcps"])
        if digest != before["gcps"] or len(gcps) != m["gcp_input_count"]:
            raise ValueError("Saved GCP bytes or count changed")
        raster = load_raster(paths["raw"], gcps=gcps, crs=m["crs"])
        if raster.geo.source!="explicit_gcps":raise ValueError("Explicit GCP georeferencing was not reproduced")
        old = m.get("gcp_rmse_native_units")
        if old is None or raster.geo.gcp_rmse is None or not math.isclose(raster.geo.gcp_rmse, float(old), rel_tol=0, abs_tol=1e-6):
            raise ValueError("Saved GCP fit RMSE could not be reproduced")
    else:
        raster = load_raster(paths["raw"])
    geo = raster.geo
    if (
        not geo.georeferenced or geo.approximate
        or geo.homography is not None or raster.rectified or raster.resampled
        or (raster.width, raster.height) != (m["width"], m["height"])
        or not CRS.from_user_input(geo.crs).equals(CRS.from_user_input(m["crs"]), ignore_axis_order=True)
    ):
        raise ValueError("Exact native source dimensions/CRS could not be reproduced")
    saved = Affine(*m["transform"])
    corners = [(0, 0), (raster.width, 0), (0, raster.height), (raster.width, raster.height)]
    roundoff = max(math.dist(geo.transform * p, saved * p) for p in corners)
    if not math.isfinite(roundoff) or roundoff > 1e-4:
        raise ValueError("Native affine could not be reproduced")
    return raster, saved, roundoff


def _candidate_paths(paths, m, before, saved):
    if len(gpd.list_layers(paths["main"])) != 1:
        raise ValueError("Expected single-layer GeoPackage")
    frame = gpd.read_file(paths["main"])
    if not {"Id", "Z_mGal", "Method"} <= set(frame.columns) or frame.Id.isna().any() or not frame.Id.is_unique:
        raise ValueError("Invalid candidate schema or IDs")
    if frame.crs is None or not CRS.from_user_input(frame.crs).equals(CRS.from_user_input(m["output_crs"]), ignore_axis_order=True):
        raise ValueError("Candidate CRS does not match exact report")
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or i <= 0 for i in frame.Id):
        raise ValueError("Expected unique positive integer candidate IDs")
    if any(g is None or g.is_empty or not g.is_valid or g.geom_type != "LineString" or g.has_z or np.asarray(g.coords).shape[1]!=2 or not np.isfinite(np.asarray(g.coords)).all() for g in frame.geometry):
        raise ValueError("Expected valid finite 2D LineString candidates")
    rows = [r for r in m.get("semantic_classifications", []) if r.get("layer") == "main"]
    if len(rows) != len(frame) or any(type(r.get("Id")) is not int or r["Id"]<=0 for r in rows) or {r.get("Id") for r in rows} != set(frame.Id):
        raise ValueError("Main features differ from automatic report IDs")
    for row in frame.itertuples():
        has_value = not pd.isna(row.Z_mGal)
        if row.Method not in {"unassigned", "auto_ocr_draft"} or (has_value != (row.Method == "auto_ocr_draft")):
            raise ValueError("Only original all-null automatic or exact automatic draft inputs are allowed")
    if m.get("labeled_count") != int(frame.Z_mGal.notna().sum()):
        raise ValueError("Report/main assigned count mismatch")
    draft=m.get("automatic_value_draft")
    assigned={int(row.Id):float(row.Z_mGal) for row in frame.itertuples() if not pd.isna(row.Z_mGal)}
    if assigned and (not draft or not all(math.isfinite(v) for v in assigned.values())):
        raise ValueError("Assigned values are not source-bound automatic drafts")
    if draft:
        evidence=draft.get("feature_records")
        if not isinstance(evidence,list) or len({r.get("Id") for r in evidence})!=len(evidence):
            raise ValueError("Missing or duplicate automatic draft feature evidence")
        recorded={}
        for record in evidence:
            i=record.get("Id");v=record.get("value")
            if type(i) is not int or i<=0 or i not in set(frame.Id):raise ValueError("Unknown draft feature Id")
            if v is not None:
                if type(v) not in (int,float) or not math.isfinite(float(v)) or record.get("tier") not in {"rapid_draft_095","independent_optical"}:
                    raise ValueError("Invalid automatic draft feature evidence")
                recorded[i]=float(v)
        if recorded!=assigned:
            raise ValueError("Automatic draft evidence values differ from candidate")
    tx, operation = _operation(CRS.from_user_input(frame.crs), CRS.from_user_input(m["crs"]))
    inv = ~saved
    native = {}
    for row in frame.itertuples():
        xy = np.asarray(row.geometry.coords)
        x, y = tx.transform(xy[:, 0], xy[:, 1], errcheck=True) if tx else (xy[:, 0], xy[:, 1])
        u, v = inv * (x, y)
        points = np.c_[u - .5, v - .5]
        if not np.isfinite(points).all() or np.any(points < -1.0) or np.any(points[:, 0] > m["width"] + 1.0) or np.any(points[:, 1] > m["height"] + 1.0):
            raise ValueError("Native candidate outside exact raster coordinates")
        native[int(row.Id)] = LineString(points)
    if layer_fingerprint(paths["main"]) != before["main"]:
        raise ValueError("Candidate changed during read")
    return frame, native, operation


def profile_review(*, main, report, raw, expected_raw_sha256, expected_report_sha256, output, gcps=None, expected_gcps_sha256=None):
    """Write a new, source-bound interval-only audit JSON; never alter vectors."""
    output = Path(output)
    if output.suffix.casefold() != ".json" or output.exists() or output.is_symlink():
        raise FileExistsError("Choose a fresh JSON audit output")
    paths, m, before, external = _paths_and_report(main, report, raw, expected_raw_sha256, expected_report_sha256, gcps, expected_gcps_sha256)
    if output.resolve() in {p.resolve() for p in paths.values()}:
        raise ValueError("Output must not overwrite an input")
    raw_path=paths["raw"].resolve()
    if output.parent.resolve()==raw_path.parent and (output.stem.casefold()==raw_path.stem.casefold() or output.name.casefold().startswith(raw_path.name.casefold()+".")):
        raise ValueError("Output must not create a raster sidecar")
    raster, saved, roundoff = _native_raster(paths, m, before, external)
    frame, native, operation = _candidate_paths(paths, m, before, saved)
    ink = ink_mask(raster.image)
    if raster.valid_mask is not None:
        ink &= raster.valid_mask
    profiles, stats = detect(ink)
    axes = [LineString([p.start, p.end]) for p in profiles]
    tree = STRtree(axes)
    records = []
    for row in frame.itertuples():
        i = int(row.Id)
        geom = native[i]
        index = list(map(int, tree.query(geom, predicate="dwithin", distance=POLICY["path_distance_px"])))
        if not index:
            continue
        raw_runs = overlap(geom, [profiles[k] for k in index])
        for run in raw_runs:
            run["profile"] = index[run["profile"]]
        if not raw_runs:
            continue
        union, unique, fraction = union_intervals(raw_runs, float(geom.length))
        records.append({
            "Id": i,
            "geometry_sha256": geometry_hash(row.geometry),
            "existing_method": row.Method,
            "existing_value_mgal": None if pd.isna(row.Z_mGal) else float(row.Z_mGal),
            "feature_length_px": float(geom.length),
            "raw_runs": raw_runs,
            "unique_intervals": union,
            "unique_overlap_length_px": unique,
            "unique_coverage_fraction": fraction,
            "review_only": True,
        })
    if _snapshot(paths) != before:
        raise ValueError("Source changed during profile audit; output withheld")
    result = {
        "status": "completed",
        "experimental": True,
        "review_only": True,
        "method": "survey_station_dot_periodicity",
        "scope": "Native ink profile evidence; flags indicate overlap intervals only, not whole-feature class or certified gravity correctness",
        "source_fingerprints": before,
        "source_paths": {k: str(v) for k, v in paths.items()},
        "coordinate_space": "native_working_pixel_centers_x_col_y_row",
        "transform": list(saved)[:6],
        "native_width": m["width"],
        "native_height": m["height"],
        "source_crs": m["crs"],
        "output_crs": m["output_crs"],
        "coordinate_operation": operation,
        "affine_reproduction_max_corner_error_m": roundoff,
        "policy": {
            **POLICY,
            "transverse_arm_veto": {
                "angles_deg_from_normal": [-60, -30, 0, 30, 60],
                "ray_length_px": 8,
                "ray_start_px": "max(4, dot_diameter/2+2)",
                "min_ink_fraction": .75,
            },
        },
        "statistics": stats,
        "profiles": [asdict(p) for p in profiles],
        "input_feature_count": len(frame),
        "flagged_feature_count": len(records),
        "flagged_features": records,
        "note": "Unique arclength intervals are unions of duplicate detections. No vector or gravity value is changed. A missing flag does not certify purity; a flag may cover only part of a mixed feature.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        draft = Path(temp) / "audit.json"
        draft.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        if _snapshot(paths) != before:
            raise ValueError("Source changed during audit staging")
        os.link(draft, output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("main", "report", "raw", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-raw-sha256", required=True, help="Known exact input raster digest")
    parser.add_argument("--expected-report-sha256", required=True, help="Known exact automatic source report digest")
    parser.add_argument("--gcps", type=Path, help="Explicit exact saved external controls, if report used one")
    parser.add_argument("--expected-gcps-sha256", help="Independently recorded exact GCP file SHA-256, required with --gcps")
    args = parser.parse_args()
    result = profile_review(**vars(args))
    print(f"Review-only profile audit: {result['flagged_feature_count']} of {result['input_feature_count']} candidates. {args.output}")


if __name__ == "__main__":
    main()
