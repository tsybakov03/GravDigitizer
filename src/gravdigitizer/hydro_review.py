"""Standalone directional hydrographic interval evidence; never cut a parent line."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import CRS, network
from shapely import get_coordinates
from shapely.ops import substring

from gravdigitizer.apply_values import layer_fingerprint
from gravdigitizer.hydro_overlay import (
    HydroOverlay,
    _hydro_fingerprint,
    _local_vector,
    _metric_crs,
    load_hydro_layer,
)

TOLERANCE_M = 75.0
SAMPLE_M = 25.0
ANGLE_DEG = 30.0


def aligned_intervals(
    overlay: HydroOverlay, geometry, geometry_crs, *, min_run_m=300.0
):
    """Return original projected substrings at consecutive aligned sample cells.

    This is proximity/direction evidence, NOT a contour/hydro classification.
    Parent geometry remains untouched, even if a run spans the whole parent.
    """
    if not math.isfinite(min_run_m) or min_run_m <= 0:
        raise ValueError("min_run_m must be finite and positive")
    if geometry_crs is None:
        raise ValueError("Candidate layer has no CRS")
    if (
        geometry is None
        or geometry.is_empty
        or geometry.geom_type != "LineString"
        or not geometry.is_valid
        or geometry.has_z
        or not np.isfinite(get_coordinates(geometry)).all()
    ):
        raise ValueError("Candidate geometry must be a finite valid 2D LineString")
    projected = overlay._project_candidate(geometry, CRS.from_user_input(geometry_crs))
    length = float(projected.length)
    if (
        not np.isfinite(get_coordinates(projected)).all()
        or not math.isfinite(length)
        or length <= 0
        or not projected.is_valid
    ):
        raise ValueError("Invalid projected candidate geometry")
    if length < min_run_m or not overlay.segments:
        return []
    step, good, i, j = overlay._directional_samples(
        projected, length, TOLERANCE_M, SAMPLE_M, ANGLE_DEG
    )
    changes = np.diff(np.r_[False, good, False].astype(np.int8))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    longest = float(np.max((ends - starts) * step, initial=0))
    coverage = float(good.mean())
    result = []
    for a, b in zip(starts, ends, strict=True):
        if (b - a) * step < min_run_m:
            continue
        start, end = float(a * step), min(length, float(b * step))
        local_sources = sorted(set(overlay._ids[j[(i >= a) & (i < b)]].tolist()))
        part = substring(projected, start, end)
        if part.geom_type != "LineString" or part.is_empty or not part.is_valid:
            raise ValueError("Invalid directional interval substring")
        result.append(
            {
                "start_m": start,
                "end_m": end,
                "interval_length_m": float(part.length),
                "sample_cells": int(b - a),
                "actual_sample_m": float(step),
                "parent_length_m": length,
                "parent_aligned_fraction": coverage,
                "parent_longest_run_m": longest,
                "matched_hydro": json.dumps(local_sources, ensure_ascii=False),
                "geometry": part,
            }
        )
    return result


def _fresh_paths(destination, report):
    names = {destination.name.casefold(), report.name.casefold()}
    names.update(
        (destination.name + x).casefold() for x in ("-wal", "-shm", "-journal")
    )
    if destination.parent.is_dir() and any(
        p.name.casefold() in names for p in destination.parent.iterdir()
    ):
        raise FileExistsError(
            "Hydro review output or sidecar exists; choose a fresh name"
        )


def _publish_fresh(files):
    """Exclusive creation, only publishing validated staged files."""
    created = []
    try:
        for source, target in files:
            with source.open("rb") as inp, target.open("xb") as out:
                created.append(target)
                shutil.copyfileobj(inp, out)
    except OSError:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def create_hydro_review(
    input_path,
    hydro_path,
    output_path,
    *,
    metric_crs,
    input_layer=None,
    hydro_layers=None,
    hydro_source_crs=None,
    min_run_m=300.0,
):
    """Generate a fresh GPKG of interval evidence and a source-bound JSON report."""
    import geopandas as gpd
    import pandas as pd
    import pyogrio

    source, hydro, destination = map(Path, (input_path, hydro_path, output_path))
    if (
        source.suffix.casefold() not in {".gpkg", ".shp"}
        or destination.suffix.casefold() != ".gpkg"
    ):
        raise ValueError(
            "Candidate input must be .shp/.gpkg; hydro review output must be .gpkg"
        )
    if destination.resolve() in {source.resolve(), hydro.resolve()}:
        raise ValueError("Hydro review output must be separate from both inputs")
    if network.is_network_enabled():
        raise ValueError(
            "Disable PROJ network access for offline hydrographic comparison"
        )
    target = _metric_crs(metric_crs)
    if not math.isfinite(min_run_m) or min_run_m <= 0:
        raise ValueError("min_run_m must be finite and positive")
    report_path = destination.with_suffix(".gpkg.review.json")
    _fresh_paths(destination, report_path)
    _local_vector(source)
    _local_vector(hydro)
    source_fp = layer_fingerprint(source)
    hydro_fp = _hydro_fingerprint(hydro)
    layers = gpd.list_layers(source)["name"].tolist()
    if input_layer is None:
        if len(layers) != 1:
            raise ValueError(
                "Select one candidate --input-layer for unambiguous parents"
            )
        input_layer = layers[0]
    if input_layer not in layers:
        raise ValueError("Unknown candidate input layer")
    frame = gpd.read_file(source, layer=input_layer)
    if frame.crs is None:
        raise ValueError("Candidate layer has no CRS")
    if "Id" not in frame or frame.Id.isna().any() or not frame.Id.is_unique:
        raise ValueError("Candidate layer requires unique non-null Id values")
    if any(not re.fullmatch(r"[1-9]\d*", str(x)) for x in frame.Id):
        raise ValueError("Candidate Id must be a positive integer")
    overlay = load_hydro_layer(
        hydro, metric_crs=target, source_crs=hydro_source_crs, layers=hydro_layers
    )
    if overlay.metadata["source_fingerprint"] != hydro_fp:
        raise ValueError("Hydro source changed during loading")
    rows = []
    for ident, g in zip(frame.Id, frame.geometry, strict=True):
        intervals = aligned_intervals(overlay, g, frame.crs, min_run_m=min_run_m)
        for run in intervals:
            rows.append(
                {
                    **run,
                    "parent_id": int(ident),
                    "parent_layer": input_layer,
                    "parent_wkb_sha256": hashlib.sha256(g.wkb).hexdigest(),
                    "candidate_fingerprint": source_fp,
                    "hydro_fingerprint": hydro_fp,
                    "geo_status": "not_independently_verified",
                    "review_only": 1,
                    "evidence_kind": "directional_overlap_only",
                }
            )
    if layer_fingerprint(source) != source_fp or _hydro_fingerprint(hydro) != hydro_fp:
        raise ValueError("An input vector changed during hydro review")
    schema = {
        "parent_id": "int64",
        "parent_layer": "object",
        "start_m": "float64",
        "end_m": "float64",
        "interval_length_m": "float64",
        "sample_cells": "int64",
        "actual_sample_m": "float64",
        "parent_length_m": "float64",
        "parent_aligned_fraction": "float64",
        "parent_longest_run_m": "float64",
        "matched_hydro": "object",
        "parent_wkb_sha256": "object",
        "candidate_fingerprint": "object",
        "hydro_fingerprint": "object",
        "geo_status": "object",
        "review_only": "int64",
        "evidence_kind": "object",
    }
    data = pd.DataFrame(
        [{k: r[k] for k in schema} for r in rows], columns=list(schema)
    ).astype(schema)
    review = gpd.GeoDataFrame(
        data,
        geometry=gpd.GeoSeries([r["geometry"] for r in rows], crs=target),
        crs=target,
    )
    report = {
        "schema": "gravdigitizer.hydro-interval-review.v1",
        "review_only": True,
        "geo_status": "not_independently_verified",
        "classification_changed": False,
        "z_assigned": False,
        "source_filename": source.name,
        "source_layer": input_layer,
        "source_fingerprint": source_fp,
        "source_crs": CRS.from_user_input(frame.crs).to_string(),
        "hydro_source": overlay.metadata,
        "candidate_operations": list(overlay.candidate_operations.values()),
        "metric_crs": target.to_string(),
        "tolerance_m": TOLERANCE_M,
        "sample_m": SAMPLE_M,
        "angle_deg": ANGLE_DEG,
        "min_run_m": min_run_m,
        "parent_count": len(frame),
        "parents_with_intervals": len({r["parent_id"] for r in rows}),
        "interval_count": len(rows),
        "interval_length_m": sum(r["interval_length_m"] for r in rows),
        "note": "Continuous aligned sample cells, not proof of hydrography; parent lines remain unchanged. No overlap is not proof of gravity.",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="grav-hydro-review-", dir=destination.parent) as tmp:
        staged, staged_report = Path(tmp) / "intervals.gpkg", Path(tmp) / "report.json"
        pyogrio.write_dataframe(
            review,
            staged,
            layer="hydro_interval_review",
            driver="GPKG",
            geometry_type="LineString",
        )
        check = gpd.read_file(staged)
        if (
            len(check) != len(review)
            or not CRS.from_user_input(check.crs).equals(target, ignore_axis_order=True)
            or any(
                g.wkb != h.wkb
                for g, h in zip(review.geometry, check.geometry, strict=True)
            )
        ):
            raise ValueError("Hydro review output round-trip validation failed")
        if (
            layer_fingerprint(source) != source_fp
            or _hydro_fingerprint(hydro) != hydro_fp
        ):
            raise ValueError("An input vector changed before output publication")
        report["output_fingerprint"] = layer_fingerprint(staged)
        staged_report.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        _fresh_paths(destination, report_path)
        _publish_fresh([(staged, destination), (staged_report, report_path)])
    return report
