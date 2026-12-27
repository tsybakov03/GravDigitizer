"""Read-only geospatial candidate quality audit; flags are not deletion rules."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from shapely import hausdorff_distance, normalize
from shapely.geometry import LineString, MultiLineString
from shapely.strtree import STRtree


def _text(value):
    return None if value is None or pd.isna(value) else str(value)


def _numeric(value):
    if value is None or pd.isna(value):
        return None, False
    try:
        value = float(value)
        return (value, False) if isfinite(value) else (None, True)
    except (ValueError, TypeError):
        return None, True


def audit_contours(
    source: str | Path | gpd.GeoDataFrame,
    *,
    short_length_m=50.0,
    long_length_m=10000.0,
    near_distance_m=15.0,
    near_length_ratio=0.85,
    confidence_threshold=0.5,
    expected_sheets=None,
) -> dict:
    """Flag malformed data, short/long lines, crossings and similar nearby lines.

    Distance-based checks require a metric projected CRS; no implicit transform.
    Near coincidence uses symmetric discrete Hausdorff distance and comparable
    line lengths, not merely intersecting buffers. All spatial flags are review
    suggestions, never verified false positives or automatic deletion rules.
    IDs and zero-based row offsets allow locating issues even with repeated IDs.
    A zero near-distance disables the near-coincidence check.
    """
    params = (
        short_length_m,
        long_length_m,
        near_distance_m,
        near_length_ratio,
        confidence_threshold,
    )
    if (
        not all(isfinite(x) for x in params)
        or not 0 <= short_length_m < long_length_m
        or near_distance_m < 0
        or not 0 < near_length_ratio <= 1
        or not 0 <= confidence_threshold <= 1
    ):
        raise ValueError("Invalid quality audit thresholds")
    frame = (
        source.copy() if isinstance(source, gpd.GeoDataFrame) else gpd.read_file(source)
    )
    crs = CRS.from_user_input(frame.crs) if frame.crs is not None else None
    metric = bool(
        crs
        and crs.is_projected
        and crs.axis_info
        and all(
            abs(axis.unit_conversion_factor - 1) < 1e-9 for axis in crs.axis_info[:2]
        )
    )
    required = {"Id", "Z_mGal"}
    missing = sorted(required - set(frame.columns))
    flags = defaultdict(list)
    groups = defaultdict(list)
    ids = defaultdict(list)
    seen_geom = {}
    exact_pairs = []
    good = []
    lengths = {}
    nulls = Counter({field: 0 for field in ("Z_mGal", "Conf", "LConf")})
    all_sheets = set()
    row_sheets = {}
    row_ids = {}
    for i, (_, row) in enumerate(frame.iterrows()):
        identifier = _text(row.get("Id"))
        row_ids[i] = identifier
        sheet = _text(row.get("Sheet")) or _text(row.get("Source")) or "(unknown)"
        row_sheets[i] = sheet
        # A merged feature may legitimately have more than one origin.
        all_sheets.update(sheet.split("|"))
        groups[sheet].append(i)
        if identifier is None:
            flags["missing_id"].append(i)
        else:
            ids[identifier].append(i)
        for field in ("Z_mGal", "Conf", "LConf"):
            number, bad = _numeric(row.get(field))
            if number is None:
                nulls[field] += 1
            if bad or (
                field != "Z_mGal" and number is not None and not 0 <= number <= 1
            ):
                flags["invalid_" + field].append(i)
            if field == "Conf" and number is not None and number < confidence_threshold:
                flags["low_confidence"].append(i)
        geom = row[frame.geometry.name]
        if geom is None or geom.is_empty:
            flags["missing_or_empty_geometry"].append(i)
            continue
        if not isinstance(geom, (LineString, MultiLineString)):
            flags["non_line_geometry"].append(i)
            continue
        if (
            geom.has_z
            or not geom.is_valid
            or not np.isfinite(geom.bounds).all()
            or geom.length <= 0
        ):
            flags["invalid_geometry"].append(i)
            continue
        if not geom.is_simple:
            flags["non_simple_line"].append(i)
        key = normalize(geom).wkb
        if key in seen_geom:
            flags["exact_duplicate_geometry"].extend([seen_geom[key], i])
            exact_pairs.append([seen_geom[key], i])
        else:
            seen_geom[key] = i
        good.append((i, geom))
        if metric:
            length = float(geom.length)
            lengths[i] = length
            if length < short_length_m:
                flags["short_line"].append(i)
            if length > long_length_m:
                flags["long_line"].append(i)
    for duplicates in ids.values():
        if len(duplicates) > 1:
            flags["duplicate_id"].extend(duplicates)
    crossing_pairs = []
    near_pairs = []
    if good:
        geometries = [g for _, g in good]
        tree = STRtree(geometries)
        for k, (i, geom) in enumerate(good):
            for j in tree.query(geom, predicate="crosses"):
                if j > k:
                    crossing_pairs.append([i, good[j][0]])
            if metric and near_distance_m:
                for j in tree.query(
                    geom, predicate="dwithin", distance=near_distance_m
                ):
                    if j <= k:
                        continue
                    other_i, other = good[j]
                    a, b = lengths[i], lengths[other_i]
                    if min(a, b) / max(a, b) < near_length_ratio:
                        continue
                    # Bounding boxes must also be close on every edge.
                    if (
                        max(abs(x - y) for x, y in zip(geom.bounds, other.bounds))
                        > near_distance_m
                    ):
                        continue
                    if normalize(geom).wkb == normalize(other).wkb:
                        continue
                    if hausdorff_distance(geom, other, densify=0.5) <= near_distance_m:
                        near_pairs.append([i, other_i])
    for name, pairs in [("crossing", crossing_pairs), ("near_coincident", near_pairs)]:
        flags[name] = [i for pair in pairs for i in pair]
    flags = {name: sorted(set(rows)) for name, rows in flags.items()}

    def describe(length_values):
        if not length_values:
            return None
        vals = np.asarray(length_values)
        return {
            "total": float(vals.sum()),
            "min": float(vals.min()),
            "median": float(np.median(vals)),
            "p95": float(np.quantile(vals, 0.95)),
            "max": float(vals.max()),
        }

    def located(rows):
        return [{"row": i, "id": row_ids[i], "sheet": row_sheets[i]} for i in rows]

    per_sheet = {}
    for sheet, rows in groups.items():
        rs = set(rows)
        per_sheet[sheet] = {
            "count": len(rows),
            "length_m": describe([lengths[i] for i in rows if i in lengths]),
            "flags": {
                name: len(rs.intersection(flag_rows))
                for name, flag_rows in flags.items()
            },
        }
    expected = None if expected_sheets is None else {str(x) for x in expected_sheets}
    return {
        "feature_count": len(frame),
        "crs": crs.to_string() if crs else None,
        "metric_projected": metric,
        "columns": list(frame.columns),
        "missing_fields": missing,
        "sheet_count": len(all_sheets),
        "sheets": sorted(all_sheets),
        "missing_expected_sheets": sorted(expected - all_sheets)
        if expected is not None
        else None,
        "unexpected_sheets": sorted(all_sheets - expected)
        if expected is not None
        else None,
        "null_count": dict(nulls),
        "length_m": describe(list(lengths.values())),
        "thresholds": {
            "short_length_m": short_length_m,
            "long_length_m": long_length_m,
            "near_distance_m": near_distance_m,
            "near_length_ratio": near_length_ratio,
            "confidence_threshold": confidence_threshold,
        },
        "flag_counts": {name: len(rows) for name, rows in flags.items()},
        "flags": {name: located(rows) for name, rows in flags.items()},
        "exact_duplicate_pairs": [located(pair) for pair in exact_pairs],
        "crossing_pairs": [located(pair) for pair in crossing_pairs],
        "near_coincident_pairs": [located(pair) for pair in near_pairs],
        "per_sheet": per_sheet,
        "note": (
            "Read-only. A non-simple line or crossing may indicate a tracing error; "
            "near coincidence may be real parallel contours or overlap at a sheet seam. "
            "Flags are candidates for review, not confirmed errors. Distance checks are "
            "skipped for non-metric CRS. Missing labels are not zero."
        ),
    }
