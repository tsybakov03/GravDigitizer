"""Combine explicitly selected, georeferenced digitized sheets.

The merge preserves physical anomaly values, including nulls. By default only
exact duplicate geometries carrying the same value are consolidated; reversed
coordinates are equivalent. Optional endpoint stitching is intentionally
conservative and disabled by default.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import cos, isfinite, radians
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from scipy.spatial import cKDTree
from shapely import normalize
from shapely.geometry import LineString, MultiLineString
from shapely.strtree import STRtree


@dataclass(frozen=True)
class SheetLayer:
    """One selected vector layer and its unique physical map-sheet identifier."""

    path: Path
    sheet: str


@dataclass
class _Row:
    geometry: LineString | MultiLineString
    value: float | None
    confidence: float | None
    label_confidence: float | None
    origins: list[dict[str, Any]]


def _text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value)


def _number(value: Any, field: str) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        result = float(value)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{field} must be numeric or null, got {value!r}") from error
    if not isfinite(result):
        raise ValueError(f"{field} must be finite or null")
    return result


def _confidence(value: Any, field: str) -> float | None:
    result = _number(value, field)
    if result is not None and not 0 <= result <= 1:
        raise ValueError(f"{field} must be between 0 and 1")
    return result


def _min_conf(a: float | None, b: float | None) -> float | None:
    # Consolidation never raises confidence and never fills an unknown score.
    return min(a, b) if a is not None and b is not None else None


def _combined(a: _Row, b: _Row, geometry) -> _Row:
    return _Row(
        geometry, a.value,
        _min_conf(a.confidence, b.confidence),
        _min_conf(a.label_confidence, b.label_confidence),
        [*a.origins, *b.origins],
    )


def _chosen(inputs: Iterable[str | Path | SheetLayer]) -> list[SheetLayer]:
    result = []
    paths = set()
    sheet_ids = set()
    for item in inputs:
        if isinstance(item, SheetLayer):
            layer = SheetLayer(Path(item.path), item.sheet.strip())
        else:
            path = Path(item)
            layer = SheetLayer(path, path.stem)
        resolved = layer.path.resolve()
        key = layer.sheet.casefold()
        if not key:
            raise ValueError("A sheet identifier cannot be blank")
        if resolved in paths:
            raise ValueError(f"Repeated input vector layer: {layer.path}")
        if key in sheet_ids:
            raise ValueError(
                f"Repeated physical sheet ID {layer.sheet!r}; "
                "select one vector variant per sheet"
            )
        if layer.path.suffix.lower() not in {".gpkg", ".shp"}:
            raise ValueError(f"Unsupported vector input: {layer.path}")
        if not layer.path.is_file():
            raise FileNotFoundError(f"Missing vector input: {layer.path}")
        paths.add(resolved)
        sheet_ids.add(key)
        result.append(layer)
    if not result:
        raise ValueError("Select at least one georeferenced vector layer")
    return result


def _read(layer: SheetLayer, target: CRS) -> tuple[list[_Row], dict]:
    frame = gpd.read_file(layer.path)
    if frame.crs is None:
        raise ValueError(
            f"Input {layer.path} has no CRS (possibly a pixel-coordinate result); "
            "georeference it before merging"
        )
    source_crs = CRS.from_user_input(frame.crs)
    if source_crs.name.lower().startswith('undefined'):
        raise ValueError(f'Input {layer.path} has an undefined CRS')
    if "Z_mGal" not in frame.columns:
        raise ValueError(f"Input {layer.path} does not contain numeric Z_mGal")
    if source_crs != target:
        frame = frame.to_crs(target)
    result = []
    for i, record in frame.iterrows():
        geom = record.geometry
        if (
            not isinstance(geom, (LineString, MultiLineString)) or geom.is_empty
            or not geom.is_valid or geom.has_z or geom.length <= 0
            or not np.isfinite(geom.bounds).all()
        ):
            raise ValueError(f"{layer.path} row {i}: expected a valid non-empty 2-D line")
        value = _number(record.get("Z_mGal"), "Z_mGal")
        conf = _confidence(record.get("Conf"), "Conf")
        lconf = _confidence(record.get("LConf"), "LConf")
        origin = {
            "sheet": layer.sheet,
            "vector": layer.path.name,
            "id": _text(record.get("Id", i)),
            "source": _text(record.get("Source")) or layer.path.name,
            "method": _text(record.get("Method")),
            "confidence": conf,
            "label_confidence": lconf,
            "value_mgal": value,
        }
        result.append(_Row(geom, value, conf, lconf, [origin]))
    return result, {
        "sheet": layer.sheet,
        "input": str(layer.path),
        "source_crs": source_crs.to_string(),
        "features": len(result),
        "labeled": sum(r.value is not None for r in result),
        "reprojected": source_crs != target,
    }


def _dedup(rows: list[_Row], enabled: bool):
    result = []
    seen = {}
    geometry_values = defaultdict(set)
    duplicates = 0
    for row in rows:
        geom_key = normalize(row.geometry).wkb
        geometry_values[geom_key].add(row.value)
        key = (geom_key, row.value)
        if enabled and key in seen:
            index = seen[key]
            result[index] = _combined(result[index], row, result[index].geometry)
            duplicates += 1
        else:
            seen.setdefault(key, len(result))
            result.append(row)
    conflicts = sum(len(vals) > 1 for vals in geometry_values.values())
    return result, duplicates, conflicts


@dataclass(frozen=True)
class _Endpoint:
    line_index: int
    end: int
    point: np.ndarray
    outward: np.ndarray


def _ends(i: int, geom) -> list[_Endpoint]:
    if not isinstance(geom, LineString) or geom.is_ring or not geom.is_simple:
        return []
    coords = np.asarray(geom.coords)
    if np.array_equal(coords[0], coords[-1]):
        return []
    result = []
    for end, points in ((0, coords), (1, coords[::-1])):
        outward = points[0] - points[1:]
        distances = np.linalg.norm(outward, axis=1)
        good = np.flatnonzero(distances > 0)
        if len(good):
            j = good[0]
            result.append(_Endpoint(i, end, points[0], outward[j] / distances[j]))
    return result


def _sheet_ids(row: _Row) -> set[str]:
    return {entry["sheet"].casefold() for entry in row.origins}


def _tangent_compatible(a: _Endpoint, b: _Endpoint, threshold: float) -> bool:
    if float(np.dot(a.outward, -b.outward)) < threshold:
        return False
    gap = b.point - a.point
    norm = float(np.linalg.norm(gap))
    if norm <= 1e-10:
        return True
    direction = gap / norm
    return (
        float(np.dot(a.outward, direction)) >= threshold
        and float(np.dot(b.outward, -direction)) >= threshold
    )


def _join(rows, tolerance: float, angle: float):
    if tolerance == 0:
        return rows, [], 0
    ends = [end for i, r in enumerate(rows) for end in _ends(i, r.geometry)]
    if not ends:
        return rows, [], 0
    points = np.asarray([end.point for end in ends])
    tree = cKDTree(points)
    threshold = cos(radians(angle))
    neighbours = []
    for i, end in enumerate(ends):
        value = rows[end.line_index].value
        if value is None:
            neighbours.append([])
            continue
        # A nearby unlabeled endpoint could also be the true continuation;
        # count it as ambiguity rather than infer a label or join through it.
        neighbourhood = []
        for j in tree.query_ball_point(end.point, tolerance):
            other = ends[j]
            if j == i or other.line_index == end.line_index:
                continue
            other_value = rows[other.line_index].value
            if other_value is None or other_value == value:
                neighbourhood.append(j)
        neighbours.append(neighbourhood)
    pairs = []
    ambiguous = 0
    for i, options in enumerate(neighbours):
        if len(options) > 1:
            ambiguous += 1
            continue
        if len(options) != 1:
            continue
        j = options[0]
        if j <= i or neighbours[j] != [i]:
            continue
        a, b = ends[i], ends[j]
        ra, rb = rows[a.line_index], rows[b.line_index]
        if (
            ra.value is None or ra.value != rb.value
            or _sheet_ids(ra).intersection(_sheet_ids(rb))
            or not _tangent_compatible(a, b, threshold)
        ):
            continue
        pairs.append((i, j))
    # Do not greedily choose between chains or multiple viable joins on one
    # line. One isolated mutually unique cross-sheet pair at a time.
    counts = defaultdict(int)
    for i, j in pairs:
        counts[ends[i].line_index] += 1
        counts[ends[j].line_index] += 1
    geometries = [r.geometry for r in rows]
    spatial = STRtree(geometries)
    replaced = {}
    used = set()
    joined = []
    for i, j in pairs:
        a, b = ends[i], ends[j]
        if counts[a.line_index] != 1 or counts[b.line_index] != 1:
            ambiguous += 1
            continue
        ra, rb = rows[a.line_index], rows[b.line_index]
        aa = list(ra.geometry.coords)
        bb = list(rb.geometry.coords)
        if a.end == 0:
            aa.reverse()
        if b.end == 1:
            bb.reverse()
        gap = float(np.linalg.norm(a.point - b.point))
        if gap > 0:
            bridge = LineString([aa[-1], bb[0]])
            # Never bridge across an existing third contour, even if labeled
            # differently; an explicit tolerance does not excuse a crossing.
            if any(
                k not in {a.line_index, b.line_index} and bridge.intersects(geometries[k])
                for k in spatial.query(bridge)
            ):
                continue
        combined = LineString(aa + (bb[1:] if aa[-1] == bb[0] else bb))
        if not combined.is_valid or not combined.is_simple:
            continue
        low, high = sorted((a.line_index, b.line_index))
        replaced[low] = _combined(ra, rb, combined)
        used.add(high)
        joined.append({
            "sheets": sorted(_sheet_ids(ra) | _sheet_ids(rb)),
            "value_mgal": ra.value,
            "gap_m": gap,
        })
    return [replaced.get(i, row) for i, row in enumerate(rows) if i not in used], joined, ambiguous


def _destination(path, inputs, overwrite):
    output = Path(path)
    if output.suffix.lower() not in {".gpkg", ".shp"}:
        raise ValueError("Merged output must end in .shp or .gpkg")
    if output.resolve() in {item.path.resolve() for item in inputs}:
        raise ValueError("Output must not overwrite an input layer")
    if output.is_dir():
        raise ValueError("Merged output is a directory")
    provenance = output.with_suffix(".provenance.json")
    paths = [output, provenance]
    if output.suffix.lower() == ".shp":
        paths.extend(output.with_suffix(ext) for ext in (".dbf", ".shx", ".prj", ".cpg"))
    if not overwrite:
        for candidate in paths:
            if candidate.exists():
                raise FileExistsError(f"Output exists: {candidate}; use --overwrite")
    return output, provenance


def _list_field(origins, field):
    return "|".join(dict.fromkeys(str(o[field]) for o in origins if o.get(field) is not None))


def _short(text: str, shp: bool) -> str:
    if not shp or len(text.encode("utf-8")) <= 250:
        return text
    # Shapefile text fields have a 254-byte size limit; exact provenance lives
    # in the dedicated JSON file, which is not subject to that limit.
    return text.encode("utf-8")[:245].decode("utf-8", errors="ignore") + "..."


def merge_layers(
    inputs: Iterable[str | Path | SheetLayer],
    output: str | Path, *, crs,
    deduplicate: bool = True, join_tolerance: float = 0.0,
    max_angle_deg: float = 25.0, overwrite: bool = False,
) -> dict[str, Any]:
    """Merge selected sheet vectors in an explicit target CRS and write output.

    Refuses input layers without CRS and repeated specified sheet identifiers
    (select exactly one variant per physical sheet). Numeric Z_mGal values are
    never scaled, inferred, or otherwise changed. Optional endpoint joins use
    metres, require a metric projected CRS and are disabled by default.
    Returns a JSON-serializable audit report. Complete per-feature provenance is
    written to a companion .provenance.json file even for Shapefile outputs.
    """
    if crs is None:
        raise ValueError("Explicit common CRS required")
    target = CRS.from_user_input(crs)
    if (
        not isinstance(join_tolerance, (float, int))
        or not isfinite(join_tolerance)
        or join_tolerance < 0
        or not isfinite(max_angle_deg)
        or not 0 < max_angle_deg < 90
    ):
        raise ValueError("Join tolerance must be nonnegative and angle must be 0–90°")
    if join_tolerance > 0 and (
        not target.is_projected or not target.axis_info
        or any(abs(axis.unit_conversion_factor - 1) > 1e-9 for axis in target.axis_info[:2])
    ):
        raise ValueError("Endpoint joining requires a projected CRS measured in metres")
    layers = _chosen(inputs)
    destination, provenance_path = _destination(output, layers, overwrite)
    rows = []
    details = []
    for layer in layers:
        batch, description = _read(layer, target)
        rows.extend(batch)
        details.append(description)
    before = len(rows)
    rows, duplicates, conflicts = _dedup(rows, deduplicate)
    rows, joins, ambiguous = _join(rows, float(join_tolerance), max_angle_deg)
    shp = destination.suffix.lower() == ".shp"
    records, geometry, provenance = [], [], []
    for i, row in enumerate(rows, 1):
        origins = row.origins
        records.append({
            "Id": i, "Z_mGal": row.value,
            "Conf": row.confidence, "LConf": row.label_confidence,
            "Sheet": _short(_list_field(origins, "sheet"), shp),
            "Source": _short(_list_field(origins, "source"), shp),
            "Method": _short(_list_field(origins, "method"), shp) or None,
            "Origin": _short(_list_field(origins, "vector"), shp),
            "ProvCount": len(origins),
            "Provenance": str(i),
        })
        geometry.append(row.geometry)
        provenance.append({"output_id": i, "origins": origins})
    columns = [
        "Id", "Z_mGal", "Conf", "LConf", "Sheet", "Source", "Method",
        "Origin", "ProvCount", "Provenance",
    ]
    frame = gpd.GeoDataFrame(records, columns=columns, geometry=geometry, crs=target)
    frame = frame.astype({
        "Id": "int32", "Z_mGal": "float64", "Conf": "float64",
        "LConf": "float64", "ProvCount": "int32",
        **dict.fromkeys(("Sheet", "Source", "Method", "Origin", "Provenance"), "object"),
    })
    destination.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"index": False, "driver": "ESRI Shapefile" if shp else "GPKG"}
    if shp:
        kwargs["encoding"] = "UTF-8"
    else:
        kwargs["layer"] = "contours"
    geometry_type = (
        "MultiLineString" if (frame.geom_type == "MultiLineString").any() else "LineString"
    )
    frame.to_file(destination, geometry_type=geometry_type, **kwargs)
    with provenance_path.open("w", encoding="utf-8") as handle:
        json.dump(provenance, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return {
        "status": "completed", "output": str(destination),
        "provenance_file": str(provenance_path),
        "crs": target.to_string(), "input_layers": details,
        "features_before": before, "features_after": len(rows),
        "exact_duplicates_removed": duplicates,
        "conflicting_duplicate_geometries_retained": conflicts,
        "endpoint_joins": len(joins), "join_details": joins,
        "ambiguous_endpoints_not_joined": ambiguous,
        "labeled_count": sum(row.value is not None for row in rows),
        "unlabeled_count": sum(row.value is None for row in rows),
        "warnings": (
            ["Coincident geometries with different labels were retained for review."]
            if conflicts else []
        ),
    }
