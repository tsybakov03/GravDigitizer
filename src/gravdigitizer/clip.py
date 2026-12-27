"""Explicit map-frame clipping with per-fragment provenance, never a reference fit."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon


def _line_parts(geometry):
    if isinstance(geometry, LineString):
        if not geometry.is_empty and geometry.length > 0:
            yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from _line_parts(part)


def clip_contours(input, output, polygon, *, polygon_crs, overwrite=False) -> dict:
    """Clip valid lines to an explicit independently chosen map-frame polygon.

    Reprojects polygon to the known source CRS; never guesses coordinates or
    derives bounds from reference lines. Each output fragment keeps all source
    attributes except Id, which is reassigned uniquely; ParentId and Part link
    it to the original line. A complete row/id mapping is returned. Only the
    separately named output is written, including when overwrite is allowed.
    Caller must select and independently verify the polygon.
    """
    source, destination = Path(input), Path(output)
    if (
        str(source.resolve()).casefold() == str(destination.resolve()).casefold()
        or str(source.resolve().with_suffix("")).casefold()
        == str(destination.resolve().with_suffix("")).casefold()
    ):
        raise ValueError("Clip output must not overwrite the source layer")
    if source.suffix.lower() not in {
        ".shp",
        ".gpkg",
    } or destination.suffix.lower() not in {".shp", ".gpkg"}:
        raise ValueError("Clip requires Shapefile or GeoPackage input and output")
    paths = [destination]
    if destination.suffix.lower() == ".shp":
        paths += [
            destination.with_suffix(ext)
            for ext in (".dbf", ".shx", ".prj", ".cpg", ".sbn", ".sbx", ".qix")
        ]
    existing = (
        {p.name.casefold(): p for p in destination.parent.iterdir()}
        if destination.parent.is_dir()
        else {}
    )
    if any(
        path.name.casefold() in existing
        and existing[path.name.casefold()].name != path.name
        for path in paths
    ):
        raise FileExistsError(
            "Clip output conflicts with an existing differently cased file"
        )
    if not overwrite and any(path.exists() for path in paths):
        raise FileExistsError(
            "Clip output already exists; choose an unused path or --overwrite"
        )
    if (
        not isinstance(polygon, (Polygon, MultiPolygon))
        or polygon.is_empty
        or not polygon.is_valid
        or polygon.area <= 0
    ):
        raise ValueError("Clip polygon must be valid and nonempty with positive area")
    if polygon_crs is None:
        raise ValueError("Explicit verified polygon CRS required")
    frame = gpd.read_file(source)
    if frame.crs is None:
        raise ValueError("Input has no CRS; georeference before clipping")
    crs = CRS.from_user_input(frame.crs)
    if crs.name.lower().startswith("undefined"):
        raise ValueError("Input CRS is undefined; georeference before clipping")
    for field in ("Id", "Z_mGal"):
        if field not in frame.columns:
            raise ValueError(f"Input is missing required field {field}")
    if frame.Id.isna().any() or not frame.Id.is_unique:
        raise ValueError("Input Id must be unique and non-null for fragment provenance")
    if {"parentid", "part"}.intersection(c.casefold() for c in frame.columns):
        raise ValueError(
            "Input already has clip provenance fields; clip original layer instead"
        )
    if destination.suffix.lower() == ".shp":
        columns = [c for c in frame.columns if c != frame.geometry.name] + [
            "ParentId",
            "Part",
        ]
        if any(len(c.encode("utf-8")) > 10 for c in columns) or len(
            {c.casefold() for c in columns}
        ) != len(columns):
            raise ValueError(
                "Input field names cannot be preserved in Shapefile; use GeoPackage"
            )
    frame_polygon = gpd.GeoSeries([polygon], crs=polygon_crs).to_crs(crs).iloc[0]
    if (
        frame_polygon.is_empty
        or not frame_polygon.is_valid
        or frame_polygon.area <= 0
        or not np.isfinite(frame_polygon.bounds).all()
    ):
        raise ValueError("Clip polygon became invalid after reprojection")
    rows, parts, parent_ids, part_nums, mapping = [], [], [], [], []
    retained_rows = set()
    for i, geom in enumerate(frame.geometry):
        if (
            not isinstance(geom, (LineString, MultiLineString))
            or geom.is_empty
            or not geom.is_valid
            or geom.has_z
            or geom.length <= 0
            or not np.isfinite(geom.bounds).all()
        ):
            raise ValueError(f"Input row {i} is not a valid, nonempty 2-D line")
        original = frame.Id.iloc[i]
        if hasattr(original, "item"):
            original = original.item()
        for part_no, geom_part in enumerate(
            _line_parts(geom.intersection(frame_polygon)), 1
        ):
            if not geom_part.is_valid:
                raise ValueError(f"Clipping produced invalid line at input row {i}")
            rows.append(i)
            parts.append(geom_part)
            parent_ids.append(str(original))
            part_nums.append(part_no)
            retained_rows.add(i)
            mapping.append(
                {
                    "Id": len(rows),
                    "ParentId": original,
                    "Part": part_no,
                    "parent_row": i,
                }
            )
    result = frame.iloc[rows].copy().reset_index(drop=True)
    result.set_geometry(gpd.GeoSeries(parts, index=result.index, crs=crs), inplace=True)
    result["Id"] = pd.Series(
        np.arange(1, len(rows) + 1, dtype=np.int64), index=result.index
    )
    result["ParentId"] = pd.Series(parent_ids, index=result.index, dtype="object")
    result["Part"] = pd.Series(part_nums, index=result.index, dtype="int32")
    destination.parent.mkdir(parents=True, exist_ok=True)
    kwargs = (
        {"driver": "GPKG", "layer": "contours"}
        if destination.suffix.lower() == ".gpkg"
        else {"driver": "ESRI Shapefile", "encoding": "UTF-8"}
    )
    result.to_file(destination, index=False, geometry_type="LineString", **kwargs)
    report = {
        "input": str(source),
        "output": str(destination),
        "crs": crs.to_string(),
        "polygon_crs": CRS.from_user_input(polygon_crs).to_string(),
        "input_features": len(frame),
        "output_features": len(result),
        "input_features_retained": len(retained_rows),
        "input_features_removed": len(frame) - len(retained_rows),
        "labeled_output": int(result.Z_mGal.notna().sum()),
        "mapping": mapping,
        "note": "Explicit map-frame clip; labels/other attributes preserved, output Id reassigned with ParentId and Part. No automatic reference fit.",
    }
    if (
        crs.is_projected
        and crs.axis_info
        and all(
            abs(axis.unit_conversion_factor - 1) < 1e-9 for axis in crs.axis_info[:2]
        )
    ):
        report["input_length_m"] = float(frame.length.sum())
        report["output_length_m"] = float(result.length.sum())
    return report
