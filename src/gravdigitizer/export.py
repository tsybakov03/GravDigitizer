"""Write detected, attributed contour lines to standard GIS vector formats.

A missing anomaly is stored as a null, never as zero. Pixel-coordinate exports
are allowed but remain deliberately unreferenced.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, MultiLineString


@dataclass(frozen=True)
class ContourFeature:
    """One extracted contour, with coordinates in the output CRS.

    When no CRS is known, coordinates can instead be image columns and rows.
    ``confidence`` concerns line extraction; ``label_confidence`` concerns the
    anomaly value, and either may be unknown.
    """

    geometry: LineString | MultiLineString | Sequence[Sequence[float]]
    value: float | None = None
    confidence: float | None = None
    source: str | None = None
    label_method: str | None = None
    label_confidence: float | None = None


def _number(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    number = float(value)
    if np.isnan(number):
        return None
    if not isfinite(number):
        raise ValueError(f"{name} must be finite or missing")
    return number


def _geometry(feature: ContourFeature) -> LineString | MultiLineString:
    geom = feature.geometry
    if not isinstance(geom, (LineString, MultiLineString)):
        geom = LineString(geom)
    if (
        geom.is_empty
        or not geom.is_valid
        or geom.length <= 0
        or not np.isfinite(geom.bounds).all()
        or geom.has_z
    ):
        raise ValueError("Contours must be valid, non-empty 2-D lines")
    return geom


def contours_to_geodataframe(
    lines: Iterable[ContourFeature], *, crs: Any = None
) -> gpd.GeoDataFrame:
    """Build the export table; Shapefile field names stay within 10 characters."""
    records: list[dict[str, Any]] = []
    geometry: list[LineString | MultiLineString] = []
    for index, feature in enumerate(lines, start=1):
        geometry.append(_geometry(feature))
        records.append(
            {
                "Id": index,
                "Z_mGal": _number(feature.value, "Z_mGal"),
                "Conf": _number(feature.confidence, "Conf"),
                "LConf": _number(feature.label_confidence, "LConf"),
                "Source": feature.source,
                "Method": feature.label_method,
            }
        )
    columns = ["Id", "Z_mGal", "Conf", "LConf", "Source", "Method"]
    frame = gpd.GeoDataFrame(records, columns=columns, geometry=geometry, crs=crs)
    return frame.astype(
        {
            "Id": "int32",
            "Z_mGal": "float64",
            "Conf": "float64",
            "LConf": "float64",
            "Source": "object",
            "Method": "object",
        }
    )


def export_contours(
    path: str | Path, lines: Iterable[ContourFeature], *, crs: Any = None
) -> Path:
    """Write .shp (with companion files) or .gpkg, returning the main file path.

    ``Z_mGal`` remains numeric and nullable to match the reference attribute.
    No transformation or assignment of missing coordinates/values occurs here.
    """
    destination = Path(path)
    driver = {".shp": "ESRI Shapefile", ".gpkg": "GPKG"}.get(destination.suffix.lower())
    if driver is None:
        raise ValueError("Vector output must end in .shp or .gpkg")
    frame = contours_to_geodataframe(lines, crs=crs)
    destination.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {"driver": driver, "index": False}
    if driver == "ESRI Shapefile":
        kwargs["encoding"] = "UTF-8"
    else:
        kwargs["layer"] = "contours"
    geometry_type = (
        "MultiLineString"
        if (frame.geom_type == "MultiLineString").any()
        else "LineString"
    )
    frame.to_file(destination, geometry_type=geometry_type, **kwargs)
    if driver == "ESRI Shapefile":
        # GDAL can preserve old .prj files on overwriting an unreferenced
        # Shapefile. Index and alternate projection sidecars are likewise stale.
        obsolete = [".sbn", ".sbx", ".qix", ".qpj"]
        if crs is None:
            obsolete.append(".prj")
        for suffix in obsolete:
            destination.with_suffix(suffix).unlink(missing_ok=True)
            destination.with_suffix(suffix.upper()).unlink(missing_ok=True)
    return destination
