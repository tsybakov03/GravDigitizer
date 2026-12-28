"""Optional local vector hydrography evidence; never erase or retrace geometry.

A sustained directionally aligned run near a known waterway or water polygon
boundary is a review suggestion, not proof of hydrography. Absence of public
hydrography is not evidence that a line is an isocontour.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
from pyproj import CRS, network
from pyproj.exceptions import ProjError
from pyproj.transformer import TransformerGroup
from shapely import STRtree, get_coordinates, line_interpolate_point, points
from shapely.geometry import LineString
from shapely.ops import transform


@dataclass(frozen=True)
class HydroEvidence:
    review_recommended: bool
    coverage: float
    max_run_m: float
    length_m: float
    reason: str
    matched_sources: tuple[str, ...] = ()


class HydroTransformError(ValueError):
    """No safe offline, known-accuracy coordinate operation for hydro matching."""


def _operation(source: CRS, target: CRS):
    if network.is_network_enabled():
        raise HydroTransformError(
            "Disable PROJ network access for offline hydrographic comparison"
        )
    if source.equals(target, ignore_axis_order=True):
        return None, {
            "source_crs": source.to_string(),
            "target_crs": target.to_string(),
            "operation": "identity",
            "accuracy_m": 0.0,
            "best_available": True,
            "ballpark_allowed": False,
        }
    try:
        group = TransformerGroup(source, target, always_xy=True, allow_ballpark=False)
    except ProjError as error:
        raise HydroTransformError(
            f"No safe offline coordinate operation: {error}"
        ) from error
    if not group.best_available or not group.transformers:
        raise HydroTransformError(
            "Best non-ballpark coordinate operation unavailable locally (missing transform/grid)"
        )
    converter = group.transformers[0]
    accuracy = float(converter.accuracy)
    conversion_only = bool(
        source.geodetic_crs is not None
        and target.geodetic_crs is not None
        and source.geodetic_crs.equals(target.geodetic_crs, ignore_axis_order=True)
        and converter.operations
        and all(step.type_name == "Conversion" for step in converter.operations)
    )
    if (not math.isfinite(accuracy) or accuracy < 0) and not conversion_only:
        raise HydroTransformError(
            "Best non-ballpark coordinate operation has unknown stated accuracy"
        )
    area = converter.area_of_use
    return converter, {
        "source_crs": source.to_string(),
        "target_crs": target.to_string(),
        "operation": converter.description,
        "accuracy_m": accuracy if math.isfinite(accuracy) and accuracy >= 0 else None,
        "accuracy_basis": "same-geodetic-CRS projection/axis conversion only"
        if conversion_only
        else "PROJ stated operation accuracy",
        "best_available": True,
        "ballpark_allowed": False,
        "area_of_use": None
        if area is None
        else {"name": area.name, "bounds_lonlat": list(area.bounds)},
    }


def _local_vector(path):
    if path.suffix.casefold() not in {".shp", ".gpkg", ".geojson"}:
        raise ValueError(
            "Hydrographic source requires local .shp, .gpkg or .geojson (no VRT/remote sources)"
        )
    if not path.is_file():
        raise FileNotFoundError(f"Local hydro vector does not exist: {path}")
    # Reject a renamed VRT/container that GDAL might otherwise autodetect.
    with path.open("rb") as stream:
        header = stream.read(4096)
    valid = (
        header.startswith(b"\x00\x00\x27\x0a")
        if path.suffix.casefold() == ".shp"
        else header.startswith(b"SQLite format 3\x00")
        if path.suffix.casefold() == ".gpkg"
        else header.decode("utf-8-sig", errors="replace").lstrip().startswith("{")
    )
    if not valid:
        raise ValueError(
            "Hydro source content does not match local vector file extension"
        )


def _metric_crs(value) -> CRS:
    crs = CRS.from_user_input(value)
    if (
        not crs.is_projected
        or len(crs.axis_info) < 2
        or any(
            not math.isclose(a.unit_conversion_factor, 1.0, abs_tol=1e-10)
            for a in crs.axis_info[:2]
        )
    ):
        raise ValueError("Hydro comparison CRS must be projected with metre units")
    if (
        crs.to_epsg() == 3857
        or "popular visualisation pseudo mercator"
        in str(crs.coordinate_operation).casefold()
        or "pseudo-mercator" in crs.name.casefold()
    ):
        raise HydroTransformError(
            "Web Mercator is not a suitable local ground-distance CRS; choose an appropriate projected metre CRS"
        )
    return crs


def _parts(geometry):
    if geometry is None or geometry.is_empty:
        return
    if geometry.geom_type in ("LineString", "LinearRing"):
        yield geometry
    elif geometry.geom_type == "Polygon":
        yield geometry.exterior
        yield from geometry.interiors
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from _parts(part)


def _reproject(geometry, converter):
    if converter is None:
        return geometry

    def xy(x, y, z=None):
        try:
            return converter.transform(x, y, errcheck=True)
        except ProjError as error:
            raise HydroTransformError(
                f"Coordinate operation failed: {error}"
            ) from error

    return transform(xy, geometry)


class HydroOverlay:
    """Spatial index of individual local hydrographic line/boundary segments."""

    def __init__(self, geometries, *, metric_crs="EPSG:28420"):
        self.metric_crs = _metric_crs(metric_crs)
        self.metadata = {}
        self.segments = []
        self._axes = []
        self._ids = []
        self._transformers = {}
        self.candidate_operations = {}
        # Input is iterable of (provenance id, geometry already in metric CRS).
        for identifier, geometry in geometries:
            for part in _parts(geometry):
                p = get_coordinates(part)
                if not np.isfinite(p).all():
                    raise ValueError("Hydro geometry contains non-finite coordinates")
                for a, b in pairwise(p):
                    v = b - a
                    n = float(np.linalg.norm(v))
                    if n > 0.1:
                        self.segments.append(LineString([a, b]))
                        self._axes.append(v / n)
                        self._ids.append(str(identifier))
        self._axes = np.asarray(self._axes, dtype=float)
        self._ids = np.asarray(self._ids, dtype=object)
        self._tree = STRtree(self.segments)

    def _project_candidate(self, geometry, source):
        key = source.to_wkt()
        if key not in self._transformers:
            converter, metadata = _operation(source, self.metric_crs)
            self._transformers[key] = converter
            self.candidate_operations[key] = metadata
        return _reproject(geometry, self._transformers[key])

    def _directional_samples(self, geometry, length, tolerance_m, sample_m, angle_deg):
        """The unchanged midpoint/direction calculation used by both review modes."""
        n = max(1, math.ceil(length / sample_m))
        step = length / n
        positions = (np.arange(n) + 0.5) * step
        coords = get_coordinates(line_interpolate_point(geometry, positions))
        ahead = get_coordinates(
            line_interpolate_point(geometry, np.minimum(length, positions + sample_m))
        )
        behind = get_coordinates(
            line_interpolate_point(geometry, np.maximum(0.0, positions - sample_m))
        )
        v = ahead - behind
        norms = np.linalg.norm(v, axis=1)
        axes = np.divide(
            v, norms[:, None], out=np.zeros_like(v), where=norms[:, None] > 1e-10
        )
        pair = self._tree.query(
            points(coords), predicate="dwithin", distance=tolerance_m
        )
        good = np.zeros(n, dtype=bool)
        matched_i = np.empty(0, dtype=int)
        matched_j = np.empty(0, dtype=int)
        if pair.shape[1]:
            i, j = pair
            aligned = np.abs(np.sum(axes[i] * self._axes[j], axis=1)) >= math.cos(
                math.radians(angle_deg)
            )
            good[i[aligned]] = True
            matched_i, matched_j = i[aligned], j[aligned]
        return step, good, matched_i, matched_j

    def match(
        self,
        geometry,
        *,
        geometry_crs,
        protected: bool = False,
        tolerance_m: float = 75.0,
        sample_m: float = 25.0,
        angle_deg: float = 30.0,
        min_run_m: float = 300.0,
        min_coverage: float = 0.65,
    ) -> HydroEvidence:
        """Review one candidate after explicit CRS alignment.

        Match at the midpoint of uniform arclength intervals, weighting each
        equally. At least the configured fraction of the candidate and a
        continuous aligned run (>= max(min_run_m, half line length)) must
        coincide with local hydrographic segments. A protected candidate may
        report overlap but can never be recommended for hydro review.
        """
        for value, name in (
            (tolerance_m, "tolerance_m"),
            (sample_m, "sample_m"),
            (min_run_m, "min_run_m"),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(angle_deg) or not 0 < angle_deg < 90:
            raise ValueError("angle_deg must be between zero and 90")
        if not math.isfinite(min_coverage) or not 0 < min_coverage <= 1:
            raise ValueError("min_coverage must be in (0, 1]")
        if geometry_crs is None:
            return HydroEvidence(False, 0.0, 0.0, 0.0, "missing_candidate_crs")
        source = CRS.from_user_input(geometry_crs)
        if geometry is None or geometry.is_empty or geometry.geom_type != "LineString":
            return HydroEvidence(False, 0.0, 0.0, 0.0, "insufficient_geometry")
        if not np.isfinite(get_coordinates(geometry)).all():
            raise ValueError("Candidate geometry contains non-finite coordinates")
        geometry = self._project_candidate(geometry, source)
        length = float(geometry.length)
        if not math.isfinite(length):
            raise ValueError("Invalid projected candidate length")
        if length < min_run_m or not len(self.segments):
            return HydroEvidence(False, 0.0, 0.0, length, "insufficient_geometry")
        step, good, _, matched_j = self._directional_samples(
            geometry, length, tolerance_m, sample_m, angle_deg
        )
        matched_ids = tuple(sorted(set(self._ids[matched_j].tolist())))
        changes = np.diff(np.r_[False, good, False].astype(np.int8))
        runs = (np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)) * step
        longest = float(np.max(runs, initial=0))
        coverage = float(good.mean())
        review = bool(
            not protected
            and coverage >= min_coverage
            and longest >= max(min_run_m, 0.5 * length)
        )
        reason = (
            "directional_hydro_review"
            if review
            else "protected_label_bridge"
            if protected
            else "not_sustained"
        )
        return HydroEvidence(review, coverage, longest, length, reason, matched_ids)


def _hydro_fingerprint(path):
    if path.suffix.casefold() in {".shp", ".gpkg"}:
        from gravdigitizer.apply_values import layer_fingerprint

        return layer_fingerprint(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()

def load_hydro_layer(
    path: str | Path,
    *,
    source_crs=None,
    metric_crs="EPSG:28420",
    layers: list[str] | None = None,
) -> HydroOverlay:
    """Load a local vector file; handle all line/polygon layers unless selected.

    Explicit source_crs may supply missing metadata. It must not conflict with
    a declared layer CRS. Polygon interiors are not buffers: only boundaries
    participate. Non-line/polygon geometry is ignored. Do not fetch URLs.
    """
    import geopandas as gpd

    path = Path(path)
    _local_vector(path)
    if network.is_network_enabled():
        raise HydroTransformError(
            "Disable PROJ network access for offline hydrographic comparison"
        )
    target = _metric_crs(metric_crs)
    supplied = CRS.from_user_input(source_crs) if source_crs is not None else None
    available = gpd.list_layers(path)["name"].tolist()
    if layers is None and len(available) > 1:
        raise ValueError(
            "Multiple vector layers require explicit hydrographic layer names"
        )
    chosen = available if layers is None else list(layers)
    if (
        not chosen
        or len(set(chosen)) != len(chosen)
        or not set(chosen) <= set(available)
    ):
        raise ValueError("Hydro layer selection is empty, duplicate or unknown")

    original_fingerprint = _hydro_fingerprint(path)
    geom = []
    layer_info = []
    for layer in chosen:
        frame = gpd.read_file(path, layer=layer)
        if "geometry" not in frame:
            continue
        declared = CRS.from_user_input(frame.crs) if frame.crs is not None else None
        if (
            declared is not None
            and supplied is not None
            and not declared.equals(supplied, ignore_axis_order=True)
        ):
            raise ValueError(
                f"Hydro layer {layer} has conflicting declared and supplied CRS"
            )
        crs = declared or supplied
        if crs is None:
            raise ValueError(
                f"Hydro layer {layer} has no CRS; supply explicit source CRS"
            )
        converter, operation = _operation(crs, target)
        before = len(geom)
        for i, row in frame.iterrows():
            if row.geometry is None or row.geometry.is_empty:
                continue
            if row.geometry.geom_type not in (
                "LineString",
                "MultiLineString",
                "Polygon",
                "MultiPolygon",
                "GeometryCollection",
                "LinearRing",
            ):
                continue
            if not row.geometry.is_valid:
                raise ValueError(f"Invalid hydro geometry in {layer} row {i}")
            identifier = row.get("osm_id")
            if identifier is None or not isinstance(identifier, (str, int)):
                identifier = i
            geom.append((f"{layer}:{identifier}", _reproject(row.geometry, converter)))
        layer_info.append(
            {
                "layer": layer,
                "source_crs": crs.to_string(),
                "coordinate_operation": operation,
                "source_feature_count": len(frame),
                "indexed_feature_count": len(geom) - before,
            }
        )
    if _hydro_fingerprint(path) != original_fingerprint:
        raise ValueError("Hydro source changed during loading")
    overlay = HydroOverlay(geom, metric_crs=target)
    overlay.metadata = {
        "path": str(path),
        "source_fingerprint": original_fingerprint,
        "layers": layer_info,
        "metric_crs": target.to_string(),
        "metric_crs_area_of_use": None
        if target.area_of_use is None
        else {
            "name": target.area_of_use.name,
            "bounds_lonlat": list(target.area_of_use.bounds),
        },
        "indexed_feature_count": len(geom),
        "indexed_segment_count": len(overlay.segments),
    }
    return overlay
