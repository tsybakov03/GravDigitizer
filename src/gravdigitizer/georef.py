"""Read scanned rasters and resolve explicit raster-to-map georeferencing.

Transforms follow GDAL/rasterio's pixel-corner convention. Pixel centre
(col,row) lies at (col+.5,row+.5). No coordinate system is inferred from map
filenames, map content, nearby files or vector reference data.
"""

from __future__ import annotations

import math
import warnings as _warnings
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from rasterio.crs import CRS
from rasterio.enums import ColorInterp, Resampling
from rasterio.errors import NotGeoreferencedWarning, RasterioError

RASTER_SUFFIXES = {".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg"}
GCP = tuple[float, float, float, float]


@dataclass(frozen=True)
class GeoReference:
    transform: Affine | None
    crs: CRS | None
    status: str
    source: str
    warnings: tuple[str, ...] = ()
    approximate: bool = False
    gcp_rmse: float | None = None
    # Pixel-corner to world projective model. load_raster rectifies this into an affine image.
    homography: np.ndarray | None = None

    @property
    def georeferenced(self):
        return self.transform is not None and self.crs is not None

    def pixel_to_world(self, col, row, center: bool = True):
        """Map scalar or array pixels to native map coordinates."""
        offset = 0.5 if center else 0.0
        col, row = np.asarray(col) + offset, np.asarray(row) + offset
        if self.homography is not None:
            h = self.homography
            z = h[2, 0] * col + h[2, 1] * row + h[2, 2]
            if np.any(np.abs(z) < 1e-14):
                raise ValueError("Projective transform maps this pixel to infinity")
            return (
                (h[0, 0] * col + h[0, 1] * row + h[0, 2]) / z,
                (h[1, 0] * col + h[1, 1] * row + h[1, 2]) / z,
            )
        if self.transform is None:
            raise ValueError("No map transform; provide georeferencing or GCPs")
        a, b, c, d, e, f = tuple(self.transform)[:6]
        return a * col + b * row + c, d * col + e * row + f


@dataclass(frozen=True)
class RasterMap:
    path: Path
    image: np.ndarray
    geo: GeoReference
    valid_mask: np.ndarray | None = None

    @property
    def width(self):
        return int(self.image.shape[1])

    @property
    def height(self):
        return int(self.image.shape[0])

    @property
    def transform(self):
        return self.geo.transform

    @property
    def crs(self):
        return self.geo.crs

    @property
    def status(self):
        return self.geo.status

    @property
    def source(self):
        return self.geo.source

    @property
    def warnings(self):
        return self.geo.warnings

    @property
    def approximate(self):
        return self.geo.approximate

    @property
    def georeferenced(self):
        return self.geo.georeferenced

    @property
    def rectified(self):
        return self.geo.source.endswith(";rectified")

    @property
    def resampled(self):
        return any(n.startswith("Raster resampled from") for n in self.geo.warnings)

    def pixel_to_world(self, col, row, center=True):
        return self.geo.pixel_to_world(col, row, center=center)


def discover_rasters(directory: str | Path):
    return sorted(
        p
        for p in Path(directory).iterdir()
        if p.is_file() and p.suffix.lower() in RASTER_SUFFIXES
    )


def _sidecar(path, names):
    try:
        children = list(path.parent.iterdir())
    except OSError:
        return None
    for name in names:
        # Match the directory entries themselves: on a case-insensitive
        # filesystem, a constructed path may exist with different casing
        # from the real filename and would misreport source provenance.
        exact = next((p for p in children if p.name == name and p.is_file()), None)
        if exact is not None:
            return exact
        folded = [
            p for p in children if p.name.casefold() == name.casefold() and p.is_file()
        ]
        if len(folded) == 1:
            return folded[0]
    return None


def _find_worldfile(path):
    ext = path.suffix.lower().lstrip(".")
    short = ext[0] + ext[-1] + "w" if ext else "wld"
    names = [
        path.stem + "." + s for s in (short, ext + "w", short + "x", ext + "wx", "wld")
    ]
    names.append(path.name + "w")
    return _sidecar(path, names)


def _valid_affine(transform):
    if transform is None:
        return False
    a, b, _, d, e, _ = tuple(transform)[:6]
    return (
        all(math.isfinite(x) for x in tuple(transform)[:6])
        and abs(a * e - b * d) > 1e-25
    )


def _read_worldfile(path):
    """ESRI A,D,B,E,C,F order; translation contains centres, not corners."""
    vals = [float(s) for s in path.read_text(encoding="utf-8-sig").split()]
    if len(vals) != 6:
        raise ValueError(f"{path.name} must contain exactly six numeric coefficients")
    a, d, b, e, c, f = vals
    result = Affine(a, b, c, d, e, f) * Affine.translation(-0.5, -0.5)
    if not _valid_affine(result):
        raise ValueError(f"Invalid/singular world file: {path.name}")
    return result


def _read_xml(path):
    raw = path.read_bytes()
    try:
        return ET.fromstring(raw)
    except ET.ParseError:
        # Legacy ArcGIS PAM XML can contain CP1251 without an encoding declaration.
        return ET.fromstring(raw.decode("cp1251"))


def _xml_text(root, xpath):
    if root is None:
        return None
    node = root.find(xpath)
    return node.text.strip() if node is not None and node.text else None


def _tiff_info(path):
    """Recover numeric GeoTIFF tags even when GDAL fails on CP1251 citation names."""
    if path.suffix.lower() not in {".tiff", ".tif"}:
        return None, None, None
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(path) as im:
            tags = im.tag_v2
            keys = tags.get(34735) or ()
            doubles = tags.get(34736) or ()
            vals = {}
            for i in range(
                4, min(len(keys), 4 + 4 * int(keys[3])) if len(keys) >= 4 else 4, 4
            ):
                key, location, count, offset = keys[i : i + 4]
                if count == 1 and location == 0:
                    vals[key] = offset
                elif count == 1 and location == 34736 and offset < len(doubles):
                    vals[key] = doubles[offset]
            matrix, scale, tie = tags.get(34264), tags.get(33550), tags.get(33922)
            transform = None
            if matrix is not None and len(matrix) >= 16:
                transform = Affine(
                    matrix[0], matrix[1], matrix[3], matrix[4], matrix[5], matrix[7]
                )
            elif (
                scale is not None
                and tie is not None
                and len(scale) >= 2
                and len(tie) >= 6
            ):
                sx, sy = float(scale[0]), float(scale[1])
                col, row, _, x, y, _ = tie[:6]
                transform = Affine(sx, 0, x - col * sx, 0, -sy, y + row * sy)
            if transform is not None and vals.get(1025) == 2:
                transform = transform * Affine.translation(-0.5, -0.5)
            if not _valid_affine(transform):
                transform = None
            crs = None
            model = vals.get(1024)
            epsg = vals.get(3072) if model == 1 else vals.get(2048)
            if epsg is not None and epsg not in (0, 32767):
                crs = CRS.from_epsg(int(epsg))
            elif model == 1 and vals.get(3075) == 13:
                # CT_EquidistantConic; recover actual projection and datum codes.
                geographic = vals.get(2048)
                datum = vals.get(2050)
                if geographic is None or geographic == 32767:
                    geographic = {6284: 4284, 6326: 4326}.get(datum)
                required = (3078, 3079, 3080, 3081)
                if (
                    geographic
                    and all(k in vals for k in required)
                    and vals.get(3076) == 9001
                ):
                    geog_wkt = CRS.from_epsg(int(geographic)).to_wkt()
                    params = [
                        ("standard_parallel_1", vals[3078]),
                        ("standard_parallel_2", vals[3079]),
                        ("longitude_of_center", vals[3080]),
                        ("latitude_of_center", vals[3081]),
                        ("false_easting", vals.get(3082, 0)),
                        ("false_northing", vals.get(3083, 0)),
                    ]
                    parts = ",".join(f'PARAMETER["{k}",{float(v)}]' for k, v in params)
                    crs = CRS.from_wkt(
                        f'PROJCS["GeoTIFF Equidistant Conic",{geog_wkt},'
                        f'PROJECTION["Equidistant_Conic"],{parts},UNIT["metre",1]]'
                    )
            nodata = tags.get(42113)
            try:
                nodata = (
                    float(str(nodata).strip("\x00")) if nodata is not None else None
                )
            except (ValueError, TypeError):
                nodata = None
            return transform, crs, nodata


def _fit_affine(src, dst):
    if len(src) < 3 or len(src) != len(dst):
        raise ValueError(
            "At least three paired GCPs are required for an affine transform"
        )
    center = src.mean(axis=0)
    design = np.column_stack((src - center, np.ones(len(src))))
    weights, _, rank, _ = np.linalg.lstsq(design, dst, rcond=None)
    if rank != 3:
        raise ValueError("GCPs must be non-collinear")
    residual = design @ weights - dst
    translation = weights[2] - center @ weights[:2]
    result = Affine(
        weights[0, 0],
        weights[1, 0],
        translation[0],
        weights[0, 1],
        weights[1, 1],
        translation[1],
    )
    if not _valid_affine(result):
        raise ValueError("GCPs yield a singular transform")
    return result, float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))


def _normalize_points(points):
    center = points.mean(axis=0)
    mean_dist = np.linalg.norm(points - center, axis=1).mean()
    if mean_dist <= 0:
        raise ValueError("Identical GCPs")
    scale = math.sqrt(2.0) / mean_dist
    t = np.array(
        [[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1.0]]
    )
    return ((points - center) * scale), t


def _fit_homography(src, dst):
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError(
            "At least four paired GCPs are required for projective rectification"
        )
    norm_src, ts = _normalize_points(src)
    norm_dst, td = _normalize_points(dst)
    design = []
    for (x, y), (u, v) in zip(norm_src, norm_dst):
        design.extend(
            [
                [-x, -y, -1, 0, 0, 0, u * x, u * y, u],
                [0, 0, 0, -x, -y, -1, v * x, v * y, v],
            ]
        )
    matrix = np.asarray(design)
    if np.linalg.matrix_rank(matrix) < 8:
        raise ValueError("Projective GCPs are degenerate")
    _, _, vh = np.linalg.svd(matrix, full_matrices=True)
    h = np.linalg.inv(td) @ vh[-1, :].reshape(3, 3) @ ts
    h /= h[2, 2]
    pred = np.column_stack((src, np.ones(len(src)))) @ h.T
    result = pred[:, :2] / pred[:, 2:3]
    if not np.all(np.isfinite(result)):
        raise ValueError("Projective fit is non-finite")
    return h, float(np.sqrt(np.mean(np.sum((result - dst) ** 2, axis=1))))


def _esri_gcp_pixels(root, embedded):
    src = root.findall(".//GeodataXform/SourceGCPs/Double")
    dst = root.findall(".//GeodataXform/TargetGCPs/Double")
    if len(src) < 6 or len(src) != len(dst) or len(src) % 2:
        return None
    if embedded is None or not _valid_affine(embedded):
        return None
    source = np.array([float(i.text) for i in src]).reshape(-1, 2)
    target = np.array([float(i.text) for i in dst]).reshape(-1, 2)
    return np.array([(~embedded) * tuple(point) for point in source]), target


def _status(transform, crs):
    if transform is not None and crs is not None:
        return "georeferenced"
    if transform is not None:
        return "transform_only"
    if crs is not None:
        return "crs_only"
    return "none"


def read_georeference(
    path: str | Path,
    *,
    gcps: Sequence[GCP] | None = None,
    crs=None,
    world_file: str | Path | None = None,
) -> GeoReference:
    """Resolve explicit GCPs, ArcGIS PAM/TFwx, world files and GeoTIFF tags.

    GCPs are pixel-centre indices (col,row,x,y). A world file alone has no CRS.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    notes = []
    source = "none"
    gdal_transform = gdal_crs = embedded = embed_crs = None
    try:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with rasterio.open(path) as ds:
                if not ds.transform.is_identity and _valid_affine(ds.transform):
                    gdal_transform = ds.transform
                gdal_crs = ds.crs
    except (RasterioError, UnicodeError, OSError, ValueError) as error:
        notes.append(
            f"GDAL metadata unavailable ({type(error).__name__}); using sidecar/TIFF fallback"
        )
    try:
        embedded, embed_crs, _ = _tiff_info(path)
    except (OSError, ValueError, TypeError, RasterioError, IndexError) as error:
        notes.append(f"TIFF tags could not be decoded: {type(error).__name__}")
    aux_path = _sidecar(path, [path.name + ".aux.xml", path.stem + ".aux.xml"])
    xml = None
    if aux_path:
        try:
            xml = _read_xml(aux_path)
        except (ET.ParseError, UnicodeError, OSError) as error:
            notes.append(f"Could not parse PAM {aux_path.name}: {type(error).__name__}")
    esri = xml.find(".//GeodataXform") if xml is not None else None
    pam_crs = None
    for xp in (".//GeodataXform/SpatialReference/WKT", "./SRS"):
        value = _xml_text(xml, xp)
        if value:
            try:
                pam_crs = CRS.from_user_input(value)
                if pam_crs is not None:
                    break
            except (RasterioError, ValueError):
                notes.append(f"Could not parse PAM CRS ({xp})")
    projection_sidecar = _sidecar(path, [path.name + ".prj", path.stem + ".prj"])
    prj_crs = None
    if projection_sidecar is not None:
        try:
            prj_crs = CRS.from_wkt(projection_sidecar.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, ValueError, RasterioError):
            notes.append(f"Could not parse {projection_sidecar.name}")
    final_crs = (
        CRS.from_user_input(crs)
        if crs is not None
        else pam_crs or gdal_crs or embed_crs or prj_crs
    )
    if crs is not None:
        notes.append(
            "CRS explicitly assigned by caller; coordinates were not reprojected"
        )
    wf_path = Path(world_file) if world_file is not None else _find_worldfile(path)
    wf_transform = None
    if wf_path is not None:
        try:
            wf_transform = _read_worldfile(wf_path)
        except (OSError, ValueError) as error:
            if world_file is not None:
                raise
            notes.append(str(error))
    pam_transform = None
    pam_gt = _xml_text(xml, "./GeoTransform")
    if pam_gt:
        try:
            p = Affine.from_gdal(*(float(s) for s in pam_gt.replace(",", " ").split()))
            if _valid_affine(p):
                pam_transform = p
        except (ValueError, TypeError):
            notes.append("Invalid PAM GeoTransform")
    approximate, homography, rmse = False, None, None
    transform = None
    if gcps is not None:
        arr = np.asarray(gcps, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 4 or not np.all(np.isfinite(arr)):
            raise ValueError("GCPs must be finite (col,row,x,y) tuples")
        transform, rmse = _fit_affine(arr[:, :2] + 0.5, arr[:, 2:])
        source = "explicit_gcps"
    elif world_file is not None:
        transform, source = wf_transform, f"worldfile:{wf_path.name}"
        approximate = wf_path.suffix.lower().endswith("x")
    elif esri is not None:
        # Embedded transform on original ArcGIS scans maps image coordinates (inches);
        # source GCPs are expressed in that local coordinate system.
        controls = _esri_gcp_pixels(xml, embedded)
        order = _xml_text(xml, ".//GeodataXform/PolynomialOrder")
        kind = esri.attrib.get("{http://www.w3.org/2001/XMLSchema-instance}type", "")
        if controls is not None and ("ProjectiveXform" in kind or order == "1"):
            try:
                transform, rmse = _fit_affine(*controls)
                source = f"esri_gcp_affine:{aux_path.name}"
                if "ProjectiveXform" in kind:
                    homography, rmse = _fit_homography(*controls)
                    source = f"esri_gcp_projective:{aux_path.name}"
                    approximate = True
                    notes.append(
                        "Projective GCP model; affine is approximate until image rectification"
                    )
            except (ValueError, np.linalg.LinAlgError) as error:
                transform, homography = None, None
                notes.append(f"Could not fit ESRI GCP model: {error}")
        if transform is None and wf_transform is not None:
            transform, source = wf_transform, f"worldfile:{wf_path.name}"
            approximate = wf_path.suffix.lower().endswith("x") and order != "1"
            if order == "1":
                notes.append(
                    "First-order ArcGIS affine world file; source GCP image-local transform unavailable"
                )
        if transform is None:
            notes.append("ESRI image-local geotransform is not a map transform")
    elif pam_transform is not None:
        transform, source = pam_transform, f"pam:{aux_path.name}"
    elif wf_transform is not None and (
        embedded is None or embedded.is_identity or wf_path.suffix.lower().endswith("x")
    ):
        transform, source = wf_transform, f"worldfile:{wf_path.name}"
        approximate = wf_path.suffix.lower().endswith("x")
    elif embedded is not None and not embedded.is_identity:
        transform, source = embedded, "embedded_geotiff"
        if wf_transform is not None and not np.allclose(
            tuple(embedded)[:6], tuple(wf_transform)[:6], atol=1e-4, rtol=0
        ):
            notes.append(
                f"Embedded transform differs from {wf_path.name}; embedded transform retained"
            )
    elif gdal_transform is not None:
        transform, source = gdal_transform, "gdal_metadata"
    elif wf_transform is not None:
        transform, source = wf_transform, f"worldfile:{wf_path.name}"
    if approximate:
        notes.append(
            "Affine approximation; verify control points or use rectified raster before precision work"
        )
    if transform is not None and final_crs is None:
        notes.append(
            "Coordinate system unknown; supply explicit CRS before map-coordinate export"
        )
    if final_crs is not None and transform is None:
        notes.append(
            "Coordinate system is present but no usable raster-to-map transform"
        )
    return GeoReference(
        transform,
        final_crs,
        _status(transform, final_crs),
        source,
        tuple(notes),
        approximate,
        rmse,
        homography,
    )


def _shape(width, height, max_dimension):
    if max_dimension is None or max(width, height) <= max_dimension:
        return width, height
    if max_dimension <= 0:
        raise ValueError("max_dimension must be positive")
    scale = max_dimension / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def _normalize_gray(gray, valid):
    out = np.full(gray.shape, 255, dtype=np.uint8)
    if not np.any(valid):
        return out
    values = gray[valid]
    lo, hi = float(np.min(values)), float(np.max(values))
    if lo == hi:
        out[valid] = 255 if hi > 0 else 0
    elif lo >= 0 and hi <= 1:
        out[valid] = (values.astype(np.float32) * 255).astype(np.uint8)
    elif gray.dtype == np.uint8 and hi > 32:
        out[valid] = values
    else:
        out[valid] = np.clip(
            (values.astype(float) - lo) * 255 / (hi - lo), 0, 255
        ).astype(np.uint8)
    return out


def _nodata_footprint(raw, nodata):
    """When nodata is also the only dark class, identify broad exterior fill.

    ArcGIS legacy exports can contain only 16 (ink AND external fill) and
    255 (paper). Opening breaks thin stroke links to the exterior; only
    broad connected fill components touching image edges are masked.
    """
    match = raw == nodata
    if not np.any(match):
        return np.zeros(raw.shape, dtype=bool)
    other = raw[~match]
    collision = other.size > 0 and 0 <= nodata < 64 and np.min(other) >= 128
    if not collision:
        return match
    import cv2

    radius = max(2, min(15, round(min(raw.shape) / 350)))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    opened = cv2.morphologyEx(match.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    _, labels = cv2.connectedComponents(opened)
    boundary = np.unique(
        np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    )
    boundary = boundary[boundary != 0]
    if not len(boundary):
        return np.zeros(raw.shape, dtype=bool)
    outside = np.isin(labels, boundary).astype(np.uint8)
    return cv2.dilate(outside, kernel, iterations=1).astype(bool) & match


def _read_pixels_gdal(path, max_dimension):
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path) as ds:
            original = (ds.width, ds.height)
            w, h = _shape(*original, max_dimension)
            nodata = ds.nodata
            if ds.count == 1:
                raw = ds.read(1, out_shape=(h, w), resampling=Resampling.nearest)
                valid = np.isfinite(raw)
                if nodata is not None:
                    valid &= ~_nodata_footprint(raw, nodata)
                if ds.colorinterp[0] == ColorInterp.palette:
                    table = ds.colormap(1)
                    max_index = int(raw.max())
                    lut = np.full((max_index + 1, 3), 255, dtype=np.uint8)
                    alpha_lut = np.ones(max_index + 1, dtype=bool)
                    for index, value in table.items():
                        if 0 <= index <= max_index:
                            lut[index] = value[:3]
                            if len(value) > 3 and value[3] == 0:
                                alpha_lut[index] = False
                    rgb = lut[raw]
                    valid &= alpha_lut[raw]
                    rgb[~valid] = 255
                else:
                    lum = _normalize_gray(raw, valid)
                    rgb = np.repeat(lum[:, :, None], 3, axis=2)
            else:
                inds = [
                    i + 1
                    for i, c in enumerate(ds.colorinterp)
                    if c in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
                ]
                if len(inds) != 3:
                    inds = list(range(1, min(3, ds.count) + 1))
                raw = ds.read(
                    inds, out_shape=(len(inds), h, w), resampling=Resampling.nearest
                )
                valid = np.all(np.isfinite(raw), axis=0)
                if nodata is not None:
                    if np.all(raw == raw[0:1]):
                        valid &= ~_nodata_footprint(raw[0], nodata)
                    else:
                        valid &= ~np.all(raw == nodata, axis=0)
                alpha = next(
                    (
                        i + 1
                        for i, c in enumerate(ds.colorinterp)
                        if c == ColorInterp.alpha
                    ),
                    None,
                )
                if alpha:
                    valid &= (
                        ds.read(alpha, out_shape=(h, w), resampling=Resampling.nearest)
                        > 0
                    )
                if raw.dtype != np.uint8:
                    raw = np.stack([_normalize_gray(b, valid) for b in raw])
                if len(inds) < 3:
                    raw = np.repeat(raw[:1], 3, axis=0)
                rgb = np.moveaxis(raw, 0, -1).copy()
                rgb[~valid] = 255
            return rgb, valid, original


def _fallback_nodata(path):
    try:
        _, _, nodata = _tiff_info(path)
        if nodata is not None:
            return nodata
    except (OSError, ValueError, TypeError, IndexError, RasterioError):
        pass
    aux = _sidecar(path, [path.name + ".aux.xml", path.stem + ".aux.xml"])
    if aux is not None:
        try:
            value = _xml_text(_read_xml(aux), ".//NoDataValue")
            return float(value) if value else None
        except (ET.ParseError, OSError, ValueError, UnicodeError):
            pass
    return None


def _read_pixels_pillow(path, max_dimension):
    nodata = _fallback_nodata(path)
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(path) as im:
            original = im.size
            w, h = _shape(*original, max_dimension)
            if im.size != (w, h):
                im = im.resize((w, h), resample=Image.Resampling.NEAREST)
            if im.mode in {"1", "L", "I", "F", "I;16", "I;16B", "I;16L"}:
                raw = np.asarray(im)
                valid = np.isfinite(raw)
                if nodata is not None:
                    valid &= ~_nodata_footprint(raw, nodata)
                lum = _normalize_gray(raw, valid)
                rgb = np.repeat(lum[:, :, None], 3, axis=2)
            else:
                rgba = np.asarray(im.convert("RGBA"))
                rgb = rgba[:, :, :3].copy()
                valid = rgba[:, :, 3] > 0
                if nodata is not None:
                    if np.all(rgb == rgb[:, :, :1]):
                        valid &= ~_nodata_footprint(rgb[:, :, 0], nodata)
                    else:
                        valid &= ~np.all(rgb == nodata, axis=2)
                rgb[~valid] = 255
            return rgb, valid, original


def _rectify_projective(image, valid, geo, max_dimension):
    import cv2

    h, w = image.shape[:2]
    hom = geo.homography
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], dtype=float)
    points = corners @ hom.T
    if np.any(np.abs(points[:, 2]) < 1e-14) or not np.all(
        np.sign(points[:, 2]) == np.sign(points[0, 2])
    ):
        raise ValueError("Projective transform crosses infinity inside image")
    coords = points[:, :2] / points[:, 2:3]
    xmin, ymin = coords.min(axis=0)
    xmax, ymax = coords.max(axis=0)
    resolution = math.sqrt(abs(geo.transform.determinant))
    ow = max(1, math.ceil((xmax - xmin) / resolution))
    oh = max(1, math.ceil((ymax - ymin) / resolution))
    if max(ow, oh) > 4 * max(h, w):
        raise ValueError(
            "Projective rectification produces implausible raster dimensions"
        )
    if max_dimension and max(ow, oh) > max_dimension:
        factor = max(ow, oh) / max_dimension
        resolution *= factor
        ow, oh = (
            max(1, math.ceil((xmax - xmin) / resolution)),
            max(1, math.ceil((ymax - ymin) / resolution)),
        )
    affine = Affine(resolution, 0, xmin, 0, -resolution, ymax)

    def to_matrix(af):
        return np.array(tuple(af)).reshape(3, 3)

    cv_h = (
        to_matrix(Affine.translation(-0.5, -0.5))
        @ to_matrix(~affine)
        @ hom
        @ to_matrix(Affine.translation(0.5, 0.5))
    )
    rectified = cv2.warpPerspective(
        image, cv_h, (ow, oh), flags=cv2.INTER_NEAREST, borderValue=(255, 255, 255)
    )
    mask = (
        cv2.warpPerspective(
            valid.astype(np.uint8),
            cv_h,
            (ow, oh),
            flags=cv2.INTER_NEAREST,
            borderValue=0,
        )
        > 0
    )
    rectified[~mask] = 255
    notes = tuple(
        n
        for n in geo.warnings
        if not n.startswith(("Projective GCP model", "Affine approximation"))
    )
    notes += (
        "Projective scan rectified using supplied GCP homography; nearest-neighbour resampling",
    )
    result = replace(
        geo,
        transform=affine,
        homography=None,
        approximate=False,
        source=geo.source + ";rectified",
        warnings=notes,
    )
    return rectified, mask, result


def read_original_pixels(
    path: str | Path, *, max_dimension: int | None = None
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Read normalized source pixels without applying a geospatial warp.

    Returns (RGB image, valid mask, original (width, height)). Optional
    downsampling changes the preview dimensions but not the original size
    returned here. It is suitable for collecting explicit GCPs in original
    pixel-centre coordinates, even for an already projectively bound scan.
    """
    if max_dimension is not None and max_dimension <= 0:
        raise ValueError("max_dimension must be positive")
    path = Path(path)
    try:
        return _read_pixels_gdal(path, max_dimension)
    except (RasterioError, UnicodeError, OSError, ValueError):
        return _read_pixels_pillow(path, max_dimension)


def load_raster(
    path: str | Path,
    *,
    gcps: Sequence[GCP] | None = None,
    crs=None,
    world_file: str | Path | None = None,
    max_dimension: int | None = None,
) -> RasterMap:
    """Read RGB uint8 scan and native CRS; optionally downsample large scans.

    Bitonal 0/1 becomes 0/255. Exterior nodata becomes white and retains a
    separate valid mask. Projective originals are rectified into an affine grid.
    """
    if max_dimension is not None and max_dimension <= 0:
        raise ValueError("max_dimension must be positive")
    path = Path(path)
    geo = read_georeference(path, gcps=gcps, crs=crs, world_file=world_file)
    try:
        image, mask, original = _read_pixels_gdal(path, max_dimension)
    except (RasterioError, UnicodeError, OSError, ValueError) as error:
        image, mask, original = _read_pixels_pillow(path, max_dimension)
        geo = replace(
            geo,
            warnings=geo.warnings
            + (
                f"GDAL pixel reader unavailable ({type(error).__name__}); Pillow fallback",
            ),
        )
    if gcps is not None:
        # GCPs refer to pixel centers in the original, not downsampled raster.
        # Half-pixel outer edges are representable when a user clicks a frame.
        cols, rows = np.asarray(gcps, dtype=float)[:, :2].T
        ow, oh = original
        if (
            (cols < -0.5) | (cols > ow - 0.5) | (rows < -0.5) | (rows > oh - 0.5)
        ).any():
            raise ValueError(f"GCP lies outside original raster bounds ({ow}×{oh})")
    h, w = image.shape[:2]
    if (w, h) != original:
        scale = Affine.scale(original[0] / w, original[1] / h)
        tr = geo.transform * scale if geo.transform is not None else None
        hom = (
            geo.homography @ np.array(tuple(scale)).reshape(3, 3)
            if geo.homography is not None
            else None
        )
        geo = replace(
            geo,
            transform=tr,
            homography=hom,
            warnings=geo.warnings
            + (
                f"Raster resampled from {original[0]}×{original[1]} to {w}×{h}; affine adjusted",
            ),
        )
    if geo.homography is not None:
        image, mask, geo = _rectify_projective(image, mask, geo, max_dimension)
    return RasterMap(path, image, geo, mask)
