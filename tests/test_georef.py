"""Regression cases for scan georeferencing, normalization and controls."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine
from PIL import Image
from rasterio.crs import CRS

from gravdigitizer.georef import (
    _sidecar,
    discover_rasters,
    load_raster,
    read_georeference,
    read_original_pixels,
)


def _write_tiff(path, data, *, transform=None, crs=None, nodata=None):
    if data.ndim == 2:
        data = data[None]
    kwargs = {
        "driver": "GTiff",
        "width": data.shape[2],
        "height": data.shape[1],
        "count": data.shape[0],
        "dtype": data.dtype,
    }
    if transform is not None:
        kwargs["transform"] = transform
    if crs is not None:
        kwargs["crs"] = crs
    if nodata is not None:
        kwargs["nodata"] = nodata
    with rasterio.open(path, "w", **kwargs) as ds:
        ds.write(data)


def test_embedded_transform_and_pixel_center(tmp_path):
    p = tmp_path / "sheet.TIF"
    affine = Affine(5, 1, 200_000, -1, -4, 6_000_000)
    _write_tiff(
        p,
        np.arange(30, dtype=np.uint8).reshape(5, 6),
        transform=affine,
        crs="EPSG:28420",
    )
    result = load_raster(p)
    assert result.transform.almost_equals(affine)
    assert result.crs.to_epsg() == 28420
    assert result.status == "georeferenced"
    assert result.source == "embedded_geotiff"
    assert result.image.shape == (5, 6, 3)
    assert result.pixel_to_world(3, 2) == pytest.approx(affine * (3.5, 2.5))
    assert result.pixel_to_world(3, 2, center=False) == pytest.approx(affine * (3, 2))


def test_unreferenced_does_not_invent_coordinates(tmp_path):
    p = tmp_path / "foo.png"
    Image.fromarray(np.full((20, 30), 255, dtype=np.uint8)).save(p)
    result = load_raster(p)
    assert result.transform is None
    assert result.crs is None
    assert result.status == "none"
    with pytest.raises(ValueError, match="No map transform"):
        result.pixel_to_world(0, 0)
    explicit = read_georeference(p, crs="EPSG:28420")
    assert explicit.transform is None and explicit.status == "crs_only"


def test_worldfile_rotation_and_crs_assignment(tmp_path):
    p = tmp_path / "scan.PNG"
    Image.fromarray(np.zeros((10, 20), dtype=np.uint8)).save(p)
    world = tmp_path / "scan.PGW"
    world.write_text("4\n-1\n2\n-5\n10000\n600000\n")
    result = load_raster(p)
    assert result.status == "transform_only"
    assert result.source == "worldfile:scan.PGW"
    assert result.pixel_to_world(0, 0) == pytest.approx((10000, 600000))
    assert result.pixel_to_world(1, 1) == pytest.approx((10006, 599994))
    assert result.crs is None
    bound = read_georeference(p, crs="EPSG:28420")
    assert bound.status == "georeferenced"
    assert any("explicitly assigned" in note for note in bound.warnings)


def test_sidecar_preserves_actual_case_and_candidate_precedence(tmp_path):
    p = tmp_path / "scan.PNG"
    first = tmp_path / "scan.PGW"
    second = tmp_path / "scan.pngw"
    first.touch()
    second.touch()
    assert _sidecar(p, ["scan.pgw", "scan.pngw"]).name == "scan.PGW"


def test_sidecar_does_not_choose_ambiguous_case_variant(tmp_path):
    p = tmp_path / "scan.PNG"
    (tmp_path / "scan.PGW").touch()
    (tmp_path / "scan.Pgw").touch()
    variants = [f for f in tmp_path.iterdir() if f.name.casefold() == "scan.pgw"]
    if len(variants) < 2:
        pytest.skip("Filesystem cannot contain distinct case-only variants")
    assert _sidecar(p, ["scan.pgw"]) is None
    assert _sidecar(p, ["scan.PGW"]).name == "scan.PGW"


def test_pam_crs_with_worldfile(tmp_path):
    p = tmp_path / "image.png"
    Image.fromarray(np.zeros((10, 20), dtype=np.uint8)).save(p)
    (tmp_path / "image.pgw").write_text("10\n0\n0\n-10\n100\n200\n")
    (tmp_path / "image.png.aux.xml").write_text(
        f"<PAMDataset><SRS>{CRS.from_epsg(28420).to_wkt()}</SRS></PAMDataset>"
    )
    result = read_georeference(p)
    assert result.georeferenced
    assert result.crs.to_epsg() == 28420
    assert result.transform == Affine(10, 0, 95, 0, -10, 205)


def test_gcps_are_center_coordinates_and_reject_degenerate_points(tmp_path):
    p = tmp_path / "image.png"
    Image.fromarray(np.zeros((10, 20), dtype=np.uint8)).save(p)
    affine = Affine(25, 2, 500000, 1, -25, 6900000)
    gcps = [
        (x, y, *(affine * (x + 0.5, y + 0.5)))
        for x, y in [(0, 0), (19, 0), (0, 9), (19, 9)]
    ]
    result = read_georeference(p, gcps=gcps, crs=28420)
    assert result.transform.almost_equals(affine, precision=1e-6)
    assert result.gcp_rmse < 1e-6
    assert result.source == "explicit_gcps"
    with pytest.raises(ValueError, match="non-collinear"):
        read_georeference(p, gcps=[(0, 0, 1, 1), (1, 1, 2, 2), (2, 2, 3, 3)], crs=28420)


def test_gray_bitonal_and_int8_nodata(tmp_path):
    p = tmp_path / "thematic.tif"
    image = np.ones((20, 20), dtype=np.int8)
    image[2:10, 8] = 0
    image[:3, :3] = 16
    _write_tiff(p, image, nodata=16)
    raster = load_raster(p)
    assert np.array_equal(raster.image[6, 8], [0, 0, 0])
    assert np.array_equal(raster.image[11, 11], [255, 255, 255])
    assert np.array_equal(raster.image[0, 0], [255, 255, 255])
    assert not raster.valid_mask[0, 0]
    assert raster.valid_mask[6, 8]


def test_nodata_value_also_used_as_map_ink(tmp_path):
    p = tmp_path / "legacy_gray.tif"
    image = np.full((256, 256), 255, dtype=np.uint8)
    image[:, 0:30] = 16
    image[40:200, 130] = 16
    image[130, 0:200] = 16
    _write_tiff(p, image, nodata=16)
    raster = load_raster(p)
    assert raster.image[100, 5, 0] == 255
    assert not raster.valid_mask[100, 5]
    assert raster.image[100, 130, 0] < 100
    assert raster.valid_mask[100, 130]
    assert raster.image[130, 120, 0] < 100


def test_downsample_rescales_affine(tmp_path):
    p = tmp_path / "map.tif"
    affine = Affine(30, 2, 650000, 0, -20, 7000000)
    _write_tiff(p, np.zeros((100, 200), dtype=np.uint8), transform=affine, crs=28420)
    result = load_raster(p, max_dimension=50)
    assert result.image.shape == (25, 50, 3)
    assert result.transform.almost_equals(affine * Affine.scale(4, 4))
    assert result.resampled
    assert result.pixel_to_world(50, 25, center=False) == pytest.approx(
        affine * (200, 100)
    )


def _write_esri_pam(
    p: Path, image_transform, src_pixels, targets, kind="PolynomialXform"
):
    src = [image_transform * tuple(v) for v in src_pixels]
    source_points = "".join(f"<Double>{v}</Double>" for pair in src for v in pair)
    target_points = "".join(f"<Double>{v}</Double>" for pair in targets for v in pair)
    wkt = CRS.from_epsg(28420).to_wkt()
    Path(str(p) + ".aux.xml").write_text(
        '<PAMDataset><Metadata domain="xml:ESRI" format="xml">'
        f'<GeodataXform xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:type="{kind}">'
        "<PolynomialOrder>1</PolynomialOrder><SpatialReference>"
        f"<WKT>{wkt}</WKT></SpatialReference>"
        f"<SourceGCPs>{source_points}</SourceGCPs><TargetGCPs>{target_points}</TargetGCPs>"
        "</GeodataXform></Metadata></PAMDataset>"
    )


def test_arcgis_original_local_transform_not_map_transform(tmp_path):
    p = tmp_path / "src.TIF"
    local = Affine(0.005, 0, 0, 0, -0.005, 0.5)
    true = Affine(25, 2, 20_300_000, 1, -25, 6_900_000)
    _write_tiff(p, np.zeros((100, 100), dtype=np.uint8), transform=local)
    pix = [(0, 0), (100, 0), (0, 100), (100, 100), (50, 60)]
    _write_esri_pam(p, local, pix, [true * xy for xy in pix])
    result = read_georeference(p)
    assert result.crs.to_epsg() == 28420
    assert result.transform.almost_equals(true, precision=1e-6)
    assert result.source.startswith("esri_gcp_affine")
    assert result.gcp_rmse < 1e-6


def test_arcgis_projective_resamples_into_affine_grid(tmp_path):
    p = tmp_path / "src.TIF"
    local = Affine(0.005, 0, 0, 0, -0.005, 0.5)
    arr = np.full((100, 100), 255, dtype=np.uint8)
    arr[40:60, 40:60] = 0
    _write_tiff(p, arr, transform=local)
    pix = [(0, 0), (100, 0), (0, 100), (100, 100), (50, 50)]
    H = np.array(
        [[20, 2, 20_300_000], [1, -20, 6_900_000], [0.000002, 0, 1]], dtype=float
    )
    points = np.column_stack((pix, np.ones(len(pix)))) @ H.T
    targets = points[:, :2] / points[:, 2:]
    _write_esri_pam(p, local, pix, targets, kind="ProjectiveXform")
    geo = read_georeference(p)
    assert geo.homography is not None
    assert geo.approximate
    assert geo.gcp_rmse < 1e-5
    assert geo.pixel_to_world(100, 100, center=False) == pytest.approx(targets[3])
    raster = load_raster(p, max_dimension=120)
    assert raster.rectified
    assert raster.transform is not None
    assert raster.crs.to_epsg() == 28420
    assert raster.geo.homography is None
    assert not raster.approximate
    assert np.any(raster.image[:, :, 0] < 100)


def test_discover_rasters_ignores_auxiliary_files(tmp_path):
    for name in (
        "01.TIF",
        "01.TFwx",
        "01.tif.aux.xml",
        "01.png",
        "01.png.ovr",
        "02.bmp",
        "x.shp",
    ):
        (tmp_path / name).touch()
    assert {p.name for p in discover_rasters(tmp_path)} == {
        "01.TIF",
        "01.png",
        "02.bmp",
    }


def test_original_pixel_reader_preserves_source_dimensions(tmp_path):
    p = tmp_path / "source.png"
    pixels = np.full((100, 200), 255, dtype=np.uint8)
    pixels[20:40, 50:100] = 0
    Image.fromarray(pixels).save(p)
    image, mask, original = read_original_pixels(p, max_dimension=50)
    assert original == (200, 100)
    assert image.shape == (25, 50, 3)
    assert mask.shape == (25, 50)
    assert np.any(image[:, :, 0] == 0)


def test_gcp_bounds_use_original_dimensions_not_preview(tmp_path):
    p = tmp_path / "image.png"
    Image.fromarray(np.full((20, 40), 255, dtype=np.uint8)).save(p)
    points = [
        (0, 0, 500000, 7000000),
        (39.5, 0, 500390, 7000000),
        (0, 19.5, 500000, 6999810),
    ]
    assert load_raster(p, gcps=points, crs=28420, max_dimension=10).georeferenced
    with pytest.raises(ValueError, match="outside original raster bounds"):
        load_raster(
            p,
            gcps=[points[0], (40, 0, 500400, 7000000), points[2]],
            crs=28420,
            max_dimension=10,
        )
