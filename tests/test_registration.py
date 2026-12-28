"""Image-only georeference transfers; no private data fixtures."""
from pathlib import Path

import cv2
import numpy as np
import pytest
from affine import Affine
from rasterio.crs import CRS

from gravdigitizer.georef import GeoReference, RasterMap
from gravdigitizer.registration import (
    RegistrationError,
    register_from_candidates,
    register_raster,
)


def _map(seed=42):
    """Distinguishable, spatially distributed features and a shared frame."""
    rng = np.random.default_rng(seed)
    img = np.full((700, 850), 255, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (830, 680), 0, 3)
    for n in range(260):
        x, y = int(rng.integers(40, 810)), int(rng.integers(40, 650))
        if n % 2:
            axes = tuple(int(v) for v in rng.integers(4, 17, size=2))
            cv2.ellipse(img, (x, y), axes, int(rng.integers(0, 360)), 0, 330, 0, 2)
        else:
            cv2.putText(img, f"{n}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, .5, 0, 1)
    return img


def _raster(path, image, tx=None, approx=False):
    geo = GeoReference(
        tx, CRS.from_epsg(28420) if tx is not None else None,
        "georeferenced" if tx is not None else "none",
        "embedded_geotiff" if tx is not None else "none",
        approximate=approx,
    )
    return RasterMap(Path(path), image, geo)


@pytest.fixture
def pair():
    image = _map()
    matrix = cv2.getRotationMatrix2D((425, 350), 7.5, 0.94)
    matrix[:, 2] += [15, -12]
    target = cv2.warpAffine(image, matrix, (850, 700), borderValue=255)
    world = Affine(6.5, 0.0, 20_330_000, 0.0, -6.5, 7_000_000)
    expected_pixel = Affine(*matrix.ravel())
    expected = (
        world * Affine.translation(.5, .5) * expected_pixel
        * Affine.translation(-.5, -.5)
    )
    return _raster("original.tif", image), _raster("rectified.tif", target, world), expected


def test_transfer_affine_and_centres(pair):
    source, reference, expected = pair
    result = register_raster(source, reference, max_dimension=650)
    assert result.crs == CRS.from_epsg(28420)
    assert result.inliers >= 30
    assert result.inlier_ratio >= .6
    assert result.edge_agreement >= .55
    assert result.source == "image_registration:rectified.tif"
    for xy in [(0, 0), (850, 0), (0, 700), (850, 700), (425.5, 350.5)]:
        actual = np.asarray(result.transform * xy)
        expected_xy = np.asarray(expected * xy)
        assert np.linalg.norm(actual - expected_xy) < 6.5


def test_reject_wrong_map_and_unverified_reference(pair):
    source, reference, _ = pair
    wrong = _raster("neighbour.tif", _map(43), reference.transform)
    with pytest.raises(RegistrationError):
        register_raster(source, wrong, max_dimension=650)
    approximate = _raster(
        "approx.tif", reference.image, reference.transform, approx=True
    )
    with pytest.raises(RegistrationError, match="non-approximate"):
        register_raster(source, approximate)
    with pytest.raises(RegistrationError, match="explicit CRS"):
        register_raster(source, _raster("unreferenced.tif", reference.image))


def test_ambiguous_candidate_locations_refused(pair):
    source, reference, _ = pair
    conflicting = _raster(
        "different_location.tif", reference.image,
        Affine.translation(10000, 0) * reference.transform,
    )
    with pytest.raises(RegistrationError, match="Ambiguous"):
        register_from_candidates(source, iter([reference, conflicting]), max_dimension=650)


def test_candidates_accept_equivalent_duplicate_and_ignore_unbound(pair):
    source, reference, _ = pair
    duplicate = _raster("copy.tif", reference.image, reference.transform)
    unbound = _raster("unbound.tif", reference.image)
    result = register_from_candidates(
        source, iter([unbound, reference, duplicate]), max_dimension=650
    )
    assert result.reference_path.name in {"rectified.tif", "copy.tif"}


def test_featureless_source_refused(pair):
    _, reference, _ = pair
    blank = _raster("blank.tif", np.full((700, 850), 255, dtype=np.uint8))
    with pytest.raises(RegistrationError, match="distinct image features"):
        register_raster(blank, reference, max_dimension=650)
