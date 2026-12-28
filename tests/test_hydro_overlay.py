import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, Polygon

from gravdigitizer.hydro_overlay import (
    HydroOverlay,
    HydroTransformError,
    load_hydro_layer,
)


def _index():
    return HydroOverlay(
        [
            ("stream:1", LineString([(0, 0), (2000, 0)])),
            ("lake:2", Polygon([(3000, 0), (4000, 0), (4000, 1000), (3000, 1000)])),
        ],
        metric_crs=32631,
    )


def test_aligned_waterway_or_boundary_review_not_transverse():
    idx = _index()
    aligned = idx.match(LineString([(100, 25), (1900, 25)]), geometry_crs=32631)
    assert aligned.review_recommended and aligned.coverage == 1
    assert aligned.matched_sources == ("stream:1",)
    cross = idx.match(LineString([(1000, -900), (1000, 900)]), geometry_crs=32631)
    assert not cross.review_recommended
    lake_edge = idx.match(LineString([(3100, 20), (3900, 20)]), geometry_crs=32631)
    assert lake_edge.review_recommended and lake_edge.matched_sources == ("lake:2",)
    lake_inside = idx.match(LineString([(3100, 500), (3900, 500)]), geometry_crs=32631)
    assert not lake_inside.review_recommended


def test_brief_proximity_protected_labels_missing_crs_and_bad_metric_crs():
    idx = _index()
    brief = LineString([(-1200, 0), (300, 0), (300, -1000)])
    assert not idx.match(brief, geometry_crs=32631).review_recommended
    protected = idx.match(
        LineString([(100, 25), (1900, 25)]), geometry_crs=32631, protected=True
    )
    assert not protected.review_recommended
    assert protected.reason == "protected_label_bridge" and protected.coverage == 1
    unknown = idx.match(LineString([(0, 0), (2000, 0)]), geometry_crs=None)
    assert not unknown.review_recommended and unknown.reason == "missing_candidate_crs"
    assert not idx.match(Point(0, 0), geometry_crs=32631).review_recommended
    with pytest.raises(ValueError, match="projected"):
        HydroOverlay([], metric_crs=4326)


def test_local_layers_provenance_and_reprojection(tmp_path):
    p = tmp_path / "hydro.gpkg"
    gpd.GeoDataFrame(
        {"osm_id": ["17"]},
        geometry=[LineString([(0, 0), (0.02, 0)])],
        crs=4326,
    ).to_file(p, driver="GPKG", layer="waterways")
    overlay = load_hydro_layer(p, metric_crs=32631, layers=["waterways"])
    e = overlay.match(LineString([(0.001, 0.0001), (0.019, 0.0001)]), geometry_crs=4326)
    assert e.review_recommended and e.matched_sources == ("waterways:17",)
    assert overlay.metadata["layers"][0]["source_crs"] == "EPSG:4326"
    assert overlay.metadata["source_fingerprint"].startswith("sha256:")
    assert overlay.metadata["indexed_segment_count"] > 0
    assert (
        "conversion only"
        in overlay.metadata["layers"][0]["coordinate_operation"]["accuracy_basis"]
    )
    assert next(iter(overlay.candidate_operations.values()))["best_available"] is True
    with pytest.raises(ValueError, match="conflicting"):
        load_hydro_layer(p, source_crs=32631)
    with pytest.raises(ValueError, match="unknown"):
        load_hydro_layer(p, layers=["missing"])
    with pytest.raises(FileNotFoundError):
        load_hydro_layer(tmp_path / "missing.gpkg")


def test_missing_shapefile_crs_requires_explicit_source(tmp_path):
    p = tmp_path / "hydro.shp"
    gpd.GeoDataFrame(geometry=[LineString([(0, 0), (2000, 0)])], crs=32631).to_file(p)
    p.with_suffix(".prj").unlink()
    with pytest.raises(ValueError, match="no CRS"):
        load_hydro_layer(p, metric_crs=32631)
    idx = load_hydro_layer(p, source_crs=32631, metric_crs=32631)
    assert idx.match(
        LineString([(100, 25), (1900, 25)]), geometry_crs=32631
    ).review_recommended


def test_local_formats_and_multiple_layers_need_explicit_selection(tmp_path):
    p = tmp_path / "combined.gpkg"
    frame = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (0.01, 0)])], crs=4326)
    frame.to_file(p, driver="GPKG", layer="waterways")
    frame.to_file(p, driver="GPKG", layer="roads")
    with pytest.raises(ValueError, match="explicit hydrographic"):
        load_hydro_layer(p, metric_crs=32631)
    assert (
        load_hydro_layer(p, metric_crs=32631, layers=["waterways"]).metadata[
            "indexed_feature_count"
        ]
        == 1
    )
    bad = tmp_path / "fake.geojson"
    bad.write_text("<OGRVRTDataSource/>")
    with pytest.raises(ValueError, match="does not match"):
        load_hydro_layer(bad, metric_crs=32631)
    vrt = tmp_path / "fake.vrt"
    vrt.write_text("<OGRVRTDataSource/>")
    with pytest.raises(ValueError, match="local"):
        load_hydro_layer(vrt, metric_crs=32631)


def test_strict_crs_no_ballpark_or_network_and_webmercator_refused():
    from pyproj import CRS, network

    from gravdigitizer.hydro_overlay import _operation

    with pytest.raises(HydroTransformError, match="Web Mercator"):
        HydroOverlay([], metric_crs=3857)
    unknown = CRS.from_user_input(
        "+proj=tmerc +lat_0=0 +lon_0=114 +k=1 +x_0=500000 +y_0=0 +ellps=krass +units=m +no_defs"
    )
    with pytest.raises(HydroTransformError):
        _operation(unknown, CRS.from_epsg(32650))
    old = network.is_network_enabled()
    try:
        network.set_network_enabled(True)
        with pytest.raises(HydroTransformError, match="network"):
            _operation(CRS.from_epsg(4326), CRS.from_epsg(32631))
    finally:
        network.set_network_enabled(old)
