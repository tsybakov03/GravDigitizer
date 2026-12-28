import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, Polygon, box

from gravdigitizer.clip import clip_contours


def test_clip_splits_and_preserves_known_null_and_provenance(tmp_path):
    src = tmp_path / "input.gpkg"
    data = gpd.GeoDataFrame(
        {
            "Id": [10, 20, 30],
            "Z_mGal": [-38.5, None, 0.0],
            "Conf": [0.7, 0.8, 0.9],
            "Source": ["a"] * 3,
        },
        geometry=[
            LineString([(-1, 1), (11, 1), (11, 3), (-1, 3)]),
            LineString([(-1, 5), (11, 5)]),
            LineString([(20, 20), (30, 30)]),
        ],
        crs="EPSG:28420",
    )
    data.to_file(src)
    dest = tmp_path / "clip.shp"
    report = clip_contours(src, dest, box(0, 0, 10, 10), polygon_crs="EPSG:28420")
    result = gpd.read_file(dest)
    assert report["input_features_removed"] == 1 and len(result) == 3
    assert (
        result.Id.is_unique
        and list(result.ParentId) == ["10", "10", "20"]
        and result.Part.tolist() == [1, 2, 1]
    )
    assert (
        result.Z_mGal.iloc[:2].tolist() == [-38.5, -38.5]
        and result.Z_mGal.isna().sum() == 1
    )
    assert (
        result.Conf.tolist() == [0.7, 0.7, 0.8] and result.Source.tolist() == ["a"] * 3
    )
    assert report["mapping"][2]["ParentId"] == 20 and len(gpd.read_file(src)) == 3
    with pytest.raises(FileExistsError):
        clip_contours(src, dest, box(0, 0, 10, 10), polygon_crs="EPSG:28420")
    with pytest.raises(ValueError, match="not overwrite"):
        clip_contours(
            src, src, box(0, 0, 10, 10), polygon_crs="EPSG:28420", overwrite=True
        )


def test_clip_empty_and_crs_reprojection(tmp_path):
    src = tmp_path / "input.gpkg"
    gpd.GeoDataFrame(
        {"Id": [1], "Z_mGal": [0.0]},
        geometry=[LineString([(-100, 0), (100, 0)])],
        crs="EPSG:3857",
    ).to_file(src)
    dest = tmp_path / "clip.gpkg"
    r = clip_contours(
        src, dest, box(-0.0001, -0.0001, 0.0001, 0.0001), polygon_crs="EPSG:4326"
    )
    assert r["output_features"] == 1 and r["output_length_m"] == pytest.approx(
        22.2639, abs=0.001
    )
    assert gpd.read_file(dest).Z_mGal.iloc[0] == 0
    empty = tmp_path / "empty.gpkg"
    r = clip_contours(src, empty, box(20, 20, 21, 21), polygon_crs="EPSG:4326")
    assert r["output_features"] == 0 and gpd.read_file(empty).empty


def test_clip_rejects_bad_inputs(tmp_path):
    src = tmp_path / "input.gpkg"
    gpd.GeoDataFrame(
        {"Id": [1], "Z_mGal": [None]}, geometry=[Point(0, 0)], crs="EPSG:28420"
    ).to_file(src)
    shape = box(-1, -1, 1, 1)
    out = tmp_path / "out.gpkg"
    with pytest.raises(ValueError, match="2-D line"):
        clip_contours(src, out, shape, polygon_crs="EPSG:28420")
    with pytest.raises(ValueError, match="polygon CRS"):
        clip_contours(src, out, shape, polygon_crs=None)
    with pytest.raises(ValueError, match="valid and nonempty"):
        clip_contours(
            src,
            out,
            Polygon([(0, 0), (1, 1), (0, 1), (1, 0)]),
            polygon_crs="EPSG:28420",
        )
    assert not out.exists()
