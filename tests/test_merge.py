"""Synthetic sheet merge and conservative stitching tests."""
import json

import geopandas as gpd
import pytest
from shapely.geometry import LineString

from gravdigitizer.export import ContourFeature, export_contours
from gravdigitizer.merge import SheetLayer, merge_layers


def _write(tmp_path, name, rows, crs="EPSG:28420"):
    return export_contours(
        tmp_path / name,
        [
            ContourFeature(
                geometry=LineString(points), value=value,
                confidence=.9, source=name, label_method="manual",
                label_confidence=.95 if value is not None else None,
            )
            for points, value in rows
        ],
        crs=crs,
    )


def test_dedup_reverse_preserves_null_conflict_and_provenance(tmp_path):
    a = _write(tmp_path, "one.shp", [
        ([(100, 100), (110, 115), (120, 110)], 32.5),
        ([(400, 400), (420, 400)], None),
    ])
    b = _write(tmp_path, "two.gpkg", [
        ([(120, 110), (110, 115), (100, 100)], 32.5),
        ([(100, 100), (110, 115), (120, 110)], 33.0),
    ])
    out = tmp_path / "merged.shp"
    result = merge_layers(
        [SheetLayer(a, "1"), SheetLayer(b, "2")], out, crs="EPSG:28420"
    )
    assert result["features_before"] == 4
    assert result["features_after"] == 3
    assert result["exact_duplicates_removed"] == 1
    assert result["conflicting_duplicate_geometries_retained"] == 1
    frame = gpd.read_file(out)
    assert frame.crs.to_epsg() == 28420
    assert list(frame.Z_mGal.dropna()) == [32.5, 33.0]
    assert frame.Z_mGal.isna().sum() == 1
    merged = frame.loc[frame.Z_mGal == 32.5].iloc[0]
    assert merged.ProvCount == 2
    assert merged.Sheet == "1|2"
    assert merged.Conf == pytest.approx(.9)
    prov = json.loads(out.with_suffix(".provenance.json").read_text())
    assert [x["sheet"] for x in prov[0]["origins"]] == ["1", "2"]


def test_reproject_to_explicit_crs(tmp_path):
    a = _write(tmp_path, "ll.gpkg", [([(109.0, 62.0), (109.1, 62.1)], 10.5)], crs="EPSG:4326")
    b = _write(tmp_path, "meters.gpkg", [([(0, 0), (100, 100)], 25)], crs="EPSG:3857")
    out = tmp_path / "out.gpkg"
    report = merge_layers([a, b], out, crs="EPSG:3857")
    frame = gpd.read_file(out)
    expected = gpd.read_file(a).to_crs("EPSG:3857").geometry.iloc[0]
    assert frame.geometry.iloc[0].equals_exact(expected, tolerance=1e-6)
    assert report["input_layers"][0]["reprojected"]
    assert report["features_after"] == 2
    assert list(frame.Z_mGal) == [10.5, 25.0]


def test_refuse_unreferenced_or_duplicate_sheet_and_overwrite(tmp_path):
    pixel = _write(tmp_path, "pixels.shp", [([(1, 2), (3, 5)], 5)], crs=None)
    bound = _write(tmp_path, "bound.shp", [([(100, 200), (300, 500)], 5)])
    variant = _write(tmp_path, "variant.shp", [([(110, 200), (300, 500)], 5)])
    out = tmp_path / "merged.shp"
    with pytest.raises(ValueError, match="no CRS"):
        merge_layers([bound, pixel], out, crs="EPSG:28420")
    assert not out.exists()
    with pytest.raises(ValueError, match="Repeated physical sheet"):
        merge_layers(
            [SheetLayer(bound, "7"), SheetLayer(variant, "7")],
            out, crs="EPSG:28420",
        )
    with pytest.raises(ValueError, match="not overwrite an input"):
        merge_layers([bound], bound, crs="EPSG:28420", overwrite=True)
    merge_layers([bound], out, crs="EPSG:28420")
    with pytest.raises(FileExistsError, match="Output exists"):
        merge_layers([bound], out, crs="EPSG:28420")


def test_optional_unique_cross_sheet_tangent_join(tmp_path):
    a = _write(tmp_path, "one.gpkg", [([(0, 0), (10, 0)], 32.5)])
    b = _write(tmp_path, "two.gpkg", [([(11, 0), (20, 0)], 32.5)])
    out = tmp_path / "joined.gpkg"
    report = merge_layers([a, b], out, crs="EPSG:28420", join_tolerance=1.5)
    frame = gpd.read_file(out)
    assert report["endpoint_joins"] == 1
    assert report["join_details"][0]["gap_m"] == 1
    assert report["features_after"] == 1
    assert frame.Z_mGal.iloc[0] == 32.5
    assert frame.geometry.iloc[0].length == pytest.approx(20)


@pytest.mark.parametrize("target_value", [None, 33.0])
def test_join_refuses_unknown_or_different_values(tmp_path, target_value):
    a = _write(tmp_path, "a.gpkg", [([(0, 0), (10, 0)], 32.5)])
    b = _write(tmp_path, "b.gpkg", [([(11, 0), (20, 0)], target_value)])
    result = merge_layers(
        [a, b], tmp_path / "out.gpkg", crs="EPSG:28420", join_tolerance=2
    )
    assert result["endpoint_joins"] == 0
    assert result["features_after"] == 2


def test_join_refuses_ambiguous_nearby_endpoint(tmp_path):
    a = _write(tmp_path, "a.gpkg", [([(0, 0), (10, 0)], 32.5)])
    b = _write(tmp_path, "b.gpkg", [
        ([(11, 0), (20, 0)], 32.5),
        ([(11, 0.3), (20, 5)], None),
    ])
    result = merge_layers(
        [a, b], tmp_path / "out.gpkg", crs="EPSG:28420", join_tolerance=2
    )
    assert result["endpoint_joins"] == 0
    assert result["ambiguous_endpoints_not_joined"] >= 1
    assert result["features_after"] == 3


def test_join_refuses_incompatible_tangents_and_geographic_units(tmp_path):
    a = _write(tmp_path, "a.gpkg", [([(0, 0), (10, 0)], 32.5)])
    b = _write(tmp_path, "b.gpkg", [([(11, 0), (11, 9)], 32.5)])
    result = merge_layers(
        [a, b], tmp_path / "out.gpkg", crs="EPSG:28420", join_tolerance=2
    )
    assert result["endpoint_joins"] == 0
    with pytest.raises(ValueError, match="metres"):
        merge_layers(
            [a, b], tmp_path / "out_ll.gpkg", crs="EPSG:4326", join_tolerance=2
        )
