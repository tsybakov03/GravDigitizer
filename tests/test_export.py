"""Round-trip export tests."""

from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import LineString, MultiLineString

from gravdigitizer.export import ContourFeature, export_contours


@pytest.mark.parametrize("suffix", [".shp", ".gpkg"])
def test_export_values_crs_and_unicode(tmp_path: Path, suffix: str) -> None:
    dest = tmp_path / f"изоаномалы{suffix}"
    lines = [
        ContourFeature(
            [(20330979, 6966932), (20331100, 6967100)],
            0.0,
            0.7,
            "карта.tif",
            "ocr",
            0.8,
        ),
        ContourFeature(
            LineString([(20331100, 6967100), (20331200, 6967200)]),
            value=None,
            confidence=0.5,
        ),
        ContourFeature([(20331300, 6967300), (20331400, 6967400)], value=-2.5),
    ]
    assert export_contours(dest, lines, crs="EPSG:28420") == dest
    result = gpd.read_file(dest)
    assert result.crs.to_epsg() == 28420
    assert result.columns.tolist() == [
        "Id",
        "Z_mGal",
        "Conf",
        "LConf",
        "Source",
        "Method",
        "geometry",
    ]
    assert result.Id.tolist() == [1, 2, 3]
    assert result.Z_mGal.iloc[0] == 0
    assert result.Z_mGal.isna().tolist() == [False, True, False]
    assert result.Z_mGal.iloc[2] == -2.5
    assert result.Source.iloc[0] == "карта.tif"
    assert result.geometry.iloc[0].equals(LineString(lines[0].geometry))
    if suffix == ".shp":
        for ext in (".shx", ".dbf", ".prj", ".cpg"):
            assert dest.with_suffix(ext).exists()


@pytest.mark.parametrize("suffix", [".shp", ".gpkg"])
def test_empty_layer_is_writeable(tmp_path: Path, suffix: str) -> None:
    dest = tmp_path / f"empty{suffix}"
    export_contours(dest, [], crs="EPSG:28420")
    result = gpd.read_file(dest)
    assert len(result) == 0
    assert "Z_mGal" in result.columns
    assert result.crs.to_epsg() == 28420


def test_multiline_export(tmp_path: Path) -> None:
    path = tmp_path / "multi.shp"
    geom = MultiLineString([[(0, 0), (10, 0)], [(30, 0), (40, 0)]])
    export_contours(path, [ContourFeature(geom, 10.0)], crs="EPSG:3857")
    assert gpd.read_file(path).geometry.iloc[0].equals(geom)


def test_pixel_shp_is_explicitly_unreferenced(tmp_path: Path) -> None:
    path = tmp_path / "pixel.shp"
    export_contours(path, [ContourFeature([(0, 0), (10, 0)])])
    result = gpd.read_file(path)
    assert result.crs is None
    assert not path.with_suffix(".prj").exists()
    assert result.Z_mGal.isna().all()


def test_reject_unsupported_extension(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must end"):
        export_contours(tmp_path / "out.json", [])


def test_reject_degenerate_line(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="valid"):
        export_contours(
            tmp_path / "out.shp", [ContourFeature([(1, 1), (1, 1)])], crs="EPSG:3857"
        )


def test_pixel_overwrite_removes_stale_projection(tmp_path: Path) -> None:
    path = tmp_path / "reuse.shp"
    lines = [ContourFeature([(0, 0), (10, 0)])]
    export_contours(path, lines, crs="EPSG:3857")
    assert path.with_suffix(".prj").exists()
    export_contours(path, lines)
    assert not path.with_suffix(".prj").exists()
    assert gpd.read_file(path).crs is None
