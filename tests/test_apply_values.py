import csv

import geopandas as gpd
from shapely.geometry import LineString

from gravdigitizer.apply_values import layer_fingerprint
from gravdigitizer.cli import main
from gravdigitizer.export import ContourFeature, export_contours


def _vector(path):
    export_contours(
        path,
        [
            ContourFeature(LineString([(0, 0), (10, 10)]), source="sheet"),
            ContourFeature(
                LineString([(0, 20), (10, 30)]),
                value=-40,
                source="sheet",
                label_method="manual",
                label_confidence=1,
            ),
        ],
        crs="EPSG:28420",
    )


def _csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "layer",
                "Id",
                "source_fingerprint",
                "approved",
                "approved_value",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def test_approved_values_exact_layer_roundtrip(tmp_path):
    source = tmp_path / "sheet.shp"
    _vector(source)
    original = layer_fingerprint(source)
    review = tmp_path / "review.csv"
    _csv(
        review,
        [
            {
                "layer": "main",
                "Id": 1,
                "source_fingerprint": original,
                "approved": "true",
                "approved_value": "-38.5",
            },
            {
                "layer": "main",
                "Id": 2,
                "source_fingerprint": original,
                "approved": "false",
                "approved_value": "-90",
            },
        ],
    )
    output = tmp_path / "approved.gpkg"
    assert (
        main(
            [
                "apply-values",
                str(source),
                "--review",
                str(review),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert layer_fingerprint(source) == original
    before, after = gpd.read_file(source), gpd.read_file(output)
    assert before.geometry.equals(after.geometry)
    assert after.Z_mGal.tolist() == [-38.5, -40]
    assert after.Method.tolist() == ["manual_review", "manual"]
    assert output.with_suffix(".applied_values.json").exists()
    assert (
        main(
            [
                "apply-values",
                str(source),
                "--review",
                str(review),
                "--output",
                str(output),
            ]
        )
        == 2
    )


def test_wrong_layer_duplicate_unsigned_and_replace_guard(tmp_path):
    source = tmp_path / "sheet.gpkg"
    _vector(source)
    fingerprint = layer_fingerprint(source)
    review = tmp_path / "review.csv"
    output = tmp_path / "new.gpkg"
    base = [
        "apply-values",
        str(source),
        "--review",
        str(review),
        "--output",
        str(output),
    ]
    row = {
        "layer": "main",
        "Id": 1,
        "source_fingerprint": fingerprint,
        "approved": "true",
        "approved_value": "-38.5",
    }
    for invalid in [
        [{**row, "source_fingerprint": "sha256:wrong"}],
        [{**row, "approved_value": "38.5"}],
        [{**row, "approved_value": "NaN"}],
        [{**row, "layer": "review"}],
        [{**row, "Id": 999}],
        [row, row],
        [row, {**row, "Id": 2}],
        [{**row, "approved": "false"}],
    ]:
        _csv(review, invalid)
        assert main(base) == 2
        assert not output.exists()
        assert layer_fingerprint(source) == fingerprint
    _csv(review, [{**row, "Id": 2, "approved_value": "+40.5"}])
    assert main(base) == 2
    assert main([*base, "--replace-existing"]) == 0
    assert gpd.read_file(output).Z_mGal.iloc[1] == 40.5
    assert layer_fingerprint(source) == fingerprint


def test_unsafe_shapefile_conversion_raster_stem_and_journal_refused(tmp_path):
    source = tmp_path / "sheet.gpkg"
    _vector(source)
    frame = gpd.read_file(source)
    frame["Provenance"] = "a" * 300
    frame.to_file(source, driver="GPKG", layer="contours", index=False)
    review = tmp_path / "review.csv"
    row = {
        "layer": "main",
        "Id": 1,
        "source_fingerprint": layer_fingerprint(source),
        "approved": "true",
        "approved_value": "-37.5",
    }
    _csv(review, [row])
    bad = tmp_path / "converted.shp"
    assert (
        main(
            ["apply-values", str(source), "--review", str(review), "--output", str(bad)]
        )
        == 2
    )
    assert not bad.exists()
    stale = tmp_path / "stale.gpkg"
    journal = tmp_path / "stale.gpkg-wal"
    journal.write_bytes(b"old journal")
    assert (
        main(
            [
                "apply-values",
                str(source),
                "--review",
                str(review),
                "--output",
                str(stale),
            ]
        )
        == 2
    )
    assert journal.read_bytes() == b"old journal" and not stale.exists()
    shapefile = tmp_path / "sheet2.shp"
    _vector(shapefile)
    _csv(review, [{**row, "source_fingerprint": layer_fingerprint(shapefile)}])
    from PIL import Image

    raster = tmp_path / "same.tif"
    Image.new("L", (32, 32), 255).save(raster)
    raster_bytes = raster.read_bytes()
    assert (
        main(
            [
                "apply-values",
                str(shapefile),
                "--review",
                str(review),
                "--output",
                str(tmp_path / "same.shp"),
            ]
        )
        == 2
    )
    assert raster.read_bytes() == raster_bytes and not (tmp_path / "same.prj").exists()
