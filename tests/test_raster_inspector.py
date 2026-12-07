import csv

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from gravdigitizer.raster_inspector import inspect_directory, inspect_raster


def _write_raster(path) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=3,
        height=2,
        count=2,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(100, 200, 30, 30),
        nodata=0,
    ) as dataset:
        dataset.write(np.zeros((2, 2, 3), dtype=np.uint8))


def test_inspect_raster_returns_metadata(tmp_path):
    raster_path = tmp_path / "synthetic.tif"
    _write_raster(raster_path)

    metadata = inspect_raster(raster_path)

    assert metadata["filename"] == "synthetic.tif"
    assert metadata["width"] == 3
    assert metadata["height"] == 2
    assert metadata["bands"] == 2
    assert metadata["dtype"] == "uint8"
    assert metadata["data_types"] == ("uint8", "uint8")
    assert metadata["crs"] == "EPSG:4326"
    assert metadata["transform"] == (30.0, 0.0, 100.0, 0.0, -30.0, 200.0)
    assert metadata["pixel_resolution"] == (30.0, 30.0)
    assert metadata["pixel_size_x"] == 30.0
    assert metadata["pixel_size_y"] == -30.0
    assert metadata["bounds"] == (100.0, 140.0, 190.0, 200.0)
    assert metadata["nodata"] == 0.0
    assert metadata["georeferenced"] is True
    assert metadata["error"] is None


def test_raster_without_crs_or_transform_is_not_georeferenced(tmp_path):
    raster_path = tmp_path / "unreferenced.tif"
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        width=3,
        height=2,
        count=1,
        dtype="uint8",
    ) as dataset:
        dataset.write(np.zeros((1, 2, 3), dtype=np.uint8))

    metadata = inspect_raster(raster_path)

    assert metadata["crs"] is None
    assert metadata["transform"] == (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    assert metadata["georeferenced"] is False


def test_inspect_directory_reports_corrupt_tiff_and_continues(tmp_path):
    valid_path = tmp_path / "valid.tif"
    corrupt_path = tmp_path / "corrupt.TIFF"
    output_path = tmp_path / "reports" / "inventory.csv"
    _write_raster(valid_path)
    corrupt_path.write_bytes(b"not a TIFF")

    inspect_directory(tmp_path, output_path)

    with output_path.open(newline="", encoding="utf-8-sig") as csv_file:
        rows = {row["filename"]: row for row in csv.DictReader(csv_file)}

    assert rows["valid.tif"]["width"] == "3"
    assert rows["valid.tif"]["data_types"] == "uint8;uint8"
    assert rows["valid.tif"]["bounds_left"] == "100.0"
    assert rows["valid.tif"]["bounds_bottom"] == "140.0"
    assert rows["valid.tif"]["bounds_right"] == "190.0"
    assert rows["valid.tif"]["bounds_top"] == "200.0"
    assert rows["valid.tif"]["error"] == ""
    assert rows["corrupt.TIFF"]["width"] == ""
    assert rows["corrupt.TIFF"]["error"]


def test_all_corrupt_tiffs_are_written_to_csv(tmp_path):
    first_path = tmp_path / "first.tif"
    second_path = tmp_path / "second.tiff"
    output_path = tmp_path / "inventory.csv"
    first_path.write_bytes(b"corrupt first TIFF")
    second_path.write_bytes(b"corrupt second TIFF")

    inspect_directory(tmp_path, output_path)

    with output_path.open(newline="", encoding="utf-8-sig") as csv_file:
        rows = list(csv.DictReader(csv_file))

    assert [row["filename"] for row in rows] == ["first.tif", "second.tiff"]
    assert all(row["error"] for row in rows)


def test_empty_directory_raises_file_not_found(tmp_path):
    output_path = tmp_path / "inventory.csv"

    with pytest.raises(FileNotFoundError, match="No TIFF files found"):
        inspect_directory(tmp_path, output_path)

    assert not output_path.exists()


def test_inspection_does_not_modify_original_input_files(tmp_path):
    valid_path = tmp_path / "valid.tif"
    corrupt_path = tmp_path / "corrupt.tif"
    output_path = tmp_path / "inventory.csv"
    _write_raster(valid_path)
    corrupt_path.write_bytes(b"corrupt TIFF")
    original_bytes = {
        valid_path: valid_path.read_bytes(),
        corrupt_path: corrupt_path.read_bytes(),
    }

    inspect_directory(tmp_path, output_path)

    assert {path: path.read_bytes() for path in original_bytes} == original_bytes