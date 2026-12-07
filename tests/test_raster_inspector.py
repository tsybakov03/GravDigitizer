import csv
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
import rasterio
import tifffile
from rasterio.errors import NotGeoreferencedWarning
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


def _write_cited_geotiff(
    path: Path,
    *,
    one_bit: bool = False,
    with_matrix: bool = False,
) -> bytes:
    pcs_name = "\u0422\u0435\u0441\u0442\u043e\u0432\u044b\u0439"
    ascii_placeholder = (
        f"PCS Name = {'?' * len(pcs_name)}|GCS Name = GCS_Pulkovo_1942|"
    ).encode("ascii")
    key_directory = (
        1,
        1,
        0,
        3,
        1024,
        0,
        1,
        1,
        3072,
        0,
        1,
        32767,
        3073,
        34737,
        len(ascii_placeholder),
        0,
    )
    extratags = [
        (33550, "d", 3, (30.0, 30.0, 0.0), False),
        (33922, "d", 6, (0.0, 0.0, 0.0, 500.0, 700.0, 0.0), False),
        (34735, "H", len(key_directory), key_directory, False),
        (34736, "d", 1, (6378137.0,), False),
        (34737, "s", len(ascii_placeholder), ascii_placeholder, False),
    ]
    if with_matrix:
        matrix = (
            20.0,
            0.0,
            0.0,
            900.0,
            0.0,
            -20.0,
            0.0,
            1200.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        )
        extratags.append((34264, "d", len(matrix), matrix, False))
    image = (
        np.array([[False, True, False], [True, False, True]], dtype=bool)
        if one_bit
        else np.zeros((2, 3), dtype=np.uint8)
    )
    tifffile.imwrite(
        path,
        image,
        bitspersample=1 if one_bit else None,
        extratags=extratags,
    )
    return f"PCS Name = {pcs_name}|GCS Name = GCS_Pulkovo_1942|".encode("cp1251")


def _ensure_cp1251_breaks_rasterio(path: Path, ascii_bytes: bytes) -> Path:
    try:
        with rasterio.open(path):
            pass
    except UnicodeDecodeError:
        return path

    patched_path = path.with_name(f"{path.stem}-cp1251{path.suffix}")
    shutil.copyfile(path, patched_path)
    with tifffile.TiffFile(patched_path) as image:
        tag = image.pages[0].tags[34737]
        value_offset, value_count = tag.valueoffset, tag.count

    patched_value = ascii_bytes + b"\0"
    assert len(patched_value) == value_count
    with patched_path.open("r+b") as raster_file:
        raster_file.seek(value_offset)
        raster_file.write(patched_value)

    with pytest.raises(UnicodeDecodeError):
        rasterio.open(patched_path)
    return patched_path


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
    assert metadata["reader"] == "rasterio"
    assert metadata["compression"] == "none"
    assert metadata["georeferenced"] is True
    assert metadata["georef_status"] == "georeferenced"
    assert metadata["near_origin"] is True
    assert metadata["error"] is None


def test_cp1251_geoascii_falls_back_to_tifffile(tmp_path):
    raster_path = tmp_path / "cyrillic-citation.tif"
    ascii_bytes = _write_cited_geotiff(raster_path)
    raster_path = _ensure_cp1251_breaks_rasterio(raster_path, ascii_bytes)

    metadata = inspect_raster(raster_path)

    assert metadata["reader"] == "tifffile"
    assert metadata["crs"] == "\u0422\u0435\u0441\u0442\u043e\u0432\u044b\u0439"
    assert metadata["compression"] == "none"
    assert metadata["transform"] == (30.0, 0.0, 500.0, 0.0, -30.0, 700.0)
    assert metadata["bounds"] == (500.0, 640.0, 590.0, 700.0)
    assert metadata["georef_status"] == "georeferenced"
    assert metadata["error"] is None


def test_one_bit_tiff_uses_bool_dtype_in_fallback(tmp_path):
    raster_path = tmp_path / "one-bit.tif"
    ascii_bytes = _write_cited_geotiff(raster_path, one_bit=True)
    raster_path = _ensure_cp1251_breaks_rasterio(raster_path, ascii_bytes)

    metadata = inspect_raster(raster_path)

    assert metadata["reader"] == "tifffile"
    assert metadata["dtype"] == "bool(1-bit)"
    assert metadata["data_types"] == ("bool(1-bit)",)
    assert metadata["bands"] == 1


def test_one_bit_packbits_tiff_reports_dtype_and_compression(tmp_path):
    raster_path = tmp_path / "one-bit-packbits.tif"
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        width=3,
        height=2,
        count=1,
        dtype="uint8",
        nbits=1,
        compress="PACKBITS",
        transform=from_origin(3, 3, 1, 1),
    ) as dataset:
        dataset.write(np.array([[[0, 1, 0], [1, 0, 1]]], dtype=np.uint8))

    metadata = inspect_raster(raster_path)

    assert metadata["reader"] == "rasterio"
    assert metadata["dtype"] == "bool(1-bit)"
    assert metadata["compression"] == "packbits"
    assert metadata["near_origin"] is True


def test_model_transformation_tag_builds_affine_in_fallback(tmp_path):
    raster_path = tmp_path / "matrix-transform.tif"
    ascii_bytes = _write_cited_geotiff(raster_path, with_matrix=True)
    raster_path = _ensure_cp1251_breaks_rasterio(raster_path, ascii_bytes)

    metadata = inspect_raster(raster_path)

    assert metadata["reader"] == "tifffile"
    assert metadata["transform"] == (20.0, 0.0, 900.0, 0.0, -20.0, 1200.0)
    assert metadata["bounds"] == (900.0, 1160.0, 960.0, 1200.0)


def test_near_origin_bounds_are_reported(tmp_path):
    raster_path = tmp_path / "near-origin.tif"
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="uint8",
        transform=from_origin(10, 10, 2, 2),
    ) as dataset:
        dataset.write(np.zeros((1, 2, 2), dtype=np.uint8))

    metadata = inspect_raster(raster_path)

    assert metadata["georef_status"] == "transform_only"
    assert metadata["near_origin"] is True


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

    with warnings.catch_warnings():
        warnings.simplefilter("error", NotGeoreferencedWarning)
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
    assert rows["valid.tif"]["reader"] == "rasterio"
    assert rows["valid.tif"]["compression"] == "none"
    assert rows["valid.tif"]["georef_status"] == "georeferenced"
    assert rows["valid.tif"]["near_origin"] == "True"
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
    assert all("Rasterio failed" in row["error"] for row in rows)
    assert all("tifffile failed" in row["error"] for row in rows)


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