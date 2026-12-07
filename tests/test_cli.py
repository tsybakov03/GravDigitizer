import csv
from pathlib import Path

import numpy as np
import pytest
import rasterio

from gravdigitizer.cli import main


def _write_raster(path: Path) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="uint8",
    ) as dataset:
        dataset.write(np.zeros((1, 2, 2), dtype=np.uint8))


def test_inspect_command_reports_counts_and_csv_path(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _write_raster(input_dir / "valid.tif")
    (input_dir / "corrupt.tif").write_bytes(b"not a TIFF")
    output_csv = tmp_path / "reports" / "inventory.csv"

    exit_code = main(
        ["inspect", str(input_dir), "--output", str(output_csv)]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Processed 2 TIFF file(s); failed 1." in captured.out
    assert f"CSV: {output_csv}" in captured.out
    assert captured.err == ""
    with output_csv.open(newline="", encoding="utf-8-sig") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 2
    assert sum(bool(row["error"]) for row in rows) == 1


def test_inspect_command_uses_default_output_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _write_raster(input_dir / "valid.tif")
    monkeypatch.chdir(tmp_path)

    exit_code = main(["inspect", str(input_dir)])

    assert exit_code == 0
    assert (tmp_path / "data" / "output" / "raster_inventory.csv").is_file()


def test_inspect_command_missing_directory_returns_two(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_dir = tmp_path / "missing"

    exit_code = main(["inspect", str(missing_dir)])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "input directory does not exist" in captured.err
    assert str(missing_dir) in captured.err


def test_inspect_command_empty_directory_returns_two(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "empty"
    input_dir.mkdir()

    exit_code = main(["inspect", str(input_dir)])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "No TIFF files found" in captured.err
