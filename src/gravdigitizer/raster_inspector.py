import csv
from pathlib import Path

import rasterio
from rasterio.errors import RasterioError

_CSV_FIELDS = (
    "filename",
    "width",
    "height",
    "bands",
    "dtype",
    "data_types",
    "crs",
    "transform",
    "pixel_resolution",
    "pixel_size_x",
    "pixel_size_y",
    "bounds_left",
    "bounds_bottom",
    "bounds_right",
    "bounds_top",
    "nodata",
    "georeferenced",
    "error",
)
_BOUNDS_FIELDS = (
    "bounds_left",
    "bounds_bottom",
    "bounds_right",
    "bounds_top",
)


def inspect_raster(file_path: Path) -> dict[str, object]:
    """Inspect metadata and georeferencing for a single raster."""
    with rasterio.open(file_path) as dataset:
        transform = dataset.transform
        is_georeferenced = dataset.crs is not None and not transform.is_identity

        return {
            "filename": file_path.name,
            "width": dataset.width,
            "height": dataset.height,
            "bands": dataset.count,
            "dtype": dataset.dtypes[0],
            "data_types": tuple(dataset.dtypes),
            "crs": str(dataset.crs) if dataset.crs else None,
            "transform": tuple(transform)[:6],
            "pixel_resolution": dataset.res,
            "pixel_size_x": transform.a,
            "pixel_size_y": transform.e,
            "bounds": tuple(dataset.bounds),
            "nodata": dataset.nodata,
            "georeferenced": is_georeferenced,
            "error": None,
        }


def inspect_directory(input_dir: Path, output_csv: Path) -> tuple[int, int]:
    """Inspect TIFF files in a directory and export metadata and errors to CSV."""
    files = sorted(
        file_path
        for file_path in input_dir.iterdir()
        if file_path.is_file() and file_path.suffix.lower() in {".tif", ".tiff"}
    )

    if not files:
        raise FileNotFoundError(f"No TIFF files found in {input_dir}")

    results: list[dict[str, object]] = []
    for file_path in files:
        try:
            results.append(inspect_raster(file_path))
        except (RasterioError, OSError, ValueError) as error:
            results.append(
                {
                    "filename": file_path.name,
                    "width": None,
                    "height": None,
                    "bands": None,
                    "dtype": None,
                    "data_types": None,
                    "crs": None,
                    "transform": None,
                    "pixel_resolution": None,
                    "pixel_size_x": None,
                    "pixel_size_y": None,
                    "bounds": None,
                    "nodata": None,
                    "georeferenced": None,
                    "error": f"{type(error).__name__}: {error}",
                }
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for result in results:
            row = dict(result)
            for field in ("data_types", "transform", "pixel_resolution"):
                value = row[field]
                if value is not None:
                    row[field] = ";".join(str(item) for item in value)

            bounds = row.pop("bounds")
            row.update(
                zip(
                    _BOUNDS_FIELDS,
                    bounds if bounds is not None else (None, None, None, None),
                )
            )
            writer.writerow(row)

    failed = sum(result["error"] is not None for result in results)
    return len(files), failed


if __name__ == "__main__":
    processed, failed = inspect_directory(
        Path("data/input"),
        Path("data/output/raster_inventory.csv"),
    )
    print(
        "Processed "
        f"{processed} TIFF file(s); failed {failed}. "
        "CSV: data/output/raster_inventory.csv"
    )
