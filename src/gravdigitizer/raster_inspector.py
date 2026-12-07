
from pathlib import Path
import rasterio
import csv


def inspect_raster(file_path: Path) -> dict:
    """Inspect raster metadata and georeferencing."""

    with rasterio.open(file_path) as dataset:
        transform = dataset.transform

        is_georeferenced = (
            dataset.crs is not None
            and not transform.is_identity
        )

        return {
            "filename": file_path.name,
            "width": dataset.width,
            "height": dataset.height,
            "bands": dataset.count,
            "dtype": str(dataset.dtypes[0]),
            "crs": str(dataset.crs) if dataset.crs else None,
            "georeferenced": is_georeferenced,
            "pixel_size_x": transform.a,
            "pixel_size_y": transform.e,
            "nodata": dataset.nodata,
        }


def inspect_directory(input_dir: Path, output_csv: Path) -> None:
    """Inspect all TIFF files in a directory."""

    files = sorted(
        list(input_dir.glob("*.tif"))
        + list(input_dir.glob("*.TIF"))
        + list(input_dir.glob("*.tiff"))
        + list(input_dir.glob("*.TIFF"))
    )

    if not files:
        raise FileNotFoundError(
            f"No TIFF files found in {input_dir}"
        )

    results = []

    for file_path in files:
        try:
            results.append(inspect_raster(file_path))
            print(f"[OK] {file_path.name}")
        except Exception as error:
            print(f"[ERROR] {file_path.name}: {error}")

    if not results:
        raise RuntimeError("No TIFF files could be inspected.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nReport saved: {output_csv}")
    print(f"Processed: {len(results)} / {len(files)}")


if __name__ == "__main__":
    inspect_directory(
        Path("data/input"),
        Path("data/output/raster_inventory.csv")
    )
