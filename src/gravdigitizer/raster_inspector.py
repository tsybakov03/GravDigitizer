import csv
import math
import warnings
from pathlib import Path

import rasterio
import tifffile
from rasterio.errors import NotGeoreferencedWarning, RasterioError

_CSV_FIELDS = (
    "filename",
    "width",
    "height",
    "bands",
    "dtype",
    "data_types",
    "reader",
    "compression",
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
    "georef_status",
    "near_origin",
    "error",
)
_BOUNDS_FIELDS = (
    "bounds_left",
    "bounds_bottom",
    "bounds_right",
    "bounds_top",
)


def _compression_name(compression: object) -> str:
    if compression is None:
        return "none"
    return str(getattr(compression, "name", compression)).lower()


def _georef_status(has_transform: bool, has_crs: bool) -> str:
    if has_transform and has_crs:
        return "georeferenced"
    if has_transform:
        return "transform_only"
    if has_crs:
        return "crs_only"
    return "none"


def _near_origin(bounds: tuple[float, ...] | None) -> bool:
    return bounds is not None and all(-1000 <= value <= 1000 for value in bounds)


def _bounds_from_transform(
    width: int,
    height: int,
    transform: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float]:
    a, b, c, d, e, f = transform
    corners = (
        (c, f),
        (a * width + c, d * width + f),
        (b * height + c, e * height + f),
        (a * width + b * height + c, d * width + e * height + f),
    )
    x_values, y_values = zip(*corners)
    return min(x_values), min(y_values), max(x_values), max(y_values)


def _tag_value(page: tifffile.TiffPage, code: int) -> object | None:
    tag = page.tags.get(code)
    return tag.value if tag is not None else None


def _read_ascii_tag(
    file_path: Path,
    page: tifffile.TiffPage,
    code: int,
) -> str | None:
    tag = page.tags.get(code)
    if tag is None:
        return None

    with file_path.open("rb") as raster_file:
        raster_file.seek(tag.valueoffset)
        raw_value = raster_file.read(tag.count)
    return raw_value.split(b"\0", maxsplit=1)[0].decode(
        "cp1251",
        errors="replace",
    )


def _pcs_name(ascii_params: str | None) -> str | None:
    if ascii_params is None:
        return None
    for field in ascii_params.split("|"):
        key, separator, value = field.partition("=")
        if separator and key.strip().casefold() == "pcs name":
            return value.strip() or None
    return None


def _has_projected_crs(key_directory: object) -> bool:
    if not isinstance(key_directory, (tuple, list)) or len(key_directory) < 4:
        return False
    key_count = int(key_directory[3])
    key_end = min(len(key_directory), 4 + key_count * 4)
    return any(key_directory[index] in {3072, 3074} for index in range(4, key_end, 4))


def _affine_from_tags(
    scale: object,
    tiepoint: object,
    matrix: object,
) -> tuple[float, float, float, float, float, float] | None:
    try:
        if isinstance(matrix, (tuple, list)) and len(matrix) >= 16:
            return (
                float(matrix[0]),
                float(matrix[1]),
                float(matrix[3]),
                float(matrix[4]),
                float(matrix[5]),
                float(matrix[7]),
            )
        if (
            isinstance(scale, (tuple, list))
            and len(scale) >= 2
            and isinstance(tiepoint, (tuple, list))
            and len(tiepoint) >= 6
        ):
            scale_x, scale_y = float(scale[0]), float(scale[1])
            pixel_i, pixel_j = float(tiepoint[0]), float(tiepoint[1])
            model_x, model_y = float(tiepoint[3]), float(tiepoint[4])
            return (
                scale_x,
                0.0,
                model_x - pixel_i * scale_x,
                0.0,
                -scale_y,
                model_y + pixel_j * scale_y,
            )
    except (IndexError, TypeError, ValueError, OverflowError):
        return None
    return None


def _read_nodata(page: tifffile.TiffPage) -> float | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value = _tag_value(page, 42113)
        if value is None:
            return None
        if isinstance(value, bytes):
            value = value.decode("ascii", errors="replace")
        text = str(value).strip().strip("\0")
        return float(text) if text else None
    except (AttributeError, OSError, TypeError, UnicodeError, ValueError, OverflowError):
        return None


def _is_one_bit(bitspersample: object) -> bool:
    bits = (
        bitspersample
        if isinstance(bitspersample, (tuple, list))
        else (bitspersample,)
    )
    try:
        return bool(bits) and all(int(bit) == 1 for bit in bits)
    except (TypeError, ValueError, OverflowError):
        return False


def _is_one_bit_tiff(file_path: Path) -> bool:
    try:
        with tifffile.TiffFile(file_path) as image:
            bitspersample = image.pages[0].bitspersample
        return _is_one_bit(bitspersample)
    except (AttributeError, IndexError, OSError, TypeError, ValueError, OverflowError):
        return False


def _inspect_with_rasterio(file_path: Path) -> dict[str, object]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        dataset = rasterio.open(file_path)

    with dataset:
        transform = dataset.transform
        has_transform = not transform.is_identity
        has_crs = dataset.crs is not None
        status = _georef_status(has_transform, has_crs)
        bounds = tuple(dataset.bounds)
        affine = tuple(transform)[:6]
        is_one_bit = _is_one_bit_tiff(file_path)
        dtype = "bool(1-bit)" if is_one_bit else dataset.dtypes[0]
        data_types = (
            (dtype,) * dataset.count if is_one_bit else tuple(dataset.dtypes)
        )

        return {
            "filename": file_path.name,
            "width": dataset.width,
            "height": dataset.height,
            "bands": dataset.count,
            "dtype": dtype,
            "data_types": data_types,
            "reader": "rasterio",
            "compression": _compression_name(dataset.compression),
            "crs": str(dataset.crs) if has_crs else None,
            "transform": affine,
            "pixel_resolution": dataset.res,
            "pixel_size_x": transform.a,
            "pixel_size_y": transform.e,
            "bounds": bounds,
            "nodata": dataset.nodata,
            "georeferenced": status == "georeferenced",
            "georef_status": status,
            "near_origin": _near_origin(bounds if has_transform else None),
            "error": None,
        }


def _inspect_with_tifffile(file_path: Path) -> dict[str, object]:
    with tifffile.TiffFile(file_path) as image:
        page = image.pages[0]
        width = int(page.imagewidth)
        height = int(page.imagelength)
        band_count = int(page.samplesperpixel or 1) * len(image.pages)
        dtype = (
            "bool(1-bit)" if _is_one_bit(page.bitspersample) else str(page.dtype)
        )

        transform = _affine_from_tags(
            _tag_value(page, 33550),
            _tag_value(page, 33922),
            _tag_value(page, 34264),
        )
        key_directory = _tag_value(page, 34735)
        has_crs = _has_projected_crs(key_directory)
        ascii_params = _read_ascii_tag(file_path, page, 34737)
        crs = _pcs_name(ascii_params)
        bounds = (
            _bounds_from_transform(width, height, transform)
            if transform is not None
            else None
        )
        status = _georef_status(transform is not None, has_crs)
        compression = _compression_name(page.compression)
        pixel_resolution = (
            (math.hypot(transform[0], transform[3]), math.hypot(transform[1], transform[4]))
            if transform is not None
            else None
        )

        return {
            "filename": file_path.name,
            "width": width,
            "height": height,
            "bands": band_count,
            "dtype": dtype,
            "data_types": (dtype,) * band_count,
            "reader": "tifffile",
            "compression": compression,
            "crs": crs,
            "transform": transform,
            "pixel_resolution": pixel_resolution,
            "pixel_size_x": transform[0] if transform is not None else None,
            "pixel_size_y": transform[4] if transform is not None else None,
            "bounds": bounds,
            "nodata": _read_nodata(page),
            "georeferenced": status == "georeferenced",
            "georef_status": status,
            "near_origin": _near_origin(bounds) if transform is not None else False,
            "error": None,
        }


def inspect_raster(file_path: Path) -> dict[str, object]:
    """Inspect raster metadata, falling back to tifffile if Rasterio fails."""
    try:
        return _inspect_with_rasterio(file_path)
    except Exception as rasterio_error:  # noqa: BLE001
        try:
            return _inspect_with_tifffile(file_path)
        except Exception as tifffile_error:
            raise ValueError(
                f"Rasterio failed: {type(rasterio_error).__name__}: {rasterio_error}; "
                f"tifffile failed: {type(tifffile_error).__name__}: {tifffile_error}"
            ) from tifffile_error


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
                    "reader": None,
                    "compression": None,
                    "crs": None,
                    "transform": None,
                    "pixel_resolution": None,
                    "pixel_size_x": None,
                    "pixel_size_y": None,
                    "bounds": None,
                    "nodata": None,
                    "georeferenced": None,
                    "georef_status": None,
                    "near_origin": None,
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
