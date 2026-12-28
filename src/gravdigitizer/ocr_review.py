"""Standalone local native-pixel OCR suggestions; no contours or Z are produced."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path

from gravdigitizer.labels import _OCR_REVIEW_SCHEMA


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pixel_sha(image) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def _sidecar(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".review.json")


def _write_fresh(outputs: dict[Path, bytes]) -> None:
    """Never overwrite, including symlinks or files created during inference."""
    created = []
    try:
        for path, data in outputs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                created.append(path)
                f.write(data)
    except OSError:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def create_ocr_review(
    input_path: Path,
    output_path: Path,
    *,
    max_groups: int = 200,
    min_confidence: float = 0.8,
    roi: tuple[int, int, int, int] | None = None,
    value_range: tuple[float, float] | None = None,
    value_step: float | None = None,
    value_scale: float = 1.0,
    implicit_decimal_places: int = 0,
) -> dict:
    """Generate provisional CSV (+ provenance JSON) or a self-contained JSON.

    Entire source RGB normalization occurs in native coordinates, never a
    geospatial warp. An unsigned token stays a magnitude, even if a range was
    supplied. Existing numeric calibration explicitly supplied by the operator
    is only for review; no contour or mask is available to this command.
    """
    from gravdigitizer.georef import read_original_pixels
    from gravdigitizer.rapid_ocr import detect_rapid_review_anchors

    input_path, output_path = Path(input_path), Path(output_path)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if output_path.suffix.lower() not in {".csv", ".json"}:
        raise ValueError("OCR review output must be .csv or .json")
    paths = [output_path]
    if output_path.suffix.lower() == ".csv":
        paths.append(_sidecar(output_path))
    for path in paths:
        if path.resolve() == input_path.resolve() or path.exists() or path.is_symlink():
            raise FileExistsError(f"OCR review output must be a fresh path: {path}")
    if type(max_groups) is not int or not 1 <= max_groups <= 1000:
        raise ValueError("max_groups must be an integer from 1 to 1000")
    raw_sha = _sha_file(input_path)
    pixels, _, (width, height) = read_original_pixels(input_path)
    if pixels.shape[:2] != (height, width):
        raise ValueError("OCR review requires an unchanged native pixel grid")
    pixels_sha = _pixel_sha(pixels)
    settings = {
        "max_groups": max_groups,
        "min_confidence": min_confidence,
        "roi": roi,
        "value_range": value_range,
        "value_step": value_step,
        "value_scale": value_scale,
        "implicit_decimal_places": implicit_decimal_places,
        "unsigned_sign": None,
    }
    anchors = detect_rapid_review_anchors(pixels, **settings)
    if _sha_file(input_path) != raw_sha or _pixel_sha(pixels) != pixels_sha:
        raise ValueError("Source raster or its native pixels changed during OCR review")
    records = []
    for anchor in anchors:
        if anchor.source not in {"rapid_ocr_review", "rapid_ocr_unsigned"}:
            raise ValueError("OCR review accepts only provisional RapidOCR anchors")
        if not (0 <= anchor.x < width and 0 <= anchor.y < height):
            raise ValueError("OCR review anchor outside native raster")
        records.append(
            dict(
                **asdict(anchor),
                sign_state="unknown"
                if anchor.source == "rapid_ocr_unsigned"
                else "explicit",
                review_only=True,
                ocr_review_schema=_OCR_REVIEW_SCHEMA,
            )
        )
    report = {
        "schema": _OCR_REVIEW_SCHEMA,
        "review_only": True,
        "engine": "rapid",
        "coordinate_space": "native_pixel_centers_x_col_y_row",
        "source_filename": input_path.name,
        "source_sha256": raw_sha,
        "normalized_rgb_sha256": pixels_sha,
        "width": width,
        "height": height,
        "settings": settings,
        "anchor_count": len(records),
        "anchors": records,
    }
    encode = lambda obj: (
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    if len(paths) == 1:
        _write_fresh({output_path: encode(report)})
    else:
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "x",
                "y",
                "value",
                "confidence",
                "source",
                "text",
                "sign_state",
                "review_only",
                "ocr_review_schema",
            ],
        )
        writer.writeheader()
        writer.writerows(records)
        data = stream.getvalue().encode("utf-8-sig")
        report["csv_sha256"] = hashlib.sha256(data).hexdigest()
        _write_fresh({output_path: data, paths[1]: encode(report)})
    return report


def verify_native_review_artifact(anchor_path: Path, input_path: Path, raster) -> None:
    """A standalone OCR artifact may only be reviewed on the same native scan.

    Historical plain CSV/JSON anchors retain their existing behavior. A marked
    standalone CSV needs its provenance sidecar even when it has zero rows.
    """
    anchor_path = Path(anchor_path)
    if anchor_path.suffix.lower() == ".json":
        meta = json.loads(anchor_path.read_text(encoding="utf-8-sig"))
        if not isinstance(meta, dict) or meta.get("schema") != _OCR_REVIEW_SCHEMA:
            return
    elif anchor_path.suffix.lower() == ".csv":
        with anchor_path.open(encoding="utf-8-sig", newline="") as f:
            fields = next(csv.reader(f), [])
        if "ocr_review_schema" not in fields:
            return
        meta = json.loads(_sidecar(anchor_path).read_text(encoding="utf-8-sig"))
        if not isinstance(meta, dict) or meta.get("schema") != _OCR_REVIEW_SCHEMA:
            raise ValueError("Missing or invalid native OCR review provenance")
        if meta.get("csv_sha256") != _sha_file(anchor_path):
            raise ValueError("Native OCR review CSV differs from its provenance")
    else:
        return
    if (
        meta.get("review_only") is not True
        or raster.rectified
        or raster.resampled
        or meta.get("width") != raster.width
        or meta.get("height") != raster.height
        or meta.get("coordinate_space") != "native_pixel_centers_x_col_y_row"
        or meta.get("source_sha256") != _sha_file(Path(input_path))
        or meta.get("normalized_rgb_sha256") != _pixel_sha(raster.image)
    ):
        raise ValueError(
            "Native OCR review requires the exact source scan and native pixels (--max-dimension 0, no rectification)"
        )
