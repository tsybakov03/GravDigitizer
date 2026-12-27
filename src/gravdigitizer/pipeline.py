"""Raster-to-GIS digitization. No vector reference is accepted by inference."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DigitizeOptions:
    crs: str | None = None
    target_crs: str | None = None
    gcps: list[tuple[float, float, float, float]] | None = None
    gcps_source: Path | None = None
    world_file: Path | None = None
    roi: tuple[int, int, int, int] | None = None
    min_length_px: float = 30.0
    min_contour_confidence: float = 0.0
    color_mode: str = "auto"
    auto_frame: bool = True
    remove_grid: bool = True
    max_gap_px: float | None = None
    simplify_px: float = 0.8
    max_dimension: int | None = 5000
    labels_file: Path | None = None
    use_ocr: bool = True
    ocr_engine: str = "tesseract"
    ocr_confidence: float = 0.8
    review_confidence: float | None = None
    label_distance: float = 30.0
    label_range: tuple[float, float] | None = None
    label_step: float | None = None
    label_scale: float = 1.0
    implicit_decimal_places: int = 0
    unsigned_sign: int | None = None
    register_reference: Path | None = None
    register_directory: Path | None = None
    allow_approximate: bool = False
    allow_pixel: bool = False
    overwrite: bool = False
    preview: bool = False
    export_anchors: bool = False


def parse_gcps(rows: Any) -> list[tuple[float, float, float, float]]:
    """Validate GCP rows (original source pixel centers, independently known world x/y)."""
    if not isinstance(rows, (list, tuple)):
        raise TypeError("GCPs must be a list of [col,row,x,y] or objects")
    result = []
    for i, row in enumerate(rows, 1):
        try:
            if isinstance(row, dict):
                raw = [row[k] for k in ("col", "row", "x", "y")]
            elif isinstance(row, (list, tuple)):
                raw = row
            else:
                raise TypeError("GCP must be an array or object")
            if len(raw) != 4 or any(isinstance(v, bool) for v in raw):
                raise ValueError("expected exactly four numeric coordinates")
            vals = tuple(float(v) for v in raw)
            if not all(math.isfinite(v) for v in vals):
                raise ValueError("coordinates must be finite")
            if vals[0] < -0.5 or vals[1] < -0.5:
                raise ValueError("pixel coordinates cannot be before raster edge")
            result.append(vals)
        except (TypeError, KeyError, ValueError) as error:
            raise ValueError(f"Invalid GCP at row {i}: {error}") from error
    if len(result) < 3:
        raise ValueError("At least three non-collinear GCPs are required")
    values = np.asarray(result, dtype=float)
    # Reject repeated control pixels and degenerate affine controls before processing.
    if len({(x, y) for x, y, _, _ in result}) != len(result):
        raise ValueError("GCP pixel positions must be unique")
    for coords in (values[:, :2], values[:, 2:]):
        centered = coords - coords[0]
        if not np.isfinite(centered).all() or np.linalg.matrix_rank(centered) < 2:
            raise ValueError("GCP pixel and world positions must be non-collinear")
    return result


def load_gcps(path: Path) -> list[tuple[float, float, float, float]]:
    """CSV (col,row,x,y) or JSON list of rows/objects. Source pixel centers."""
    path = Path(path)
    if path.suffix.casefold() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
    elif path.suffix.casefold() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
    else:
        raise ValueError("GCP file must end in .csv or .json")
    return parse_gcps(rows)


def _check_output(path, options):
    if path.suffix.lower() not in {".shp", ".gpkg"}:
        raise ValueError("Output must have a .shp or .gpkg extension")
    if path.is_dir():
        raise ValueError(f"Output is a directory: {path}")
    paths = [path]
    if path.suffix.lower() == ".shp":
        paths += [path.with_suffix(ext) for ext in (".dbf", ".shx", ".prj", ".cpg")]
    if options.preview:
        paths.append(path.with_suffix(".preview.png"))
    if options.export_anchors:
        paths.append(path.with_suffix(".anchors.csv"))
    for candidate in paths:
        if candidate.exists() and not options.overwrite:
            raise FileExistsError(
                f"Output exists: {candidate}; use --overwrite to replace"
            )


def _preview(path, image, contours, assignments, anchors):
    from PIL import Image, ImageDraw

    canvas = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    width = max(2, round(max(canvas.size) / 1400))
    for contour, assignment in zip(contours, assignments, strict=True):
        points = [(float(x), float(y)) for x, y in contour.points]
        if len(points) > 1:
            draw.line(
                points,
                fill="#00b642" if assignment.value is not None else "#f35400",
                width=width,
            )
    for a in anchors:
        uncertain = a.source in {"ocr_unsigned", "rapid_ocr_unsigned"}
        anchor_color = "#bc1585" if uncertain else "#006aff"
        draw.ellipse(
            (a.x - 4, a.y - 4, a.x + 4, a.y + 4), outline=anchor_color, width=2
        )
        draw.text(
            (a.x + 5, a.y - 10),
            ("?" if uncertain else "") + f"{a.value:g}",
            fill=anchor_color,
            stroke_width=1,
            stroke_fill="white",
        )
    canvas.save(path)


def digitize_raster(
    input_path: Path, output_path: Path, options: DigitizeOptions | None = None
) -> dict[str, Any]:
    """Trace and label one map, or return an explicit skipped result if unbound."""
    from gravdigitizer.contours import extract_contours
    from gravdigitizer.export import ContourFeature, export_contours
    from gravdigitizer.georef import load_raster
    from gravdigitizer.labels import (
        assign_labels,
        detect_label_anchors,
        load_label_anchors,
    )

    input_path, output_path = Path(input_path), Path(output_path)
    options = options or DigitizeOptions()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input raster does not exist: {input_path}")
    _check_output(output_path, options)
    if output_path.suffix.lower() == ".shp" and output_path.parent.is_dir():
        from gravdigitizer.georef import discover_rasters

        if any(
            p.stem.casefold() == output_path.stem.casefold()
            for p in discover_rasters(output_path.parent)
        ):
            raise ValueError(
                "Shapefile basename collides with an input raster and could overwrite its CRS/world sidecars; use a different output basename or directory."
            )
    raster = load_raster(
        input_path,
        gcps=options.gcps,
        crs=options.crs,
        world_file=options.world_file,
        max_dimension=options.max_dimension,
    )
    transform, crs = raster.transform, raster.crs
    approx = bool(getattr(raster, "approximate", False))
    report = {
        "input": str(input_path),
        "output_requested": str(output_path),
        "output": None,
        "status": "started",
        "warnings": list(raster.warnings),
        "width": raster.width,
        "height": raster.height,
        "georef_status": str(raster.status),
        "georef_source": str(raster.source),
        "crs": str(crs) if crs is not None else None,
        "transform": list(transform)[:6] if transform is not None else None,
        "georef_approximate": approx,
        "rectified": bool(getattr(raster, "rectified", False)),
        "resampled": bool(getattr(raster, "resampled", False)),
        "working_pixel_coordinates": True,
        "gcp_input_count": len(options.gcps or []),
        "gcp_input_source": str(options.gcps_source)
        if options.gcps_source is not None
        else ("inline" if options.gcps else None),
        "requested_roi": options.roi,
        "requested_max_dimension": options.max_dimension,
        "gcp_rmse_native_units": getattr(
            getattr(raster, "geo", None), "gcp_rmse", None
        ),
    }
    referenced = transform is not None and crs is not None
    if (not referenced or approx) and (
        options.register_reference is not None or options.register_directory is not None
    ):
        from gravdigitizer.georef import discover_rasters
        from gravdigitizer.registration import (
            RegistrationError,
            register_from_candidates,
            register_raster,
        )

        try:
            if options.register_reference is not None:
                reference = load_raster(
                    options.register_reference,
                    max_dimension=min(options.max_dimension or 2400, 2400),
                )
                result = register_raster(raster, reference)
            else:

                def references():
                    for p in discover_rasters(options.register_directory):
                        if p.resolve() == input_path.resolve():
                            continue
                        try:
                            ref = load_raster(
                                p,
                                max_dimension=min(options.max_dimension or 2400, 2400),
                            )
                        except (OSError, ValueError, RuntimeError) as error:
                            report["warnings"].append(
                                f"Registration candidate {p.name} could not be read: {error}"
                            )
                            continue
                        if (
                            ref.transform is not None
                            and ref.crs is not None
                            and not getattr(ref, "approximate", False)
                        ):
                            yield ref

                result = register_from_candidates(raster, references())
            transform, crs = result.transform, result.crs
            approx = False
            if report["gcp_rmse_native_units"] is not None:
                report["prior_gcp_rmse_native_units"] = report["gcp_rmse_native_units"]
                report["gcp_rmse_native_units"] = None
            referenced = transform is not None and crs is not None
            report.update(
                georef_status="georeferenced",
                georef_source=str(result.source),
                georef_approximate=False,
                crs=str(crs),
                transform=list(transform)[:6],
                registration={
                    k: getattr(result, k, None)
                    for k in (
                        "reference_path",
                        "inliers",
                        "matches",
                        "inlier_ratio",
                        "rmse_px",
                        "p95_px",
                        "coverage",
                        "edge_agreement",
                    )
                },
            )
            report["warnings"].extend(str(w) for w in getattr(result, "warnings", ()))
        except (RegistrationError, OSError, ValueError, RuntimeError) as error:
            report["warnings"].append(f"Registration not accepted: {error}")
    if approx and not options.allow_approximate:
        referenced = False
        report["warnings"].append(
            "Only approximate georeferencing available; supply verified registration or use --allow-approximate explicitly."
        )
    if not referenced and not options.allow_pixel:
        report.update(
            status="skipped",
            reason="Missing reliable CRS and/or transform; provide GCPs, verified registration or --allow-pixel.",
            coordinate_space=None,
        )
        return report
    report["coordinate_space"] = "world" if referenced else "pixel_centers_x_col_y_row"
    coordinate_transformer = None
    if referenced and options.target_crs is not None:
        from pyproj import CRS, Transformer
        from rasterio.crs import CRS as RasterCRS

        source, target = (
            CRS.from_user_input(crs),
            CRS.from_user_input(options.target_crs),
        )
        if source != target:
            coordinate_transformer = Transformer.from_crs(
                source, target, always_xy=True
            )
        crs = RasterCRS.from_wkt(target.to_wkt())
    if not referenced:
        report["warnings"].append(
            "Output is pixel coordinates only, without CRS; target CRS does not apply."
        )
    report["output_crs"] = str(crs) if referenced else None
    if (report["rectified"] or report["resampled"]) and (
        options.roi is not None or options.labels_file is not None
    ):
        report["warnings"].append(
            "ROI/manual anchors refer to rectified/resampled working image, not original scan pixel coordinates."
        )
    if options.roi is not None:
        x0, y0, x1, y1 = options.roi
        if not (0 <= x0 < x1 <= raster.width and 0 <= y0 < y1 <= raster.height):
            raise ValueError(
                f"ROI must be inside working image {raster.width}x{raster.height}"
            )
    candidates = extract_contours(
        raster.image,
        min_length_px=options.min_length_px,
        color_mode=options.color_mode,
        roi=options.roi,
        auto_frame=options.auto_frame,
        remove_grid=options.remove_grid,
        max_gap_px=options.max_gap_px,
        simplify_px=options.simplify_px,
    )
    contours = [
        c
        for c in candidates
        if len(c.points) >= 2 and float(c.confidence) >= options.min_contour_confidence
    ]
    report.update(
        candidate_count=len(candidates),
        contour_count=len(contours),
        filtered_count=len(candidates) - len(contours),
    )
    report["label_convention"] = {
        "units": "mGal",
        "ocr_engine": options.ocr_engine,
        "implicit_decimal_places": options.implicit_decimal_places,
        "scale": options.label_scale,
        "unsigned_sign": options.unsigned_sign,
        "range": options.label_range,
        "step": options.label_step,
        "ocr_confidence": options.ocr_confidence,
        "review_confidence": options.review_confidence,
        "effective_review_confidence": options.ocr_confidence
        if options.review_confidence is None
        else options.review_confidence,
    }
    anchors = []
    anchors_ready = False
    report["ocr_engine_requested"] = options.ocr_engine
    report["label_detection_engine"] = None
    if options.labels_file is not None:
        anchors = load_label_anchors(options.labels_file)
        if any(
            not (0 <= a.x < raster.width and 0 <= a.y < raster.height) for a in anchors
        ):
            raise ValueError("Manual anchor outside working image")
        if options.roi is not None:
            x0, y0, x1, y1 = options.roi
            if any(not (x0 <= a.x < x1 and y0 <= a.y < y1) for a in anchors):
                raise ValueError("Manual anchor outside working image ROI")
        report["label_detection"] = "manual"
        report["label_detection_engine"] = "manual"
        anchors_ready = True
    elif options.use_ocr and contours:
        try:
            if options.ocr_engine == "rapid":
                from gravdigitizer.rapid_ocr import detect_rapid_review_anchors

                detector = detect_rapid_review_anchors
            elif options.ocr_engine == "tesseract":
                detector = detect_label_anchors
            else:
                raise ValueError(f"Unsupported OCR engine: {options.ocr_engine}")
            anchors = detector(
                raster.image,
                min_confidence=options.ocr_confidence,
                roi=options.roi,
                value_range=options.label_range,
                value_step=options.label_step,
                value_scale=options.label_scale,
                implicit_decimal_places=options.implicit_decimal_places,
                unsigned_sign=options.unsigned_sign,
                include_unsigned_review=True,
                review_min_confidence=options.review_confidence,
            )
            report["label_detection_engine"] = options.ocr_engine
            if options.ocr_engine == "rapid":
                # Review backend is never trusted for automatic contour attribution,
                # even where a verified legend and explicit OCR signs are present.
                anchors_ready = False
                report["label_detection"] = "rapid_review_only"
                report["warnings"].append(
                    "RapidOCR candidates require human review and approval; no RapidOCR value is automatically assigned."
                )
            else:
                anchors_ready = (
                    options.label_range is not None and options.label_step is not None
                )
                report["label_detection"] = (
                    "ocr_calibrated" if anchors_ready else "ocr_candidates_only"
                )
                if not anchors_ready:
                    report["warnings"].append(
                        "OCR candidates are saved for review, but no OCR values are assigned without the verified map legend range and interval."
                    )
        except (RuntimeError, ImportError) as error:
            report["label_detection"] = (
                "rapid_unavailable"
                if options.ocr_engine == "rapid"
                else "ocr_unavailable"
            )
            report["label_detection_engine"] = options.ocr_engine
            report["warnings"].append(str(error))
    else:
        report["label_detection"] = "disabled" if not options.use_ocr else "no_contours"
    assignments = assign_labels(
        [c.points for c in contours],
        [
            a
            for a in anchors
            if a.source
            not in {"ocr_unsigned", "rapid_ocr_unsigned", "rapid_ocr_review"}
            and (
                options.labels_file is not None
                or a.confidence >= options.ocr_confidence
            )
        ]
        if anchors_ready
        else [],
        max_distance=options.label_distance,
    )
    if len(assignments) != len(contours):
        raise RuntimeError("Invalid label assignment length")
    report.update(
        anchor_count=len(anchors),
        unsigned_anchor_count=sum(
            a.source in {"ocr_unsigned", "rapid_ocr_unsigned"} for a in anchors
        ),
        rapid_review_count=sum(
            a.source in {"rapid_ocr_unsigned", "rapid_ocr_review"} for a in anchors
        ),
        labeled_count=sum(a.value is not None for a in assignments),
        unlabeled_count=sum(a.value is None for a in assignments),
        label_methods=dict(Counter(str(a.source) for a in assignments)),
        label_reasons=dict(Counter(str(a.reason) for a in assignments)),
        anchors=[
            {
                "x": float(a.x),
                "y": float(a.y),
                "value": float(a.value),
                "confidence": float(a.confidence),
                "source": str(a.source),
                "text": getattr(a, "text", None),
            }
            for a in anchors
        ],
    )
    if report["unsigned_anchor_count"]:
        report["warnings"].append(
            "Unsigned OCR candidates are provisional magnitudes, never assigned as Z_mGal. Confirm sign in offline review or provide a verified sheet convention."
        )
    if report["unlabeled_count"]:
        report["warnings"].append("Unassigned Z_mGal values are null, not zero.")
    if not contours:
        report["warnings"].append(
            "No contour candidates passed filters; inspect source and adjust ROI/parameters."
        )
    features = []
    for contour, assignment in zip(contours, assignments, strict=True):
        points = [(float(x), float(y)) for x, y in contour.points]
        geometry = (
            [transform * (x + 0.5, y + 0.5) for x, y in points]
            if referenced
            else points
        )
        if coordinate_transformer is not None:
            xx, yy = zip(*geometry)
            xx, yy = coordinate_transformer.transform(xx, yy, errcheck=True)
            geometry = list(zip(xx, yy))
        features.append(
            ContourFeature(
                geometry=geometry,
                value=assignment.value,
                confidence=float(contour.confidence),
                source=input_path.name,
                label_method=assignment.source,
                label_confidence=float(assignment.confidence),
            )
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = export_contours(output_path, features, crs=crs if referenced else None)
    report.update(status="completed", output=str(written))
    if options.export_anchors:
        path = output_path.with_suffix(".anchors.csv")
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(
                file, fieldnames=("x", "y", "value", "confidence", "source", "text")
            )
            writer.writeheader()
            writer.writerows(report["anchors"])
        report["anchors_csv"] = str(path)
    if options.preview:
        path = output_path.with_suffix(".preview.png")
        try:
            _preview(path, raster.image, contours, assignments, anchors)
            report["preview"] = str(path)
        except (OSError, ValueError, TypeError) as error:
            report["warnings"].append(f"Could not create preview: {error}")
    return report


def write_report(path: Path, value: Any) -> None:
    """Atomically checkpoint JSON, leaving prior report intact on interruption."""
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as file:
            temp_path = Path(file.name)
            json.dump(
                value, file, ensure_ascii=False, indent=2, allow_nan=False, default=str
            )
            file.write("\n")
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
