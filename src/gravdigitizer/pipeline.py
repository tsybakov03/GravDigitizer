"""Raster-to-GIS digitization. No vector reference is accepted by inference."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DigitizeOptions:
    crs: str | None = None
    target_crs: str | None = None
    gcps: list[tuple[float, float, float, float]] | None = None
    gcps_source: Path | None = None
    gcps_source_sha256: str | None = None
    world_file: Path | None = None
    roi: tuple[int, int, int, int] | None = None
    min_length_px: float = 30.0
    min_contour_confidence: float = 0.0
    color_mode: str = "auto"
    auto_frame: bool = True
    remove_grid: bool = True
    max_gap_px: float | None = None
    simplify_px: float = 0.8
    gravity_review: bool = False
    gravity_threshold: float = 0.65
    remove_label_text: bool = False
    gap_ocr_review: bool = False
    hydro_layer: Path | None = None
    hydro_layer_names: tuple[str, ...] | None = None
    hydro_source_crs: str | None = None
    hydro_metric_crs: str | None = None
    hydro_georef_verified: bool = False
    hachure_convention: str | None = None
    hachure_tick_px: tuple[float, float] = (4.0, 22.0)
    hachure_corridor_px: float = 3.0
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


def load_gcps_with_hash(
    path: Path,
) -> tuple[list[tuple[float, float, float, float]], str]:
    """Parse exact saved UTF-8 bytes and bind their SHA-256; reject concurrent edits."""
    path = Path(path)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    text = data.decode("utf-8-sig")
    if path.suffix.casefold() == ".json":
        rows = json.loads(text)
    elif path.suffix.casefold() == ".csv":
        import io

        rows = list(csv.DictReader(io.StringIO(text, newline="")))
    else:
        raise ValueError("GCP file must end in .csv or .json")
    parsed = parse_gcps(rows)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("GCP file changed during parsing")
    return parsed, digest


def load_gcps(path: Path) -> list[tuple[float, float, float, float]]:
    """CSV (col,row,x,y) or JSON list of rows/objects. Source pixel centers."""
    return load_gcps_with_hash(path)[0]


def _check_output(path, options):
    if path.suffix.lower() not in {".shp", ".gpkg"}:
        raise ValueError("Output must have a .shp or .gpkg extension")
    if path.is_dir():
        raise ValueError(f"Output is a directory: {path}")
    paths = [path]
    review = path.with_suffix(f".review{path.suffix}")
    mask = path.with_suffix(".textmask.png")
    unmasked = path.with_suffix(f".unmasked{path.suffix}")
    value_review = path.with_suffix(".values_review.csv")
    gap_review = path.with_suffix(".gap_ocr_review.csv")
    if not options.gap_ocr_review and gap_review.exists():
        raise ValueError(
            "Existing gap OCR review shares this basename; choose a different output when disabling it"
        )
    if options.gap_ocr_review:
        paths.append(gap_review)
    if not options.gravity_review and (review.exists() or value_review.exists()):
        raise ValueError(
            "Existing semantic review layer shares this basename; choose a different output for baseline mode"
        )
    if not options.remove_label_text and (mask.exists() or unmasked.exists()):
        raise ValueError(
            "Existing text mask shares this basename; choose a different output when disabling text removal"
        )
    if path.suffix.lower() == ".shp":
        paths += [path.with_suffix(ext) for ext in (".dbf", ".shx", ".prj", ".cpg")]
    if options.gravity_review:
        paths.extend((review, value_review))
        if review.suffix.lower() == ".shp":
            paths += [
                review.with_suffix(ext) for ext in (".dbf", ".shx", ".prj", ".cpg")
            ]
    if options.remove_label_text:
        paths.extend((mask, unmasked))
        if unmasked.suffix.lower() == ".shp":
            paths.extend(
                unmasked.with_suffix(ext) for ext in (".dbf", ".shx", ".prj", ".cpg")
            )
    if options.preview:
        paths.append(path.with_suffix(".preview.png"))
    if options.export_anchors:
        paths.append(path.with_suffix(".anchors.csv"))
    for candidate in paths:
        if candidate.exists() and not options.overwrite:
            raise FileExistsError(
                f"Output exists: {candidate}; use --overwrite to replace"
            )


def _preview(path, image, contours, assignments, anchors, review_contours=()):
    from PIL import Image, ImageDraw

    canvas = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    width = max(2, round(max(canvas.size) / 1400))
    for contour in review_contours:
        points = [(float(x), float(y)) for x, y in contour.points]
        if len(points) > 1:
            draw.line(points, fill="#b494c6", width=width)
    for contour, assignment in zip(contours, assignments, strict=True):
        points = [(float(x), float(y)) for x, y in contour.points]
        if len(points) > 1:
            draw.line(
                points,
                fill=(
                    "#00a4c7"
                    if assignment.source == "hachure_inferred"
                    else "#00b642"
                    if assignment.value is not None
                    else "#f35400"
                ),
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
        LabelAssignment,
        assign_labels,
        detect_label_anchors,
        load_label_anchors,
    )

    input_path, output_path = Path(input_path), Path(output_path)
    options = options or DigitizeOptions()
    if not 0.5 <= options.gravity_threshold <= 0.95:
        raise ValueError(
            "Gravity classification threshold must be between 0.5 and 0.95"
        )
    if options.hydro_layer is not None:
        if Path(options.hydro_layer).suffix.casefold() not in {
            ".shp",
            ".gpkg",
            ".geojson",
        }:
            raise ValueError(
                "Hydrographic source requires local .shp, .gpkg or .geojson"
            )
        if not options.gravity_review:
            raise ValueError("Hydrographic overlay requires gravity review mode")
        from pyproj import network

        if network.is_network_enabled():
            raise ValueError(
                "Hydrographic overlay requires PROJ network disabled; no network grid downloads allowed"
            )
        if not Path(options.hydro_layer).is_file():
            raise FileNotFoundError(
                f"Local hydrographic layer not found: {options.hydro_layer}"
            )
    elif (
        options.hydro_georef_verified
        or options.hydro_layer_names
        or options.hydro_source_crs
        or options.hydro_metric_crs
    ):
        raise ValueError("Hydrographic options require an explicit local hydro layer")
    if options.gap_ocr_review and (
        not options.gravity_review
        or not options.remove_label_text
        or not options.use_ocr
        or options.ocr_engine != "rapid"
        or options.labels_file is not None
    ):
        raise ValueError(
            "Gap OCR review requires gravity review, text masking, local RapidOCR and no manual/no-OCR mode"
        )
    if options.remove_label_text and not options.gravity_review:
        raise ValueError("Text removal requires gravity review mode")
    hmin, hmax = options.hachure_tick_px
    if (
        not all(math.isfinite(v) for v in (hmin, hmax, options.hachure_corridor_px))
        or not 0 < options.hachure_corridor_px < hmin < hmax
    ):
        raise ValueError("Hachure distances require 0 < corridor < min tick < max tick")
    if options.hachure_convention not in {None, "decrease", "increase"}:
        raise ValueError("Invalid hachure convention")
    if options.hachure_convention is not None and (
        not options.gravity_review
        or options.label_step is None
        or not math.isfinite(options.label_step)
        or options.label_step <= 0
    ):
        raise ValueError(
            "Hachure inference requires gravity review and verified positive label step"
        )
    if not input_path.is_file():
        raise FileNotFoundError(f"Input raster does not exist: {input_path}")
    _check_output(output_path, options)
    if output_path.suffix.lower() == ".shp" and output_path.parent.is_dir():
        from gravdigitizer.georef import discover_rasters

        stems = {output_path.stem.casefold()}
        if options.gravity_review:
            stems.add(
                output_path.with_suffix(f".review{output_path.suffix}").stem.casefold()
            )
        if options.remove_label_text:
            stems.add(
                output_path.with_suffix(
                    f".unmasked{output_path.suffix}"
                ).stem.casefold()
            )
        if any(
            p.stem.casefold() in stems for p in discover_rasters(output_path.parent)
        ):
            raise ValueError(
                "Shapefile basename collides with an input raster and could overwrite its CRS/world sidecars; use a different output basename or directory."
            )
    # Even explicit overwrite is for generated products, not source maps,
    # control files, or reviewed anchor inputs.
    generated = [output_path]
    if options.gravity_review:
        generated.extend(
            (
                output_path.with_suffix(f".review{output_path.suffix}"),
                output_path.with_suffix(".values_review.csv"),
            )
        )
    if options.remove_label_text:
        generated.extend(
            (
                output_path.with_suffix(".textmask.png"),
                output_path.with_suffix(f".unmasked{output_path.suffix}"),
            )
        )
    if options.gap_ocr_review:
        generated.append(output_path.with_suffix(".gap_ocr_review.csv"))
    if options.preview:
        generated.append(output_path.with_suffix(".preview.png"))
    if options.export_anchors:
        generated.append(output_path.with_suffix(".anchors.csv"))
    protected = {
        p.resolve()
        for p in (
            input_path,
            options.gcps_source,
            options.world_file,
            options.labels_file,
            options.register_reference,
            options.hydro_layer,
        )
        if p is not None
    }
    if any(p.resolve() in protected for p in generated):
        raise ValueError(
            "An output would overwrite a source raster, control file or reviewed anchors"
        )
    if options.hydro_layer is not None:
        hydro = Path(options.hydro_layer)
        if any(
            p.parent.resolve() == hydro.parent.resolve()
            and p.stem.casefold() == hydro.stem.casefold()
            for p in generated
        ):
            raise ValueError("Output basename collides with local hydrographic source")
    gcp_digest = None
    if options.gcps_source is not None:
        saved_gcps, gcp_digest = load_gcps_with_hash(options.gcps_source)
        if saved_gcps != list(options.gcps or []) or (
            options.gcps_source_sha256 is not None
            and options.gcps_source_sha256 != gcp_digest
        ):
            raise ValueError("Saved GCP file changed since digitize controls were read")
    elif options.gcps_source_sha256 is not None:
        raise ValueError("GCP source digest requires a saved GCP file")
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
        "gcp_input_sha256": gcp_digest,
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
    native_crs = crs if referenced else None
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

    def native_world_geometry(contour):
        points = [(float(x), float(y)) for x, y in contour.points]
        return (
            [transform * (x + 0.5, y + 0.5) for x, y in points]
            if referenced
            else points
        )

    def world_geometry(contour):
        geometry = native_world_geometry(contour)
        if coordinate_transformer is not None:
            xx, yy = zip(*geometry)
            xx, yy = coordinate_transformer.transform(xx, yy, errcheck=True)
            geometry = list(zip(xx, yy))
        return geometry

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

    def trace(**extra):
        return extract_contours(
            raster.image,
            min_length_px=options.min_length_px,
            color_mode=options.color_mode,
            roi=options.roi,
            auto_frame=options.auto_frame,
            remove_grid=options.remove_grid,
            max_gap_px=options.max_gap_px,
            simplify_px=options.simplify_px,
            **extra,
        )

    # Keep baseline timing and behavior: only OCR if actual candidates exist.
    candidates = [] if options.gravity_review else trace()
    contours = [
        c
        for c in candidates
        if len(c.points) >= 2 and float(c.confidence) >= options.min_contour_confidence
    ]
    report["gravity_review"] = options.gravity_review
    report["gravity_threshold"] = (
        options.gravity_threshold if options.gravity_review else None
    )
    report["text_removal_requested"] = options.remove_label_text
    report["hachure_convention"] = options.hachure_convention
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
    elif options.use_ocr and (contours or options.gravity_review):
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
    review_contours = []
    review_rows = []
    accepted_indices = []
    active_mask = None
    active_regions = []
    unmasked_contours = None
    gap_result = None
    gap_negative_positions = []
    gap_conflict_records = []
    if options.gravity_review:
        from gravdigitizer.semantic import classify_contours

        def region_record(region):
            return {
                "anchor": {
                    "x": region.anchor.x,
                    "y": region.anchor.y,
                    "text": region.anchor.text,
                    "source": region.anchor.source,
                    "confidence": region.anchor.confidence,
                },
                "bbox": list(region.bbox),
                "axis": list(region.axis),
                "glyph_count": int(region.glyph_count),
                "removed_pixels": int(region.removed_pixels),
            }

        def uniquely_bridged(paths, region_count):
            claims = [set() for _ in range(region_count)]
            for i, candidate in enumerate(paths):
                for bridge in getattr(candidate, "text_bridges", ()):
                    if not 0 <= bridge.region_index < region_count:
                        raise RuntimeError("Invalid text bridge region index")
                    claims[bridge.region_index].add(i)
            return [i for i, claim in enumerate(claims) if len(claim) == 1]

        if options.remove_label_text:
            from gravdigitizer.textmask import build_label_text_mask

            # An OCR proposal alone cannot erase isolated real contour loops.
            # Always retain untouched candidate geometry, including removed or
            # altered traces, in a separate audit layer. Trials run sequentially.
            text_result = build_label_text_mask(
                raster.image,
                [a for a in anchors if a.source != "manual" and a.text],
                roi=options.roi,
                min_confidence=max(0.8, options.ocr_confidence),
            )
            unmasked_contours = trace()
            candidates = unmasked_contours
            active_mask = np.zeros_like(text_result.mask)
            kept = []
            if text_result.regions:
                trial = trace(
                    text_mask=text_result.mask, text_regions=text_result.regions
                )
                kept = uniquely_bridged(trial, len(text_result.regions))
                if kept:
                    active_regions = [text_result.regions[i] for i in kept]
                    active_mask = text_result.mask_for_regions(kept)
                    if len(kept) == len(text_result.regions):
                        candidates = trial
                    else:
                        del trial
                        candidates = trace(
                            text_mask=active_mask, text_regions=active_regions
                        )
                        # Reconsidering the mask may remove a formerly unique bridge.
                        # Prefer the untouched baseline to repeated masking attempts.
                        if len(
                            uniquely_bridged(candidates, len(active_regions))
                        ) != len(active_regions):
                            candidates = unmasked_contours
                            kept = []
                            active_regions = []
                            active_mask.fill(False)
                else:
                    del trial
            report["text_mask_proposed_pixels"] = int(
                np.count_nonzero(text_result.mask)
            )
            report["text_mask_removed_pixels"] = int(np.count_nonzero(active_mask))
            report["text_proposed_regions"] = [
                {**region_record(r), "applied": i in kept}
                for i, r in enumerate(text_result.regions)
            ]
            report["text_regions"] = [region_record(r) for r in active_regions]
            report["text_mask_rejected_regions"] = len(text_result.regions) - len(
                active_regions
            )
            report["unmasked_candidate_count"] = len(unmasked_contours)
            report["text_mask_min_confidence"] = max(0.8, options.ocr_confidence)
            if not active_regions:
                report["warnings"].append(
                    "No uniquely bridged OCR glyph group was confirmed; unmasked candidate geometry retained."
                )
            elif len(active_regions) < len(text_result.regions):
                report["warnings"].append(
                    "Unsupported OCR masks were rejected. Only uniquely bridged glyph regions were suppressed; unmasked geometry retained separately."
                )
            del text_result
            if options.gap_ocr_review:
                import cv2

                from gravdigitizer.gap_ocr import propose_gap_review_anchors

                # Geometry already finalized using only normal OCR. Gap OCR may
                # propose false numbers beside profile/river strokes; its new
                # proposals never enter masking, bridging or contour inference.
                old_threads = cv2.getNumThreads()
                try:
                    gap_result = propose_gap_review_anchors(
                        raster.image,
                        unmasked_contours,
                        existing_anchors=anchors,
                        min_confidence=max(0.8, options.ocr_confidence),
                        value_range=options.label_range,
                        value_step=options.label_step,
                        value_scale=options.label_scale,
                        implicit_decimal_places=options.implicit_decimal_places,
                        unsigned_sign=options.unsigned_sign,
                        roi=options.roi,
                    )
                    report["gap_ocr_review"] = {
                        "status": "completed",
                        "stats": gap_result.stats,
                        "proposals": [asdict(p) for p in gap_result.proposals],
                        "note": "Review only on unmasked working-raster paths. New proposals do not change line geometry or assign values; conflicting or nearby unresolved evidence can veto value suggestions.",
                    }
                except (RuntimeError, ImportError) as error:
                    report["gap_ocr_review"] = {
                        "status": "unavailable",
                        "reason": str(error),
                        "proposals": [],
                    }
                    report["warnings"].append(
                        "Gap OCR review unavailable: " + str(error)
                    )
                finally:
                    cv2.setNumThreads(old_threads)
        else:
            candidates = trace()
        classified = classify_contours(
            raster.image,
            candidates,
            color_mode=options.color_mode,
            threshold=options.gravity_threshold,
        )
        if len(classified) != len(candidates):
            raise RuntimeError("Invalid semantic classification length")
        contours = []
        for index, (contour, classification) in enumerate(
            zip(candidates, classified, strict=True)
        ):
            accepted = (
                classification.class_name == "gravity_candidate"
                and float(contour.confidence) >= options.min_contour_confidence
                and len(contour.points) >= 2
            )
            row = {
                "candidate_index": index,
                "class_name": str(classification.class_name),
                "class_confidence": float(classification.confidence),
                "reason": list(classification.reason),
                "extraction_confidence": float(contour.confidence),
                "text_bridges": [
                    asdict(b) for b in getattr(contour, "text_bridges", ())
                ],
                "accepted": accepted,
            }
            if accepted:
                contours.append(contour)
                accepted_indices.append(index)
                row.update(layer="main", Id=len(contours))
            elif len(contour.points) >= 2:
                review_contours.append(contour)
                row.update(layer="review", Id=len(review_contours))
            else:
                row.update(layer=None, Id=None)
            review_rows.append(row)
        report["semantic_classifications"] = review_rows
        report["semantic_class_counts"] = dict(
            Counter(row["class_name"] for row in review_rows)
        )
        report["review_contour_count"] = len(review_contours)
        report["warnings"].append(
            "Experimental gravity selection: semantic classification is a reviewable heuristic, not verified gravity interpretation. All rejected valid lines remain in a separate review layer."
        )
        # In this mode, ordinary nearest-line OCR attribution is disabled. A
        # supported bridge may justify assignment independently; manual points are explicit.
        if options.labels_file is None:
            report["warnings"].append(
                "Experimental gravity mode does not assign numeric OCR values by nearest-line distance; manual or bridge-supported values only."
            )
    report.update(
        candidate_count=len(candidates),
        contour_count=len(contours),
        filtered_count=len(candidates) - len(contours),
    )
    if options.gravity_review:
        from gravdigitizer.textmask import (
            assign_label_regions,
            provisional_bridge_labels,
        )

        trusted_ocr = (
            anchors_ready
            and options.labels_file is None
            and options.ocr_engine == "tesseract"
        )
        full_direct = assign_label_regions(
            [c.points for c in candidates],
            active_regions,
            [getattr(c, "text_bridges", ()) for c in candidates],
            manual_anchors=anchors if options.labels_file is not None else [],
            trusted_ocr=trusted_ocr,
            max_distance=options.label_distance,
            min_confidence=options.ocr_confidence,
        )
        if len(full_direct) != len(candidates):
            raise RuntimeError("Invalid semantic label assignment length")
        if trusted_ocr:
            report["label_detection"] = "ocr_bridge_only"
        provisional = provisional_bridge_labels(
            [c.points for c in candidates],
            active_regions,
            [getattr(c, "text_bridges", ()) for c in candidates],
            min_confidence=options.ocr_confidence,
        )
        if len(provisional) != len(candidates):
            raise RuntimeError("Invalid provisional bridge label length")
        if gap_result is not None:
            # Preserve conflicting raw readings and abstain from even a signed
            # provisional value on the associated region. It cannot seed a
            # hachure review suggestion until reviewed by a person.
            for proposal_index, proposal in enumerate(gap_result.proposals):
                is_conflict = proposal.status.startswith("conflicting")
                if proposal.anchor is not None:
                    center = (proposal.anchor.x, proposal.anchor.y)
                elif is_conflict:
                    # Even an internally contradictory recognition may have no
                    # accepted anchor; preserve the observed gap center as
                    # spatial negative evidence, never as a value.
                    center = getattr(proposal, "conflict_center", None)
                    if center is None:
                        center = tuple(
                            np.asarray(proposal.endpoints, dtype=float).mean(axis=0)
                        )
                else:
                    continue
                xy = tuple(float(v) for v in center)
                if len(xy) != 2 or not all(math.isfinite(v) for v in xy):
                    raise RuntimeError("Invalid gap OCR negative-evidence coordinates")
                if proposal.status != "duplicate_existing_anchor":
                    gap_negative_positions.append(xy)
                if is_conflict:
                    gap_conflict_records.append(
                        {
                            "proposal_index": proposal_index,
                            "center_xy": xy,
                            "status": proposal.status,
                            "readings": proposal.readings,
                            "anchor": asdict(proposal.anchor)
                            if proposal.anchor is not None
                            else None,
                        }
                    )
            report["gap_ocr_review"]["negative_evidence_positions"] = (
                gap_negative_positions
            )
            scale = float(np.clip(max(raster.width, raster.height) * 0.0042, 12, 24))
            radius = max(8, scale * 0.8)
            n_conflict = 0
            for i, record in enumerate(provisional):
                if record is None:
                    continue
                indices = {
                    reading["region_index"] for reading in record.get("readings", [])
                }
                matches = [
                    record
                    for record in gap_conflict_records
                    if any(
                        math.hypot(
                            record["center_xy"][0] - active_regions[j].anchor.x,
                            record["center_xy"][1] - active_regions[j].anchor.y,
                        )
                        <= radius
                        for j in indices
                    )
                ]
                if matches:
                    provisional[i] = {
                        **record,
                        "value": None,
                        "magnitude": None,
                        "sign_state": "conflict",
                        "gap_ocr_conflicts": matches,
                    }
                    n_conflict += 1
            report["gap_ocr_review"]["conflicting_bridge_values_abstained"] = n_conflict
            if n_conflict:
                report["warnings"].append(
                    "Gap OCR conflicted with existing bridge proposals; affected physical candidate values were set to review-only conflict, not silently resolved."
                )
        report["provisional_bridge_label_count"] = sum(
            v is not None for v in provisional
        )
        report["provisional_bridge_main_count"] = sum(
            provisional[i] is not None for i in accepted_indices
        )
        for row, assignment, candidate in zip(
            review_rows, full_direct, provisional, strict=True
        ):
            row["direct_label_evidence"] = asdict(assignment)
            row["provisional_label_evidence"] = candidate
        if options.hydro_layer is not None:
            from pyproj import CRS

            hydro_detail = {
                "status": "abstained",
                "source": str(options.hydro_layer),
                "layer_names": options.hydro_layer_names,
                "source_crs_override": options.hydro_source_crs,
                "georef_verified_explicitly": options.hydro_georef_verified,
                "geometry_crs": str(native_crs) if referenced else None,
                "output_crs": str(crs) if referenced else None,
                "comparison_crs": None,
                "downgraded_count": 0,
                "note": "External local hydrographic comparison only; never erase geometry, infer values or upload source maps.",
            }
            report["hydrographic_overlay"] = hydro_detail
            if not referenced or approx or not options.hydro_georef_verified:
                hydro_detail["reason"] = (
                    "requires reliable geographic coordinates and explicit verified georeferencing"
                )
            else:
                metric = CRS.from_user_input(options.hydro_metric_crs or crs)
                if (
                    not metric.is_projected
                    or not metric.axis_info
                    or any(
                        abs(a.unit_conversion_factor - 1) > 1e-9
                        for a in metric.axis_info[:2]
                    )
                ):
                    hydro_detail["reason"] = (
                        "metric projected comparison CRS required; set --hydro-metric-crs explicitly"
                    )
                else:
                    from shapely.geometry import LineString

                    from gravdigitizer.hydro_overlay import (
                        HydroTransformError,
                        load_hydro_layer,
                    )

                    trial = []
                    overlay = None
                    try:
                        overlay = load_hydro_layer(
                            options.hydro_layer,
                            source_crs=options.hydro_source_crs,
                            metric_crs=metric,
                            layers=options.hydro_layer_names,
                        )
                        hydro_detail["metadata"] = overlay.metadata
                        if not overlay.metadata.get("indexed_segment_count"):
                            hydro_detail["reason"] = (
                                "local hydrographic layer has no usable line or water-boundary segments"
                            )
                        else:
                            for i in accepted_indices:
                                is_protected = (
                                    bool(getattr(candidates[i], "text_bridges", ()))
                                    or full_direct[i].value is not None
                                )
                                evidence = overlay.match(
                                    LineString(native_world_geometry(candidates[i])),
                                    geometry_crs=native_crs,
                                    protected=is_protected,
                                )
                                trial.append((i, is_protected, evidence))
                            hydro_detail.update(
                                status="completed",
                                reason=None,
                                comparison_crs=metric.to_string(),
                            )
                    except HydroTransformError as error:
                        # One unsafe operation makes the entire overlay abstain.
                        # No row mutations occur before the full trial succeeds.
                        hydro_detail["reason"] = str(error)
                    if overlay is not None:
                        hydro_detail["candidate_coordinate_operations"] = list(
                            overlay.candidate_operations.values()
                        )
                    hydro_detail["thresholds"] = {
                        "tolerance_m": 75,
                        "sample_m": 25,
                        "angle_deg": 30,
                        "min_run_m": 300,
                        "min_coverage": 0.65,
                    }
                    if hydro_detail["status"] == "completed":
                        hydro_detail["tested_main_count"] = len(trial)
                        hydro_detail["protected_count"] = sum(
                            protected for _, protected, _ in trial
                        )
                        for i, is_protected, evidence in trial:
                            row = review_rows[i]
                            row["pre_hydro_layer"] = row["layer"]
                            row["pre_hydro_Id"] = row["Id"]
                            row["hydrographic_evidence"] = asdict(evidence)
                            row["hydro_action"] = (
                                "protected" if is_protected else "retained"
                            )
                            if evidence.review_recommended and not is_protected:
                                row["accepted"] = False
                                row["pre_hydro_class_name"] = row["class_name"]
                                row["class_name"] = "ambiguous"
                                row["reason"].append(
                                    "local_hydrographic_alignment_review"
                                )
                                row["hydro_action"] = "downgraded_to_review"
                                hydro_detail["downgraded_count"] += 1
                        # Repartition and assign final Ids before applying values or writing CSVs.
                        accepted_indices, contours, review_contours = [], [], []
                        for i, (row, contour) in enumerate(
                            zip(review_rows, candidates, strict=True)
                        ):
                            if row["accepted"]:
                                accepted_indices.append(i)
                                contours.append(contour)
                                row.update(layer="main", Id=len(contours))
                            elif len(contour.points) >= 2:
                                review_contours.append(contour)
                                row.update(layer="review", Id=len(review_contours))
                            else:
                                row.update(layer=None, Id=None)
                        report.update(
                            contour_count=len(contours),
                            review_contour_count=len(review_contours),
                            filtered_count=len(candidates) - len(contours),
                            semantic_class_counts=dict(
                                Counter(row["class_name"] for row in review_rows)
                            ),
                            provisional_bridge_main_count=sum(
                                provisional[i] is not None for i in accepted_indices
                            ),
                        )
            if hydro_detail["status"] == "abstained":
                report["warnings"].append(
                    "Hydrographic overlay abstained: " + hydro_detail["reason"]
                )
            else:
                report["warnings"].append(
                    "Local hydrographic alignment is review evidence, not proof: river mapping may be sparse, disconnected fragments may combine into a matched run, historic map and modern geography may differ. All flagged lines retained in review."
                )
        assignments = [full_direct[i] for i in accepted_indices]
    else:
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
    if options.gravity_review:
        from gravdigitizer.hachures import (
            detect_hachures,
            infer_hachure_values,
            suggest_hachure_values,
        )

        report["hachure_detection_parameters"] = {
            "min_tick_px": hmin,
            "max_tick_px": hmax,
            "corridor_px": options.hachure_corridor_px,
            "min_ticks": 2,
            "coordinate_space": "working_pixels",
        }
        if report["resampled"] and options.hachure_convention is not None:
            report["warnings"].append(
                "Hachure distances are working-pixel tolerances, not automatically scaled. Recheck tick size on the resampled image before relying on inference."
            )
        evidence = detect_hachures(
            raster.image,
            candidates,
            color_mode=options.color_mode,
            min_tick_px=hmin,
            max_tick_px=hmax,
            corridor_px=options.hachure_corridor_px,
        )
        report["hachure_evidence"] = [
            {"candidate_index": int(i), **asdict(e)}
            for i, e in sorted(evidence.items())
        ]
        # Unselected ring candidates remain spatial constraints. Omitting them
        # could skip an intermediate ring and infer an incorrect contour step.
        absence_reasons = {
            "",
            "no nearby label",
            "no unambiguous label",
            "no confirmed label bridge",
        }
        # Rejected candidates never seed or receive an inferred value, but
        # direct evidence on an immediate rejected descendant must still veto
        # confident nesting extrapolation. Keep it as explicit abstention.
        full_assignments = [
            LabelAssignment(None, 0.0, "unassigned", "semantic_review_direct_evidence")
            if direct.value is not None or direct.reason not in absence_reasons
            else LabelAssignment(None, 0.0, "unknown", "semantic_review")
            for direct in full_direct
        ]
        for i, assignment in zip(accepted_indices, assignments, strict=True):
            full_assignments[i] = assignment
        if options.hachure_convention is not None and (
            anchors or gap_negative_positions
        ):
            from shapely.geometry import LineString, Point

            ink_anchors = [Point(a.x, a.y) for a in anchors]
            gap_points = [Point(*xy) for xy in gap_negative_positions]
            eligible_reasons = {
                "",
                "no nearby label",
                "no unambiguous label",
                "no confirmed label bridge",
            }
            blocked_count = 0
            gap_blocked_count = 0
            accepted_set = set(accepted_indices)
            for i in range(len(candidates)):
                current = full_assignments[i]
                allowed = eligible_reasons if i in accepted_set else {"semantic_review"}
                if current.value is not None or (
                    current.reason not in allowed
                    and not (
                        gap_points and current.reason == "provisional label bridge"
                    )
                ):
                    continue
                line = LineString(candidates[i].points)
                near_direct = any(
                    line.distance(anchor) <= options.label_distance
                    for anchor in ink_anchors
                )
                near_gap = any(
                    line.distance(point) <= options.label_distance
                    for point in gap_points
                )
                if current.reason == "provisional label bridge" and not near_gap:
                    continue
                if near_direct or near_gap:
                    # Even unaccepted OCR (unknown sign, conflicting candidates,
                    # no unique text bridge) is unresolved direct evidence.
                    full_assignments[i] = LabelAssignment(
                        None,
                        0.0,
                        "unassigned",
                        (
                            "nearby unresolved gap evidence"
                            if near_gap
                            else "nearby unresolved direct label evidence"
                        )
                        if i in accepted_set
                        else "semantic_review_direct_evidence",
                    )
                    blocked_count += 1
                    gap_blocked_count += int(near_gap)
            report["hachure_blocked_nearby_label_count"] = blocked_count
            if options.gap_ocr_review:
                report["gap_ocr_review"]["hachure_blocked_nearby_gap_count"] = (
                    gap_blocked_count
                )
        inferred = infer_hachure_values(
            candidates,
            full_assignments,
            evidence,
            step=options.label_step,
            convention=options.hachure_convention,
        )
        if len(inferred) != len(candidates):
            raise RuntimeError("Invalid hachure assignment length")
        previous = assignments
        assignments = [inferred[i] for i in accepted_indices]
        if options.label_range is not None:
            lo, hi = options.label_range
            assignments = [
                old
                if old.value is None
                and new.value is not None
                and not lo <= new.value <= hi
                else new
                for old, new in zip(previous, assignments, strict=True)
            ]
        for i, assignment in zip(accepted_indices, assignments, strict=True):
            review_rows[i]["final_label_assignment"] = asdict(assignment)
        if options.hachure_convention is not None:
            suggestions = suggest_hachure_values(
                candidates,
                full_assignments,
                evidence,
                provisional_labels={
                    i: value for i, value in enumerate(provisional) if value is not None
                },
                step=options.label_step,
                convention=options.hachure_convention,
            )
            unresolved = {
                i
                for i, assignment in zip(accepted_indices, assignments, strict=True)
                if assignment.value is None
            }
            suggestions = [
                s
                for s in suggestions
                if s.candidate_index in unresolved
                and (
                    options.label_range is None
                    or options.label_range[0]
                    <= s.suggested_value
                    <= options.label_range[1]
                )
            ]
        else:
            suggestions = []
        for suggestion in suggestions:
            review_rows[suggestion.candidate_index]["hachure_suggestion"] = asdict(
                suggestion
            )
        report["hachure_review_suggestions"] = [asdict(s) for s in suggestions]
        report["hachure_review_suggestion_count"] = len(suggestions)
        report["hachure_inferred_count"] = sum(
            old.value is None and new.value is not None
            for old, new in zip(previous, assignments, strict=True)
        )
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

    features = [
        ContourFeature(
            geometry=world_geometry(contour),
            value=assignment.value,
            confidence=float(contour.confidence),
            source=input_path.name,
            label_method=assignment.source,
            label_confidence=float(assignment.confidence),
        )
        for contour, assignment in zip(contours, assignments, strict=True)
    ]
    if options.gcps_source is not None and (
        hashlib.sha256(Path(options.gcps_source).read_bytes()).hexdigest() != gcp_digest
    ):
        raise ValueError("Saved GCP file changed during digitization")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = export_contours(output_path, features, crs=crs if referenced else None)
    report.update(status="completed", output=str(written))
    if options.gravity_review:
        review_path = output_path.with_suffix(f".review{output_path.suffix}")
        review_features = [
            ContourFeature(
                geometry=world_geometry(contour),
                confidence=float(contour.confidence),
                source=input_path.name,
                label_method="semantic_review",
            )
            for contour in review_contours
        ]
        export_contours(review_path, review_features, crs=crs if referenced else None)
        report["semantic_review_layer"] = str(review_path)
        values_path = output_path.with_suffix(".values_review.csv")
        from gravdigitizer.apply_values import layer_fingerprint

        fingerprints = {
            "main": layer_fingerprint(output_path),
            "review": layer_fingerprint(review_path),
        }
        report["source_fingerprints"] = fingerprints
        value_columns = (
            "layer",
            "Id",
            "candidate_index",
            "class_name",
            "hydro_action",
            "hydro_coverage",
            "hydro_run_m",
            "hydro_reason",
            "hydro_sources",
            "candidate_value",
            "magnitude",
            "sign_state",
            "raw_text",
            "candidate_source",
            "candidate_confidence",
            "region_index",
            "candidate_review_only",
            "hachure_parent_index",
            "hachure_rule",
            "hachure_delta",
            "Z_mGal",
            "Z_method",
            "Z_confidence",
            "Z_reason",
            "review_required",
            "source_fingerprint",
            "approved",
            "approved_value",
        )
        with values_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=value_columns)
            writer.writeheader()
            for row in review_rows:
                if row["layer"] is None:
                    continue
                candidate = row.get("provisional_label_evidence") or {}
                hachure = row.get("hachure_suggestion") or {}
                if hachure and not candidate:
                    candidate = {
                        "value": hachure["suggested_value"],
                        "magnitude": abs(hachure["suggested_value"]),
                        "sign_state": "provisional_hachure_from_"
                        + hachure["seed_sign_state"],
                        "source": "hachure_review_suggestion",
                        "confidence": hachure["confidence"],
                    }
                written_label = row.get("final_label_assignment") or {}
                hydro = row.get("hydrographic_evidence") or {}
                writer.writerow(
                    {
                        "layer": row["layer"],
                        "source_fingerprint": fingerprints[row["layer"]],
                        "approved": False,
                        "approved_value": "",
                        "Id": row["Id"],
                        "candidate_index": row["candidate_index"],
                        "class_name": row["class_name"],
                        "hydro_action": row.get("hydro_action"),
                        "hydro_coverage": hydro.get("coverage"),
                        "hydro_run_m": hydro.get("max_run_m"),
                        "hydro_reason": hydro.get("reason"),
                        "hydro_sources": json.dumps(
                            hydro.get("matched_sources"), ensure_ascii=False
                        )
                        if hydro.get("matched_sources")
                        else "",
                        "candidate_value": candidate.get("value"),
                        "magnitude": candidate.get("magnitude"),
                        "sign_state": candidate.get("sign_state"),
                        "raw_text": candidate.get("text"),
                        "candidate_source": candidate.get("source"),
                        "candidate_confidence": candidate.get("confidence"),
                        "region_index": candidate.get("region_index"),
                        "candidate_review_only": bool(candidate),
                        "hachure_parent_index": hachure.get("parent_index"),
                        "hachure_rule": hachure.get("rule"),
                        "hachure_delta": hachure.get("delta"),
                        "Z_mGal": written_label.get("value"),
                        "Z_method": written_label.get("source"),
                        "Z_confidence": written_label.get("confidence"),
                        "Z_reason": written_label.get("reason"),
                        "review_required": bool(candidate)
                        or row["layer"] == "review"
                        or written_label.get("value") is None
                        or written_label.get("source") == "hachure_inferred",
                    }
                )
        report["values_review_csv"] = str(values_path)
        if active_mask is not None:
            from PIL import Image

            text_path = output_path.with_suffix(".textmask.png")
            Image.fromarray(active_mask.astype(np.uint8) * 255).save(text_path)
            report["text_mask"] = str(text_path)
            unmasked_path = output_path.with_suffix(f".unmasked{output_path.suffix}")
            unmasked_features = [
                ContourFeature(
                    geometry=world_geometry(c),
                    confidence=float(c.confidence),
                    source=input_path.name,
                    label_method="unmasked_audit",
                )
                for c in unmasked_contours
                if len(c.points) >= 2
            ]
            export_contours(
                unmasked_path, unmasked_features, crs=crs if referenced else None
            )
            report["unmasked_audit_layer"] = str(unmasked_path)
        if options.gap_ocr_review:
            gap_path = output_path.with_suffix(".gap_ocr_review.csv")
            unmasked_fp = layer_fingerprint(unmasked_path)
            coordinate_space = "working_pixel_centers_x_col_y_row"
            calibration_state = (
                "configured_range_and_step"
                if options.label_range is not None and options.label_step is not None
                else "unverified_physical_calibration"
            )
            report["gap_ocr_review"].update(
                unmasked_fingerprint=unmasked_fp,
                coordinate_space=coordinate_space,
                working_width=raster.width,
                working_height=raster.height,
                rectified=report["rectified"],
                resampled=report["resampled"],
                calibration_state=calibration_state,
            )
            gap_fields = (
                "proposal_index",
                "source_raster",
                "unmasked_fingerprint",
                "coordinate_space",
                "working_width",
                "working_height",
                "calibration_state",
                "center_xy_px",
                "unmasked_path_index_a",
                "unmasked_path_index_b",
                "unmasked_Id_a",
                "unmasked_Id_b",
                "endpoint_a_px",
                "endpoint_b_px",
                "crop_bbox_px",
                "geometry_score",
                "tangent_alignment",
                "gap_length_px",
                "glyph_score",
                "status",
                "raw_text",
                "raw_status",
                "candidate_value",
                "magnitude",
                "sign_state",
                "candidate_confidence",
                "candidate_source",
                "readings_json",
                "review_only",
            )
            unmasked_ids = {
                i: j
                for j, i in enumerate(
                    (i for i, c in enumerate(unmasked_contours) if len(c.points) >= 2),
                    1,
                )
            }
            with gap_path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=gap_fields)
                writer.writeheader()
                for i, proposal in enumerate(
                    gap_result.proposals if gap_result is not None else []
                ):
                    anchor = proposal.anchor
                    unknown = anchor is not None and anchor.source in {
                        "ocr_unsigned",
                        "rapid_ocr_unsigned",
                    }
                    center = (
                        (anchor.x, anchor.y)
                        if anchor is not None
                        else getattr(proposal, "conflict_center", None)
                    )
                    if center is None:
                        center = tuple(
                            float(v)
                            for v in np.asarray(proposal.endpoints, dtype=float).mean(
                                axis=0
                            )
                        )
                    conflict_radius = max(
                        8,
                        float(
                            np.clip(max(raster.width, raster.height) * 0.0042, 12, 24)
                        )
                        * 0.8,
                    )
                    conflict = proposal.status.startswith("conflicting") or any(
                        math.hypot(
                            center[0] - record["center_xy"][0],
                            center[1] - record["center_xy"][1],
                        )
                        <= conflict_radius
                        for record in gap_conflict_records
                    )
                    writer.writerow(
                        {
                            "proposal_index": i,
                            "source_raster": input_path.name,
                            "unmasked_fingerprint": unmasked_fp,
                            "coordinate_space": coordinate_space,
                            "working_width": raster.width,
                            "working_height": raster.height,
                            "calibration_state": calibration_state,
                            "center_xy_px": json.dumps(center),
                            "unmasked_path_index_a": proposal.path_indices[0],
                            "unmasked_path_index_b": proposal.path_indices[1],
                            "unmasked_Id_a": unmasked_ids.get(proposal.path_indices[0]),
                            "unmasked_Id_b": unmasked_ids.get(proposal.path_indices[1]),
                            "endpoint_a_px": json.dumps(proposal.endpoints[0]),
                            "endpoint_b_px": json.dumps(proposal.endpoints[1]),
                            "crop_bbox_px": json.dumps(proposal.crop_bbox),
                            "geometry_score": proposal.geometry_score,
                            "tangent_alignment": proposal.tangent_alignment,
                            "gap_length_px": proposal.gap_length_px,
                            "glyph_score": proposal.glyph_score,
                            "status": "conflicting_nearby_gap_proposal"
                            if conflict
                            and not proposal.status.startswith("conflicting")
                            else proposal.status,
                            "raw_status": proposal.status,
                            "raw_text": anchor.text if anchor else None,
                            "candidate_value": anchor.value
                            if anchor
                            and not unknown
                            and not conflict
                            and calibration_state == "configured_range_and_step"
                            else None,
                            "magnitude": abs(anchor.value)
                            if anchor and not conflict
                            else None,
                            "sign_state": "conflict"
                            if conflict
                            else "unknown"
                            if unknown
                            else (
                                "ocr_explicit_sign"
                                if anchor.text
                                and anchor.text.lstrip().startswith(
                                    ("+", "-", "−", "–")
                                )
                                else "configured_sheet_sign"
                            )
                            if anchor
                            else "unresolved",
                            "candidate_confidence": anchor.confidence
                            if anchor
                            else None,
                            "candidate_source": anchor.source if anchor else None,
                            "readings_json": json.dumps(
                                proposal.readings, ensure_ascii=False
                            ),
                            "review_only": True,
                        }
                    )
            report["gap_ocr_review"]["csv"] = str(gap_path)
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
            _preview(
                path, raster.image, contours, assignments, anchors, review_contours
            )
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
